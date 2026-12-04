import {
  env,
  evictDurableObject,
  introspectWorkflow,
  runInDurableObject,
  SELF,
} from "cloudflare:test";
import { getAgentByName } from "agents";
import { describe, expect, it } from "vitest";
import type {
  CommitRunResultPayload,
  DomainConfigResponse,
  EnqueueTaskResponse,
  GetHarnessResponse,
  GetLibraryResponse,
  ListRunsResponse,
  RunDetailResponse,
  RunSummary,
} from "../src/agent";
import type { RolloutResult } from "../src/executor";
import {
  createInitialHarness,
  diffHarnesses,
  type HarnessTree,
  validateHarness,
} from "../src/harness";
import type {
  ComposeResult,
  LibraryEntryInput,
  ProposeResult,
  ReflectEvaluation,
  ReflectOutput,
} from "../src/improver";
import {
  combineRunTokenUsage,
  createEmptyRunTokenUsage,
  mergeTokenUsageSummaries,
  type TokenUsageSummary,
} from "../src/llm";

interface ApiErrorResponse {
  readonly error: {
    readonly code: string;
    readonly message: string;
  };
}

const BASE_URL = "http://example.com";
const JSON_CONTENT_TYPE = "application/json; charset=utf-8";
const RUN_ID_REGEX = /^run_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const ISO_UTC_REGEX = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/;
const NON_EXISTENT_RUN_ID = "run_00000000-0000-4000-8000-000000000000";

let domainSeq = 0;

function uniqueDomain(prefix: string): string {
  domainSeq += 1;
  return `${prefix}-${domainSeq}-${crypto.randomUUID().slice(0, 8)}`;
}

async function fetchJson<T>(
  path: string,
  init?: RequestInit,
): Promise<{ readonly res: Response; readonly body: T }> {
  const res = await SELF.fetch(`${BASE_URL}${path}`, init);
  expect(res.headers.get("content-type")).toBe(JSON_CONTENT_TYPE);
  const body = (await res.json()) as T;
  return { res, body };
}

function postJson<T>(
  path: string,
  payload: unknown,
): Promise<{ readonly res: Response; readonly body: T }> {
  return fetchJson<T>(path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(payload),
  });
}

function patchJson<T>(
  path: string,
  payload: unknown,
): Promise<{ readonly res: Response; readonly body: T }> {
  return fetchJson<T>(path, {
    method: "PATCH",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(payload),
  });
}

function postRaw<T>(
  path: string,
  rawBody: string,
  method: "POST" | "PATCH" = "POST",
): Promise<{ readonly res: Response; readonly body: T }> {
  return fetchJson<T>(path, {
    method,
    headers: { "content-type": "application/json" },
    body: rawBody,
  });
}

async function sleep(ms: number): Promise<void> {
  await new Promise<void>((resolve) => {
    setTimeout(resolve, ms);
  });
}

async function waitForRunTerminal(
  domain: string,
  runId: string,
  options?: {
    readonly expectedStatus?: "completed" | "failed";
    readonly includeSteps?: boolean;
    readonly timeoutMs?: number;
  },
): Promise<RunDetailResponse> {
  const timeoutMs = options?.timeoutMs ?? 15_000;
  const query = options?.includeSteps === true ? "?includeSteps=true" : "";
  const deadline = Date.now() + timeoutMs;
  let lastRun: RunDetailResponse | null = null;

  while (Date.now() < deadline) {
    const { res, body } = await fetchJson<RunDetailResponse>(
      `/domains/${domain}/runs/${runId}${query}`,
    );
    expect(res.status).toBe(200);
    lastRun = body;
    if (body.status === "completed" || body.status === "failed") {
      if (options?.expectedStatus !== undefined) {
        expect(body.status).toBe(options.expectedStatus);
      }
      return body;
    }
    await sleep(25);
  }

  throw new Error(
    `Timed out waiting for run "${runId}" in domain "${domain}" to reach terminal state (last status: ${lastRun?.status ?? "none"}).`,
  );
}

function makeTokenUsageSummary(input: {
  readonly promptTokens: number;
  readonly cachedContentTokens: number;
  readonly outputTokens: number;
  readonly thoughtTokens: number;
  readonly llmCalls: number;
  readonly cacheHitCalls: number;
}): TokenUsageSummary {
  const uncachedPromptTokens = Math.max(0, input.promptTokens - input.cachedContentTokens);
  const totalTokens = input.promptTokens + input.outputTokens + input.thoughtTokens;
  const cacheHitRate =
    input.promptTokens > 0
      ? Math.round(Math.min(1, input.cachedContentTokens / input.promptTokens) * 10_000) / 10_000
      : 0;

  return {
    promptTokens: input.promptTokens,
    cachedContentTokens: input.cachedContentTokens,
    outputTokens: input.outputTokens,
    thoughtTokens: input.thoughtTokens,
    uncachedPromptTokens,
    totalTokens,
    cacheHitRate,
    llmCalls: input.llmCalls,
    cacheHitCalls: input.cacheHitCalls,
  };
}

function makeRolloutResult(
  summary: string,
  tokenUsage: TokenUsageSummary,
  artifacts: Readonly<Record<string, string>> = { "output.md": summary },
): RolloutResult {
  return {
    status: "submitted",
    submitted: true,
    finalSummary: summary,
    artifacts,
    trajectory: `[assistant] ${summary}`,
    metrics: {
      turns: tokenUsage.llmCalls,
      toolCalls: 2,
      toolErrors: 0,
      hookBlocks: 0,
      loadedSkills: [],
      compactionCount: 0,
      tokenUsage,
    },
  };
}

function makeCandidateV2Harness(base: HarnessTree): HarnessTree {
  const skillKey = "verify-json-output";
  const candidate: HarnessTree = {
    system: base.system.replace(
      "## Available Skills\n(none yet)",
      `## Available Skills\n- \`${skillKey}\`: Validate JSON deliverable keys before calling submit_deliverable.`,
    ),
    skills: {
      [skillKey]: {
        description: "Checklist for validating JSON deliverables before submission.",
        body: "Always verify that output.json parses cleanly and includes every required key before calling submit_deliverable.",
      },
    },
    hooks: [
      {
        id: "require-output-json",
        event: "beforeFinish",
        requireArtifactNames: ["output.json"],
        blockReason: "Write output.json before calling submit_deliverable.",
      },
    ],
  };

  const validation = validateHarness(candidate);
  if (!validation.ok) {
    throw new Error(`Invalid test v2 harness: ${JSON.stringify(validation.issues)}`);
  }

  return candidate;
}

describe("1. HTTP 7 endpoints contract and validation errors", () => {
  it("seeds v1 on GET /harness and validates limit/includeHarness query parameters", async () => {
    const domain = uniqueDomain("harness-api");
    const initialHarness = createInitialHarness();

    const { res, body } = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness`);
    expect(res.status).toBe(200);
    expect(body.domain).toBe(domain);
    expect(body.totalVersions).toBe(1);
    expect(body.current.version).toBe(1);
    expect(body.current.parentVersion).toBeNull();
    expect(body.current.sourceRunId).toBeNull();
    expect(body.current.harness).toEqual(initialHarness);
    expect(body.current.editsMd).toBe("");
    expect(body.current.edits).toEqual([]);
    expect(body.current.createdAt).toMatch(ISO_UTC_REGEX);

    expect(body.versions).toHaveLength(1);
    const [v1Summary] = body.versions;
    expect(v1Summary).toBeDefined();
    expect(v1Summary?.version).toBe(1);
    expect(v1Summary?.parentVersion).toBeNull();
    expect(v1Summary?.sourceRunId).toBeNull();
    expect(v1Summary?.isActive).toBe(true);
    expect(v1Summary?.editsMd).toBe("");
    expect(v1Summary?.edits).toEqual([]);
    expect(v1Summary?.createdAt).toMatch(ISO_UTC_REGEX);
    expect(v1Summary !== undefined && "harness" in v1Summary).toBe(false);

    // Explicit includeHarness=false and boundary limits
    const falseRes = await fetchJson<GetHarnessResponse>(
      `/domains/${domain}/harness?limit=1&includeHarness=false`,
    );
    expect(falseRes.res.status).toBe(200);
    expect(falseRes.body.versions).toHaveLength(1);
    expect(falseRes.body.versions[0]?.harness).toBeUndefined();

    const maxLimitRes = await fetchJson<GetHarnessResponse>(
      `/domains/${domain}/harness?limit=100&includeHarness=true`,
    );
    expect(maxLimitRes.res.status).toBe(200);
    expect(maxLimitRes.body.versions).toHaveLength(1);
    expect(maxLimitRes.body.versions[0]?.harness).toEqual(initialHarness);

    // Invalid query parameters
    for (const badQuery of [
      "?limit=0",
      "?limit=101",
      "?limit=-5",
      "?limit=1.5",
      "?limit=abc",
      "?limit=",
      "?includeHarness=1",
      "?includeHarness=yes",
      "?includeHarness=TRUE",
    ]) {
      const bad = await fetchJson<ApiErrorResponse>(`/domains/${domain}/harness${badQuery}`);
      expect(bad.res.status).toBe(400);
      expect(bad.body.error.code).toBe("INVALID_REQUEST");
      expect(bad.body.error.message.length).toBeGreaterThan(0);
    }
  });

  it("returns empty GET /library initially and validates limit boundaries", async () => {
    const domain = uniqueDomain("library-api");

    const { res, body } = await fetchJson<GetLibraryResponse>(`/domains/${domain}/library`);
    expect(res.status).toBe(200);
    expect(body).toEqual({
      domain,
      count: 0,
      entries: [],
    });

    const minLimit = await fetchJson<GetLibraryResponse>(`/domains/${domain}/library?limit=1`);
    expect(minLimit.res.status).toBe(200);
    expect(minLimit.body.entries).toEqual([]);

    const maxLimit = await fetchJson<GetLibraryResponse>(`/domains/${domain}/library?limit=200`);
    expect(maxLimit.res.status).toBe(200);
    expect(maxLimit.body.entries).toEqual([]);

    for (const badQuery of ["?limit=0", "?limit=201", "?limit=-1", "?limit=2.5", "?limit=nan"]) {
      const bad = await fetchJson<ApiErrorResponse>(`/domains/${domain}/library${badQuery}`);
      expect(bad.res.status).toBe(400);
      expect(bad.body.error.code).toBe("INVALID_REQUEST");
    }
  });

  it("supports GET/PATCH /config partial updates, null resets, validation, 16 KiB limit, and Allow header", async () => {
    const domain = uniqueDomain("config-api");

    const initial = await fetchJson<DomainConfigResponse>(`/domains/${domain}/config`);
    expect(initial.res.status).toBe(200);
    expect(initial.body).toEqual({
      domain,
      overrides: {
        solverModel: null,
        improverModel: null,
        maxToolTurns: null,
      },
      defaults: {
        solverModel: "gemini-4-hydrogen",
        improverModel: "gemini-4-hydrogen",
        maxToolTurns: 12,
      },
      effective: {
        solverModel: "gemini-4-hydrogen",
        improverModel: "gemini-4-hydrogen",
        maxToolTurns: 12,
      },
      updatedAt: null,
    });

    // Partial update 1: solverModel only
    const patch1 = await patchJson<DomainConfigResponse>(`/domains/${domain}/config`, {
      solverModel: "gemini-4-neon",
    });
    expect(patch1.res.status).toBe(200);
    expect(patch1.body.overrides).toEqual({
      solverModel: "gemini-4-neon",
      improverModel: null,
      maxToolTurns: null,
    });
    expect(patch1.body.effective).toEqual({
      solverModel: "gemini-4-neon",
      improverModel: "gemini-4-hydrogen",
      maxToolTurns: 12,
    });
    expect(patch1.body.updatedAt).toMatch(ISO_UTC_REGEX);

    // Partial update 2: maxToolTurns preserves solverModel
    const patch2 = await patchJson<DomainConfigResponse>(`/domains/${domain}/config`, {
      maxToolTurns: 7,
    });
    expect(patch2.res.status).toBe(200);
    expect(patch2.body.overrides).toEqual({
      solverModel: "gemini-4-neon",
      improverModel: null,
      maxToolTurns: 7,
    });
    expect(patch2.body.effective).toEqual({
      solverModel: "gemini-4-neon",
      improverModel: "gemini-4-hydrogen",
      maxToolTurns: 7,
    });

    // Partial null reset: resets solverModel while keeping maxToolTurns
    const patch3 = await patchJson<DomainConfigResponse>(`/domains/${domain}/config`, {
      solverModel: null,
    });
    expect(patch3.res.status).toBe(200);
    expect(patch3.body.overrides).toEqual({
      solverModel: null,
      improverModel: null,
      maxToolTurns: 7,
    });
    expect(patch3.body.effective).toEqual({
      solverModel: "gemini-4-hydrogen",
      improverModel: "gemini-4-hydrogen",
      maxToolTurns: 7,
    });

    // Full null reset
    const patch4 = await patchJson<DomainConfigResponse>(`/domains/${domain}/config`, {
      solverModel: null,
      improverModel: null,
      maxToolTurns: null,
    });
    expect(patch4.res.status).toBe(200);
    expect(patch4.body.overrides).toEqual({
      solverModel: null,
      improverModel: null,
      maxToolTurns: null,
    });
    expect(patch4.body.effective).toEqual(patch4.body.defaults);

    const afterReset = await fetchJson<DomainConfigResponse>(`/domains/${domain}/config`);
    expect(afterReset.res.status).toBe(200);
    expect(afterReset.body.overrides).toEqual({
      solverModel: null,
      improverModel: null,
      maxToolTurns: null,
    });
    expect(afterReset.body.updatedAt).toBe(patch4.body.updatedAt);

    // Reject empty object, unknown key, invalid model, out-of-range maxToolTurns, invalid JSON
    for (const invalidPayload of [
      {},
      { extraKey: "nope" },
      { solverModel: "UPPERCASE-INVALID" },
      { solverModel: "" },
      { maxToolTurns: 0 },
      { maxToolTurns: 31 },
      { maxToolTurns: 2.5 },
      { maxToolTurns: "12" },
    ]) {
      const bad = await patchJson<ApiErrorResponse>(`/domains/${domain}/config`, invalidPayload);
      expect(bad.res.status).toBe(400);
      expect(bad.body.error.code).toBe("INVALID_REQUEST");
    }

    const badJson = await postRaw<ApiErrorResponse>(
      `/domains/${domain}/config`,
      "{not-valid-json",
      "PATCH",
    );
    expect(badJson.res.status).toBe(400);
    expect(badJson.body.error.code).toBe("INVALID_REQUEST");

    // > 16 KiB UTF-8 payload -> 413 PAYLOAD_TOO_LARGE
    const oversizedConfigBody = `{"solverModel":"${"a".repeat(16 * 1024 + 32)}"}`;
    const tooLargeAscii = await postRaw<ApiErrorResponse>(
      `/domains/${domain}/config`,
      oversizedConfigBody,
      "PATCH",
    );
    expect(tooLargeAscii.res.status).toBe(413);
    expect(tooLargeAscii.body.error.code).toBe("PAYLOAD_TOO_LARGE");

    // Multi-byte UTF-8 body where string.length < 16 KiB but byte length > 16 KiB
    const multibyteConfigBody = `{"solverModel":"${"あ".repeat(6_000)}"}`;
    expect(multibyteConfigBody.length).toBeLessThan(16 * 1024);
    expect(new TextEncoder().encode(multibyteConfigBody).byteLength).toBeGreaterThan(16 * 1024);
    const tooLargeUtf8 = await postRaw<ApiErrorResponse>(
      `/domains/${domain}/config`,
      multibyteConfigBody,
      "PATCH",
    );
    expect(tooLargeUtf8.res.status).toBe(413);
    expect(tooLargeUtf8.body.error.code).toBe("PAYLOAD_TOO_LARGE");

    // Method not allowed on /config -> 405 + Allow: GET, PATCH
    for (const method of ["POST", "PUT", "DELETE"]) {
      const methodRes = await fetchJson<ApiErrorResponse>(`/domains/${domain}/config`, { method });
      expect(methodRes.res.status).toBe(405);
      expect(methodRes.res.headers.get("allow")).toBe("GET, PATCH");
      expect(methodRes.body.error.code).toBe("METHOD_NOT_ALLOWED");
    }
  });

  it("handles POST /tasks, GET /runs (descending, lightweight, limit), and GET /runs/:runId (?includeSteps)", async () => {
    const domain = uniqueDomain("runs-api");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);

    const emptyRuns = await fetchJson<ListRunsResponse>(`/domains/${domain}/runs`);
    expect(emptyRuns.res.status).toBe(200);
    expect(emptyRuns.body).toEqual({
      domain,
      count: 0,
      runs: [],
    });

    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "task-same-id",
      prompt: "Analyze input file",
      files: { "notes/input.txt": "hello world" },
    });
    expect(post1.res.status).toBe(202);
    expect(post1.body.runId).toMatch(RUN_ID_REGEX);
    expect(post1.res.headers.get("location")).toBe(`/domains/${domain}/runs/${post1.body.runId}`);
    expect(post1.body.domain).toBe(domain);
    expect(post1.body.taskId).toBe("task-same-id");
    expect(post1.body.status).toBe("running");
    expect(post1.body.queuePosition).toBe(0);
    expect(post1.body.effectiveConfig).toEqual({
      solverModel: "gemini-4-hydrogen",
      improverModel: "gemini-4-hydrogen",
      maxToolTurns: 12,
    });
    expect(post1.body.createdAt).toMatch(ISO_UTC_REGEX);

    await waitForRunTerminal(domain, post1.body.runId, { expectedStatus: "completed" });

    // Re-submitting the same taskId without files and with empty config {} creates a distinct runId
    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "task-same-id",
      prompt: "Re-evaluate after harness check",
      config: {},
    });
    expect(post2.res.status).toBe(202);
    expect(post2.body.runId).toMatch(RUN_ID_REGEX);
    expect(post2.body.runId).not.toBe(post1.body.runId);
    expect(post2.res.headers.get("location")).toBe(`/domains/${domain}/runs/${post2.body.runId}`);

    await waitForRunTerminal(domain, post2.body.runId, { expectedStatus: "completed" });

    // Ensure all workflow instances finished cleanly before assertions
    const instances = await introspector.get();
    for (const instance of instances) {
      await instance.waitForStatus("complete");
    }

    // GET /runs descending order & lightweight payload
    const listAll = await fetchJson<ListRunsResponse>(`/domains/${domain}/runs`);
    expect(listAll.res.status).toBe(200);
    expect(listAll.body.domain).toBe(domain);
    expect(listAll.body.count).toBe(2);
    expect(listAll.body.runs).toHaveLength(2);
    expect(listAll.body.runs[0]?.runId).toBe(post2.body.runId);
    expect(listAll.body.runs[1]?.runId).toBe(post1.body.runId);

    for (const summary of listAll.body.runs) {
      const record = summary as unknown as Record<string, unknown>;
      expect("deliverable" in record).toBe(false);
      expect("reflection" in record).toBe(false);
      expect("steps" in record).toBe(false);
      expect("input" in record).toBe(false);
      expect("input_json" in record).toBe(false);
      expect(summary.effectiveConfig).toEqual({
        solverModel: "gemini-4-hydrogen",
        improverModel: "gemini-4-hydrogen",
        maxToolTurns: 12,
      });
      expect(summary.tokenUsage).toEqual(createEmptyRunTokenUsage());
      expect(summary.timestamps.createdAt).toMatch(ISO_UTC_REGEX);
      expect(summary.timestamps.startedAt).toMatch(ISO_UTC_REGEX);
      expect(summary.timestamps.completedAt).toMatch(ISO_UTC_REGEX);
    }

    // GET /runs limit boundary checks
    const listLimit1 = await fetchJson<ListRunsResponse>(`/domains/${domain}/runs?limit=1`);
    expect(listLimit1.res.status).toBe(200);
    expect(listLimit1.body.count).toBe(1);
    expect(listLimit1.body.runs[0]?.runId).toBe(post2.body.runId);

    const listLimit100 = await fetchJson<ListRunsResponse>(`/domains/${domain}/runs?limit=100`);
    expect(listLimit100.res.status).toBe(200);
    expect(listLimit100.body.count).toBe(2);

    for (const badQuery of ["?limit=0", "?limit=101", "?limit=-1", "?limit=1.5", "?limit=abc"]) {
      const bad = await fetchJson<ApiErrorResponse>(`/domains/${domain}/runs${badQuery}`);
      expect(bad.res.status).toBe(400);
      expect(bad.body.error.code).toBe("INVALID_REQUEST");
    }

    // GET /runs/:runId default (no steps), includeSteps=false, includeSteps=true
    const detailDefault = await fetchJson<RunDetailResponse>(
      `/domains/${domain}/runs/${post1.body.runId}`,
    );
    expect(detailDefault.res.status).toBe(200);
    expect(detailDefault.body.domain).toBe(domain);
    expect(detailDefault.body.runId).toBe(post1.body.runId);
    expect(detailDefault.body.status).toBe("completed");
    expect(detailDefault.body.decision).toBe("keep_base");
    expect(detailDefault.body.composeDecision).toBe("KEEP_BASE");
    expect(detailDefault.body.adopted).toBe(false);
    expect(detailDefault.body.libraryAction).toBe("NO_ENTRY");
    expect(detailDefault.body.effectiveConfig).toEqual(post1.body.effectiveConfig);
    expect(detailDefault.body.tokenUsage).toEqual(createEmptyRunTokenUsage());
    expect(detailDefault.body.deliverable).not.toBeNull();
    expect(detailDefault.body.reflection).toBeNull();
    expect("steps" in detailDefault.body).toBe(false);

    const detailFalse = await fetchJson<RunDetailResponse>(
      `/domains/${domain}/runs/${post1.body.runId}?includeSteps=false`,
    );
    expect(detailFalse.res.status).toBe(200);
    expect("steps" in detailFalse.body).toBe(false);

    const detailWithSteps = await fetchJson<RunDetailResponse>(
      `/domains/${domain}/runs/${post1.body.runId}?includeSteps=true`,
    );
    expect(detailWithSteps.res.status).toBe(200);
    expect(detailWithSteps.body.steps).toBeDefined();
    expect(detailWithSteps.body.steps).toHaveLength(1);
    expect(detailWithSteps.body.steps?.[0]?.stepName).toBe("base-rollout");
    expect(detailWithSteps.body.steps?.[0]?.createdAt).toMatch(ISO_UTC_REGEX);
    expect(detailWithSteps.body.deliverable).toEqual(detailWithSteps.body.steps?.[0]?.payload);

    // Invalid includeSteps, invalid runId, missing runId
    const badIncludeSteps = await fetchJson<ApiErrorResponse>(
      `/domains/${domain}/runs/${post1.body.runId}?includeSteps=yes`,
    );
    expect(badIncludeSteps.res.status).toBe(400);
    expect(badIncludeSteps.body.error.code).toBe("INVALID_REQUEST");

    for (const badRunId of ["invalid-id", "run_1234", "run_AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA"]) {
      const badRun = await fetchJson<ApiErrorResponse>(`/domains/${domain}/runs/${badRunId}`);
      expect(badRun.res.status).toBe(400);
      expect(badRun.body.error.code).toBe("INVALID_REQUEST");
    }

    const notFoundRun = await fetchJson<ApiErrorResponse>(
      `/domains/${domain}/runs/${NON_EXISTENT_RUN_ID}`,
    );
    expect(notFoundRun.res.status).toBe(404);
    expect(notFoundRun.body.error.code).toBe("RUN_NOT_FOUND");
  });

  it("enforces domain, route, method (405 + Allow), payload size (413), file, and task config validations", async () => {
    const domain = uniqueDomain("errors-api");

    // 400 INVALID_DOMAIN
    for (const badDomain of ["UpperCase", "-leading-hyphen", "bad.dot", "a".repeat(65)]) {
      const res = await fetchJson<ApiErrorResponse>(`/domains/${badDomain}/harness`);
      expect(res.res.status).toBe(400);
      expect(res.body.error.code).toBe("INVALID_DOMAIN");
    }

    // 404 NOT_FOUND for unknown routes
    for (const unknownPath of [
      "/",
      "/domains",
      `/domains/${domain}`,
      `/domains/${domain}/unknown`,
      `/domains/${domain}/runs/${NON_EXISTENT_RUN_ID}/extra`,
    ]) {
      const res = await fetchJson<ApiErrorResponse>(unknownPath);
      expect(res.res.status).toBe(404);
      expect(res.body.error.code).toBe("NOT_FOUND");
    }

    // 405 METHOD_NOT_ALLOWED + Allow header on every route
    const methodCases: ReadonlyArray<{
      readonly path: string;
      readonly method: string;
      readonly expectedAllow: string;
    }> = [
      { path: `/domains/${domain}/tasks`, method: "GET", expectedAllow: "POST" },
      { path: `/domains/${domain}/runs`, method: "POST", expectedAllow: "GET" },
      {
        path: `/domains/${domain}/runs/${NON_EXISTENT_RUN_ID}`,
        method: "DELETE",
        expectedAllow: "GET",
      },
      { path: `/domains/${domain}/harness`, method: "POST", expectedAllow: "GET" },
      { path: `/domains/${domain}/library`, method: "PUT", expectedAllow: "GET" },
      { path: `/domains/${domain}/config`, method: "DELETE", expectedAllow: "GET, PATCH" },
    ];
    for (const testCase of methodCases) {
      const res = await fetchJson<ApiErrorResponse>(testCase.path, { method: testCase.method });
      expect(res.res.status).toBe(405);
      expect(res.res.headers.get("allow")).toBe(testCase.expectedAllow);
      expect(res.body.error.code).toBe("METHOD_NOT_ALLOWED");
    }

    // 413 PAYLOAD_TOO_LARGE (> 512 KiB ASCII and multi-byte UTF-8)
    const oversizedAscii = JSON.stringify({
      taskId: "too-big-ascii",
      prompt: "ok",
      files: { "big.txt": "x".repeat(512 * 1024 + 64) },
    });
    const tooLargeAscii = await postRaw<ApiErrorResponse>(
      `/domains/${domain}/tasks`,
      oversizedAscii,
    );
    expect(tooLargeAscii.res.status).toBe(413);
    expect(tooLargeAscii.body.error.code).toBe("PAYLOAD_TOO_LARGE");

    const oversizedUtf8 = JSON.stringify({
      taskId: "too-big-utf8",
      prompt: "ok",
      files: { "utf8.txt": "あ".repeat(180_000) },
    });
    expect(oversizedUtf8.length).toBeLessThan(512 * 1024);
    expect(new TextEncoder().encode(oversizedUtf8).byteLength).toBeGreaterThan(512 * 1024);
    const tooLargeUtf8 = await postRaw<ApiErrorResponse>(`/domains/${domain}/tasks`, oversizedUtf8);
    expect(tooLargeUtf8.res.status).toBe(413);
    expect(tooLargeUtf8.body.error.code).toBe("PAYLOAD_TOO_LARGE");

    // Invalid JSON
    const badJson = await postRaw<ApiErrorResponse>(`/domains/${domain}/tasks`, "{broken-json");
    expect(badJson.res.status).toBe(400);
    expect(badJson.body.error.code).toBe("INVALID_REQUEST");

    // Too many files (51 > 50)
    const tooManyFiles: Record<string, string> = {};
    for (let i = 1; i <= 51; i += 1) {
      tooManyFiles[`file-${i}.txt`] = "ok";
    }

    // Total files > 384 KiB while entire HTTP body <= 512 KiB
    const totalFilesTooLarge: Record<string, string> = {
      "part1.txt": "a".repeat(100 * 1024),
      "part2.txt": "b".repeat(100 * 1024),
      "part3.txt": "c".repeat(100 * 1024),
      "part4.txt": "d".repeat(100 * 1024),
    };

    const invalidTaskPayloads: readonly unknown[] = [
      { taskId: "   ", prompt: "ok" },
      { taskId: "t".repeat(129), prompt: "ok" },
      { taskId: "bad\ntask", prompt: "ok" },
      { taskId: "bad\u0000task", prompt: "ok" },
      { taskId: "ok", prompt: "   " },
      { taskId: "ok", prompt: "p".repeat(32_001) },
      { taskId: "ok", prompt: "ok", files: [] },
      { taskId: "ok", prompt: "ok", files: { "a.txt": 123 } },
      { taskId: "ok", prompt: "ok", files: { "../escape.txt": "bad" } },
      { taskId: "ok", prompt: "ok", files: { "/absolute.txt": "bad" } },
      { taskId: "ok", prompt: "ok", files: { "win\\path.txt": "bad" } },
      { taskId: "ok", prompt: "ok", files: { "double//slash.txt": "bad" } },
      { taskId: "ok", prompt: "ok", files: { "": "bad" } },
      { taskId: "ok", prompt: "ok", files: tooManyFiles },
      { taskId: "ok", prompt: "ok", files: { "over-128k.txt": "a".repeat(128 * 1024 + 1) } },
      { taskId: "ok", prompt: "ok", files: totalFilesTooLarge },
      // Task config forbids null values, unknown keys, invalid model/turns
      { taskId: "ok", prompt: "ok", config: { solverModel: null } },
      { taskId: "ok", prompt: "ok", config: { improverModel: null } },
      { taskId: "ok", prompt: "ok", config: { maxToolTurns: null } },
      { taskId: "ok", prompt: "ok", config: { unknownKey: "x" } },
      { taskId: "ok", prompt: "ok", config: { solverModel: "BAD MODEL" } },
      { taskId: "ok", prompt: "ok", config: { maxToolTurns: 0 } },
      { taskId: "ok", prompt: "ok", config: { maxToolTurns: 31 } },
    ];

    for (const payload of invalidTaskPayloads) {
      const res = await postJson<ApiErrorResponse>(`/domains/${domain}/tasks`, payload);
      expect(res.res.status).toBe(400);
      expect(res.body.error.code).toBe("INVALID_REQUEST");
    }
  });
});

describe("2. Config 3-tier precedence and queued run immutability", () => {
  it("resolves env defaults < PATCH /config < POST /tasks config", async () => {
    const domain = uniqueDomain("config-precedence");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);

    // Tier 1: env defaults only
    const run1Post = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "tier-env",
      prompt: "Run with env defaults",
    });
    expect(run1Post.res.status).toBe(202);
    expect(run1Post.body.effectiveConfig).toEqual({
      solverModel: "gemini-4-hydrogen",
      improverModel: "gemini-4-hydrogen",
      maxToolTurns: 12,
    });
    const run1Done = await waitForRunTerminal(domain, run1Post.body.runId, {
      expectedStatus: "completed",
    });
    expect(run1Done.effectiveConfig).toEqual(run1Post.body.effectiveConfig);

    // Tier 2: PATCH /config overrides solverModel & maxToolTurns
    const patchRes = await patchJson<DomainConfigResponse>(`/domains/${domain}/config`, {
      solverModel: "gemini-4-neon",
      maxToolTurns: 8,
    });
    expect(patchRes.res.status).toBe(200);

    const run2Post = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "tier-domain",
      prompt: "Run with domain config",
    });
    expect(run2Post.res.status).toBe(202);
    expect(run2Post.body.effectiveConfig).toEqual({
      solverModel: "gemini-4-neon",
      improverModel: "gemini-4-hydrogen",
      maxToolTurns: 8,
    });
    const run2Done = await waitForRunTerminal(domain, run2Post.body.runId, {
      expectedStatus: "completed",
    });
    expect(run2Done.effectiveConfig).toEqual(run2Post.body.effectiveConfig);

    // Tier 3: POST /tasks config overrides solverModel & improverModel while inheriting domain maxToolTurns
    const run3Post = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "tier-task",
      prompt: "Run with per-task override",
      config: {
        solverModel: "gemini-4-carbon",
        improverModel: "gemini-4-helium",
      },
    });
    expect(run3Post.res.status).toBe(202);
    expect(run3Post.body.effectiveConfig).toEqual({
      solverModel: "gemini-4-carbon",
      improverModel: "gemini-4-helium",
      maxToolTurns: 8,
    });
    const run3Done = await waitForRunTerminal(domain, run3Post.body.runId, {
      expectedStatus: "completed",
    });
    expect(run3Done.effectiveConfig).toEqual(run3Post.body.effectiveConfig);

    const instances = await introspector.get();
    for (const instance of instances) {
      await instance.waitForStatus("complete");
    }
  });

  it("keeps queued run effectiveConfig immutable when PATCH /config changes before dispatch", async () => {
    const domain = uniqueDomain("config-immutability");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    await introspector.modifyAll(async (m) => {
      await m.mockStepError({ name: "stub-execute" }, new Error("hold"), 1);
    });

    const initialConfig = {
      solverModel: "gemini-4-neon",
      improverModel: "gemini-4-argon",
      maxToolTurns: 9,
    } as const;
    const patchBefore = await patchJson<DomainConfigResponse>(
      `/domains/${domain}/config`,
      initialConfig,
    );
    expect(patchBefore.res.status).toBe(200);

    // Enqueue run1 (immediately running and held 500ms by retry delay)
    const run1Post = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "immut-run-1",
      prompt: "First run holding the domain lock",
    });
    expect(run1Post.res.status).toBe(202);
    expect(run1Post.body.status).toBe("running");
    expect(run1Post.body.queuePosition).toBe(0);
    expect(run1Post.body.effectiveConfig).toEqual(initialConfig);

    // Enqueue run2 while run1 is running -> deterministically queued
    const run2Post = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "immut-run-2",
      prompt: "Queued run whose config must stay frozen",
    });
    expect(run2Post.res.status).toBe(202);
    expect(run2Post.body.status).toBe("queued");
    expect(run2Post.body.queuePosition).toBe(1);
    expect(run2Post.body.effectiveConfig).toEqual(initialConfig);

    // Mutate domain config WHILE run2 is queued
    const updatedConfig = {
      solverModel: "gemini-4-carbon",
      improverModel: "gemini-4-helium",
      maxToolTurns: 25,
    } as const;
    const patchDuringQueue = await patchJson<DomainConfigResponse>(
      `/domains/${domain}/config`,
      updatedConfig,
    );
    expect(patchDuringQueue.res.status).toBe(200);

    // Immediately verify queued run2 still holds the config snapshotted at enqueue time
    const run2WhileQueued = await fetchJson<RunDetailResponse>(
      `/domains/${domain}/runs/${run2Post.body.runId}`,
    );
    expect(run2WhileQueued.res.status).toBe(200);
    expect(run2WhileQueued.body.status).toBe("queued");
    expect(run2WhileQueued.body.effectiveConfig).toEqual(initialConfig);

    // Wait for run1 and run2 to complete
    const run1Done = await waitForRunTerminal(domain, run1Post.body.runId, {
      expectedStatus: "completed",
    });
    const run2Done = await waitForRunTerminal(domain, run2Post.body.runId, {
      expectedStatus: "completed",
    });
    expect(run1Done.effectiveConfig).toEqual(initialConfig);
    expect(run2Done.effectiveConfig).toEqual(initialConfig);

    // A new run enqueued after PATCH /config picks up the updated config
    const run3Post = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "immut-run-3",
      prompt: "New run after config update",
    });
    expect(run3Post.res.status).toBe(202);
    expect(run3Post.body.effectiveConfig).toEqual(updatedConfig);
    const run3Done = await waitForRunTerminal(domain, run3Post.body.runId, {
      expectedStatus: "completed",
    });
    expect(run3Done.effectiveConfig).toEqual(updatedConfig);

    const instances = await introspector.get();
    for (const instance of instances) {
      await instance.waitForStatus("complete");
    }
  });
});

describe("3. DO SQLite persistence, idempotent token aggregation, and eviction recovery", () => {
  it("aggregates Solver/Improver token usage idempotently and survives DO eviction after v2 adoption + library + config", async () => {
    const domain = uniqueDomain("sqlite-eviction");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    // Bypass stub workflow RPC side effects so this test drives saveRunStep and commitRunResult deterministically
    await introspector.modifyAll(async (m) => {
      await m.mockStepResult({ name: "stub-execute" }, { skipped: true });
      await m.mockStepResult({ name: "step-6-commit" }, { skipped: true });
      await m.mockStepResult({ name: "__agent_reportComplete_0" }, { skipped: true });
    });

    const post = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "task-persist-v2",
      prompt: "Produce structured JSON report",
      files: { "input.json": '{"items":[1,2,3]}' },
    });
    expect(post.res.status).toBe(202);
    expect(post.body.status).toBe("running");
    const runId = post.body.runId;

    // Wait for bypassed stub workflow to finish completely so zero background RPCs race with direct RPC calls
    const instances = await introspector.get();
    expect(instances).toHaveLength(1);
    await instances[0]?.waitForStatus("complete");

    // Before any saveRunStep, tokenUsage must be zero-initialized (never null)
    const unsavedDetail = await fetchJson<RunDetailResponse>(`/domains/${domain}/runs/${runId}`);
    expect(unsavedDetail.res.status).toBe(200);
    expect(unsavedDetail.body.status).toBe("running");
    expect(unsavedDetail.body.tokenUsage).toEqual(createEmptyRunTokenUsage());

    const unsavedList = await fetchJson<ListRunsResponse>(`/domains/${domain}/runs`);
    expect(unsavedList.res.status).toBe(200);
    expect(unsavedList.body.runs[0]?.tokenUsage).toEqual(createEmptyRunTokenUsage());

    const agent = await getAgentByName(env.DOMAIN_HARNESS_AGENT, domain);
    const v1Harness = createInitialHarness();
    const v2Harness = makeCandidateV2Harness(v1Harness);
    const v2Diff = diffHarnesses(v1Harness, v2Harness);

    // Save Solver & Improver steps with non-trivial cached/uncached/thought token counts
    const baseRolloutUsage = makeTokenUsageSummary({
      promptTokens: 1_000,
      cachedContentTokens: 400,
      outputTokens: 200,
      thoughtTokens: 100,
      llmCalls: 2,
      cacheHitCalls: 1,
    });
    const probeInvUsage = makeTokenUsageSummary({
      promptTokens: 1_500,
      cachedContentTokens: 1_000,
      outputTokens: 250,
      thoughtTokens: 150,
      llmCalls: 2,
      cacheHitCalls: 2,
    });
    const finalRolloutUsage = makeTokenUsageSummary({
      promptTokens: 2_500,
      cachedContentTokens: 2_100,
      outputTokens: 350,
      thoughtTokens: 250,
      llmCalls: 3,
      cacheHitCalls: 2,
    });

    const proposeInvUsage = makeTokenUsageSummary({
      promptTokens: 2_000,
      cachedContentTokens: 1_500,
      outputTokens: 300,
      thoughtTokens: 500,
      llmCalls: 1,
      cacheHitCalls: 1,
    });
    const composeUsage = makeTokenUsageSummary({
      promptTokens: 1_000,
      cachedContentTokens: 500,
      outputTokens: 150,
      thoughtTokens: 250,
      llmCalls: 1,
      cacheHitCalls: 1,
    });
    const reflectUsageInitial = makeTokenUsageSummary({
      promptTokens: 800,
      cachedContentTokens: 400,
      outputTokens: 100,
      thoughtTokens: 100,
      llmCalls: 1,
      cacheHitCalls: 1,
    });
    const reflectUsageRetried = makeTokenUsageSummary({
      promptTokens: 1_000,
      cachedContentTokens: 1_000,
      outputTokens: 150,
      thoughtTokens: 50,
      llmCalls: 1,
      cacheHitCalls: 1,
    });

    const baseRollout = makeRolloutResult("Base rollout summary", baseRolloutUsage, {
      "draft.txt": "draft",
    });
    const probeInvRollout = makeRolloutResult("Probe INV summary", probeInvUsage, {
      "probe.txt": "probe",
    });
    const finalRollout = makeRolloutResult("Final verified summary", finalRolloutUsage, {
      "output.json": '{"status":"ok","count":3}',
    });

    const proposeInvPayload: ProposeResult = {
      role: "INV",
      hypothesis: "Add verification skill and beforeFinish hook for output.json",
      harness: v2Harness,
      diff: v2Diff,
      attempts: 1,
      fallbackUsed: false,
      validationIssues: [],
      tokenUsage: proposeInvUsage,
    };
    const composePayload: ComposeResult = {
      decision: "SYNTHESIZE",
      reasoning: "Combine skill checklist with artifact existence hook",
      candidateHarness: v2Harness,
      diff: v2Diff,
      skippedLlm: false,
      attempts: 1,
      fallbackUsed: false,
      validationIssues: [],
      tokenUsage: composeUsage,
    };
    const reflection: ReflectOutput = {
      adoptCandidate: true,
      adoptReasoning: "Final rollout produced verified output.json with zero tool errors.",
      attributions: [
        {
          changeId: v2Diff.changes[0]?.changeId ?? "change-1",
          verdict: "helped",
          observation: "Prompted explicit JSON schema verification before submission.",
        },
      ],
      libraryAction: "COMMIT",
      libraryEntry: {
        cue: "Task requires structured JSON deliverable",
        lesson: "Pair a verification skill with a beforeFinish artifact hook.",
        evidence: "Final rollout emitted valid output.json with 0 errors.",
        confidence: "high",
      },
    };
    const reflectEvalInitial: ReflectEvaluation = {
      reflection,
      decision: "adopt",
      adopted: true,
      effectiveLibraryAction: "COMMIT",
      effectiveLibraryEntry: reflection.libraryEntry ?? null,
      guardReasons: [],
      attempts: 1,
      fallbackUsed: false,
      tokenUsage: reflectUsageInitial,
    };
    const reflectEvalRetried: ReflectEvaluation = {
      ...reflectEvalInitial,
      attempts: 2,
      tokenUsage: reflectUsageRetried,
    };

    await agent.saveRunStep(runId, "base-rollout", baseRollout);
    await agent.saveRunStep(runId, "propose-inv", proposeInvPayload);
    await agent.saveRunStep(runId, "probe-inv", probeInvRollout);
    await agent.saveRunStep(runId, "compose", composePayload);

    // Committing before deliverableStepName ("final-rollout") is saved must fail without corrupting state
    const libraryEntry: LibraryEntryInput = {
      cue: "Task requires structured JSON deliverable",
      lesson: "Pair a verification skill with a beforeFinish artifact hook.",
      evidence: "Final rollout emitted valid output.json with 0 errors.",
      confidence: "high",
    };
    const commitPayload: CommitRunResultPayload = {
      decision: "adopt",
      composeDecision: "SYNTHESIZE",
      deliverableStepName: "final-rollout",
      candidateHarness: v2Harness,
      diff: v2Diff,
      reflection,
      libraryAction: "COMMIT",
      libraryEntry,
    };
    const rawStub = env.DOMAIN_HARNESS_AGENT.get(env.DOMAIN_HARNESS_AGENT.idFromName(domain));
    const missingStepError = await runInDurableObject(rawStub, async (instance) => {
      try {
        await instance.commitRunResult(runId, commitPayload);
        return null;
      } catch (error: unknown) {
        return error instanceof Error ? error.message : String(error);
      }
    });
    expect(missingStepError).toMatch(/deliverable step "final-rollout" was not saved/);

    await agent.saveRunStep(runId, "final-rollout", finalRollout);
    await agent.saveRunStep(runId, "reflect", reflectEvalInitial);

    const expectedInitialSolver = mergeTokenUsageSummaries([
      baseRolloutUsage,
      probeInvUsage,
      finalRolloutUsage,
    ]);
    const expectedInitialImprover = mergeTokenUsageSummaries([
      proposeInvUsage,
      composeUsage,
      reflectUsageInitial,
    ]);
    const expectedInitialTotal = combineRunTokenUsage(
      expectedInitialSolver,
      expectedInitialImprover,
    );

    const afterInitialSteps = await fetchJson<RunDetailResponse>(
      `/domains/${domain}/runs/${runId}`,
    );
    expect(afterInitialSteps.res.status).toBe(200);
    expect(afterInitialSteps.body.tokenUsage).toEqual(expectedInitialTotal);

    // Retry idempotency: re-saving identical steps must NOT double count
    await agent.saveRunStep(runId, "base-rollout", baseRollout);
    await agent.saveRunStep(runId, "propose-inv", proposeInvPayload);

    const afterDuplicateRetry = await fetchJson<RunDetailResponse>(
      `/domains/${domain}/runs/${runId}`,
    );
    expect(afterDuplicateRetry.res.status).toBe(200);
    expect(afterDuplicateRetry.body.tokenUsage).toEqual(expectedInitialTotal);

    // Re-saving a step with updated payload replaces its contribution rather than accumulating
    await agent.saveRunStep(runId, "reflect", reflectEvalRetried);
    const expectedFinalImprover = mergeTokenUsageSummaries([
      proposeInvUsage,
      composeUsage,
      reflectUsageRetried,
    ]);
    const expectedFinalTotal = combineRunTokenUsage(expectedInitialSolver, expectedFinalImprover);

    const afterUpdatedRetry = await fetchJson<RunDetailResponse>(
      `/domains/${domain}/runs/${runId}`,
    );
    expect(afterUpdatedRetry.res.status).toBe(200);
    expect(afterUpdatedRetry.body.tokenUsage).toEqual(expectedFinalTotal);

    // Atomic commit: adopt v2 + save library entry
    const ack1 = await agent.commitRunResult(runId, commitPayload);
    expect(ack1).toEqual({
      committed: true,
      alreadyCompleted: false,
      finalHarnessVersion: 2,
    });

    // Retry idempotency of commitRunResult: must be a no-op returning alreadyCompleted=true and v2
    const ack2 = await agent.commitRunResult(runId, commitPayload);
    expect(ack2).toEqual({
      committed: false,
      alreadyCompleted: true,
      finalHarnessVersion: 2,
    });

    // Persist domain config overrides before eviction
    const configPatch = await patchJson<DomainConfigResponse>(`/domains/${domain}/config`, {
      solverModel: "gemini-4-neon",
      maxToolTurns: 18,
    });
    expect(configPatch.res.status).toBe(200);

    // Evict the running DO instance to tear down all in-memory state while keeping SQLite
    await evictDurableObject(rawStub);

    // Verify full state restoration across all HTTP read surfaces after cold boot
    const harnessAfter = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness`);
    expect(harnessAfter.res.status).toBe(200);
    expect(harnessAfter.body.totalVersions).toBe(2);
    expect(harnessAfter.body.current.version).toBe(2);
    expect(harnessAfter.body.current.parentVersion).toBe(1);
    expect(harnessAfter.body.current.sourceRunId).toBe(runId);
    expect(harnessAfter.body.current.harness).toEqual(v2Harness);
    expect(harnessAfter.body.current.editsMd).toBe(v2Diff.editsMd);
    expect(harnessAfter.body.current.edits).toEqual(v2Diff.changes);
    expect(harnessAfter.body.versions.map((v) => v.version)).toEqual([2, 1]);
    expect(harnessAfter.body.versions[0]?.isActive).toBe(true);
    expect(harnessAfter.body.versions[1]?.isActive).toBe(false);
    expect(harnessAfter.body.versions[0]?.harness).toBeUndefined();
    expect(harnessAfter.body.versions[1]?.harness).toBeUndefined();

    const harnessWithTrees = await fetchJson<GetHarnessResponse>(
      `/domains/${domain}/harness?includeHarness=true`,
    );
    expect(harnessWithTrees.res.status).toBe(200);
    expect(harnessWithTrees.body.versions[0]?.harness).toEqual(v2Harness);
    expect(harnessWithTrees.body.versions[1]?.harness).toEqual(v1Harness);

    const harnessLimit1 = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness?limit=1`);
    expect(harnessLimit1.res.status).toBe(200);
    expect(harnessLimit1.body.totalVersions).toBe(2);
    expect(harnessLimit1.body.current.version).toBe(2);
    expect(harnessLimit1.body.versions.map((v) => v.version)).toEqual([2]);

    const libraryAfter = await fetchJson<GetLibraryResponse>(`/domains/${domain}/library`);
    expect(libraryAfter.res.status).toBe(200);
    expect(libraryAfter.body.count).toBe(1);
    expect(libraryAfter.body.entries).toHaveLength(1);
    const savedEntry = libraryAfter.body.entries[0];
    expect(savedEntry?.entryId).toMatch(/^lib_/);
    expect(savedEntry?.sourceRunId).toBe(runId);
    expect(savedEntry?.harnessVersionBefore).toBe(1);
    expect(savedEntry?.harnessVersionAfter).toBe(2);
    expect(savedEntry?.cue).toBe(libraryEntry.cue);
    expect(savedEntry?.lesson).toBe(libraryEntry.lesson);
    expect(savedEntry?.evidence).toBe(libraryEntry.evidence);
    expect(savedEntry?.confidence).toBe("high");

    const configAfter = await fetchJson<DomainConfigResponse>(`/domains/${domain}/config`);
    expect(configAfter.res.status).toBe(200);
    expect(configAfter.body.overrides).toEqual({
      solverModel: "gemini-4-neon",
      improverModel: null,
      maxToolTurns: 18,
    });
    expect(configAfter.body.effective).toEqual({
      solverModel: "gemini-4-neon",
      improverModel: "gemini-4-hydrogen",
      maxToolTurns: 18,
    });
    expect(configAfter.body.updatedAt).toBe(configPatch.body.updatedAt);

    const runsAfter = await fetchJson<ListRunsResponse>(`/domains/${domain}/runs`);
    expect(runsAfter.res.status).toBe(200);
    expect(runsAfter.body.count).toBe(1);
    expect(runsAfter.body.runs[0]?.runId).toBe(runId);
    expect(runsAfter.body.runs[0]?.status).toBe("completed");
    expect(runsAfter.body.runs[0]?.adopted).toBe(true);
    expect(runsAfter.body.runs[0]?.finalHarnessVersion).toBe(2);
    expect(runsAfter.body.runs[0]?.tokenUsage).toEqual(expectedFinalTotal);

    const detailAfter = await fetchJson<RunDetailResponse>(
      `/domains/${domain}/runs/${runId}?includeSteps=true`,
    );
    expect(detailAfter.res.status).toBe(200);
    expect(detailAfter.body.status).toBe("completed");
    expect(detailAfter.body.decision).toBe("adopt");
    expect(detailAfter.body.composeDecision).toBe("SYNTHESIZE");
    expect(detailAfter.body.adopted).toBe(true);
    expect(detailAfter.body.libraryAction).toBe("COMMIT");
    expect(detailAfter.body.baseHarnessVersion).toBe(1);
    expect(detailAfter.body.finalHarnessVersion).toBe(2);
    expect(detailAfter.body.deliverable).toEqual(finalRollout);
    expect(detailAfter.body.reflection).toEqual(reflection);
    expect(detailAfter.body.tokenUsage).toEqual(expectedFinalTotal);
    const steps = detailAfter.body.steps ?? [];
    expect(steps.map((s) => s.stepName).sort()).toEqual([
      "base-rollout",
      "compose",
      "final-rollout",
      "probe-inv",
      "propose-inv",
      "reflect",
    ]);
    for (let i = 1; i < steps.length; i += 1) {
      const prev = steps[i - 1];
      const curr = steps[i];
      if (prev !== undefined && curr !== undefined) {
        expect(prev.createdAt <= curr.createdAt).toBe(true);
        if (prev.createdAt === curr.createdAt) {
          expect(prev.stepName <= curr.stepName).toBe(true);
        }
      }
    }
  });
});

describe("4. Same-domain strict FIFO serialization (deterministic)", () => {
  it("queues subsequent tasks while run1 holds the lock and transfers deliverable from run_steps", async () => {
    const domain = uniqueDomain("fifo-serial");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    await introspector.modifyAll(async (m) => {
      await m.mockStepError({ name: "stub-execute" }, new Error("hold"), 1);
    });

    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "fifo-1",
      prompt: "First FIFO task",
    });
    expect(post1.res.status).toBe(202);
    expect(post1.body.status).toBe("running");
    expect(post1.body.queuePosition).toBe(0);

    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "fifo-2",
      prompt: "Second FIFO task",
    });
    expect(post2.res.status).toBe(202);
    expect(post2.body.status).toBe("queued");
    expect(post2.body.queuePosition).toBe(1);

    const post3 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "fifo-3",
      prompt: "Third FIFO task",
    });
    expect(post3.res.status).toBe(202);
    expect(post3.body.status).toBe("queued");
    expect(post3.body.queuePosition).toBe(2);

    // Only run1 should have created a workflow instance so far
    const initialInstances = await introspector.get();
    expect(initialInstances).toHaveLength(1);

    const run1Done = await waitForRunTerminal(domain, post1.body.runId, {
      expectedStatus: "completed",
      includeSteps: true,
    });
    const run2Done = await waitForRunTerminal(domain, post2.body.runId, {
      expectedStatus: "completed",
      includeSteps: true,
    });
    const run3Done = await waitForRunTerminal(domain, post3.body.runId, {
      expectedStatus: "completed",
      includeSteps: true,
    });

    const allInstances = await introspector.get();
    expect(allInstances).toHaveLength(3);
    for (const instance of allInstances) {
      await instance.waitForStatus("complete");
    }

    // Strict non-overlapping FIFO execution order
    expect(run1Done.timestamps.completedAt).not.toBeNull();
    expect(run2Done.timestamps.startedAt).not.toBeNull();
    expect(run2Done.timestamps.completedAt).not.toBeNull();
    expect(run3Done.timestamps.startedAt).not.toBeNull();

    const r1CompletedMs = Date.parse(run1Done.timestamps.completedAt ?? "");
    const r2StartedMs = Date.parse(run2Done.timestamps.startedAt ?? "");
    const r2CompletedMs = Date.parse(run2Done.timestamps.completedAt ?? "");
    const r3StartedMs = Date.parse(run3Done.timestamps.startedAt ?? "");
    expect(r1CompletedMs).toBeLessThanOrEqual(r2StartedMs);
    expect(r2CompletedMs).toBeLessThanOrEqual(r3StartedMs);

    // Verify deliverable transferred from run_steps ("base-rollout") for every completed run
    for (const run of [run1Done, run2Done, run3Done]) {
      const baseStep = run.steps?.find((s) => s.stepName === "base-rollout");
      expect(baseStep).toBeDefined();
      expect(run.deliverable).not.toBeNull();
      expect(run.deliverable).toEqual(baseStep?.payload);
    }
  });
});

describe("5. Non-deadlock recovery on workflow failure and uncommitted completion", () => {
  it("marks run1 failed on permanent stub-execute error via onWorkflowError and immediately advances run2", async () => {
    const domain = uniqueDomain("error-recovery");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    // Hold attempt 1 on stub-execute so we can attach a permanent failure specifically to run1
    await introspector.modifyAll(async (m) => {
      await m.mockStepError({ name: "stub-execute" }, new Error("hold"), 1);
    });

    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "fail-1",
      prompt: "Task that permanently fails in stub-execute",
    });
    expect(post1.res.status).toBe(202);
    expect(post1.body.status).toBe("running");
    expect(post1.body.queuePosition).toBe(0);

    const [instance1] = await introspector.get();
    expect(instance1).toBeDefined();
    await instance1?.modify(async (m) => {
      await m.mockStepError({ name: "stub-execute" }, new Error("fatal"), 5);
    });

    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "recover-2",
      prompt: "Queued task that must succeed after run1 fails",
    });
    expect(post2.res.status).toBe(202);
    expect(post2.body.status).toBe("queued");
    expect(post2.body.queuePosition).toBe(1);

    await instance1?.waitForStatus("errored");

    const run1Done = await waitForRunTerminal(domain, post1.body.runId, {
      expectedStatus: "failed",
    });
    const run2Done = await waitForRunTerminal(domain, post2.body.runId, {
      expectedStatus: "completed",
      includeSteps: true,
    });

    const allInstances = await introspector.get();
    expect(allInstances).toHaveLength(2);
    await allInstances[1]?.waitForStatus("complete");

    expect(run1Done.status).toBe("failed");
    expect(run1Done.error).toContain("fatal");
    expect(run1Done.deliverable).toBeNull();
    expect(run1Done.adopted).toBe(false);
    expect(run1Done.timestamps.completedAt).not.toBeNull();

    expect(run2Done.status).toBe("completed");
    expect(run2Done.deliverable).not.toBeNull();
    expect(run2Done.timestamps.startedAt).not.toBeNull();
    expect(Date.parse(run1Done.timestamps.completedAt ?? "")).toBeLessThanOrEqual(
      Date.parse(run2Done.timestamps.startedAt ?? ""),
    );

    // Harness and library must remain untouched after run1 failure
    const harnessAfter = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness`);
    expect(harnessAfter.body.current.version).toBe(1);
    expect(harnessAfter.body.totalVersions).toBe(1);
    const libraryAfter = await fetchJson<GetLibraryResponse>(`/domains/${domain}/library`);
    expect(libraryAfter.body.count).toBe(0);
  });

  it("fails uncommitted completed workflow via onWorkflowComplete failsafe and advances run2", async () => {
    const domain = uniqueDomain("uncommitted-failsafe");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    // Hold attempt 1 on stub-execute so we can bypass step-6-commit specifically on run1
    await introspector.modifyAll(async (m) => {
      await m.mockStepError({ name: "stub-execute" }, new Error("hold"), 1);
    });

    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "uncommitted-1",
      prompt: "Task whose commit step is bypassed",
    });
    expect(post1.res.status).toBe(202);
    expect(post1.body.status).toBe("running");
    expect(post1.body.queuePosition).toBe(0);

    const [instance1] = await introspector.get();
    expect(instance1).toBeDefined();
    // Miniflare checks `if (replaceResult)` truthiness, so pass a truthy mock result to bypass step-6-commit
    await instance1?.modify(async (m) => {
      await m.mockStepResult({ name: "step-6-commit" }, { skipped: true });
    });

    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "after-uncommitted-2",
      prompt: "Queued task that must run after uncommitted failsafe",
    });
    expect(post2.res.status).toBe(202);
    expect(post2.body.status).toBe("queued");
    expect(post2.body.queuePosition).toBe(1);

    await instance1?.waitForStatus("complete");

    const run1Done = await waitForRunTerminal(domain, post1.body.runId, {
      expectedStatus: "failed",
    });
    const run2Done = await waitForRunTerminal(domain, post2.body.runId, {
      expectedStatus: "completed",
      includeSteps: true,
    });

    const allInstances = await introspector.get();
    expect(allInstances).toHaveLength(2);
    await allInstances[1]?.waitForStatus("complete");

    expect(run1Done.status).toBe("failed");
    expect(run1Done.error).toBe("Workflow completed without commit");
    expect(run1Done.deliverable).toBeNull();
    expect(run1Done.timestamps.completedAt).not.toBeNull();

    expect(run2Done.status).toBe("completed");
    expect(run2Done.deliverable).not.toBeNull();
    expect(run2Done.timestamps.startedAt).not.toBeNull();
    expect(Date.parse(run1Done.timestamps.completedAt ?? "")).toBeLessThanOrEqual(
      Date.parse(run2Done.timestamps.startedAt ?? ""),
    );
  });
});

describe("6. Cross-domain parallel execution", () => {
  it("runs tasks across distinct domains concurrently without blocking each other", async () => {
    const domainA = uniqueDomain("parallel-a");
    const domainB = uniqueDomain("parallel-b");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    await introspector.modifyAll(async (m) => {
      await m.mockStepError({ name: "stub-execute" }, new Error("hold"), 1);
    });

    const [postA, postB] = await Promise.all([
      postJson<EnqueueTaskResponse>(`/domains/${domainA}/tasks`, {
        taskId: "parallel-task-a",
        prompt: "Run in domain A",
      }),
      postJson<EnqueueTaskResponse>(`/domains/${domainB}/tasks`, {
        taskId: "parallel-task-b",
        prompt: "Run in domain B",
      }),
    ]);

    expect(postA.res.status).toBe(202);
    expect(postB.res.status).toBe(202);
    expect(postA.body.status).toBe("running");
    expect(postA.body.queuePosition).toBe(0);
    expect(postB.body.status).toBe("running");
    expect(postB.body.queuePosition).toBe(0);

    // Both domains are simultaneously running
    const [statusA, statusB] = await Promise.all([
      fetchJson<RunDetailResponse>(`/domains/${domainA}/runs/${postA.body.runId}`),
      fetchJson<RunDetailResponse>(`/domains/${domainB}/runs/${postB.body.runId}`),
    ]);
    expect(statusA.body.status).toBe("running");
    expect(statusB.body.status).toBe("running");

    const [doneA, doneB] = await Promise.all([
      waitForRunTerminal(domainA, postA.body.runId, { expectedStatus: "completed" }),
      waitForRunTerminal(domainB, postB.body.runId, { expectedStatus: "completed" }),
    ]);
    expect(doneA.status).toBe("completed");
    expect(doneB.status).toBe("completed");

    const allInstances = await introspector.get();
    expect(allInstances).toHaveLength(2);
    for (const instance of allInstances) {
      await instance.waitForStatus("complete");
    }

    // Verify per-domain run list isolation
    const [runsA, runsB] = await Promise.all([
      fetchJson<ListRunsResponse>(`/domains/${domainA}/runs`),
      fetchJson<ListRunsResponse>(`/domains/${domainB}/runs`),
    ]);
    expect(runsA.body.runs.map((r: RunSummary) => r.runId)).toEqual([postA.body.runId]);
    expect(runsB.body.runs.map((r: RunSummary) => r.runId)).toEqual([postB.body.runId]);
  });
});
