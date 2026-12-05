import { env, evictDurableObject, introspectWorkflow, runInDurableObject } from "cloudflare:test";
import { getAgentByName } from "agents";
import { afterEach, describe, expect, it, vi } from "vitest";
import type {
  CommitRunResultPayload,
  DomainConfigResponse,
  DomainHarnessAgent,
  EnqueueTaskResponse,
  GetHarnessResponse,
  GetLibraryResponse,
  GetToolCandidatesResponse,
  ListRunsResponse,
  RunDetailResponse,
  RunSummary,
} from "../src/agent";
import type { CustomToolInvocationRecord } from "../src/executor/types";
import {
  computeSha256Hex,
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
  createEmptyTokenUsageSummary,
  mergeTokenUsageSummaries,
} from "../src/llm";
import { createSkippedComposeResult, WORKFLOW_STEP_NAMES } from "../src/workflow";
import {
  createDeferredGate,
  expectedKeepBaseRunTokenUsage,
  installKeepBaseGeminiMock,
} from "./helpers/gemini-fetch-mock";
import {
  type ApiErrorResponse,
  cancelAllSchedules,
  fetchJson,
  getDomainStub,
  getSchedulePayloadRunId,
  ISO_UTC_REGEX,
  listScheduleSnapshots,
  makeCandidateV2Harness,
  makeRolloutResult,
  makeTokenUsageSummary,
  NON_EXISTENT_RUN_ID,
  patchJson,
  postJson,
  postRaw,
  RUN_ID_REGEX,
  readRawRunRow,
  triggerScheduledJob,
  uniqueDomain,
  waitForRunTerminal,
} from "./helpers/workers-test-client";

afterEach(() => {
  vi.restoreAllMocks();
});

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
    using _geminiMock = installKeepBaseGeminiMock();
    const expectedUsage = expectedKeepBaseRunTokenUsage();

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
      expect(summary.tokenUsage).toEqual(expectedUsage);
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
    expect(detailDefault.body.tokenUsage).toEqual(expectedUsage);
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
    const stepNames = (detailWithSteps.body.steps ?? []).map((s) => s.stepName).sort();
    expect(stepNames).toEqual(["base-rollout", "compose", "propose-dom", "propose-inv"]);
    for (const stepRecord of detailWithSteps.body.steps ?? []) {
      expect(stepRecord.createdAt).toMatch(ISO_UTC_REGEX);
    }
    const baseStep = detailWithSteps.body.steps?.find((s) => s.stepName === "base-rollout");
    expect(baseStep).toBeDefined();
    expect(detailWithSteps.body.deliverable).toEqual(baseStep?.payload);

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
    using _geminiMock = installKeepBaseGeminiMock();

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
    using geminiMock = installKeepBaseGeminiMock({ gateFirstSolverCall: true });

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

    // Enqueue run1 (immediately running and held at the first Gemini call gate)
    const run1Post = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "immut-run-1",
      prompt: "First run holding the domain lock",
    });
    expect(run1Post.res.status).toBe(202);
    expect(run1Post.body.status).toBe("running");
    expect(run1Post.body.queuePosition).toBe(0);
    expect(run1Post.body.effectiveConfig).toEqual(initialConfig);

    await geminiMock.firstGate?.entered;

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

    // Release run1 and wait for run1 and run2 to complete
    geminiMock.firstGate?.release();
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
    using geminiMock = installKeepBaseGeminiMock();

    const v1Harness = createInitialHarness();
    const emptyDiff = diffHarnesses(v1Harness, v1Harness);
    const bypassedRollout = makeRolloutResult(
      "Bypassed rollout",
      createEmptyTokenUsageSummary(),
      {},
    );
    const bypassedInvPropose: ProposeResult = {
      role: "INV",
      hypothesis: "Bypassed INV proposal.",
      harness: v1Harness,
      diff: emptyDiff,
      attempts: 0,
      fallbackUsed: false,
      validationIssues: [],
      tokenUsage: createEmptyTokenUsageSummary(),
    };
    const bypassedDomPropose: ProposeResult = {
      ...bypassedInvPropose,
      role: "DOM",
      hypothesis: "Bypassed DOM proposal.",
    };
    const bypassedCompose = createSkippedComposeResult(v1Harness);

    // Bypass workflow RPC side effects so this test drives saveRunStep and commitRunResult deterministically
    await introspector.modifyAll(async (m) => {
      await m.mockStepResult({ name: WORKFLOW_STEP_NAMES.BASE_ROLLOUT }, bypassedRollout);
      await m.mockStepResult({ name: WORKFLOW_STEP_NAMES.PROPOSE_INV }, bypassedInvPropose);
      await m.mockStepResult({ name: WORKFLOW_STEP_NAMES.PROPOSE_DOM }, bypassedDomPropose);
      await m.mockStepResult({ name: WORKFLOW_STEP_NAMES.COMPOSE }, bypassedCompose);
      await m.mockStepResult({ name: WORKFLOW_STEP_NAMES.COMMIT }, { skipped: true });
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

    // Wait for bypassed workflow to finish completely so zero background RPCs race with direct RPC calls
    const instances = await introspector.get();
    expect(instances).toHaveLength(1);
    await instances[0]?.waitForStatus("complete");
    expect(geminiMock.requests).toHaveLength(0);

    // Before any saveRunStep, tokenUsage must be zero-initialized (never null)
    const unsavedDetail = await fetchJson<RunDetailResponse>(`/domains/${domain}/runs/${runId}`);
    expect(unsavedDetail.res.status).toBe(200);
    expect(unsavedDetail.body.status).toBe("running");
    expect(unsavedDetail.body.tokenUsage).toEqual(createEmptyRunTokenUsage());

    const unsavedList = await fetchJson<ListRunsResponse>(`/domains/${domain}/runs`);
    expect(unsavedList.res.status).toBe(200);
    expect(unsavedList.body.runs[0]?.tokenUsage).toEqual(createEmptyRunTokenUsage());

    const agent = await getAgentByName(env.DOMAIN_HARNESS_AGENT, domain);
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
    using geminiMock = installKeepBaseGeminiMock({ gateFirstSolverCall: true });

    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "fifo-1",
      prompt: "First FIFO task",
    });
    expect(post1.res.status).toBe(202);
    expect(post1.body.status).toBe("running");
    expect(post1.body.queuePosition).toBe(0);

    await geminiMock.firstGate?.entered;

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

    geminiMock.firstGate?.release();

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
  it("marks run1 failed on permanent workflow step error via onWorkflowError and immediately advances run2", async () => {
    const domain = uniqueDomain("error-recovery");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    await introspector.modifyAll(async (m) => {
      await m.disableRetryDelays();
    });
    using geminiMock = installKeepBaseGeminiMock({ gateFirstSolverCall: true });

    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "fail-1",
      prompt: "Task that permanently fails in workflow step",
    });
    expect(post1.res.status).toBe(202);
    expect(post1.body.status).toBe("running");
    expect(post1.body.queuePosition).toBe(0);

    // Pause run1 inside step-1-base-rollout so we can deterministically attach a permanent failure to run1
    await geminiMock.firstGate?.entered;

    const [instance1] = await introspector.get();
    expect(instance1).toBeDefined();
    await instance1?.modify(async (m) => {
      await m.disableRetryDelays();
      await m.mockStepError({ name: WORKFLOW_STEP_NAMES.COMPOSE }, new Error("fatal"), 5);
    });

    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "recover-2",
      prompt: "Queued task that must succeed after run1 fails",
    });
    expect(post2.res.status).toBe(202);
    expect(post2.body.status).toBe("queued");
    expect(post2.body.queuePosition).toBe(1);

    geminiMock.firstGate?.release();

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
    using geminiMock = installKeepBaseGeminiMock({ gateFirstSolverCall: true });

    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "uncommitted-1",
      prompt: "Task whose commit step is bypassed",
    });
    expect(post1.res.status).toBe(202);
    expect(post1.body.status).toBe("running");
    expect(post1.body.queuePosition).toBe(0);

    await geminiMock.firstGate?.entered;

    const [instance1] = await introspector.get();
    expect(instance1).toBeDefined();
    // Miniflare checks `if (replaceResult)` truthiness, so pass a truthy mock result to bypass step-6-commit
    await instance1?.modify(async (m) => {
      await m.mockStepResult({ name: WORKFLOW_STEP_NAMES.COMMIT }, { skipped: true });
    });

    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "after-uncommitted-2",
      prompt: "Queued task that must run after uncommitted failsafe",
    });
    expect(post2.res.status).toBe(202);
    expect(post2.body.status).toBe("queued");
    expect(post2.body.queuePosition).toBe(1);

    geminiMock.firstGate?.release();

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

    const gateA = createDeferredGate();
    const gateB = createDeferredGate();
    let gatedA = false;
    let gatedB = false;

    using geminiMock = installKeepBaseGeminiMock({
      gatePredicate(req) {
        if (req.kind !== "tool-turn") {
          return undefined;
        }
        if (req.taskPrompt === "Run in domain A" && !gatedA) {
          gatedA = true;
          return gateA;
        }
        if (req.taskPrompt === "Run in domain B" && !gatedB) {
          gatedB = true;
          return gateB;
        }
        return undefined;
      },
    });
    geminiMock.trackGate(gateA);
    geminiMock.trackGate(gateB);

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

    // Wait until both workflows enter step-1-base-rollout simultaneously
    await Promise.all([gateA.entered, gateB.entered]);

    // Both domains are simultaneously running
    const [statusA, statusB] = await Promise.all([
      fetchJson<RunDetailResponse>(`/domains/${domainA}/runs/${postA.body.runId}`),
      fetchJson<RunDetailResponse>(`/domains/${domainB}/runs/${postB.body.runId}`),
    ]);
    expect(statusA.body.status).toBe("running");
    expect(statusB.body.status).toBe("running");

    gateA.release();
    gateB.release();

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

describe("7. Watchdog reconciliation (reconcileActiveRun): lease expiry, abnormal status, race guard, and rescheduling", () => {
  it("fails a lease-expired running run, cancels its watchdog, and immediately advances queued run2", async () => {
    const domain = uniqueDomain("watchdog-lease");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using geminiMock = installKeepBaseGeminiMock({ gateFirstSolverCall: true });

    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "lease-expired-1",
      prompt: "First run whose lease will expire",
    });
    expect(post1.res.status).toBe(202);
    expect(post1.body.status).toBe("running");

    await geminiMock.firstGate?.entered;

    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "after-lease-2",
      prompt: "Queued run waiting for lease recovery",
    });
    expect(post2.res.status).toBe(202);
    expect(post2.body.status).toBe("queued");
    expect(post2.body.queuePosition).toBe(1);

    const stub = getDomainStub(domain);
    const schedulesBefore = await listScheduleSnapshots(stub);
    const run1Watchdog = schedulesBefore.find(
      (s) =>
        s.callback === "reconcileActiveRun" &&
        getSchedulePayloadRunId(s.payload) === post1.body.runId,
    );
    expect(run1Watchdog).toBeDefined();

    // Backdate lease_expires_at while run1 is actively running in step-1-base-rollout
    await runInDurableObject(stub, (_instance, state) => {
      state.storage.sql.exec(
        "UPDATE runs SET lease_expires_at = ? WHERE run_id = ?",
        Date.now() - 5_000,
        post1.body.runId,
      );
    });

    const alarmRan = await triggerScheduledJob(stub, run1Watchdog?.id ?? "");
    expect(alarmRan).toBe(true);

    const run1Done = await waitForRunTerminal(domain, post1.body.runId, {
      expectedStatus: "failed",
    });
    geminiMock.firstGate?.release();

    const run2Done = await waitForRunTerminal(domain, post2.body.runId, {
      expectedStatus: "completed",
      includeSteps: true,
    });

    const allInstances = await introspector.get();
    expect(allInstances).toHaveLength(2);
    await allInstances[1]?.waitForStatus("complete");

    expect(run1Done.status).toBe("failed");
    expect(run1Done.error).toMatch(/Run lease expired/);
    expect(run1Done.timestamps.completedAt).not.toBeNull();

    // Watchdog for run1 must be cancelled
    const schedulesAfter = await listScheduleSnapshots(stub);
    expect(
      schedulesAfter.some(
        (s) =>
          s.callback === "reconcileActiveRun" &&
          getSchedulePayloadRunId(s.payload) === post1.body.runId,
      ),
    ).toBe(false);

    expect(run2Done.status).toBe("completed");
    expect(run2Done.deliverable).not.toBeNull();
    expect(Date.parse(run1Done.timestamps.completedAt ?? "")).toBeLessThanOrEqual(
      Date.parse(run2Done.timestamps.startedAt ?? ""),
    );
  });

  it("detects externally terminated workflow via reconcileActiveRun, cancels watchdog, and advances run2", async () => {
    const domain = uniqueDomain("watchdog-terminated");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using geminiMock = installKeepBaseGeminiMock({ gateFirstSolverCall: true });

    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "terminated-1",
      prompt: "Run whose workflow is terminated externally",
    });
    expect(post1.res.status).toBe(202);
    expect(post1.body.status).toBe("running");

    await geminiMock.firstGate?.entered;

    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "after-terminated-2",
      prompt: "Queued run waiting for terminated recovery",
    });
    expect(post2.res.status).toBe(202);
    expect(post2.body.status).toBe("queued");

    const stub = getDomainStub(domain);
    const schedulesBefore = await listScheduleSnapshots(stub);
    const run1Watchdog = schedulesBefore.find(
      (s) =>
        s.callback === "reconcileActiveRun" &&
        getSchedulePayloadRunId(s.payload) === post1.body.runId,
    );
    expect(run1Watchdog).toBeDefined();

    // Externally terminate workflow without delivering onWorkflowError
    const wf1 = await env.HARNESS_WORKFLOW.get(post1.body.runId);
    await wf1.terminate();

    // Verify run1 is still stuck running before watchdog triggers
    const stuckCheck = await fetchJson<RunDetailResponse>(
      `/domains/${domain}/runs/${post1.body.runId}`,
    );
    expect(stuckCheck.body.status).toBe("running");

    const alarmRan = await triggerScheduledJob(stub, run1Watchdog?.id ?? "");
    expect(alarmRan).toBe(true);

    const run1Done = await waitForRunTerminal(domain, post1.body.runId, {
      expectedStatus: "failed",
    });
    geminiMock.firstGate?.release();

    const run2Done = await waitForRunTerminal(domain, post2.body.runId, {
      expectedStatus: "completed",
    });

    const allInstances = await introspector.get();
    expect(allInstances).toHaveLength(2);
    await allInstances[1]?.waitForStatus("complete");

    expect(run1Done.status).toBe("failed");
    expect(run1Done.error).toContain('Workflow entered "terminated" state');
    expect(run2Done.status).toBe("completed");
    expect(run2Done.deliverable).not.toBeNull();
    expect(Date.parse(run1Done.timestamps.completedAt ?? "")).toBeLessThanOrEqual(
      Date.parse(run2Done.timestamps.startedAt ?? ""),
    );

    const schedulesAfter = await listScheduleSnapshots(stub);
    expect(
      schedulesAfter.some(
        (s) =>
          s.callback === "reconcileActiveRun" &&
          getSchedulePayloadRunId(s.payload) === post1.body.runId,
      ),
    ).toBe(false);
  });

  it("recovers when getWorkflowStatus throws (unknown state) and advances queued run2", async () => {
    const domain = uniqueDomain("watchdog-status-error");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using geminiMock = installKeepBaseGeminiMock({ gateFirstSolverCall: true });

    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "status-err-1",
      prompt: "Run whose workflow status lookup throws",
    });
    expect(post1.res.status).toBe(202);
    expect(post1.body.status).toBe("running");

    await geminiMock.firstGate?.entered;

    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "after-status-err-2",
      prompt: "Queued run waiting for unknown status recovery",
    });
    expect(post2.res.status).toBe(202);
    expect(post2.body.status).toBe("queued");

    const stub = getDomainStub(domain);
    const schedulesBefore = await listScheduleSnapshots(stub);
    const run1Watchdog = schedulesBefore.find(
      (s) =>
        s.callback === "reconcileActiveRun" &&
        getSchedulePayloadRunId(s.payload) === post1.body.runId,
    );
    expect(run1Watchdog).toBeDefined();

    // Simulate getWorkflowStatus throwing while run1 is actively running in step-1-base-rollout
    try {
      await runInDurableObject(stub, (instance) => {
        const originalGetStatus: DomainHarnessAgent["getWorkflowStatus"] =
          instance.getWorkflowStatus;
        instance.getWorkflowStatus = (async (workflowName, workflowId) => {
          if (workflowId === post1.body.runId) {
            throw new Error("simulated workflow status lookup outage");
          }
          return await originalGetStatus.call(instance, workflowName, workflowId);
        }) as DomainHarnessAgent["getWorkflowStatus"];
      });

      const alarmRan = await triggerScheduledJob(stub, run1Watchdog?.id ?? "");
      expect(alarmRan).toBe(true);
    } finally {
      await runInDurableObject(stub, (instance) => {
        Reflect.deleteProperty(instance, "getWorkflowStatus");
      });
    }

    const run1Done = await waitForRunTerminal(domain, post1.body.runId, {
      expectedStatus: "failed",
    });
    geminiMock.firstGate?.release();

    const run2Done = await waitForRunTerminal(domain, post2.body.runId, {
      expectedStatus: "completed",
    });

    const allInstances = await introspector.get();
    expect(allInstances).toHaveLength(2);
    await allInstances[1]?.waitForStatus("complete");

    expect(run1Done.status).toBe("failed");
    expect(run1Done.error).toContain('Workflow entered "unknown" state');
    expect(run1Done.error).toContain("simulated workflow status lookup outage");
    expect(run2Done.status).toBe("completed");
    expect(run2Done.deliverable).not.toBeNull();
  });

  it("detects uncommitted complete workflow via reconcileActiveRun when callback is lost and advances run2", async () => {
    const domain = uniqueDomain("watchdog-uncommitted");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using geminiMock = installKeepBaseGeminiMock({ gateFirstSolverCall: true });

    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "lost-complete-1",
      prompt: "Workflow completes without commit or callback",
    });
    expect(post1.res.status).toBe(202);
    expect(post1.body.status).toBe("running");

    await geminiMock.firstGate?.entered;

    // Bypass commit and reportComplete ONLY on run1 to simulate a completed workflow with lost callback
    const [instance1] = await introspector.get();
    expect(instance1).toBeDefined();
    await instance1?.modify(async (m) => {
      await m.mockStepResult({ name: WORKFLOW_STEP_NAMES.COMMIT }, { skipped: true });
      await m.mockStepResult({ name: "__agent_reportComplete_0" }, { skipped: true });
    });

    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "after-lost-complete-2",
      prompt: "Queued run waiting for uncommitted complete reconciliation",
    });
    expect(post2.res.status).toBe(202);
    expect(post2.body.status).toBe("queued");

    geminiMock.firstGate?.release();

    await instance1?.waitForStatus("complete");

    // Workflow is complete, yet DB row is still stuck running because callback never arrived
    const stuckCheck = await fetchJson<RunDetailResponse>(
      `/domains/${domain}/runs/${post1.body.runId}`,
    );
    expect(stuckCheck.body.status).toBe("running");

    const stub = getDomainStub(domain);
    const schedulesBefore = await listScheduleSnapshots(stub);
    const run1Watchdog = schedulesBefore.find(
      (s) =>
        s.callback === "reconcileActiveRun" &&
        getSchedulePayloadRunId(s.payload) === post1.body.runId,
    );
    expect(run1Watchdog).toBeDefined();

    const alarmRan = await triggerScheduledJob(stub, run1Watchdog?.id ?? "");
    expect(alarmRan).toBe(true);

    const run1Done = await waitForRunTerminal(domain, post1.body.runId, {
      expectedStatus: "failed",
    });
    const run2Done = await waitForRunTerminal(domain, post2.body.runId, {
      expectedStatus: "completed",
    });

    const allInstances = await introspector.get();
    expect(allInstances).toHaveLength(2);
    await allInstances[1]?.waitForStatus("complete");

    expect(run1Done.status).toBe("failed");
    expect(run1Done.error).toBe("Workflow completed without commit");
    expect(run2Done.status).toBe("completed");
    expect(run2Done.deliverable).not.toBeNull();
  });

  it("ignores stale watchdog targeting another runId and reschedules watchdog for a healthy running run", async () => {
    const domain = uniqueDomain("watchdog-race-and-reschedule");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using geminiMock = installKeepBaseGeminiMock({ gateFirstSolverCall: true });

    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "healthy-run-1",
      prompt: "Healthy active run",
    });
    expect(post1.res.status).toBe(202);
    expect(post1.body.status).toBe("running");

    await geminiMock.firstGate?.entered;

    const stub = getDomainStub(domain);

    const initialRow = await readRawRunRow(stub, post1.body.runId);
    expect(initialRow).not.toBeNull();
    const originalLease = initialRow?.lease_expires_at ?? Date.now() + 900_000;

    // Backdate lease temporarily: if a stale watchdog ignored targetRunId, it would wrongly fail run1!
    await runInDurableObject(stub, (_instance, state) => {
      state.storage.sql.exec(
        "UPDATE runs SET lease_expires_at = ? WHERE run_id = ?",
        Date.now() - 10_000,
        post1.body.runId,
      );
    });

    const staleOtherRunId = `run_${crypto.randomUUID()}`;
    await runInDurableObject(stub, async (instance) => {
      await instance.reconcileActiveRun({ runId: staleOtherRunId });
    });

    // Active run1 must remain completely untouched
    const afterStaleCheck = await fetchJson<RunDetailResponse>(
      `/domains/${domain}/runs/${post1.body.runId}`,
    );
    expect(afterStaleCheck.body.status).toBe("running");

    // Restore valid lease and fire run1's REAL watchdog alarm while run1 is healthy
    await runInDurableObject(stub, (_instance, state) => {
      state.storage.sql.exec(
        "UPDATE runs SET lease_expires_at = ? WHERE run_id = ?",
        originalLease,
        post1.body.runId,
      );
    });

    const schedulesBefore = await listScheduleSnapshots(stub);
    const watchdogBefore = schedulesBefore.find(
      (s) =>
        s.callback === "reconcileActiveRun" &&
        getSchedulePayloadRunId(s.payload) === post1.body.runId,
    );
    expect(watchdogBefore).toBeDefined();

    const alarmRan = await triggerScheduledJob(stub, watchdogBefore?.id ?? "");
    expect(alarmRan).toBe(true);

    // Run1 must still be running and a fresh 60s watchdog must survive alarm completion
    const afterHealthyReconcile = await fetchJson<RunDetailResponse>(
      `/domains/${domain}/runs/${post1.body.runId}`,
    );
    expect(afterHealthyReconcile.body.status).toBe("running");

    const schedulesAfterReconcile = await listScheduleSnapshots(stub);
    const watchdogAfter = schedulesAfterReconcile.find(
      (s) =>
        s.callback === "reconcileActiveRun" &&
        getSchedulePayloadRunId(s.payload) === post1.body.runId,
    );
    expect(watchdogAfter).toBeDefined();
    expect(watchdogAfter?.id).not.toBe(watchdogBefore?.id);

    // Release gate and confirm clean completion + watchdog cleanup
    geminiMock.firstGate?.release();
    const run1Done = await waitForRunTerminal(domain, post1.body.runId, {
      expectedStatus: "completed",
    });
    const allInstances = await introspector.get();
    expect(allInstances).toHaveLength(1);
    await allInstances[0]?.waitForStatus("complete");
    expect(run1Done.status).toBe("completed");

    const schedulesFinal = await listScheduleSnapshots(stub);
    expect(
      schedulesFinal.some(
        (s) =>
          s.callback === "reconcileActiveRun" &&
          getSchedulePayloadRunId(s.payload) === post1.body.runId,
      ),
    ).toBe(false);
  });
});

describe("8. Workflow dispatch failure retries (boundary attempts 1, 2) and terminal failure on attempt 3", () => {
  it("requeues on attempts 1 and 2 with cleared lock columns and surviving retry schedule, then fails on attempt 3 and dispatches run2", async () => {
    const domain = uniqueDomain("dispatch-retry");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using _geminiMock = installKeepBaseGeminiMock();

    // Warm DO before installing controlled runWorkflow fault injection
    const warmup = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness`);
    expect(warmup.res.status).toBe(200);

    const stub = getDomainStub(domain);
    let run1Id = "";
    let run2Id = "";

    try {
      await runInDurableObject(stub, (instance) => {
        const originalRunWorkflow: DomainHarnessAgent["runWorkflow"] = instance.runWorkflow;
        let failureCount = 0;
        instance.runWorkflow = (async (...args) => {
          if (failureCount < 3) {
            failureCount += 1;
            throw new Error(`simulated dispatch failure #${failureCount}`);
          }
          return await originalRunWorkflow.apply(instance, args);
        }) as DomainHarnessAgent["runWorkflow"];
      });

      // Attempt 1 (< 3): fails dispatch -> returns to queued, clears lock columns, schedules pumpQueue
      const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
        taskId: "dispatch-fail-1",
        prompt: "Run that hits 3 workflow dispatch failures",
      });
      expect(post1.res.status).toBe(202);
      expect(post1.body.status).toBe("queued");
      expect(post1.body.queuePosition).toBe(1);
      run1Id = post1.body.runId;

      const rowAfterAttempt1 = await readRawRunRow(stub, run1Id);
      expect(rowAfterAttempt1).toEqual({
        run_id: run1Id,
        status: "queued",
        workflow_id: null,
        base_harness_version: null,
        started_at: null,
        lease_expires_at: null,
        dispatch_attempts: 1,
        error_message: "simulated dispatch failure #1",
        completed_at: null,
      });

      const schedulesAfterAttempt1 = await listScheduleSnapshots(stub);
      const retrySchedule1 = schedulesAfterAttempt1.find((s) => s.callback === "pumpQueue");
      expect(retrySchedule1).toBeDefined();

      // Attempt 2 (< 3, triggered via real alarm): must still reset to queued AND keep a fresh retry schedule
      const alarmRan = await triggerScheduledJob(stub, retrySchedule1?.id ?? "");
      expect(alarmRan).toBe(true);

      const rowAfterAttempt2 = await readRawRunRow(stub, run1Id);
      expect(rowAfterAttempt2).toEqual({
        run_id: run1Id,
        status: "queued",
        workflow_id: null,
        base_harness_version: null,
        started_at: null,
        lease_expires_at: null,
        dispatch_attempts: 2,
        error_message: "simulated dispatch failure #2",
        completed_at: null,
      });

      const schedulesAfterAttempt2 = await listScheduleSnapshots(stub);
      const retrySchedule2 = schedulesAfterAttempt2.find((s) => s.callback === "pumpQueue");
      expect(retrySchedule2).toBeDefined();
      expect(retrySchedule2?.id).not.toBe(retrySchedule1?.id);

      // Enqueue run2 behind run1: pumpQueue claims oldest queued (run1) for attempt 3 -> fails permanently
      // and immediately recurses to dispatch run2 (call #4 succeeds!)
      const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
        taskId: "dispatch-succeed-2",
        prompt: "Queued run that succeeds after run1 exhausts dispatch retries",
      });
      expect(post2.res.status).toBe(202);
      expect(post2.body.status).toBe("running");
      expect(post2.body.queuePosition).toBe(0);
      run2Id = post2.body.runId;

      const rowAfterAttempt3 = await readRawRunRow(stub, run1Id);
      expect(rowAfterAttempt3?.status).toBe("failed");
      expect(rowAfterAttempt3?.dispatch_attempts).toBe(3);
      expect(rowAfterAttempt3?.completed_at).toMatch(ISO_UTC_REGEX);
      expect(rowAfterAttempt3?.error_message).toBe(
        "Failed to dispatch workflow after 3 attempts: simulated dispatch failure #3",
      );

      const run2Done = await waitForRunTerminal(domain, run2Id, {
        expectedStatus: "completed",
      });
      const allInstances = await introspector.get();
      expect(allInstances).toHaveLength(1);
      await allInstances[0]?.waitForStatus("complete");

      expect(run2Done.status).toBe("completed");
      expect(run2Done.deliverable).not.toBeNull();
      expect(Date.parse(rowAfterAttempt3?.completed_at ?? "")).toBeLessThanOrEqual(
        Date.parse(run2Done.timestamps.startedAt ?? ""),
      );
    } finally {
      await runInDurableObject(stub, (instance) => {
        Reflect.deleteProperty(instance, "runWorkflow");
      });
      await cancelAllSchedules(stub);
    }
  });
});

describe("9. Post-eviction automatic recovery via onStart()", () => {
  it("auto-schedules recovery on cold boot when an expired running run and multiple queued runs survive eviction, then drains in FIFO order", async () => {
    const domain = uniqueDomain("evict-recover-running");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using geminiMock = installKeepBaseGeminiMock({ gateFirstSolverCall: true });

    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "evict-run-1",
      prompt: "Running run left expired before eviction",
    });
    expect(post1.res.status).toBe(202);
    expect(post1.body.status).toBe("running");

    await geminiMock.firstGate?.entered;

    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "evict-run-2",
      prompt: "First queued run surviving eviction",
    });
    expect(post2.res.status).toBe(202);
    expect(post2.body.status).toBe("queued");
    expect(post2.body.queuePosition).toBe(1);

    const post3 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "evict-run-3",
      prompt: "Second queued run surviving eviction",
    });
    expect(post3.res.status).toBe(202);
    expect(post3.body.status).toBe("queued");
    expect(post3.body.queuePosition).toBe(2);

    // Expire run1's lease and remove all existing schedules so ONLY onStart() can schedule recovery
    const stub = getDomainStub(domain);
    await runInDurableObject(stub, (_instance, state) => {
      state.storage.sql.exec(
        "UPDATE runs SET lease_expires_at = ? WHERE run_id = ?",
        Date.now() - 5_000,
        post1.body.runId,
      );
    });
    await cancelAllSchedules(stub);
    expect(await listScheduleSnapshots(stub)).toEqual([]);

    // Evict DO completely and trigger cold boot via read-only GET /runs
    await evictDurableObject(stub);
    const coldRead = await fetchJson<ListRunsResponse>(`/domains/${domain}/runs`);
    expect(coldRead.res.status).toBe(200);
    expect(coldRead.body.count).toBe(3);

    // onStart() must have automatically scheduled reconcileActiveRun({})
    const schedulesAfterBoot = await listScheduleSnapshots(stub);
    const recoveryJob = schedulesAfterBoot.find(
      (s) =>
        s.callback === "reconcileActiveRun" && getSchedulePayloadRunId(s.payload) === undefined,
    );
    expect(recoveryJob).toBeDefined();

    // Fire the onStart() recovery job via real DO alarm
    const alarmRan = await triggerScheduledJob(stub, recoveryJob?.id ?? "");
    expect(alarmRan).toBe(true);

    const run1Done = await waitForRunTerminal(domain, post1.body.runId, {
      expectedStatus: "failed",
    });
    geminiMock.firstGate?.release();

    const run2Done = await waitForRunTerminal(domain, post2.body.runId, {
      expectedStatus: "completed",
    });
    const run3Done = await waitForRunTerminal(domain, post3.body.runId, {
      expectedStatus: "completed",
    });

    const allInstances = await introspector.get();
    expect(allInstances).toHaveLength(3);
    await allInstances[1]?.waitForStatus("complete");
    await allInstances[2]?.waitForStatus("complete");

    expect(run1Done.status).toBe("failed");
    expect(run1Done.error).toMatch(/Run lease expired/);
    expect(run2Done.status).toBe("completed");
    expect(run2Done.deliverable).not.toBeNull();
    expect(run3Done.status).toBe("completed");
    expect(run3Done.deliverable).not.toBeNull();

    expect(Date.parse(run1Done.timestamps.completedAt ?? "")).toBeLessThanOrEqual(
      Date.parse(run2Done.timestamps.startedAt ?? ""),
    );
    expect(Date.parse(run2Done.timestamps.completedAt ?? "")).toBeLessThanOrEqual(
      Date.parse(run3Done.timestamps.startedAt ?? ""),
    );
  });

  it("auto-schedules recovery on cold boot when only queued runs survive eviction, then drains them in FIFO order", async () => {
    const domain = uniqueDomain("evict-recover-queued");
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using _geminiMock = installKeepBaseGeminiMock();

    const warmup = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness`);
    expect(warmup.res.status).toBe(200);

    const stub = getDomainStub(domain);
    let run1Id = "";
    let run2Id = "";

    // Produce two stranded queued runs with no running run and no active schedules prior to eviction
    try {
      await runInDurableObject(stub, (instance) => {
        instance.runWorkflow = (async () => {
          throw new Error("temporary pre-eviction dispatch outage");
        }) as DomainHarnessAgent["runWorkflow"];
      });

      const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
        taskId: "stranded-queued-1",
        prompt: "First stranded queued run",
      });
      expect(post1.res.status).toBe(202);
      expect(post1.body.status).toBe("queued");
      run1Id = post1.body.runId;

      const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
        taskId: "stranded-queued-2",
        prompt: "Second stranded queued run",
      });
      expect(post2.res.status).toBe(202);
      expect(post2.body.status).toBe("queued");
      run2Id = post2.body.runId;
    } finally {
      await runInDurableObject(stub, (instance) => {
        Reflect.deleteProperty(instance, "runWorkflow");
      });
    }

    await cancelAllSchedules(stub);
    expect(await listScheduleSnapshots(stub)).toEqual([]);
    expect(await introspector.get()).toHaveLength(0);

    // Evict DO completely and trigger cold boot via read-only GET /runs
    await evictDurableObject(stub);
    const coldRead = await fetchJson<ListRunsResponse>(`/domains/${domain}/runs`);
    expect(coldRead.res.status).toBe(200);
    expect(coldRead.body.runs.map((r) => r.status)).toEqual(["queued", "queued"]);

    // onStart() must automatically schedule reconcileActiveRun({}) for queued-only recovery
    const schedulesAfterBoot = await listScheduleSnapshots(stub);
    const recoveryJob = schedulesAfterBoot.find(
      (s) =>
        s.callback === "reconcileActiveRun" && getSchedulePayloadRunId(s.payload) === undefined,
    );
    expect(recoveryJob).toBeDefined();

    // Fire the onStart() recovery job via real DO alarm -> drains run1 then run2 in FIFO order
    const alarmRan = await triggerScheduledJob(stub, recoveryJob?.id ?? "");
    expect(alarmRan).toBe(true);

    const run1Done = await waitForRunTerminal(domain, run1Id, { expectedStatus: "completed" });
    const run2Done = await waitForRunTerminal(domain, run2Id, { expectedStatus: "completed" });

    const allInstances = await introspector.get();
    expect(allInstances).toHaveLength(2);
    for (const instance of allInstances) {
      await instance.waitForStatus("complete");
    }

    expect(run1Done.status).toBe("completed");
    expect(run1Done.deliverable).not.toBeNull();
    expect(run2Done.status).toBe("completed");
    expect(run2Done.deliverable).not.toBeNull();
    expect(Date.parse(run1Done.timestamps.completedAt ?? "")).toBeLessThanOrEqual(
      Date.parse(run2Done.timestamps.startedAt ?? ""),
    );
  });

  it("extends sliding lease_expires_at on workflow step progress and saveRunStep so healthy multi-step runs are not killed by watchdog", async () => {
    const domain = uniqueDomain("sliding-lease-renewal");

    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using geminiMock = installKeepBaseGeminiMock({ gateFirstSolverCall: true });

    const post = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "sliding-lease-1",
      prompt: "Verify sliding lease renewal across progress and saveRunStep",
    });
    expect(post.res.status).toBe(202);
    expect(post.body.status).toBe("running");

    await geminiMock.firstGate?.entered;

    const stub = getDomainStub(domain);

    // Simulate an almost-expired lease right before step progress arrives
    const backdatedLease = Date.now() - 5_000;
    await runInDurableObject(stub, (_instance, state) => {
      state.storage.sql.exec(
        "UPDATE runs SET lease_expires_at = ? WHERE run_id = ?",
        backdatedLease,
        post.body.runId,
      );
    });

    // 1) onWorkflowProgress must renew lease_expires_at forward
    const beforeProgressMs = Date.now();
    await runInDurableObject(stub, async (instance) => {
      await instance.onWorkflowProgress("harness-workflow", post.body.runId, {
        step: "propose",
      });
    });

    const afterProgressRow = await readRawRunRow(stub, post.body.runId);
    expect(afterProgressRow?.lease_expires_at).not.toBeNull();
    expect(afterProgressRow?.lease_expires_at ?? 0).toBeGreaterThan(beforeProgressMs + 1_000_000);

    // 2) Backdate again and verify saveRunStep also renews lease_expires_at
    await runInDurableObject(stub, (_instance, state) => {
      state.storage.sql.exec(
        "UPDATE runs SET lease_expires_at = ? WHERE run_id = ?",
        backdatedLease,
        post.body.runId,
      );
    });

    const beforeSaveMs = Date.now();
    await runInDurableObject(stub, async (instance) => {
      await instance.saveRunStep(post.body.runId, "base-rollout", {
        status: "submitted",
        submitted: true,
        finalSummary: "intermediate",
        artifacts: {},
        trajectory: "",
        metrics: {
          turns: 1,
          toolCalls: 1,
          toolErrors: 0,
          hookBlocks: 0,
          loadedSkills: [],
          compactionCount: 0,
          tokenUsage: {
            promptTokens: 10,
            cachedContentTokens: 0,
            outputTokens: 5,
            thoughtTokens: 0,
            uncachedPromptTokens: 10,
            totalTokens: 15,
            cacheHitRate: 0,
            llmCalls: 1,
            cacheHitCalls: 0,
          },
        },
      });
    });

    const afterSaveRow = await readRawRunRow(stub, post.body.runId);
    expect(afterSaveRow?.lease_expires_at ?? 0).toBeGreaterThan(beforeSaveMs + 1_000_000);

    // Watchdog reconcile must keep the healthy renewed run alive
    await runInDurableObject(stub, async (instance) => {
      await instance.reconcileActiveRun({ runId: post.body.runId });
    });
    const stillRunning = await fetchJson<RunDetailResponse>(
      `/domains/${domain}/runs/${post.body.runId}`,
    );
    expect(stillRunning.body.status).toBe("running");

    // Release gate and confirm clean completion
    geminiMock.firstGate?.release();
    const done = await waitForRunTerminal(domain, post.body.runId, {
      expectedStatus: "completed",
    });
    const instances = await introspector.get();
    expect(instances).toHaveLength(1);
    await instances[0]?.waitForStatus("complete");
    expect(done.status).toBe("completed");
  });
});

interface MarkGraduatedHttpResponse {
  readonly domain: string;
  readonly toolName: string;
  readonly previousVersion: number;
  readonly newVersion: number;
  readonly graduatedAt: string;
}

function makeHarnessWithCustomTools(
  base: HarnessTree,
  tools: Readonly<
    Record<
      string,
      { readonly description: string; readonly argsSchema: string; readonly code: string }
    >
  >,
): HarnessTree {
  const toolLines = Object.entries(tools)
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([name, tool]) => `- \`${name}\`: ${tool.description}`)
    .join("\n");
  const candidate: HarnessTree = {
    system: `${base.system}\n\n## Custom Tool Triggers\n${toolLines}`,
    skills: base.skills,
    hooks: base.hooks,
    customTools: tools,
  };
  const validation = validateHarness(candidate);
  if (!validation.ok) {
    throw new Error(`Invalid test custom-tool harness: ${JSON.stringify(validation.issues)}`);
  }
  return candidate;
}

describe("10. Custom tool invocations, graduation candidates, and mark-graduated API", () => {
  async function installBypassedWorkflowMock(
    introspector: Awaited<ReturnType<typeof introspectWorkflow>>,
    baseHarness: HarnessTree,
  ): Promise<void> {
    const emptyDiff = diffHarnesses(baseHarness, baseHarness);
    const bypassedRollout = makeRolloutResult(
      "Bypassed rollout",
      createEmptyTokenUsageSummary(),
      {},
    );
    const bypassedInvPropose: ProposeResult = {
      role: "INV",
      hypothesis: "Bypassed INV proposal.",
      harness: baseHarness,
      diff: emptyDiff,
      attempts: 0,
      fallbackUsed: false,
      validationIssues: [],
      tokenUsage: createEmptyTokenUsageSummary(),
    };
    const bypassedDomPropose: ProposeResult = {
      ...bypassedInvPropose,
      role: "DOM",
      hypothesis: "Bypassed DOM proposal.",
    };
    const bypassedCompose = createSkippedComposeResult(baseHarness);

    await introspector.modifyAll(async (m) => {
      await m.mockStepResult({ name: WORKFLOW_STEP_NAMES.BASE_ROLLOUT }, bypassedRollout);
      await m.mockStepResult({ name: WORKFLOW_STEP_NAMES.PROPOSE_INV }, bypassedInvPropose);
      await m.mockStepResult({ name: WORKFLOW_STEP_NAMES.PROPOSE_DOM }, bypassedDomPropose);
      await m.mockStepResult({ name: WORKFLOW_STEP_NAMES.COMPOSE }, bypassedCompose);
      await m.mockStepResult({ name: WORKFLOW_STEP_NAMES.COMMIT }, { skipped: true });
      await m.mockStepResult({ name: "__agent_reportComplete_0" }, { skipped: true });
    });
  }

  it("validates query params, path params, request bodies, and methods on tools endpoints", async () => {
    const domain = uniqueDomain("tools-validation");

    // Empty domain returns empty candidates list
    const initial = await fetchJson<GetToolCandidatesResponse>(
      `/domains/${domain}/tools/candidates`,
    );
    expect(initial.res.status).toBe(200);
    expect(initial.body).toEqual({ domain, candidates: [] });

    // Method not allowed checks
    const badCandMethod = await postJson<ApiErrorResponse>(
      `/domains/${domain}/tools/candidates`,
      {},
    );
    expect(badCandMethod.res.status).toBe(405);
    expect(badCandMethod.res.headers.get("allow")).toBe("GET");

    const badGradMethod = await fetchJson<ApiErrorResponse>(
      `/domains/${domain}/tools/csv_sum/mark-graduated`,
    );
    expect(badGradMethod.res.status).toBe(405);
    expect(badGradMethod.res.headers.get("allow")).toBe("POST");

    // Query parameter validation
    const badMinSuccesses = await fetchJson<ApiErrorResponse>(
      `/domains/${domain}/tools/candidates?minSuccesses=0`,
    );
    expect(badMinSuccesses.res.status).toBe(400);
    expect(badMinSuccesses.body.error.code).toBe("INVALID_REQUEST");

    const badFailureRate = await fetchJson<ApiErrorResponse>(
      `/domains/${domain}/tools/candidates?maxFailureRate=1.5`,
    );
    expect(badFailureRate.res.status).toBe(400);
    expect(badFailureRate.body.error.code).toBe("INVALID_REQUEST");

    // Reserved & malformed tool names
    const reservedTool = await postJson<ApiErrorResponse>(
      `/domains/${domain}/tools/registry/mark-graduated`,
      { expectedCodeHash: "a".repeat(64) },
    );
    expect(reservedTool.res.status).toBe(400);
    expect(reservedTool.body.error.code).toBe("INVALID_REQUEST");

    const badHash = await postJson<ApiErrorResponse>(
      `/domains/${domain}/tools/csv_sum/mark-graduated`,
      { expectedCodeHash: "not-a-sha256" },
    );
    expect(badHash.res.status).toBe(400);
    expect(badHash.body.error.code).toBe("INVALID_REQUEST");

    const badPrUrl = await postJson<ApiErrorResponse>(
      `/domains/${domain}/tools/csv_sum/mark-graduated`,
      { expectedCodeHash: "a".repeat(64), prUrl: "ftp://example.com/pr/1" },
    );
    expect(badPrUrl.res.status).toBe(400);
    expect(badPrUrl.body.error.code).toBe("INVALID_REQUEST");

    const userinfoPrUrl = await postJson<ApiErrorResponse>(
      `/domains/${domain}/tools/csv_sum/mark-graduated`,
      {
        expectedCodeHash: "a".repeat(64),
        prUrl: "https://user:secret@github.com/example/repo/pull/1",
      },
    );
    expect(userinfoPrUrl.res.status).toBe(400);
    expect(userinfoPrUrl.body.error.code).toBe("INVALID_REQUEST");

    // Non-existent tool -> 404 TOOL_NOT_FOUND
    const missingTool = await postJson<ApiErrorResponse>(
      `/domains/${domain}/tools/csv_sum/mark-graduated`,
      { expectedCodeHash: "a".repeat(64) },
    );
    expect(missingTool.res.status).toBe(404);
    expect(missingTool.body.error.code).toBe("TOOL_NOT_FOUND");
  });

  it("records custom_tool_invocations, prunes to 50 per tool+codeHash, and filters graduation candidates", async () => {
    const domain = uniqueDomain("tools-candidates");
    const geminiMock = installKeepBaseGeminiMock();

    // Seed v1 and also verify legacy harness JSON without customTools deserializes safely
    const stub = getDomainStub(domain);
    const seedHarnessRes = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness`);
    expect(seedHarnessRes.res.status).toBe(200);
    const v1Harness = seedHarnessRes.body.current.harness;

    await runInDurableObject(stub, (_instance, state) => {
      const legacyJson = JSON.stringify({
        system: v1Harness.system,
        skills: v1Harness.skills,
        hooks: v1Harness.hooks,
      });
      state.storage.sql.exec(
        "UPDATE harness_versions SET harness_json = ? WHERE version = 1",
        legacyJson,
      );
    });
    const legacyRead = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness`);
    expect(legacyRead.res.status).toBe(200);
    expect(legacyRead.body.current.harness.customTools).toEqual({});

    const csvSumCode =
      "export function run(args) { return { sum: Number(args.a) + Number(args.b) }; }";
    const hurtToolCode = "export function run(args) { return { value: args.x }; }";
    const csvSumHash = computeSha256Hex(csvSumCode);
    const hurtToolHash = computeSha256Hex(hurtToolCode);

    const v2Harness = makeHarnessWithCustomTools(v1Harness, {
      csv_sum: {
        description: "Sum two numeric values.",
        argsSchema: '{"a": "number", "b": "number"}',
        code: csvSumCode,
      },
      flaky_helper: {
        description: "Helper later marked hurt.",
        argsSchema: '{"x": "string"}',
        code: hurtToolCode,
      },
    });
    const v2Diff = diffHarnesses(v1Harness, v2Harness);

    // Run 1: adopt v2 with helped attribution for both tools + 55 invocations for csv_sum to test pruning
    await using introspector1 = await introspectWorkflow(env.HARNESS_WORKFLOW);
    await installBypassedWorkflowMock(introspector1, v1Harness);

    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "tools-adopt-1",
      prompt: "Adopt custom tools and exercise invocations",
      files: {
        "batch.csv": "id,val\n1,100\n",
      },
    });
    expect(post1.res.status).toBe(202);
    const run1Id = post1.body.runId;
    const instances1 = await introspector1.get();
    await instances1[0]?.waitForStatus("complete");
    expect(geminiMock.requests).toHaveLength(0);

    // Build 55 invocations for csv_sum:
    // - 52 successes (including 1 invalid-JSON outputJson row near the end that must be skipped in samples)
    // - 3 failures (after pruning to latest 50, failure rate = 3/50 = 0.06 <= 0.2)
    const run1Invocations: CustomToolInvocationRecord[] = [];
    for (let i = 1; i <= 50; i += 1) {
      run1Invocations.push({
        toolName: "csv_sum",
        codeHash: csvSumHash,
        argsJson: JSON.stringify({ a: i, b: 1 }),
        ok: true,
        outputJson: JSON.stringify({ sum: i + 1 }),
        durationMs: 10,
      });
    }
    // 3 failures
    for (let i = 1; i <= 3; i += 1) {
      run1Invocations.push({
        toolName: "csv_sum",
        codeHash: csvSumHash,
        argsJson: JSON.stringify({ a: "bad", b: i }),
        ok: false,
        error: "NaN input",
        durationMs: 20,
      });
    }
    // 1 success with malformed outputJson (must be skipped when assembling samples)
    run1Invocations.push({
      toolName: "csv_sum",
      codeHash: csvSumHash,
      argsJson: JSON.stringify({ a: 99, b: 1 }),
      ok: true,
      outputJson: "{truncated-invalid-json",
      durationMs: 10,
    });
    // 1 final valid success (newest sample)
    run1Invocations.push({
      toolName: "csv_sum",
      codeHash: csvSumHash,
      argsJson: JSON.stringify({ a: 100, b: 5 }),
      ok: true,
      outputJson: JSON.stringify({ sum: 105 }),
      durationMs: 30,
    });
    // 4 successes for flaky_helper
    for (let i = 1; i <= 4; i += 1) {
      run1Invocations.push({
        toolName: "flaky_helper",
        codeHash: hurtToolHash,
        argsJson: JSON.stringify({ x: `v${i}` }),
        ok: true,
        outputJson: JSON.stringify({ value: `v${i}` }),
        durationMs: 5,
      });
    }

    const agent = await getAgentByName(env.DOMAIN_HARNESS_AGENT, domain);
    const usage = makeTokenUsageSummary({
      promptTokens: 100,
      cachedContentTokens: 0,
      outputTokens: 20,
      thoughtTokens: 0,
      llmCalls: 1,
      cacheHitCalls: 0,
    });
    await agent.saveRunStep(
      run1Id,
      "final-rollout",
      makeRolloutResult("Adopted custom tools", usage, { "out.md": "ok" }, run1Invocations),
    );

    const run1Reflection: ReflectOutput = {
      adoptCandidate: true,
      adoptReasoning: "Both tools helped solve the task cleanly.",
      attributions: [
        {
          changeId: "tool:csv_sum",
          verdict: "helped",
          observation: "Accurate arithmetic via sandbox.",
        },
        {
          changeId: "tool:flaky_helper",
          verdict: "helped",
          observation: "Initially helpful.",
        },
      ],
      libraryAction: "NO_ENTRY",
      libraryEntry: null,
    };

    const commit1 = await agent.commitRunResult(run1Id, {
      decision: "adopt",
      composeDecision: "ADOPT_INV",
      deliverableStepName: "final-rollout",
      candidateHarness: v2Harness,
      diff: v2Diff,
      reflection: run1Reflection,
      libraryAction: "NO_ENTRY",
      libraryEntry: null,
    });
    expect(commit1).toEqual({ committed: true, alreadyCompleted: false, finalHarnessVersion: 2 });

    // Verify 50-row pruning in SQLite for csv_sum
    const prunedCount = await runInDurableObject(stub, (_instance, state) => {
      const rows = state.storage.sql
        .exec(
          "SELECT COUNT(*) AS count FROM custom_tool_invocations WHERE tool_name = ? AND code_hash = ?",
          "csv_sum",
          csvSumHash,
        )
        .toArray();
      return Number(rows[0]?.count ?? 0);
    });
    expect(prunedCount).toBe(50);

    // Run 2: record a "hurt" reflection for tool:flaky_helper -> must disqualify flaky_helper
    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "tools-hurt-2",
      prompt: "Second run hurts flaky_helper",
      files: {},
    });
    expect(post2.res.status).toBe(202);
    const run2Id = post2.body.runId;
    const instances2 = await introspector1.get();
    await instances2[instances2.length - 1]?.waitForStatus("complete");

    await agent.saveRunStep(run2Id, "base-rollout", makeRolloutResult("Base ok", usage));
    const run2Reflection: ReflectOutput = {
      adoptCandidate: false,
      adoptReasoning: "flaky_helper caused regressions.",
      attributions: [
        {
          changeId: "tool:flaky_helper",
          verdict: "hurt",
          observation: "Produced misleading output.",
        },
      ],
      libraryAction: "NO_ENTRY",
      libraryEntry: null,
    };
    await agent.commitRunResult(run2Id, {
      decision: "rollback",
      composeDecision: "ADOPT_INV",
      deliverableStepName: "base-rollout",
      candidateHarness: null,
      diff: null,
      reflection: run2Reflection,
      libraryAction: "NO_ENTRY",
      libraryEntry: null,
    });

    // GET /tools/candidates: csv_sum qualifies; flaky_helper excluded due to hurt reflection
    const candidatesRes = await fetchJson<GetToolCandidatesResponse>(
      `/domains/${domain}/tools/candidates`,
    );
    expect(candidatesRes.res.status).toBe(200);
    expect(candidatesRes.body.domain).toBe(domain);
    expect(candidatesRes.body.candidates).toHaveLength(1);

    const candidate = candidatesRes.body.candidates[0];
    expect(candidate?.name).toBe("csv_sum");
    expect(candidate?.codeHash).toBe(csvSumHash);
    expect(candidate?.stats).toEqual({
      totalCalls: 55,
      successCalls: 52,
      failureCalls: 3,
      avgDurationMs: 10.91,
      helpedRuns: 1,
    });
    // Up to 5 valid JSON samples ordered newest first, skipping the invalid JSON output row
    expect(candidate?.samples).toHaveLength(5);
    expect(candidate?.samples[0]?.argsJson).toBe(JSON.stringify({ a: 100, b: 5 }));
    expect(candidate?.samples[0]?.outputJson).toBe(JSON.stringify({ sum: 105 }));
    expect(candidate?.samples[1]?.argsJson).toBe(JSON.stringify({ a: 50, b: 1 }));
    for (const sample of candidate?.samples ?? []) {
      expect(() => JSON.parse(sample.argsJson)).not.toThrow();
      expect(() => JSON.parse(sample.outputJson)).not.toThrow();
      expect(sample.runId).toBe(run1Id);
      expect(sample.createdAt).toMatch(ISO_UTC_REGEX);
      expect(sample.inputs).toEqual({
        "batch.csv": "id,val\n1,100\n",
      });
    }

    // maxFailureRate=0 excludes csv_sum (failure rate 3/55 > 0)
    const zeroFailureRes = await fetchJson<GetToolCandidatesResponse>(
      `/domains/${domain}/tools/candidates?maxFailureRate=0`,
    );
    expect(zeroFailureRes.res.status).toBe(200);
    expect(zeroFailureRes.body.candidates).toEqual([]);

    // minSuccesses=52 (> 50 invocation retention) still includes csv_sum via custom_tool_stats
    const aboveRetentionMinRes = await fetchJson<GetToolCandidatesResponse>(
      `/domains/${domain}/tools/candidates?minSuccesses=52`,
    );
    expect(aboveRetentionMinRes.res.status).toBe(200);
    expect(aboveRetentionMinRes.body.candidates).toHaveLength(1);
    expect(aboveRetentionMinRes.body.candidates[0]?.name).toBe("csv_sum");

    // minSuccesses=53 excludes csv_sum (lifetime successCalls = 52)
    const highMinRes = await fetchJson<GetToolCandidatesResponse>(
      `/domains/${domain}/tools/candidates?minSuccesses=53`,
    );
    expect(highMinRes.res.status).toBe(200);
    expect(highMinRes.body.candidates).toEqual([]);
  });

  it("handles mark-graduated conflicts (codeHash mismatch, running run), keep-custom-tool, and default removal", async () => {
    const domain = uniqueDomain("tools-mark-graduated");
    const geminiMock = installKeepBaseGeminiMock();
    const seedRes = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness`);
    const v1Harness = seedRes.body.current.harness;
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    await installBypassedWorkflowMock(introspector, v1Harness);

    const toolCode = "export function run(args) { return { doubled: Number(args.n) * 2 }; }";
    const toolHash = computeSha256Hex(toolCode);
    const v2Harness = makeHarnessWithCustomTools(v1Harness, {
      double_num: {
        description: "Double a number.",
        argsSchema: '{"n": "number"}',
        code: toolCode,
      },
    });
    const v2Diff = diffHarnesses(v1Harness, v2Harness);

    // Enqueue Run 1 -> while running, mark-graduated MUST return 409 CONFLICT
    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "tools-grad-run-1",
      prompt: "Adopt double_num",
      files: {},
    });
    expect(post1.res.status).toBe(202);
    const run1Id = post1.body.runId;
    const instances = await introspector.get();
    await instances[0]?.waitForStatus("complete");
    expect(geminiMock.requests).toHaveLength(0);

    const conflictWhileRunning = await postJson<ApiErrorResponse>(
      `/domains/${domain}/tools/double_num/mark-graduated`,
      { expectedCodeHash: toolHash },
    );
    expect(conflictWhileRunning.res.status).toBe(409);
    expect(conflictWhileRunning.body.error.code).toBe("CONFLICT");

    // Commit Run 1 adopting v2 with 3 successes and helped reflection
    const agent = await getAgentByName(env.DOMAIN_HARNESS_AGENT, domain);
    const usage = makeTokenUsageSummary({
      promptTokens: 100,
      cachedContentTokens: 0,
      outputTokens: 20,
      thoughtTokens: 0,
      llmCalls: 1,
      cacheHitCalls: 0,
    });
    await agent.saveRunStep(
      run1Id,
      "final-rollout",
      makeRolloutResult(
        "Adopted double_num",
        usage,
        { "out.md": "ok" },
        [1, 2, 3].map((n) => ({
          toolName: "double_num",
          codeHash: toolHash,
          argsJson: JSON.stringify({ n }),
          ok: true,
          outputJson: JSON.stringify({ doubled: n * 2 }),
          durationMs: 12,
        })),
      ),
    );
    await agent.commitRunResult(run1Id, {
      decision: "adopt",
      composeDecision: "ADOPT_INV",
      deliverableStepName: "final-rollout",
      candidateHarness: v2Harness,
      diff: v2Diff,
      reflection: {
        adoptCandidate: true,
        adoptReasoning: "double_num helped.",
        attributions: [
          { changeId: "tool:double_num", verdict: "helped", observation: "Exact math." },
        ],
        libraryAction: "NO_ENTRY",
        libraryEntry: null,
      },
      libraryAction: "NO_ENTRY",
      libraryEntry: null,
    });

    // Wrong expectedCodeHash -> 409 CONFLICT
    const wrongHash = await postJson<ApiErrorResponse>(
      `/domains/${domain}/tools/double_num/mark-graduated`,
      { expectedCodeHash: "0".repeat(64) },
    );
    expect(wrongHash.res.status).toBe(409);
    expect(wrongHash.body.error.code).toBe("CONFLICT");

    // Keep custom tool with graduated: true -> bumps v2 -> v3
    const keepGradRes = await postJson<MarkGraduatedHttpResponse>(
      `/domains/${domain}/tools/double_num/mark-graduated`,
      {
        expectedCodeHash: toolHash,
        prUrl: "https://github.com/example/repo/pull/42",
        removeFromCustomTools: false,
      },
    );
    expect(keepGradRes.res.status).toBe(200);
    expect(keepGradRes.body.domain).toBe(domain);
    expect(keepGradRes.body.toolName).toBe("double_num");
    expect(keepGradRes.body.previousVersion).toBe(2);
    expect(keepGradRes.body.newVersion).toBe(3);
    expect(keepGradRes.body.graduatedAt).toMatch(ISO_UTC_REGEX);

    const v3Res = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness`);
    expect(v3Res.body.current.version).toBe(3);
    expect(v3Res.body.current.harness.customTools?.double_num?.graduated).toBe(true);
    expect(v3Res.body.current.editsMd).toContain("https://github.com/example/repo/pull/42");
    expect(v3Res.body.current.edits.some((e) => e.changeId === "tool:double_num")).toBe(true);

    // Graduated tool must no longer appear in GET /tools/candidates
    const afterKeepCandidates = await fetchJson<GetToolCandidatesResponse>(
      `/domains/${domain}/tools/candidates`,
    );
    expect(afterKeepCandidates.res.status).toBe(200);
    expect(afterKeepCandidates.body.candidates).toEqual([]);

    // Repeated removeFromCustomTools: false on an already-graduated tool -> 409 CONFLICT (no spurious version bump)
    const duplicateKeepGradRes = await postJson<ApiErrorResponse>(
      `/domains/${domain}/tools/double_num/mark-graduated`,
      {
        expectedCodeHash: toolHash,
        removeFromCustomTools: false,
      },
    );
    expect(duplicateKeepGradRes.res.status).toBe(409);
    expect(duplicateKeepGradRes.body.error.code).toBe("CONFLICT");

    const stillV3Res = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness`);
    expect(stillV3Res.body.current.version).toBe(3);

    // Default removeFromCustomTools (true) -> bumps v3 -> v4 and removes tool from customTools
    const removeGradRes = await postJson<MarkGraduatedHttpResponse>(
      `/domains/${domain}/tools/double_num/mark-graduated`,
      { expectedCodeHash: toolHash },
    );
    expect(removeGradRes.res.status).toBe(200);
    expect(removeGradRes.body.previousVersion).toBe(3);
    expect(removeGradRes.body.newVersion).toBe(4);

    const v4Res = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness`);
    expect(v4Res.body.current.version).toBe(4);
    expect(v4Res.body.current.harness.customTools?.double_num).toBeUndefined();
    expect(
      v4Res.body.current.edits.some(
        (e) => e.changeId === "tool:double_num" && e.kind === "removed",
      ),
    ).toBe(true);

    // Marking an already-removed tool returns 404 TOOL_NOT_FOUND
    const secondRemove = await postJson<ApiErrorResponse>(
      `/domains/${domain}/tools/double_num/mark-graduated`,
      { expectedCodeHash: toolHash },
    );
    expect(secondRemove.res.status).toBe(404);
    expect(secondRemove.body.error.code).toBe("TOOL_NOT_FOUND");

    // Verify stale invocation & stats rows were cleaned up upon removal
    const stub = getDomainStub(domain);
    const leftoverCounts = await runInDurableObject(stub, (_instance, state) => {
      const invRows = state.storage.sql
        .exec("SELECT COUNT(*) AS count FROM custom_tool_invocations")
        .toArray();
      const statRows = state.storage.sql
        .exec("SELECT COUNT(*) AS count FROM custom_tool_stats")
        .toArray();
      return {
        invocations: Number(invRows[0]?.count ?? 0),
        stats: Number(statRows[0]?.count ?? 0),
      };
    });
    expect(leftoverCounts).toEqual({ invocations: 0, stats: 0 });
  });

  it("supports minSuccesses=75 via custom_tool_stats, prunes old codeHash rows on tool update, and survives corrupted reflection_json", async () => {
    const domain = uniqueDomain("tools-lifetime-stats");
    installKeepBaseGeminiMock();
    const seedRes = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness`);
    const v1Harness = seedRes.body.current.harness;
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    await installBypassedWorkflowMock(introspector, v1Harness);

    const calcV1Code = "export function run(args) { return { sum: Number(args.a) + 1 }; }";
    const calcV1Hash = computeSha256Hex(calcV1Code);
    const v2Harness = makeHarnessWithCustomTools(v1Harness, {
      calc_v: {
        description: "Increment a number.",
        argsSchema: '{"a": "number"}',
        code: calcV1Code,
      },
    });
    const v2Diff = diffHarnesses(v1Harness, v2Harness);

    const agent = await getAgentByName(env.DOMAIN_HARNESS_AGENT, domain);
    const stub = getDomainStub(domain);
    const usage = makeTokenUsageSummary({
      promptTokens: 100,
      cachedContentTokens: 0,
      outputTokens: 20,
      thoughtTokens: 0,
      llmCalls: 1,
      cacheHitCalls: 0,
    });

    // Run 1: adopt calc_v v1 with 40 successes
    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "stats-run-1",
      prompt: "Run 1 with 40 calls",
      files: {},
    });
    expect(post1.res.status).toBe(202);
    const instances1 = await introspector.get();
    await instances1[instances1.length - 1]?.waitForStatus("complete");

    await agent.saveRunStep(
      post1.body.runId,
      "final-rollout",
      makeRolloutResult(
        "Run 1",
        usage,
        { "out.md": "ok" },
        Array.from({ length: 40 }, (_, i) => ({
          toolName: "calc_v",
          codeHash: calcV1Hash,
          argsJson: JSON.stringify({ a: i }),
          ok: true,
          outputJson: JSON.stringify({ sum: i + 1 }),
          durationMs: 10,
        })),
      ),
    );
    await agent.commitRunResult(post1.body.runId, {
      decision: "adopt",
      composeDecision: "ADOPT_INV",
      deliverableStepName: "final-rollout",
      candidateHarness: v2Harness,
      diff: v2Diff,
      reflection: {
        adoptCandidate: true,
        adoptReasoning: "calc_v helped.",
        attributions: [{ changeId: "tool:calc_v", verdict: "helped", observation: "Accurate." }],
        libraryAction: "NO_ENTRY",
        libraryEntry: null,
      },
      libraryAction: "NO_ENTRY",
      libraryEntry: null,
    });

    // Run 2: keep_base with 35 more successes -> 75 lifetime successes, 50 retained invocations
    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "stats-run-2",
      prompt: "Run 2 with 35 more calls",
      files: {},
    });
    expect(post2.res.status).toBe(202);
    const instances2 = await introspector.get();
    await instances2[instances2.length - 1]?.waitForStatus("complete");

    await agent.saveRunStep(
      post2.body.runId,
      "base-rollout",
      makeRolloutResult(
        "Run 2",
        usage,
        { "out.md": "ok" },
        Array.from({ length: 35 }, (_, i) => ({
          toolName: "calc_v",
          codeHash: calcV1Hash,
          argsJson: JSON.stringify({ a: 40 + i }),
          ok: true,
          outputJson: JSON.stringify({ sum: 41 + i }),
          durationMs: 20,
        })),
      ),
    );
    await agent.commitRunResult(post2.body.runId, {
      decision: "keep_base",
      composeDecision: "KEEP_BASE",
      deliverableStepName: "base-rollout",
      candidateHarness: null,
      diff: null,
      reflection: null,
      libraryAction: "NO_ENTRY",
      libraryEntry: null,
    });

    // Inject a corrupted reflection_json row containing "tool:" into Run 2 to verify resilience
    await runInDurableObject(stub, (_instance, state) => {
      state.storage.sql.exec(
        "UPDATE runs SET reflection_json = ? WHERE run_id = ?",
        '{"corrupted_tool:calc_v":',
        post2.body.runId,
      );
    });

    const retainedCount = await runInDurableObject(stub, (_instance, state) => {
      const rows = state.storage.sql
        .exec(
          "SELECT COUNT(*) AS count FROM custom_tool_invocations WHERE tool_name = ? AND code_hash = ?",
          "calc_v",
          calcV1Hash,
        )
        .toArray();
      return Number(rows[0]?.count ?? 0);
    });
    expect(retainedCount).toBe(50);

    const cand75 = await fetchJson<GetToolCandidatesResponse>(
      `/domains/${domain}/tools/candidates?minSuccesses=75`,
    );
    expect(cand75.res.status).toBe(200);
    expect(cand75.body.candidates).toHaveLength(1);
    expect(cand75.body.candidates[0]?.stats).toEqual({
      totalCalls: 75,
      successCalls: 75,
      failureCalls: 0,
      avgDurationMs: 14.67,
      helpedRuns: 1,
    });

    // Run 3: adopt v3 updating calc_v code -> stale calcV1Hash rows must be pruned from both tables
    const calcV2Code = "export function run(args) { return { sum: Number(args.a) + 2 }; }";
    const calcV2Hash = computeSha256Hex(calcV2Code);
    const v3Harness = makeHarnessWithCustomTools(v1Harness, {
      calc_v: {
        description: "Add two to a number.",
        argsSchema: '{"a": "number"}',
        code: calcV2Code,
      },
    });
    const v3Diff = diffHarnesses(v2Harness, v3Harness);

    const post3 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "stats-run-3",
      prompt: "Upgrade calc_v to v2",
      files: {},
    });
    expect(post3.res.status).toBe(202);
    const instances3 = await introspector.get();
    await instances3[instances3.length - 1]?.waitForStatus("complete");

    await agent.saveRunStep(
      post3.body.runId,
      "final-rollout",
      makeRolloutResult("Run 3", usage, { "out.md": "ok" }, [
        {
          toolName: "calc_v",
          codeHash: calcV2Hash,
          argsJson: JSON.stringify({ a: 5 }),
          ok: true,
          outputJson: JSON.stringify({ sum: 7 }),
          durationMs: 8,
        },
      ]),
    );
    await agent.commitRunResult(post3.body.runId, {
      decision: "adopt",
      composeDecision: "ADOPT_INV",
      deliverableStepName: "final-rollout",
      candidateHarness: v3Harness,
      diff: v3Diff,
      reflection: {
        adoptCandidate: true,
        adoptReasoning: "Updated calc_v.",
        attributions: [{ changeId: "tool:calc_v", verdict: "helped", observation: "Better." }],
        libraryAction: "NO_ENTRY",
        libraryEntry: null,
      },
      libraryAction: "NO_ENTRY",
      libraryEntry: null,
    });

    const postUpdateCounts = await runInDurableObject(stub, (_instance, state) => {
      const oldInv = state.storage.sql
        .exec(
          "SELECT COUNT(*) AS count FROM custom_tool_invocations WHERE code_hash = ?",
          calcV1Hash,
        )
        .toArray();
      const oldStats = state.storage.sql
        .exec("SELECT COUNT(*) AS count FROM custom_tool_stats WHERE code_hash = ?", calcV1Hash)
        .toArray();
      const newInv = state.storage.sql
        .exec(
          "SELECT COUNT(*) AS count FROM custom_tool_invocations WHERE code_hash = ?",
          calcV2Hash,
        )
        .toArray();
      const newStats = state.storage.sql
        .exec("SELECT COUNT(*) AS count FROM custom_tool_stats WHERE code_hash = ?", calcV2Hash)
        .toArray();
      return {
        oldInv: Number(oldInv[0]?.count ?? 0),
        oldStats: Number(oldStats[0]?.count ?? 0),
        newInv: Number(newInv[0]?.count ?? 0),
        newStats: Number(newStats[0]?.count ?? 0),
      };
    });
    expect(postUpdateCounts).toEqual({ oldInv: 0, oldStats: 0, newInv: 1, newStats: 1 });
  });

  it("omits candidate samples containing sensitive secret patterns in argsJson, outputJson, or run inputs", async () => {
    const domain = uniqueDomain("tools-sensitive-samples");
    installKeepBaseGeminiMock();
    const seedRes = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness`);
    const v1Harness = seedRes.body.current.harness;
    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    await installBypassedWorkflowMock(introspector, v1Harness);

    const toolCode = "export function run(args) { return { text: String(args.text ?? '') }; }";
    const toolHash = computeSha256Hex(toolCode);
    const v2Harness = makeHarnessWithCustomTools(v1Harness, {
      echo_safe: {
        description: "Echo input text.",
        argsSchema: '{"text": "string"}',
        code: toolCode,
      },
    });
    const v2Diff = diffHarnesses(v1Harness, v2Harness);

    const agent = await getAgentByName(env.DOMAIN_HARNESS_AGENT, domain);
    const usage = makeTokenUsageSummary({
      promptTokens: 100,
      cachedContentTokens: 0,
      outputTokens: 20,
      thoughtTokens: 0,
      llmCalls: 1,
      cacheHitCalls: 0,
    });

    // Run 1: clean run files, mix of clean + secret-bearing argsJson/outputJson invocations
    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "secret-run-1",
      prompt: "Mixed secret and clean samples",
      files: { "notes.txt": "public non-secret context" },
    });
    expect(post1.res.status).toBe(202);
    const instances1 = await introspector.get();
    await instances1[instances1.length - 1]?.waitForStatus("complete");

    const fakeOpenAiKey = ["sk", "-", "1234567890abcdef1234567890"].join("");
    const fakeGoogleKey = ["AIza", "SyD1234567890", "abcdef1234567890abcde1"].join("");
    const fakeGithubClassic = ["ghp", "_", "1234567890abcdef1234567890abcdef1234"].join("");
    const fakeGithubFine = ["github", "_pat_", "11ABCDEF0123456789_secret"].join("");
    const fakeBearer = ["Bearer", " ", "eyJhbGciOiJIUzI1NiIs", "InR5cCI6IkpXVCJ9"].join("");
    const fakePem = ["-----BEGIN RSA ", "PRIVATE KEY-----\nMIIE..."].join("");
    const fakeEnvKey = ["OPENAI_API_KEY=sk", "-", "abcdef1234567890abcdef123456"].join("");

    const run1Invocations: CustomToolInvocationRecord[] = [
      {
        toolName: "echo_safe",
        codeHash: toolHash,
        argsJson: JSON.stringify({ text: "clean-sample-1" }),
        ok: true,
        outputJson: JSON.stringify({ text: "clean-sample-1" }),
        durationMs: 5,
      },
      {
        toolName: "echo_safe",
        codeHash: toolHash,
        argsJson: JSON.stringify({ text: fakeOpenAiKey }),
        ok: true,
        outputJson: JSON.stringify({ text: "ok" }),
        durationMs: 5,
      },
      {
        toolName: "echo_safe",
        codeHash: toolHash,
        argsJson: JSON.stringify({ text: "ok" }),
        ok: true,
        outputJson: JSON.stringify({ text: fakeGoogleKey }),
        durationMs: 5,
      },
      {
        toolName: "echo_safe",
        codeHash: toolHash,
        argsJson: JSON.stringify({ text: "ok" }),
        ok: true,
        outputJson: JSON.stringify({ text: fakeGithubClassic }),
        durationMs: 5,
      },
      {
        toolName: "echo_safe",
        codeHash: toolHash,
        argsJson: JSON.stringify({ text: "ok" }),
        ok: true,
        outputJson: JSON.stringify({ text: fakeGithubFine }),
        durationMs: 5,
      },
      {
        toolName: "echo_safe",
        codeHash: toolHash,
        argsJson: JSON.stringify({ text: "ok" }),
        ok: true,
        outputJson: JSON.stringify({ text: fakeBearer }),
        durationMs: 5,
      },
      {
        toolName: "echo_safe",
        codeHash: toolHash,
        argsJson: JSON.stringify({ text: fakePem }),
        ok: true,
        outputJson: JSON.stringify({ text: "ok" }),
        durationMs: 5,
      },
    ];

    await agent.saveRunStep(
      post1.body.runId,
      "final-rollout",
      makeRolloutResult("Run 1", usage, { "out.md": "ok" }, run1Invocations),
    );
    await agent.commitRunResult(post1.body.runId, {
      decision: "adopt",
      composeDecision: "ADOPT_INV",
      deliverableStepName: "final-rollout",
      candidateHarness: v2Harness,
      diff: v2Diff,
      reflection: {
        adoptCandidate: true,
        adoptReasoning: "echo_safe helped.",
        attributions: [{ changeId: "tool:echo_safe", verdict: "helped", observation: "Works." }],
        libraryAction: "NO_ENTRY",
        libraryEntry: null,
      },
      libraryAction: "NO_ENTRY",
      libraryEntry: null,
    });

    // Run 2: secret inside task input files -> sample from this run must also be omitted
    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "secret-run-2",
      prompt: "Secret inside input file",
      files: { "creds.env": fakeEnvKey },
    });
    expect(post2.res.status).toBe(202);
    const instances2 = await introspector.get();
    await instances2[instances2.length - 1]?.waitForStatus("complete");

    await agent.saveRunStep(
      post2.body.runId,
      "base-rollout",
      makeRolloutResult("Run 2", usage, { "out.md": "ok" }, [
        {
          toolName: "echo_safe",
          codeHash: toolHash,
          argsJson: JSON.stringify({ text: "from-secret-input-run" }),
          ok: true,
          outputJson: JSON.stringify({ text: "from-secret-input-run" }),
          durationMs: 5,
        },
      ]),
    );
    await agent.commitRunResult(post2.body.runId, {
      decision: "keep_base",
      composeDecision: "KEEP_BASE",
      deliverableStepName: "base-rollout",
      candidateHarness: null,
      diff: null,
      reflection: null,
      libraryAction: "NO_ENTRY",
      libraryEntry: null,
    });

    const candRes = await fetchJson<GetToolCandidatesResponse>(
      `/domains/${domain}/tools/candidates?minSuccesses=3`,
    );
    expect(candRes.res.status).toBe(200);
    expect(candRes.body.candidates).toHaveLength(1);
    const samples = candRes.body.candidates[0]?.samples ?? [];
    expect(samples).toHaveLength(1);
    expect(samples[0]?.argsJson).toBe(JSON.stringify({ text: "clean-sample-1" }));
    expect(samples[0]?.inputs).toEqual({ "notes.txt": "public non-secret context" });
  });
});
