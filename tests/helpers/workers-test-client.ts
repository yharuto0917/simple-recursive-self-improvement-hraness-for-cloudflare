import { env, runDurableObjectAlarm, runInDurableObject, SELF } from "cloudflare:test";
import { expect } from "vitest";
import type { DomainHarnessAgent, RunDetailResponse } from "../../src/agent";
import type { CustomToolInvocationRecord, RolloutResult } from "../../src/executor/types";
import { type HarnessTree, validateHarness } from "../../src/harness";
import type { TokenUsageSummary } from "../../src/llm";

export interface ApiErrorResponse {
  readonly error: {
    readonly code: string;
    readonly message: string;
  };
}

export interface WaitForRunTerminalOptions {
  readonly expectedStatus?: "completed" | "failed";
  readonly includeSteps?: boolean;
  readonly timeoutMs?: number;
}

export interface ScheduleSnapshot {
  readonly id: string;
  readonly callback: string;
  readonly payload: unknown;
}

export interface RawRunRow {
  readonly run_id: string;
  readonly status: string;
  readonly workflow_id: string | null;
  readonly base_harness_version: number | null;
  readonly started_at: string | null;
  readonly lease_expires_at: number | null;
  readonly dispatch_attempts: number;
  readonly error_message: string | null;
  readonly completed_at: string | null;
}

export const BASE_URL = "http://example.com";
export const JSON_CONTENT_TYPE = "application/json; charset=utf-8";
export const RUN_ID_REGEX = /^run_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
export const ISO_UTC_REGEX = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/;
export const NON_EXISTENT_RUN_ID = "run_00000000-0000-4000-8000-000000000000";

let domainSeq = 0;

export function uniqueDomain(prefix: string): string {
  domainSeq += 1;
  return `${prefix}-${domainSeq}-${crypto.randomUUID().slice(0, 8)}`;
}

export async function fetchJson<T>(
  path: string,
  init?: RequestInit,
): Promise<{ readonly res: Response; readonly body: T }> {
  const res = await SELF.fetch(`${BASE_URL}${path}`, init);
  expect(res.headers.get("content-type")).toBe(JSON_CONTENT_TYPE);
  const body = (await res.json()) as T;
  return { res, body };
}

export function postJson<T>(
  path: string,
  payload: unknown,
): Promise<{ readonly res: Response; readonly body: T }> {
  return fetchJson<T>(path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function patchJson<T>(
  path: string,
  payload: unknown,
): Promise<{ readonly res: Response; readonly body: T }> {
  return fetchJson<T>(path, {
    method: "PATCH",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function postRaw<T>(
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

export async function sleep(ms: number): Promise<void> {
  await new Promise<void>((resolve) => {
    setTimeout(resolve, ms);
  });
}

export async function waitForRunTerminal(
  domain: string,
  runId: string,
  options?: WaitForRunTerminalOptions,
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

export function getDomainStub(domain: string): DurableObjectStub<DomainHarnessAgent> {
  return env.DOMAIN_HARNESS_AGENT.get(env.DOMAIN_HARNESS_AGENT.idFromName(domain));
}

export function getSchedulePayloadRunId(payload: unknown): string | undefined {
  if (typeof payload !== "object" || payload === null || Array.isArray(payload)) {
    return undefined;
  }
  const value = (payload as Record<string, unknown>).runId;
  return typeof value === "string" ? value : undefined;
}

export async function listScheduleSnapshots(
  stub: DurableObjectStub<DomainHarnessAgent>,
): Promise<readonly ScheduleSnapshot[]> {
  return await runInDurableObject(stub, async (instance) => {
    const schedules = await instance.listSchedules();
    return schedules.map((s) => ({
      id: s.id,
      callback: String(s.callback),
      payload: s.payload,
    }));
  });
}

export async function cancelAllSchedules(
  stub: DurableObjectStub<DomainHarnessAgent>,
): Promise<void> {
  await runInDurableObject(stub, async (instance) => {
    const schedules = await instance.listSchedules();
    for (const schedule of schedules) {
      await instance.cancelSchedule(schedule.id);
    }
  });
}

export async function triggerScheduledJob(
  stub: DurableObjectStub<DomainHarnessAgent>,
  scheduleId: string,
): Promise<boolean> {
  await runInDurableObject(stub, async (_instance, state) => {
    const pastMs = Date.now() - 1_000;
    state.storage.sql.exec("UPDATE cf_agents_jobs SET time = ? WHERE id = ?", pastMs, scheduleId);
    const existingAlarm = await state.storage.getAlarm();
    if (existingAlarm === null) {
      await state.storage.setAlarm(pastMs);
    }
  });
  return await runDurableObjectAlarm(stub);
}

export async function readRawRunRow(
  stub: DurableObjectStub<DomainHarnessAgent>,
  runId: string,
): Promise<RawRunRow | null> {
  return await runInDurableObject(stub, (_instance, state) => {
    const rows = state.storage.sql
      .exec(
        `SELECT
          run_id,
          status,
          workflow_id,
          base_harness_version,
          started_at,
          lease_expires_at,
          dispatch_attempts,
          error_message,
          completed_at
        FROM runs
        WHERE run_id = ?
        LIMIT 1`,
        runId,
      )
      .toArray();
    const row = rows[0];
    if (row === undefined) {
      return null;
    }
    return {
      run_id: String(row.run_id),
      status: String(row.status),
      workflow_id: row.workflow_id === null ? null : String(row.workflow_id),
      base_harness_version:
        row.base_harness_version === null ? null : Number(row.base_harness_version),
      started_at: row.started_at === null ? null : String(row.started_at),
      lease_expires_at: row.lease_expires_at === null ? null : Number(row.lease_expires_at),
      dispatch_attempts: Number(row.dispatch_attempts),
      error_message: row.error_message === null ? null : String(row.error_message),
      completed_at: row.completed_at === null ? null : String(row.completed_at),
    };
  });
}

export function makeTokenUsageSummary(input: {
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

export function makeRolloutResult(
  summary: string,
  tokenUsage: TokenUsageSummary,
  artifacts: Readonly<Record<string, string>> = { "output.md": summary },
  customToolInvocations?: readonly CustomToolInvocationRecord[],
): RolloutResult {
  return {
    status: "submitted",
    submitted: true,
    finalSummary: summary,
    artifacts,
    ...(customToolInvocations !== undefined ? { customToolInvocations } : {}),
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

export function makeCandidateV2Harness(base: HarnessTree): HarnessTree {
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
    customTools: {},
  };

  const validation = validateHarness(candidate);
  if (!validation.ok) {
    throw new Error(`Invalid test v2 harness: ${JSON.stringify(validation.issues)}`);
  }

  return candidate;
}
