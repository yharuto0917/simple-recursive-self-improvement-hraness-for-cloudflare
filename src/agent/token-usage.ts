import {
  combineRunTokenUsage,
  createEmptyRunTokenUsage,
  mergeTokenUsageSummaries,
  type RunTokenUsage,
  type TokenUsageSummary,
} from "../llm";
import { IMPROVER_STEP_NAMES, SOLVER_STEP_NAMES } from "./types";

const SOLVER_STEP_NAME_SET: ReadonlySet<string> = new Set(SOLVER_STEP_NAMES);
const IMPROVER_STEP_NAME_SET: ReadonlySet<string> = new Set(IMPROVER_STEP_NAMES);

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return false;
  }
  const proto: unknown = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function parseStepJson(raw: string, label: string): unknown {
  try {
    return JSON.parse(raw) as unknown;
  } catch (error: unknown) {
    const detail =
      error instanceof Error && error.message.trim().length > 0
        ? error.message.trim()
        : "invalid JSON";
    throw new Error(`Failed to parse JSON for ${label}: ${detail}`);
  }
}

export function extractTokenUsageSummary(value: unknown): TokenUsageSummary | null {
  if (!isPlainRecord(value)) {
    return null;
  }
  const {
    promptTokens,
    cachedContentTokens,
    outputTokens,
    thoughtTokens,
    llmCalls,
    cacheHitCalls,
  } = value;

  if (
    typeof promptTokens !== "number" ||
    typeof cachedContentTokens !== "number" ||
    typeof outputTokens !== "number" ||
    typeof thoughtTokens !== "number" ||
    typeof llmCalls !== "number" ||
    typeof cacheHitCalls !== "number"
  ) {
    return null;
  }

  return mergeTokenUsageSummaries([
    {
      promptTokens,
      cachedContentTokens,
      outputTokens,
      thoughtTokens,
      uncachedPromptTokens: 0,
      totalTokens: 0,
      cacheHitRate: 0,
      llmCalls,
      cacheHitCalls,
    },
  ]);
}

export function aggregateRunTokenUsage(
  steps: readonly { readonly step_name: string; readonly payload_json: string }[],
  runId: string,
): RunTokenUsage {
  const solverSummaries: TokenUsageSummary[] = [];
  const improverSummaries: TokenUsageSummary[] = [];

  for (const step of steps) {
    const parsed = parseStepJson(step.payload_json, `run_steps[${runId}/${step.step_name}]`);
    if (!isPlainRecord(parsed)) {
      continue;
    }

    if (SOLVER_STEP_NAME_SET.has(step.step_name)) {
      const metrics = parsed.metrics;
      if (isPlainRecord(metrics)) {
        const summary = extractTokenUsageSummary(metrics.tokenUsage);
        if (summary !== null) {
          solverSummaries.push(summary);
        }
      }
    } else if (IMPROVER_STEP_NAME_SET.has(step.step_name)) {
      const summary = extractTokenUsageSummary(parsed.tokenUsage);
      if (summary !== null) {
        improverSummaries.push(summary);
      }
    }
  }

  const solver = mergeTokenUsageSummaries(solverSummaries);
  const improver = mergeTokenUsageSummaries(improverSummaries);
  return combineRunTokenUsage(solver, improver);
}

export function parseRunTokenUsage(raw: string | null, runId: string): RunTokenUsage {
  if (raw === null) {
    return createEmptyRunTokenUsage();
  }
  const parsed = parseStepJson(raw, `runs.token_usage_json[${runId}]`);
  if (!isPlainRecord(parsed)) {
    throw new Error(`Corrupted runs.token_usage_json for run "${runId}": expected object.`);
  }
  const solver = extractTokenUsageSummary(parsed.solver);
  const improver = extractTokenUsageSummary(parsed.improver);
  if (solver === null || improver === null) {
    throw new Error(
      `Corrupted runs.token_usage_json for run "${runId}": missing solver/improver summaries.`,
    );
  }
  return combineRunTokenUsage(solver, improver);
}
