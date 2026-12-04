import type { RunTokenUsage, TokenUsage, TokenUsageSummary } from "./types";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function normalizeTokenCount(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
    return 0;
  }
  return value;
}

function buildTokenUsageSummary(totals: {
  readonly promptTokens: number;
  readonly cachedContentTokens: number;
  readonly outputTokens: number;
  readonly thoughtTokens: number;
  readonly llmCalls: number;
  readonly cacheHitCalls: number;
}): TokenUsageSummary {
  const promptTokens = normalizeTokenCount(totals.promptTokens);
  const cachedContentTokens = normalizeTokenCount(totals.cachedContentTokens);
  const outputTokens = normalizeTokenCount(totals.outputTokens);
  const thoughtTokens = normalizeTokenCount(totals.thoughtTokens);
  const llmCalls = normalizeTokenCount(totals.llmCalls);
  const cacheHitCalls = normalizeTokenCount(totals.cacheHitCalls);
  const uncachedPromptTokens = Math.max(0, promptTokens - cachedContentTokens);
  const totalTokens = promptTokens + outputTokens + thoughtTokens;
  const cacheHitRate =
    promptTokens > 0
      ? Math.round(Math.min(1, cachedContentTokens / promptTokens) * 10_000) / 10_000
      : 0;

  return {
    promptTokens,
    cachedContentTokens,
    outputTokens,
    thoughtTokens,
    uncachedPromptTokens,
    totalTokens,
    cacheHitRate,
    llmCalls,
    cacheHitCalls,
  };
}

export function extractTokenUsage(usageMetadata: unknown): TokenUsage {
  if (!isRecord(usageMetadata)) {
    return {
      promptTokens: 0,
      cachedContentTokens: 0,
      outputTokens: 0,
      thoughtTokens: 0,
    };
  }

  return {
    promptTokens: normalizeTokenCount(usageMetadata.promptTokenCount),
    cachedContentTokens: normalizeTokenCount(usageMetadata.cachedContentTokenCount),
    outputTokens: normalizeTokenCount(usageMetadata.candidatesTokenCount),
    thoughtTokens: normalizeTokenCount(usageMetadata.thoughtsTokenCount),
  };
}

export function createEmptyTokenUsageSummary(): TokenUsageSummary {
  return {
    promptTokens: 0,
    cachedContentTokens: 0,
    outputTokens: 0,
    thoughtTokens: 0,
    uncachedPromptTokens: 0,
    totalTokens: 0,
    cacheHitRate: 0,
    llmCalls: 0,
    cacheHitCalls: 0,
  };
}

export function summarizeTokenUsages(usages: readonly TokenUsage[]): TokenUsageSummary {
  let promptTokens = 0;
  let cachedContentTokens = 0;
  let outputTokens = 0;
  let thoughtTokens = 0;
  let cacheHitCalls = 0;

  for (const usage of usages) {
    const prompt = normalizeTokenCount(usage.promptTokens);
    const cached = normalizeTokenCount(usage.cachedContentTokens);
    const output = normalizeTokenCount(usage.outputTokens);
    const thought = normalizeTokenCount(usage.thoughtTokens);

    promptTokens += prompt;
    cachedContentTokens += cached;
    outputTokens += output;
    thoughtTokens += thought;
    if (cached > 0) {
      cacheHitCalls += 1;
    }
  }

  return buildTokenUsageSummary({
    promptTokens,
    cachedContentTokens,
    outputTokens,
    thoughtTokens,
    llmCalls: usages.length,
    cacheHitCalls,
  });
}

export function mergeTokenUsageSummaries(
  summaries: readonly TokenUsageSummary[],
): TokenUsageSummary {
  let promptTokens = 0;
  let cachedContentTokens = 0;
  let outputTokens = 0;
  let thoughtTokens = 0;
  let llmCalls = 0;
  let cacheHitCalls = 0;

  for (const summary of summaries) {
    promptTokens += normalizeTokenCount(summary.promptTokens);
    cachedContentTokens += normalizeTokenCount(summary.cachedContentTokens);
    outputTokens += normalizeTokenCount(summary.outputTokens);
    thoughtTokens += normalizeTokenCount(summary.thoughtTokens);
    llmCalls += normalizeTokenCount(summary.llmCalls);
    cacheHitCalls += normalizeTokenCount(summary.cacheHitCalls);
  }

  return buildTokenUsageSummary({
    promptTokens,
    cachedContentTokens,
    outputTokens,
    thoughtTokens,
    llmCalls,
    cacheHitCalls,
  });
}

export function createEmptyRunTokenUsage(): RunTokenUsage {
  return {
    ...createEmptyTokenUsageSummary(),
    solver: createEmptyTokenUsageSummary(),
    improver: createEmptyTokenUsageSummary(),
  };
}

export function combineRunTokenUsage(
  solver: TokenUsageSummary,
  improver: TokenUsageSummary,
): RunTokenUsage {
  const combined = mergeTokenUsageSummaries([solver, improver]);
  return {
    ...combined,
    solver,
    improver,
  };
}
