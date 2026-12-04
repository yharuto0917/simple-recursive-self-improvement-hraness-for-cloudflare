import type { RolloutResult } from "../executor";
import { diffHarnesses, type HarnessTree } from "../harness";
import type { ComposeResult, ReflectEvaluation, RunDecision } from "../improver";
import { createEmptyTokenUsageSummary, LlmApiError } from "../llm";
import { buildSharedRunContextPrefix } from "../prompts";
import {
  type CommitRunResultPayload,
  type RunExecutionContext,
  WORKFLOW_STATE_LIMITS,
  type WorkflowRunContextState,
} from "./types";

const TEXT_ENCODER = new TextEncoder();
const TRUNCATION_SUFFIX = "...[truncated]";
const TRAJECTORY_TRUNCATION_MARKER = "\n...[trajectory truncated]...\n";
const DEFAULT_WORKFLOW_ERROR_MESSAGE = "Workflow failed with an unknown error";
const SKIPPED_COMPOSE_REASONING =
  "Skipped compose LLM call because neither INV nor DOM proposed any harness changes.";

function compareStrings(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function getOwnValue<T>(record: Readonly<Record<string, T>>, key: string): T | undefined {
  return Object.hasOwn(record, key) ? record[key] : undefined;
}

function setOwnProperty<T>(record: Record<string, T>, key: string, value: T): void {
  Object.defineProperty(record, key, {
    value,
    enumerable: true,
    writable: true,
    configurable: true,
  });
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return false;
  }
  const proto: unknown = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function truncateHead(text: string, maxChars: number): string {
  if (maxChars <= 0) {
    return "";
  }
  if (text.length <= maxChars) {
    return text;
  }
  if (maxChars <= TRUNCATION_SUFFIX.length) {
    return text.slice(0, maxChars);
  }
  return `${text.slice(0, maxChars - TRUNCATION_SUFFIX.length)}${TRUNCATION_SUFFIX}`;
}

function truncateTrajectory(trajectory: string, maxChars: number): string {
  if (trajectory.length <= maxChars) {
    return trajectory;
  }
  if (maxChars <= TRAJECTORY_TRUNCATION_MARKER.length + 2) {
    return truncateHead(trajectory, maxChars);
  }
  const headChars = Math.min(
    3_000,
    Math.floor((maxChars - TRAJECTORY_TRUNCATION_MARKER.length) * 0.25),
  );
  const tailChars = maxChars - TRAJECTORY_TRUNCATION_MARKER.length - headChars;
  return `${trajectory.slice(0, headChars)}${TRAJECTORY_TRUNCATION_MARKER}${trajectory.slice(-tailChars)}`;
}

function reconstructMetadataInputs(
  inputFileLengths: Readonly<Record<string, number>>,
): Record<string, string> {
  const reconstructed: Record<string, string> = {};
  const filenames = Object.keys(inputFileLengths).sort(compareStrings);
  for (const name of filenames) {
    const rawLength = getOwnValue(inputFileLengths, name);
    if (rawLength === undefined) {
      continue;
    }
    const safeLength =
      typeof rawLength === "number" && Number.isFinite(rawLength) && rawLength > 0
        ? Math.floor(rawLength)
        : 0;
    setOwnProperty(reconstructed, name, " ".repeat(safeLength));
  }
  return reconstructed;
}

export function projectContextForWorkflowState(ctx: RunExecutionContext): WorkflowRunContextState {
  const sortedFileNames = Object.keys(ctx.input.files).sort(compareStrings);
  const inputFileLengths: Record<string, number> = {};
  let totalFileBytes = 0;

  for (const name of sortedFileNames) {
    const content = getOwnValue(ctx.input.files, name);
    if (content === undefined) {
      continue;
    }
    setOwnProperty(inputFileLengths, name, content.length);
    totalFileBytes += TEXT_ENCODER.encode(content).byteLength;
  }

  const filesOmitted = totalFileBytes > WORKFLOW_STATE_LIMITS.MAX_INLINE_INPUT_FILES_BYTES;
  const projectedFiles: Record<string, string> = {};

  if (!filesOmitted) {
    for (const name of sortedFileNames) {
      const content = getOwnValue(ctx.input.files, name);
      if (content !== undefined) {
        setOwnProperty(projectedFiles, name, content);
      }
    }
  }

  return {
    runId: ctx.runId,
    domain: ctx.domain,
    taskId: ctx.taskId,
    config: {
      solverModel: ctx.config.solverModel,
      improverModel: ctx.config.improverModel,
      maxToolTurns: ctx.config.maxToolTurns,
    },
    input: {
      prompt: ctx.input.prompt,
      files: projectedFiles,
    },
    baseHarnessVersion: ctx.baseHarnessVersion,
    baseHarness: ctx.baseHarness,
    libraryEntries: [...ctx.libraryEntries],
    filesOmitted,
    inputFileLengths,
  };
}

export function projectRolloutForWorkflowState(rollout: RolloutResult): RolloutResult {
  const finalSummary =
    rollout.finalSummary !== null
      ? truncateHead(rollout.finalSummary, WORKFLOW_STATE_LIMITS.MAX_WORKFLOW_FINAL_SUMMARY_CHARS)
      : null;

  const sortedArtifactNames = Object.keys(rollout.artifacts).sort(compareStrings);
  const projectedArtifacts: Record<string, string> = {};
  let remainingTotalChars = WORKFLOW_STATE_LIMITS.MAX_WORKFLOW_ARTIFACTS_TOTAL_CHARS;

  for (const name of sortedArtifactNames) {
    const content = getOwnValue(rollout.artifacts, name);
    if (content === undefined) {
      continue;
    }

    if (remainingTotalChars <= 0) {
      // Preserve every artifact key even after the preview byte/char budget is exhausted.
      setOwnProperty(projectedArtifacts, name, "");
      continue;
    }

    const previewBudget = Math.min(
      WORKFLOW_STATE_LIMITS.MAX_WORKFLOW_ARTIFACT_PREVIEW_CHARS,
      remainingTotalChars,
    );
    const preview = truncateHead(content, previewBudget);
    setOwnProperty(projectedArtifacts, name, preview);
    remainingTotalChars -= preview.length;
  }

  return {
    status: rollout.status,
    submitted: rollout.submitted,
    finalSummary,
    artifacts: projectedArtifacts,
    trajectory: truncateTrajectory(
      rollout.trajectory,
      WORKFLOW_STATE_LIMITS.MAX_WORKFLOW_TRAJECTORY_CHARS,
    ),
    metrics: {
      turns: rollout.metrics.turns,
      toolCalls: rollout.metrics.toolCalls,
      toolErrors: rollout.metrics.toolErrors,
      hookBlocks: rollout.metrics.hookBlocks,
      loadedSkills: [...rollout.metrics.loadedSkills],
      compactionCount: rollout.metrics.compactionCount,
      tokenUsage: { ...rollout.metrics.tokenUsage },
    },
  };
}

export function buildRunSharedPrefix(
  ctxState: WorkflowRunContextState,
  baseRollout: RolloutResult,
): string {
  const inputs = ctxState.filesOmitted
    ? reconstructMetadataInputs(ctxState.inputFileLengths)
    : ctxState.input.files;

  return buildSharedRunContextPrefix({
    baseHarnessVersion: ctxState.baseHarnessVersion,
    baseHarness: ctxState.baseHarness,
    task: ctxState.input.prompt,
    inputs,
    library: ctxState.libraryEntries,
    baseRollout,
  });
}

export function createSkippedComposeResult(baseHarness: HarnessTree): ComposeResult {
  return {
    decision: "KEEP_BASE",
    reasoning: SKIPPED_COMPOSE_REASONING,
    candidateHarness: baseHarness,
    diff: diffHarnesses(baseHarness, baseHarness),
    skippedLlm: true,
    attempts: 0,
    fallbackUsed: false,
    validationIssues: [],
    tokenUsage: createEmptyTokenUsageSummary(),
  };
}

export function shouldSkipFinalAndReflect(composeResult: ComposeResult): boolean {
  return composeResult.decision === "KEEP_BASE" || !composeResult.diff.hasChanges;
}

export function buildKeepBaseCommitPayload(composeResult: ComposeResult): CommitRunResultPayload {
  return {
    decision: "keep_base",
    composeDecision: composeResult.decision,
    deliverableStepName: "base-rollout",
    candidateHarness: null,
    diff: null,
    reflection: null,
    libraryAction: "NO_ENTRY",
    libraryEntry: null,
  };
}

export function buildPostReflectCommitPayload(
  composeResult: ComposeResult,
  reflectEval: ReflectEvaluation,
): CommitRunResultPayload {
  const isAdopted =
    reflectEval.adopted && reflectEval.decision === "adopt" && composeResult.diff.hasChanges;
  const decision: RunDecision = isAdopted ? "adopt" : "rollback";
  const shouldCommitLibrary =
    reflectEval.effectiveLibraryAction === "COMMIT" && reflectEval.effectiveLibraryEntry !== null;

  return {
    decision,
    composeDecision: composeResult.decision,
    deliverableStepName: isAdopted ? "final-rollout" : "base-rollout",
    candidateHarness: isAdopted ? composeResult.candidateHarness : null,
    diff: isAdopted ? composeResult.diff : null,
    reflection: reflectEval.reflection,
    libraryAction: shouldCommitLibrary ? "COMMIT" : "NO_ENTRY",
    libraryEntry: shouldCommitLibrary ? reflectEval.effectiveLibraryEntry : null,
  };
}

export function isNonRetryableLlmError(err: unknown): boolean {
  return err instanceof LlmApiError && !err.retryable;
}

export function formatWorkflowErrorMessage(err: unknown): string {
  let rawMessage: string | null = null;

  if (err instanceof Error) {
    const trimmed = err.message.trim();
    if (trimmed.length > 0) {
      rawMessage = trimmed;
    } else if (err.name.trim().length > 0) {
      rawMessage = err.name.trim();
    }
  } else if (typeof err === "string") {
    const trimmed = err.trim();
    if (trimmed.length > 0) {
      rawMessage = trimmed;
    }
  } else if (isPlainRecord(err) && typeof err.message === "string") {
    const trimmed = err.message.trim();
    if (trimmed.length > 0) {
      rawMessage = trimmed;
    }
  } else if (typeof err === "number" || typeof err === "boolean" || typeof err === "bigint") {
    rawMessage = String(err);
  } else if (err !== null && err !== undefined) {
    try {
      const serialized = JSON.stringify(err);
      if (serialized !== undefined && serialized !== "{}" && serialized !== "[]") {
        rawMessage = serialized;
      }
    } catch {
      rawMessage = null;
    }
  }

  return truncateHead(
    rawMessage ?? DEFAULT_WORKFLOW_ERROR_MESSAGE,
    WORKFLOW_STATE_LIMITS.MAX_ERROR_MESSAGE_CHARS,
  );
}
