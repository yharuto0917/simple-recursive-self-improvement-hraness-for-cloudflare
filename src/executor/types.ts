import type { Content, FunctionDeclaration } from "@google/genai";
import type { HarnessTree, ToolName } from "../harness";
import type { LlmClient, TokenUsage, TokenUsageSummary } from "../llm";
import type { CustomToolSandboxRunner } from "../sandbox/types";
import type { StaticCustomTool } from "../tools/types";

export type RolloutStatus =
  | "submitted"
  | "max_turns_exceeded"
  | "stopped_without_submit"
  | "hook_block_limit_exceeded";

export interface RolloutMetrics {
  readonly turns: number;
  readonly toolCalls: number;
  readonly toolErrors: number;
  readonly hookBlocks: number;
  readonly loadedSkills: readonly string[];
  readonly compactionCount: number;
  readonly tokenUsage: TokenUsageSummary;
}

export interface RolloutArtifactMetadata {
  readonly chars: number;
  readonly sha256: string;
}

export interface CustomToolInvocationRecord {
  readonly toolName: string;
  readonly codeHash: string;
  readonly argsJson: string;
  readonly ok: boolean;
  readonly outputJson?: string;
  readonly error?: string;
  readonly durationMs: number;
}

export interface RolloutResult {
  readonly status: RolloutStatus;
  readonly submitted: boolean;
  readonly finalSummary: string | null;
  readonly artifacts: Readonly<Record<string, string>>;
  readonly artifactMetadata?: Readonly<Record<string, RolloutArtifactMetadata>>;
  readonly customToolInvocations?: readonly CustomToolInvocationRecord[];
  readonly trajectory: string;
  readonly metrics: RolloutMetrics;
}

export const DEFAULT_ROLLOUT_MAX_DURATION_MS = 12 * 60 * 1000;

export const DEFAULT_MAX_INLINE_INPUT_TOTAL_CHARS = 200_000;
export const DEFAULT_MAX_INLINE_INPUT_FILE_CHARS = 128_000;
export const DEFAULT_SEPARATE_TURN_FILE_MIN_CHARS = 8_000;
export const DEFAULT_MAX_SEPARATE_TURN_FILES = 3;

export interface InlineInputOptions {
  readonly maxTotalChars?: number;
  readonly maxFileChars?: number;
  readonly separateTurnMinChars?: number;
  readonly maxSeparateTurnFiles?: number;
}

export interface RunRolloutParams {
  readonly llm: LlmClient;
  readonly harness: HarnessTree;
  readonly task: string;
  readonly inputs?: Readonly<Record<string, string>>;
  readonly model: string;
  readonly compactionModel?: string;
  readonly maxToolTurns?: number;
  readonly maxDurationMs?: number;
  readonly now?: () => number;
  readonly temperature?: number;
  readonly inlineInputOptions?: InlineInputOptions;
  readonly systemInstructionOverride?: string;
  readonly toolsOverride?: readonly FunctionDeclaration[];
  readonly sandboxRunner?: CustomToolSandboxRunner;
  readonly staticTools?: Readonly<Record<string, StaticCustomTool>>;
}

export const SHORT_TERM_MEMORY_LIMITS = Object.freeze({
  COMPACTION_TRIGGER_CHARS: 360_000,
  PRESERVE_HEAD_CONTENTS: 3,
  PRESERVE_TAIL_TURNS: 2,
  COMPACTED_TOOL_OUTPUT_PREVIEW_CHARS: 1_200,
  COMPACTION_MIN_SAVINGS_CHARS: 30_000,
  MAX_COMPACTIONS_PER_ROLLOUT: 2,
} as const);

export const EXECUTOR_LIMITS = Object.freeze({
  MAX_READ_INPUT_CHARS: 20_000,
  MAX_ARTIFACTS: 20,
  MAX_SINGLE_ARTIFACT_CHARS: 100_000,
  MAX_TOTAL_ARTIFACT_CHARS: 200_000,
  MAX_FINISH_HOOK_BLOCKS: 3,
  MAX_FINISH_NUDGES: 2,
  AFTER_TOOL_ERROR_SAMPLE_CHARS: 2_000,
  MAX_TRAJECTORY_CHARS: 16_000,
  TRAJECTORY_HEAD_CHARS: 3_000,
  TRAJECTORY_TAIL_CHARS: 11_000,
  TRAJECTORY_MIDDLE_ALERT_BUDGET_CHARS: 2_000,
  EVENT_MAX_ASSISTANT_CHARS: 1_500,
  EVENT_MAX_ACTION_CHARS: 800,
  EVENT_WRITE_ARTIFACT_PREVIEW_CHARS: 400,
  EVENT_MAX_OBSERVATION_CHARS: 1_500,
  EVENT_OBSERVATION_HEAD_CHARS: 1_200,
  EVENT_OBSERVATION_TAIL_CHARS: 200,
  EVENT_MAX_ERROR_CHARS: 1_000,
  MAX_CUSTOM_TOOL_INVOCATIONS_PER_ROLLOUT: 20,
  MAX_CUSTOM_TOOL_SAMPLE_CHARS: 4_000,
  MAX_CUSTOM_TOOL_OUTPUT_CHARS: 20_000,
} as const);

export type CompactionPhase = "none" | "phase_a" | "phase_b";

export type CompactionSummarySource = "none" | "deterministic" | "llm";

export interface CompactionLimits {
  readonly compactionTriggerChars?: number;
  readonly preserveHeadContents?: number;
  readonly preserveTailTurns?: number;
  readonly compactedToolOutputPreviewChars?: number;
  readonly compactionMinSavingsChars?: number;
  readonly maxCompactionsPerRollout?: number;
}

export interface CompactShortTermMemoryResult {
  readonly contents: readonly Content[];
  readonly compacted: boolean;
  readonly phase: CompactionPhase;
  readonly charsBefore: number;
  readonly charsAfter: number;
  readonly savedChars: number;
  readonly compactionCount: number;
}

export interface CompactShortTermMemoryWithLlmParams {
  readonly contents: readonly Content[];
  readonly compactionCount: number;
  readonly llm: LlmClient;
  readonly model: string;
  readonly limits?: CompactionLimits;
}

export interface CompactShortTermMemoryWithLlmResult extends CompactShortTermMemoryResult {
  readonly llmUsage?: TokenUsage;
  readonly summarySource: CompactionSummarySource;
}

export interface InputEntry {
  readonly name: string;
  readonly content: string;
}

export type TrajectoryEventKind =
  | "assistant"
  | "action"
  | "observation"
  | "observation_error"
  | "hook_block";

export interface TrajectoryEvent {
  readonly kind: TrajectoryEventKind;
  readonly text: string;
}

export type ToolExecutionOutcome =
  | {
      readonly ok: true;
      readonly output: Record<string, unknown>;
      readonly toolName: ToolName;
    }
  | {
      readonly ok: false;
      readonly error: string;
    };
