import type {
  CommitRunAck,
  CommitRunResultPayload,
  DeliverableStepName,
  HarnessWorkflowParams,
  HarnessWorkflowProgress,
  RunExecutionContext,
  RunInput,
  RunPhaseStep,
  RunStepName,
  RunStepPayload,
} from "../agent";
import { DEFAULT_ROLLOUT_MAX_DURATION_MS } from "../executor";
import type { RunDecision } from "../improver";

export type {
  CommitRunAck,
  CommitRunResultPayload,
  DeliverableStepName,
  HarnessWorkflowParams,
  HarnessWorkflowProgress,
  RunExecutionContext,
  RunInput,
  RunPhaseStep,
  RunStepName,
  RunStepPayload,
};

export const WORKFLOW_STEP_NAMES = Object.freeze({
  LOAD_CONTEXT: "step-0-load-context",
  BASE_ROLLOUT: "step-1-base-rollout",
  PROPOSE_INV: "step-2-propose-inv",
  PROPOSE_DOM: "step-2-propose-dom",
  PROBE_INV: "step-3-probe-inv",
  PROBE_DOM: "step-3-probe-dom",
  COMPOSE: "step-4-compose",
  FINAL_ROLLOUT: "step-5-final-rollout",
  REFLECT: "step-6-reflect",
  COMMIT: "step-6-commit",
} as const);

export type WorkflowStepName = (typeof WORKFLOW_STEP_NAMES)[keyof typeof WORKFLOW_STEP_NAMES];

export type ProposeBranch = "inv" | "dom";

export type WorkflowStepBackoff = "constant" | "linear" | "exponential";

export type WorkflowDurationUnit = "second" | "minute" | "hour" | "day" | "week" | "month" | "year";

export type WorkflowDurationString = `${number} ${WorkflowDurationUnit}${"s" | ""}`;

export interface WorkflowStepRetryPolicy {
  readonly limit: number;
  readonly delay: WorkflowDurationString | number;
  readonly backoff?: WorkflowStepBackoff;
}

export interface WorkflowStepPolicy {
  readonly retries?: WorkflowStepRetryPolicy;
  readonly timeout?: WorkflowDurationString | number;
}

// Sized above MAX_GENERATION_ATTEMPTS (2) * DEFAULT_GEMINI_CALL_TIMEOUT_MS (4m) = 8m
// with margin for DO RPC saveRunStep.
export const LLM_STEP_CONFIG = Object.freeze({
  retries: Object.freeze({
    limit: 2,
    delay: "5 seconds" as const,
    backoff: "exponential" as const,
  }),
  timeout: "10 minutes" as const,
} as const) satisfies WorkflowStepPolicy;

export const ROLLOUT_SOFT_MAX_DURATION_MS = DEFAULT_ROLLOUT_MAX_DURATION_MS;

// Rollout steps span multiple LLM turns (each bounded by DEFAULT_GEMINI_CALL_TIMEOUT_MS = 4m).
// Normal long rollouts stop gracefully at ROLLOUT_SOFT_MAX_DURATION_MS (12m) before the
// 18m workflow timeout (12m soft cap + 4m single-call ceiling + 2m saveRunStep margin),
// and limit: 0 structurally prevents full-rollout re-execution or delayed saveRunStep overwrites.
export const ROLLOUT_STEP_CONFIG = Object.freeze({
  retries: Object.freeze({
    limit: 0,
    delay: "5 seconds" as const,
    backoff: "constant" as const,
  }),
  timeout: "18 minutes" as const,
} as const) satisfies WorkflowStepPolicy;

export const DO_RPC_STEP_CONFIG = Object.freeze({
  retries: Object.freeze({
    limit: 3,
    delay: "2 seconds" as const,
    backoff: "constant" as const,
  }),
  timeout: "1 minute" as const,
} as const) satisfies WorkflowStepPolicy;

export const WORKFLOW_STATE_LIMITS = Object.freeze({
  MAX_INLINE_INPUT_FILES_BYTES: 64 * 1024,
  MAX_WORKFLOW_FINAL_SUMMARY_CHARS: 2_000,
  MAX_WORKFLOW_ARTIFACT_PREVIEW_CHARS: 2_000,
  MAX_WORKFLOW_ARTIFACTS_TOTAL_CHARS: 8_000,
  MAX_WORKFLOW_TRAJECTORY_CHARS: 16_000,
  MAX_ERROR_MESSAGE_CHARS: 2_000,
} as const);

export interface WorkflowRunContextState extends RunExecutionContext {
  readonly filesOmitted: boolean;
  readonly inputFileLengths: Readonly<Record<string, number>>;
}

export interface WorkflowOutcomeSummary {
  readonly runId: string;
  readonly decision: RunDecision;
  readonly finalHarnessVersion?: number;
}
