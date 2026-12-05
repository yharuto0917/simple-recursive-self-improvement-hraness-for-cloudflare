import type { CustomToolInvocationRecord, RolloutResult } from "../executor/types";
import type {
  HarnessChange,
  HarnessDiff,
  HarnessTree,
  RunConfig,
  RunConfigOverrides,
  RunConfigPatch,
} from "../harness";
import type {
  ComposeDecision,
  ComposeResult,
  LibraryAction,
  LibraryConfidence,
  LibraryEntry,
  LibraryEntryInput,
  ProposeResult,
  ReflectEvaluation,
  ReflectOutput,
  RunDecision,
} from "../improver";
import type { RunTokenUsage } from "../llm";

export type JsonPrimitive = string | number | boolean | null;
export type JsonValueLevel1 =
  | JsonPrimitive
  | readonly JsonPrimitive[]
  | { readonly [key: string]: JsonPrimitive | undefined };
export type JsonValueLevel2 =
  | JsonPrimitive
  | readonly JsonValueLevel1[]
  | { readonly [key: string]: JsonValueLevel1 | undefined };
export type JsonValueLevel3 =
  | JsonPrimitive
  | readonly JsonValueLevel2[]
  | { readonly [key: string]: JsonValueLevel2 | undefined };

export type RunStepPayload =
  | RolloutResult
  | ProposeResult
  | ComposeResult
  | ReflectEvaluation
  | JsonValueLevel3;

export interface RuntimeEnvVars {
  readonly SOLVER_MODEL?: unknown;
  readonly IMPROVER_MODEL?: unknown;
  readonly MAX_TOOL_TURNS?: unknown;
  readonly RUN_LEASE_TIMEOUT_SECONDS?: unknown;
}

export type RunStatus = "queued" | "running" | "completed" | "failed";

export type RunPhaseStep =
  | "base-rollout"
  | "propose"
  | "probe"
  | "compose"
  | "final-rollout"
  | "reflect";

export type RunStepName =
  | "base-rollout"
  | "propose-inv"
  | "propose-dom"
  | "probe-inv"
  | "probe-dom"
  | "compose"
  | "final-rollout"
  | "reflect";

export type DeliverableStepName = "base-rollout" | "final-rollout";

export interface HarnessWorkflowParams {
  readonly runId: string;
  readonly domain: string;
}

export interface HarnessWorkflowProgress {
  readonly step: RunPhaseStep;
}

export interface RunInput {
  readonly prompt: string;
  readonly files: Readonly<Record<string, string>>;
}

export interface RunExecutionContext {
  readonly runId: string;
  readonly domain: string;
  readonly taskId: string;
  readonly config: RunConfig;
  readonly input: RunInput;
  readonly baseHarnessVersion: number;
  readonly baseHarness: HarnessTree;
  readonly libraryEntries: readonly LibraryEntry[];
}

export interface CommitRunResultPayload {
  readonly decision: RunDecision;
  readonly composeDecision: ComposeDecision;
  readonly deliverableStepName: DeliverableStepName;
  readonly candidateHarness: HarnessTree | null;
  readonly diff: HarnessDiff | null;
  readonly reflection: ReflectOutput | null;
  readonly libraryAction: LibraryAction;
  readonly libraryEntry: LibraryEntryInput | null;
  readonly customToolInvocations?: readonly CustomToolInvocationRecord[];
}

export interface CommitRunAck {
  readonly committed: boolean;
  readonly alreadyCompleted: boolean;
  readonly finalHarnessVersion: number;
}

export interface EnqueueTaskInput {
  readonly taskId: string;
  readonly prompt: string;
  readonly files: Readonly<Record<string, string>>;
  readonly config?: RunConfigPatch;
}

export interface EnqueueTaskResponse {
  readonly runId: string;
  readonly domain: string;
  readonly taskId: string;
  readonly status: RunStatus;
  readonly queuePosition: number;
  readonly effectiveConfig: RunConfig;
  readonly createdAt: string;
}

export interface RunTimestamps {
  readonly createdAt: string;
  readonly startedAt: string | null;
  readonly completedAt: string | null;
}

export interface RunSummary {
  readonly runId: string;
  readonly taskId: string;
  readonly status: RunStatus;
  readonly currentStep: RunPhaseStep | null;
  readonly baseHarnessVersion: number | null;
  readonly finalHarnessVersion: number | null;
  readonly composeDecision: ComposeDecision | null;
  readonly decision: RunDecision | null;
  readonly adopted: boolean;
  readonly libraryAction: LibraryAction | null;
  readonly effectiveConfig: RunConfig;
  readonly tokenUsage: RunTokenUsage;
  readonly error: string | null;
  readonly timestamps: RunTimestamps;
}

export interface ListRunsOptions {
  readonly limit?: number;
}

export interface ListRunsResponse {
  readonly domain: string;
  readonly count: number;
  readonly runs: readonly RunSummary[];
}

export interface RunStepRecord {
  readonly stepName: RunStepName;
  readonly payload: RunStepPayload;
  readonly createdAt: string;
}

export interface GetRunOptions {
  readonly includeSteps?: boolean;
}

export interface RunDetailResponse extends RunSummary {
  readonly domain: string;
  readonly deliverable: RolloutResult | null;
  readonly reflection: ReflectOutput | null;
  readonly steps?: readonly RunStepRecord[];
}

export interface CurrentHarnessInfo {
  readonly version: number;
  readonly parentVersion: number | null;
  readonly sourceRunId: string | null;
  readonly harness: HarnessTree;
  readonly editsMd: string;
  readonly edits: readonly HarnessChange[];
  readonly createdAt: string;
}

export interface HarnessVersionSummary {
  readonly version: number;
  readonly parentVersion: number | null;
  readonly sourceRunId: string | null;
  readonly isActive: boolean;
  readonly editsMd: string;
  readonly edits: readonly HarnessChange[];
  readonly createdAt: string;
  readonly harness?: HarnessTree;
}

export interface GetHarnessOptions {
  readonly limit?: number;
  readonly includeHarness?: boolean;
}

export interface GetHarnessResponse {
  readonly domain: string;
  readonly current: CurrentHarnessInfo;
  readonly totalVersions: number;
  readonly versions: readonly HarnessVersionSummary[];
}

export interface GetLibraryOptions {
  readonly limit?: number;
}

export interface GetLibraryResponse {
  readonly domain: string;
  readonly count: number;
  readonly entries: readonly LibraryEntry[];
}

export interface DomainConfigResponse {
  readonly domain: string;
  readonly overrides: RunConfigOverrides;
  readonly defaults: RunConfig;
  readonly effective: RunConfig;
  readonly updatedAt: string | null;
}

export interface CustomToolCandidateStats {
  readonly totalCalls: number;
  readonly successCalls: number;
  readonly failureCalls: number;
  readonly avgDurationMs: number;
  readonly helpedRuns: number;
}

export interface CustomToolInvocationSample {
  readonly argsJson: string;
  readonly outputJson: string;
  readonly runId: string;
  readonly createdAt: string;
  readonly inputs?: Readonly<Record<string, string>>;
}

export interface CustomToolCandidate {
  readonly name: string;
  readonly description: string;
  readonly argsSchema: string;
  readonly code: string;
  readonly codeHash: string;
  readonly stats: CustomToolCandidateStats;
  readonly samples: readonly CustomToolInvocationSample[];
}

export interface GetToolCandidatesOptions {
  readonly minSuccesses?: number;
  readonly maxFailureRate?: number;
}

export interface GetToolCandidatesResponse {
  readonly domain: string;
  readonly candidates: readonly CustomToolCandidate[];
}

export interface MarkToolGraduatedInput {
  readonly toolName: string;
  readonly expectedCodeHash: string;
  readonly prUrl?: string;
  readonly removeFromCustomTools?: boolean;
}

export type MarkToolGraduatedFailureReason =
  | "tool_not_found"
  | "code_hash_mismatch"
  | "run_in_progress"
  | "already_graduated";

export type MarkToolGraduatedResult =
  | {
      readonly ok: true;
      readonly domain: string;
      readonly toolName: string;
      readonly previousVersion: number;
      readonly newVersion: number;
      readonly graduatedAt: string;
    }
  | {
      readonly ok: false;
      readonly reason: MarkToolGraduatedFailureReason;
      readonly message: string;
    };

export interface ReconcileActiveRunPayload {
  readonly runId?: string;
}

export const AGENT_CONSTANTS = Object.freeze({
  WORKFLOW_BINDING_NAME: "HARNESS_WORKFLOW",
  AGENT_BINDING_NAME: "DOMAIN_HARNESS_AGENT",
  DEFAULT_RUN_LEASE_TIMEOUT_SECONDS: 1200,
  MAX_DISPATCH_ATTEMPTS: 3,
  WATCHDOG_DELAY_SECONDS: 60,
  DISPATCH_RETRY_DELAY_SECONDS: 10,
  RECOVERY_DELAY_SECONDS: 5,
  DEFAULT_RUNS_LIMIT: 20,
  MIN_RUNS_LIMIT: 1,
  MAX_RUNS_LIMIT: 100,
  DEFAULT_HARNESS_LIMIT: 20,
  MIN_HARNESS_LIMIT: 1,
  MAX_HARNESS_LIMIT: 100,
  DEFAULT_LIBRARY_LIMIT: 50,
  MIN_LIBRARY_LIMIT: 1,
  MAX_LIBRARY_LIMIT: 200,
  EXECUTION_CONTEXT_LIBRARY_LIMIT: 10,
  DEFAULT_MIN_SUCCESSES: 3,
  MIN_SUCCESSES_MIN: 1,
  MIN_SUCCESSES_MAX: 100,
  DEFAULT_MAX_FAILURE_RATE: 0.2,
  MAX_INVOCATIONS_PER_TOOL_HASH: 50,
  MAX_CANDIDATE_SAMPLES: 5,
  MAX_CANDIDATE_SAMPLE_JSON_CHARS: 4_000,
  MAX_CANDIDATE_SAMPLE_INPUTS_CHARS: 32_000,
} as const);

export const RUN_STATUSES: readonly RunStatus[] = Object.freeze([
  "queued",
  "running",
  "completed",
  "failed",
] as const);

export const RUN_PHASE_STEPS: readonly RunPhaseStep[] = Object.freeze([
  "base-rollout",
  "propose",
  "probe",
  "compose",
  "final-rollout",
  "reflect",
] as const);

export const RUN_STEP_NAMES: readonly RunStepName[] = Object.freeze([
  "base-rollout",
  "propose-inv",
  "propose-dom",
  "probe-inv",
  "probe-dom",
  "compose",
  "final-rollout",
  "reflect",
] as const);

export const SOLVER_STEP_NAMES: readonly RunStepName[] = Object.freeze([
  "base-rollout",
  "probe-inv",
  "probe-dom",
  "final-rollout",
] as const);

export const IMPROVER_STEP_NAMES: readonly RunStepName[] = Object.freeze([
  "propose-inv",
  "propose-dom",
  "compose",
  "reflect",
] as const);

// Internal SQLite row & repository transition shapes

export interface CountRow {
  readonly count: number;
}

export interface ActiveRunSnapshotRow {
  readonly run_id: string;
  readonly workflow_id: string | null;
  readonly lease_expires_at: number | null;
}

export interface CommitRunRow {
  readonly status: string;
  readonly base_harness_version: number | null;
  readonly final_harness_version: number | null;
}

export interface RunContextRow {
  readonly run_id: string;
  readonly task_id: string;
  readonly status: string;
  readonly input_json: string;
  readonly solver_model: string;
  readonly improver_model: string;
  readonly max_tool_turns: number;
  readonly base_harness_version: number | null;
}

export interface DomainConfigRow {
  readonly id: number;
  readonly solver_model: string | null;
  readonly improver_model: string | null;
  readonly max_tool_turns: number | null;
  readonly updated_at: string;
}

export interface HarnessVersionRow {
  readonly version: number;
  readonly parent_version: number | null;
  readonly source_run_id: string | null;
  readonly is_active: number;
  readonly harness_json?: string;
  readonly edits_md: string;
  readonly edits_json: string;
  readonly created_at: string;
}

export interface LibraryEntryRow {
  readonly entry_id: string;
  readonly source_run_id: string;
  readonly harness_version_before: number;
  readonly harness_version_after: number | null;
  readonly cue: string;
  readonly lesson: string;
  readonly evidence: string;
  readonly confidence: LibraryConfidence;
  readonly created_at: string;
}

export interface RunSummaryRow {
  readonly run_id: string;
  readonly task_id: string;
  readonly status: string;
  readonly current_step: string | null;
  readonly base_harness_version: number | null;
  readonly final_harness_version: number | null;
  readonly compose_decision: string | null;
  readonly decision: string | null;
  readonly adopted: number;
  readonly library_action: string | null;
  readonly solver_model: string;
  readonly improver_model: string;
  readonly max_tool_turns: number;
  readonly token_usage_json: string | null;
  readonly error_message: string | null;
  readonly created_at: string;
  readonly started_at: string | null;
  readonly completed_at: string | null;
}

export interface RunDetailRow extends RunSummaryRow {
  readonly deliverable_json: string | null;
  readonly reflection_json: string | null;
}

export interface RunStepRow {
  readonly step_name: string;
  readonly payload_json: string;
  readonly created_at: string;
}

export interface CustomToolInvocationAggRow {
  readonly total_calls: number;
  readonly success_calls: number;
  readonly failure_calls: number;
  readonly avg_duration_ms: number | null;
}

export interface CustomToolStatsRow {
  readonly total_calls: number;
  readonly success_calls: number;
  readonly failure_calls: number;
  readonly total_duration_ms: number;
}

export interface CustomToolInvocationSampleRow {
  readonly run_id: string;
  readonly args_json: string;
  readonly output_json: string | null;
  readonly created_at: string;
}

export interface CompletedRunReflectionRow {
  readonly seq: number;
  readonly run_id: string;
  readonly reflection_json: string | null;
  readonly created_at: string;
}

export interface InsertedQueuedRun {
  readonly seq: number;
  readonly effectiveConfig: RunConfig;
}

export interface RunQueueState {
  readonly status: RunStatus;
  readonly queuePosition: number;
}

export interface ClaimedRun {
  readonly runId: string;
  readonly taskId: string;
  readonly dispatchAttempts: number;
}

export interface DispatchFailureOutcome {
  readonly shouldRetry: boolean;
  readonly transitionedToFailed: boolean;
}

export type ReconcileSnapshot =
  | { readonly kind: "noop" }
  | { readonly kind: "pump_queued" }
  | { readonly kind: "active"; readonly run: ActiveRunSnapshotRow };
