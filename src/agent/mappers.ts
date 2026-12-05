import type { CustomToolInvocationRecord, RolloutResult } from "../executor/types";
import {
  type AfterToolHook,
  type BeforeFinishHook,
  type DeclarativeHook,
  type HarnessChange,
  type HarnessChangeKind,
  type HarnessCustomTool,
  type HarnessSkill,
  type HarnessTree,
  isToolName,
  type ToolName,
} from "../harness";
import type {
  ComposeDecision,
  LibraryAction,
  LibraryConfidence,
  LibraryEntry,
  ReflectOutput,
  RunDecision,
} from "../improver";
import type { RunTokenUsage } from "../llm";
import {
  type CommitRunResultPayload,
  type DeliverableStepName,
  type LibraryEntryRow,
  RUN_PHASE_STEPS,
  RUN_STATUSES,
  RUN_STEP_NAMES,
  type RunInput,
  type RunPhaseStep,
  type RunStatus,
  type RunStepName,
  type RunStepPayload,
  type RunSummary,
  type RunSummaryRow,
} from "./types";

const RUN_STATUS_SET: ReadonlySet<string> = new Set(RUN_STATUSES);
const RUN_PHASE_STEP_SET: ReadonlySet<string> = new Set(RUN_PHASE_STEPS);
const RUN_STEP_NAME_SET: ReadonlySet<string> = new Set(RUN_STEP_NAMES);
const DELIVERABLE_STEP_NAME_SET: ReadonlySet<string> = new Set<string>([
  "base-rollout",
  "final-rollout",
]);
const COMPOSE_DECISION_SET: ReadonlySet<string> = new Set<string>([
  "KEEP_BASE",
  "ADOPT_INV",
  "ADOPT_DOM",
  "SYNTHESIZE",
]);
const RUN_DECISION_SET: ReadonlySet<string> = new Set<string>(["adopt", "keep_base", "rollback"]);
const LIBRARY_ACTION_SET: ReadonlySet<string> = new Set<string>(["COMMIT", "NO_ENTRY"]);
const LIBRARY_CONFIDENCE_SET: ReadonlySet<string> = new Set<string>(["high", "medium", "low"]);
const HARNESS_CHANGE_KIND_SET: ReadonlySet<string> = new Set<string>([
  "added",
  "modified",
  "removed",
]);

export function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return false;
  }
  const proto: unknown = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

export function formatErrorMessage(error: unknown, fallback: string): string {
  if (error instanceof Error) {
    const trimmed = error.message.trim();
    return trimmed.length > 0 ? trimmed : fallback;
  }
  if (typeof error === "string") {
    const trimmed = error.trim();
    return trimmed.length > 0 ? trimmed : fallback;
  }
  return fallback;
}

export function validateLimit(
  raw: number | undefined,
  defaultValue: number,
  min: number,
  max: number,
  label: string,
): number {
  if (raw === undefined) {
    return defaultValue;
  }
  if (typeof raw !== "number" || !Number.isInteger(raw) || raw < min || raw > max) {
    throw new Error(`${label} must be an integer between ${min} and ${max}.`);
  }
  return raw;
}

export function validateMaxFailureRate(
  raw: number | undefined,
  defaultValue: number,
  label: string,
): number {
  if (raw === undefined) {
    return defaultValue;
  }
  if (typeof raw !== "number" || !Number.isFinite(raw) || raw < 0 || raw > 1) {
    throw new Error(`${label} must be a finite number between 0 and 1.`);
  }
  return raw;
}

function setOwnProperty<T>(record: Record<string, T>, key: string, value: T): void {
  Object.defineProperty(record, key, {
    value,
    enumerable: true,
    writable: true,
    configurable: true,
  });
}

export function copyStringRecord(
  raw: Readonly<Record<string, string>>,
  label: string,
): Record<string, string> {
  if (!isPlainRecord(raw)) {
    throw new Error(`${label} must be a plain object mapping filenames to string contents.`);
  }
  const result: Record<string, string> = {};
  for (const key of Object.keys(raw)) {
    const value: unknown = Object.hasOwn(raw, key) ? raw[key] : undefined;
    if (typeof value !== "string") {
      throw new Error(`${label}["${key}"] must be a string.`);
    }
    setOwnProperty(result, key, value);
  }
  return result;
}

export function extractScheduledRunId(payload: unknown): string | undefined {
  if (!isPlainRecord(payload)) {
    return undefined;
  }
  return typeof payload.runId === "string" && payload.runId.length > 0 ? payload.runId : undefined;
}

export function isRunStatus(value: unknown): value is RunStatus {
  return typeof value === "string" && RUN_STATUS_SET.has(value);
}

export function parseRunStatus(value: string, runId: string): RunStatus {
  if (!isRunStatus(value)) {
    throw new Error(`Invalid run status "${value}" stored for run "${runId}".`);
  }
  return value;
}

export function isRunPhaseStep(value: unknown): value is RunPhaseStep {
  return typeof value === "string" && RUN_PHASE_STEP_SET.has(value);
}

export function parseNullableRunPhaseStep(
  value: string | null,
  runId: string,
): RunPhaseStep | null {
  if (value === null) {
    return null;
  }
  if (!isRunPhaseStep(value)) {
    throw new Error(`Invalid current_step "${value}" stored for run "${runId}".`);
  }
  return value;
}

export function isRunStepName(value: unknown): value is RunStepName {
  return typeof value === "string" && RUN_STEP_NAME_SET.has(value);
}

export function parseRunStepName(value: string, context: string): RunStepName {
  if (!isRunStepName(value)) {
    throw new Error(`Invalid step name "${value}" in ${context}.`);
  }
  return value;
}

export function isDeliverableStepName(value: unknown): value is DeliverableStepName {
  return typeof value === "string" && DELIVERABLE_STEP_NAME_SET.has(value);
}

export function isComposeDecision(value: unknown): value is ComposeDecision {
  return typeof value === "string" && COMPOSE_DECISION_SET.has(value);
}

export function parseNullableComposeDecision(
  value: string | null,
  runId: string,
): ComposeDecision | null {
  if (value === null) {
    return null;
  }
  if (!isComposeDecision(value)) {
    throw new Error(`Invalid compose_decision "${value}" stored for run "${runId}".`);
  }
  return value;
}

export function isRunDecision(value: unknown): value is RunDecision {
  return typeof value === "string" && RUN_DECISION_SET.has(value);
}

export function parseNullableRunDecision(value: string | null, runId: string): RunDecision | null {
  if (value === null) {
    return null;
  }
  if (!isRunDecision(value)) {
    throw new Error(`Invalid decision "${value}" stored for run "${runId}".`);
  }
  return value;
}

export function isLibraryAction(value: unknown): value is LibraryAction {
  return typeof value === "string" && LIBRARY_ACTION_SET.has(value);
}

export function parseNullableLibraryAction(
  value: string | null,
  runId: string,
): LibraryAction | null {
  if (value === null) {
    return null;
  }
  if (!isLibraryAction(value)) {
    throw new Error(`Invalid library_action "${value}" stored for run "${runId}".`);
  }
  return value;
}

export function isLibraryConfidence(value: unknown): value is LibraryConfidence {
  return typeof value === "string" && LIBRARY_CONFIDENCE_SET.has(value);
}

export function parseLibraryConfidence(value: string, entryId: string): LibraryConfidence {
  if (!isLibraryConfidence(value)) {
    throw new Error(`Invalid library confidence "${value}" stored for entry "${entryId}".`);
  }
  return value;
}

export function validateCommitPayload(runId: string, payload: CommitRunResultPayload): void {
  if (!isRunDecision(payload.decision)) {
    throw new Error(`Invalid commit decision "${String(payload.decision)}" for run "${runId}".`);
  }
  if (!isComposeDecision(payload.composeDecision)) {
    throw new Error(
      `Invalid composeDecision "${String(payload.composeDecision)}" for run "${runId}".`,
    );
  }
  if (!isDeliverableStepName(payload.deliverableStepName)) {
    throw new Error(
      `Invalid deliverableStepName "${String(payload.deliverableStepName)}" for run "${runId}".`,
    );
  }
  if (!isLibraryAction(payload.libraryAction)) {
    throw new Error(`Invalid libraryAction "${String(payload.libraryAction)}" for run "${runId}".`);
  }
  if (
    payload.decision === "adopt" &&
    (payload.candidateHarness === null || payload.diff === null)
  ) {
    throw new Error(
      `Cannot adopt harness for run "${runId}": candidateHarness and diff must both be non-null.`,
    );
  }
  if (payload.libraryAction === "COMMIT" && payload.libraryEntry !== null) {
    const entry = payload.libraryEntry;
    if (
      typeof entry.cue !== "string" ||
      typeof entry.lesson !== "string" ||
      typeof entry.evidence !== "string" ||
      !isLibraryConfidence(entry.confidence)
    ) {
      throw new Error(`Invalid libraryEntry payload for run "${runId}".`);
    }
  }
  if (payload.customToolInvocations !== undefined) {
    if (!Array.isArray(payload.customToolInvocations)) {
      throw new Error(`Invalid customToolInvocations payload for run "${runId}": expected array.`);
    }
    for (let idx = 0; idx < payload.customToolInvocations.length; idx += 1) {
      parseCustomToolInvocationRecord(
        payload.customToolInvocations[idx],
        `commitRunResult[${runId}].customToolInvocations[${idx}]`,
      );
    }
  }
}

export function parseCustomToolInvocationRecord(
  raw: unknown,
  label: string,
): CustomToolInvocationRecord {
  if (
    !isPlainRecord(raw) ||
    typeof raw.toolName !== "string" ||
    raw.toolName.length === 0 ||
    typeof raw.codeHash !== "string" ||
    raw.codeHash.length === 0 ||
    typeof raw.argsJson !== "string" ||
    typeof raw.ok !== "boolean" ||
    typeof raw.durationMs !== "number" ||
    !Number.isFinite(raw.durationMs) ||
    raw.durationMs < 0
  ) {
    throw new Error(`Invalid custom tool invocation record in ${label}.`);
  }
  if (raw.outputJson !== undefined && typeof raw.outputJson !== "string") {
    throw new Error(`Invalid outputJson in ${label}: expected string.`);
  }
  if (raw.error !== undefined && typeof raw.error !== "string") {
    throw new Error(`Invalid error in ${label}: expected string.`);
  }
  return {
    toolName: raw.toolName,
    codeHash: raw.codeHash,
    argsJson: raw.argsJson,
    ok: raw.ok,
    ...(raw.outputJson !== undefined ? { outputJson: raw.outputJson } : {}),
    ...(raw.error !== undefined ? { error: raw.error } : {}),
    durationMs: raw.durationMs,
  };
}

export function extractCustomToolInvocationsFromDeliverableStep(
  payloadJson: string,
  runId: string,
): readonly CustomToolInvocationRecord[] {
  const label = `run_steps[${runId}].customToolInvocations`;
  const parsed = parseJsonRaw(payloadJson, label);
  if (!isPlainRecord(parsed) || parsed.customToolInvocations === undefined) {
    return [];
  }
  if (!Array.isArray(parsed.customToolInvocations)) {
    throw new Error(`Corrupted ${label}: expected array.`);
  }
  return parsed.customToolInvocations.map((item, idx) =>
    parseCustomToolInvocationRecord(item, `${label}[${idx}]`),
  );
}

function parseJsonRaw(raw: string, label: string): unknown {
  try {
    return JSON.parse(raw) as unknown;
  } catch (error: unknown) {
    throw new Error(
      `Failed to parse JSON for ${label}: ${formatErrorMessage(error, "invalid JSON")}`,
    );
  }
}

function validateJsonSafe(value: unknown, label: string): void {
  if (
    value === null ||
    typeof value === "string" ||
    typeof value === "boolean" ||
    (typeof value === "number" && Number.isFinite(value))
  ) {
    return;
  }
  if (Array.isArray(value)) {
    for (const item of value) {
      validateJsonSafe(item, label);
    }
    return;
  }
  if (isPlainRecord(value)) {
    for (const key of Object.keys(value)) {
      const entryValue = Object.hasOwn(value, key) ? value[key] : undefined;
      if (entryValue !== undefined) {
        validateJsonSafe(entryValue, label);
      }
    }
    return;
  }
  throw new Error(`Non-JSON value encountered in ${label}.`);
}

export function parseRunStepPayload(raw: string, label: string): RunStepPayload {
  const parsed = parseJsonRaw(raw, label);
  validateJsonSafe(parsed, label);
  return parsed as RunStepPayload;
}

function parseStoredObject<T extends object>(raw: string, label: string): T {
  const parsed = parseJsonRaw(raw, label);
  if (!isPlainRecord(parsed)) {
    throw new Error(`Stored JSON for ${label} must be a plain object.`);
  }
  return parsed as T;
}

export function parseRunInput(raw: string, runId: string): RunInput {
  const parsed = parseJsonRaw(raw, `runs.input_json[${runId}]`);
  if (!isPlainRecord(parsed) || typeof parsed.prompt !== "string") {
    throw new Error(`Corrupted runs.input_json for run "${runId}": missing prompt.`);
  }
  const rawFiles = parsed.files;
  if (!isPlainRecord(rawFiles)) {
    throw new Error(`Corrupted runs.input_json for run "${runId}": missing files object.`);
  }
  const files: Record<string, string> = {};
  for (const key of Object.keys(rawFiles)) {
    const content = Object.hasOwn(rawFiles, key) ? rawFiles[key] : undefined;
    if (typeof content !== "string") {
      throw new Error(`Corrupted runs.input_json for run "${runId}": file "${key}" is not string.`);
    }
    setOwnProperty(files, key, content);
  }
  return {
    prompt: parsed.prompt,
    files,
  };
}

function parseDeclarativeHook(raw: unknown, label: string): DeclarativeHook {
  if (!isPlainRecord(raw) || typeof raw.id !== "string") {
    throw new Error(`Corrupted hook entry in ${label}: missing string id.`);
  }

  if (raw.event === "beforeFinish") {
    if (typeof raw.blockReason !== "string") {
      throw new Error(`Corrupted beforeFinish hook "${raw.id}" in ${label}: missing blockReason.`);
    }
    let requireToolCalled: ToolName[] | undefined;
    if (raw.requireToolCalled !== undefined) {
      if (!Array.isArray(raw.requireToolCalled) || !raw.requireToolCalled.every(isToolName)) {
        throw new Error(
          `Corrupted beforeFinish hook "${raw.id}" in ${label}: invalid requireToolCalled.`,
        );
      }
      requireToolCalled = [...raw.requireToolCalled];
    }

    let requireArtifactNames: string[] | undefined;
    if (raw.requireArtifactNames !== undefined) {
      if (
        !Array.isArray(raw.requireArtifactNames) ||
        !raw.requireArtifactNames.every((item): item is string => typeof item === "string")
      ) {
        throw new Error(
          `Corrupted beforeFinish hook "${raw.id}" in ${label}: invalid requireArtifactNames.`,
        );
      }
      requireArtifactNames = [...raw.requireArtifactNames];
    }

    let requireJsonKeys:
      | { readonly artifact: string; readonly keys: readonly string[] }
      | undefined;
    if (raw.requireJsonKeys !== undefined) {
      if (
        !isPlainRecord(raw.requireJsonKeys) ||
        typeof raw.requireJsonKeys.artifact !== "string" ||
        !Array.isArray(raw.requireJsonKeys.keys) ||
        !raw.requireJsonKeys.keys.every((item): item is string => typeof item === "string")
      ) {
        throw new Error(
          `Corrupted beforeFinish hook "${raw.id}" in ${label}: invalid requireJsonKeys.`,
        );
      }
      requireJsonKeys = {
        artifact: raw.requireJsonKeys.artifact,
        keys: [...raw.requireJsonKeys.keys],
      };
    }

    const hook: BeforeFinishHook = {
      id: raw.id,
      event: "beforeFinish",
      ...(requireToolCalled !== undefined ? { requireToolCalled } : {}),
      ...(requireArtifactNames !== undefined ? { requireArtifactNames } : {}),
      ...(requireJsonKeys !== undefined ? { requireJsonKeys } : {}),
      blockReason: raw.blockReason,
    };
    return hook;
  }

  if (raw.event === "afterTool") {
    if (typeof raw.matchErrorRegex !== "string" || typeof raw.appendHint !== "string") {
      throw new Error(
        `Corrupted afterTool hook "${raw.id}" in ${label}: missing matchErrorRegex or appendHint.`,
      );
    }
    let toolName: ToolName | undefined;
    if (raw.toolName !== undefined) {
      if (!isToolName(raw.toolName)) {
        throw new Error(`Corrupted afterTool hook "${raw.id}" in ${label}: invalid toolName.`);
      }
      toolName = raw.toolName;
    }

    const hook: AfterToolHook = {
      id: raw.id,
      event: "afterTool",
      ...(toolName !== undefined ? { toolName } : {}),
      matchErrorRegex: raw.matchErrorRegex,
      appendHint: raw.appendHint,
    };
    return hook;
  }

  throw new Error(
    `Corrupted hook "${raw.id}" in ${label}: unsupported event "${String(raw.event)}".`,
  );
}

export function parseHarnessTree(raw: string, version: number): HarnessTree {
  const label = `harness_versions.harness_json[v${version}]`;
  const parsed = parseJsonRaw(raw, label);
  if (!isPlainRecord(parsed) || typeof parsed.system !== "string") {
    throw new Error(`Corrupted ${label}: missing system prompt.`);
  }
  if (!isPlainRecord(parsed.skills)) {
    throw new Error(`Corrupted ${label}: missing skills map.`);
  }
  if (!Array.isArray(parsed.hooks)) {
    throw new Error(`Corrupted ${label}: missing hooks array.`);
  }

  const skills: Record<string, HarnessSkill> = {};
  for (const key of Object.keys(parsed.skills)) {
    const rawSkill = Object.hasOwn(parsed.skills, key) ? parsed.skills[key] : undefined;
    if (
      !isPlainRecord(rawSkill) ||
      typeof rawSkill.description !== "string" ||
      typeof rawSkill.body !== "string"
    ) {
      throw new Error(`Corrupted ${label}: invalid skill "${key}".`);
    }
    setOwnProperty(skills, key, {
      description: rawSkill.description,
      body: rawSkill.body,
    });
  }

  const hooks = parsed.hooks.map((item) => parseDeclarativeHook(item, label));

  const customTools: Record<string, HarnessCustomTool> = {};
  if (parsed.customTools !== undefined) {
    if (!isPlainRecord(parsed.customTools)) {
      throw new Error(`Corrupted ${label}: customTools must be a plain object.`);
    }
    for (const key of Object.keys(parsed.customTools)) {
      const rawTool = Object.hasOwn(parsed.customTools, key) ? parsed.customTools[key] : undefined;
      if (
        !isPlainRecord(rawTool) ||
        typeof rawTool.description !== "string" ||
        typeof rawTool.argsSchema !== "string" ||
        typeof rawTool.code !== "string" ||
        (rawTool.graduated !== undefined && typeof rawTool.graduated !== "boolean")
      ) {
        throw new Error(`Corrupted ${label}: invalid custom tool "${key}".`);
      }
      setOwnProperty(customTools, key, {
        description: rawTool.description,
        argsSchema: rawTool.argsSchema,
        code: rawTool.code,
        ...(rawTool.graduated !== undefined ? { graduated: rawTool.graduated } : {}),
      });
    }
  }

  return {
    system: parsed.system,
    skills,
    hooks,
    customTools,
  };
}

function isHarnessChangeKind(value: unknown): value is HarnessChangeKind {
  return typeof value === "string" && HARNESS_CHANGE_KIND_SET.has(value);
}

export function parseHarnessChanges(raw: string, version: number): readonly HarnessChange[] {
  const label = `harness_versions.edits_json[v${version}]`;
  const parsed = parseJsonRaw(raw, label);
  if (!Array.isArray(parsed)) {
    throw new Error(`Corrupted ${label}: expected array.`);
  }

  return parsed.map((item, idx) => {
    if (
      !isPlainRecord(item) ||
      typeof item.changeId !== "string" ||
      !isHarnessChangeKind(item.kind) ||
      typeof item.summary !== "string" ||
      typeof item.detail !== "string"
    ) {
      throw new Error(`Corrupted ${label}[${idx}]: invalid HarnessChange entry.`);
    }
    return {
      changeId: item.changeId,
      kind: item.kind,
      summary: item.summary,
      detail: item.detail,
    };
  });
}

export function parseStoredDeliverable(raw: string | null, runId: string): RolloutResult | null {
  if (raw === null) {
    return null;
  }
  return parseStoredObject<RolloutResult>(raw, `runs.deliverable_json[${runId}]`);
}

export function parseStoredReflection(raw: string | null, runId: string): ReflectOutput | null {
  if (raw === null) {
    return null;
  }
  return parseStoredObject<ReflectOutput>(raw, `runs.reflection_json[${runId}]`);
}

export function toLibraryEntry(row: LibraryEntryRow): LibraryEntry {
  return {
    entryId: row.entry_id,
    sourceRunId: row.source_run_id,
    harnessVersionBefore: row.harness_version_before,
    harnessVersionAfter: row.harness_version_after,
    cue: row.cue,
    lesson: row.lesson,
    evidence: row.evidence,
    confidence: parseLibraryConfidence(row.confidence, row.entry_id),
    createdAt: row.created_at,
  };
}

export function toRunSummary(row: RunSummaryRow, tokenUsage: RunTokenUsage): RunSummary {
  return {
    runId: row.run_id,
    taskId: row.task_id,
    status: parseRunStatus(row.status, row.run_id),
    currentStep: parseNullableRunPhaseStep(row.current_step, row.run_id),
    baseHarnessVersion: row.base_harness_version,
    finalHarnessVersion: row.final_harness_version,
    composeDecision: parseNullableComposeDecision(row.compose_decision, row.run_id),
    decision: parseNullableRunDecision(row.decision, row.run_id),
    adopted: row.adopted === 1,
    libraryAction: parseNullableLibraryAction(row.library_action, row.run_id),
    effectiveConfig: {
      solverModel: row.solver_model,
      improverModel: row.improver_model,
      maxToolTurns: row.max_tool_turns,
    },
    tokenUsage,
    error: row.error_message,
    timestamps: {
      createdAt: row.created_at,
      startedAt: row.started_at,
      completedAt: row.completed_at,
    },
  };
}
