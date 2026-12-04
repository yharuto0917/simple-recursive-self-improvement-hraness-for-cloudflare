import type { RunConfig, RunConfigOverrides, RunConfigPatch } from "../harness";
import type { LibraryEntry } from "../improver";
import { mergeDomainConfigOverrides, resolveEffectiveConfig, toRunConfigOverrides } from "./config";
import {
  parseHarnessChanges,
  parseHarnessTree,
  parseRunInput,
  parseRunStatus,
  parseRunStepName,
  parseRunStepPayload,
  parseStoredDeliverable,
  parseStoredReflection,
  toLibraryEntry,
  toRunSummary,
} from "./mappers";
import type { SqlQueryFn } from "./schema";
import { aggregateRunTokenUsage, parseRunTokenUsage } from "./token-usage";
import {
  type ActiveRunSnapshotRow,
  AGENT_CONSTANTS,
  type ClaimedRun,
  type CommitRunAck,
  type CommitRunResultPayload,
  type CommitRunRow,
  type CountRow,
  type CurrentHarnessInfo,
  type DispatchFailureOutcome,
  type DomainConfigRow,
  type GetHarnessResponse,
  type HarnessVersionRow,
  type HarnessVersionSummary,
  type InsertedQueuedRun,
  type LibraryEntryRow,
  type ReconcileSnapshot,
  type RunContextRow,
  type RunDetailResponse,
  type RunDetailRow,
  type RunExecutionContext,
  type RunPhaseStep,
  type RunQueueState,
  type RunStepName,
  type RunStepRecord,
  type RunStepRow,
  type RunSummary,
  type RunSummaryRow,
} from "./types";

export function readDomainConfigRow(sql: SqlQueryFn): DomainConfigRow | undefined {
  const rows = sql<DomainConfigRow>`
    SELECT id, solver_model, improver_model, max_tool_turns, updated_at
    FROM domain_config
    WHERE id = 1
    LIMIT 1
  `;
  return rows[0];
}

export function upsertDomainConfig(
  sql: SqlQueryFn,
  validatedPatch: RunConfigPatch,
  nowIso: string,
): RunConfigOverrides {
  const existing = toRunConfigOverrides(readDomainConfigRow(sql));
  const merged = mergeDomainConfigOverrides(existing, validatedPatch);

  sql`
    INSERT INTO domain_config (
      id,
      solver_model,
      improver_model,
      max_tool_turns,
      updated_at
    ) VALUES (
      1,
      ${merged.solverModel},
      ${merged.improverModel},
      ${merged.maxToolTurns},
      ${nowIso}
    )
    ON CONFLICT(id) DO UPDATE SET
      solver_model = excluded.solver_model,
      improver_model = excluded.improver_model,
      max_tool_turns = excluded.max_tool_turns,
      updated_at = excluded.updated_at
  `;

  return merged;
}

export function insertQueuedRun(
  sql: SqlQueryFn,
  params: {
    readonly runId: string;
    readonly taskId: string;
    readonly inputJson: string;
    readonly defaults: RunConfig;
    readonly requestPatch: RunConfigPatch | undefined;
    readonly createdAt: string;
  },
): InsertedQueuedRun {
  const overrides = toRunConfigOverrides(readDomainConfigRow(sql));
  const effectiveConfig = resolveEffectiveConfig(params.defaults, overrides, params.requestPatch);

  sql`
    INSERT INTO runs (
      run_id,
      task_id,
      status,
      input_json,
      solver_model,
      improver_model,
      max_tool_turns,
      created_at,
      updated_at
    ) VALUES (
      ${params.runId},
      ${params.taskId},
      'queued',
      ${params.inputJson},
      ${effectiveConfig.solverModel},
      ${effectiveConfig.improverModel},
      ${effectiveConfig.maxToolTurns},
      ${params.createdAt},
      ${params.createdAt}
    )
  `;

  const seqRows = sql<{ readonly seq: number }>`
    SELECT seq FROM runs WHERE run_id = ${params.runId} LIMIT 1
  `;
  const seqRow = seqRows[0];
  if (seqRow === undefined) {
    throw new Error(`Failed to locate inserted run "${params.runId}" in SQLite.`);
  }

  return {
    seq: seqRow.seq,
    effectiveConfig,
  };
}

export function readRunQueueState(sql: SqlQueryFn, runId: string, seq: number): RunQueueState {
  const runRows = sql<{ readonly status: string }>`
    SELECT status FROM runs WHERE run_id = ${runId} LIMIT 1
  `;
  const runRow = runRows[0];
  if (runRow === undefined) {
    throw new Error(`Run "${runId}" was not found after enqueue dispatch.`);
  }

  const status = parseRunStatus(runRow.status, runId);
  if (status !== "queued") {
    return { status, queuePosition: 0 };
  }

  const countRows = sql<CountRow>`
    SELECT COUNT(*) AS count
    FROM runs
    WHERE status = 'queued' AND seq <= ${seq}
  `;
  return {
    status,
    queuePosition: Number(countRows[0]?.count ?? 1),
  };
}

export function listRunSummaries(sql: SqlQueryFn, limit: number): readonly RunSummary[] {
  const rows = sql<RunSummaryRow>`
    SELECT
      run_id,
      task_id,
      status,
      current_step,
      base_harness_version,
      final_harness_version,
      compose_decision,
      decision,
      adopted,
      library_action,
      solver_model,
      improver_model,
      max_tool_turns,
      token_usage_json,
      error_message,
      created_at,
      started_at,
      completed_at
    FROM runs
    ORDER BY seq DESC
    LIMIT ${limit}
  `;

  return rows.map((row) => toRunSummary(row, parseRunTokenUsage(row.token_usage_json, row.run_id)));
}

export function getRunDetail(
  sql: SqlQueryFn,
  domain: string,
  runId: string,
  includeSteps: boolean,
): RunDetailResponse | null {
  const rows = sql<RunDetailRow>`
    SELECT
      run_id,
      task_id,
      status,
      current_step,
      base_harness_version,
      final_harness_version,
      compose_decision,
      decision,
      adopted,
      library_action,
      solver_model,
      improver_model,
      max_tool_turns,
      token_usage_json,
      deliverable_json,
      reflection_json,
      error_message,
      created_at,
      started_at,
      completed_at
    FROM runs
    WHERE run_id = ${runId}
    LIMIT 1
  `;
  const row = rows[0];
  if (row === undefined) {
    return null;
  }

  const summary = toRunSummary(row, parseRunTokenUsage(row.token_usage_json, row.run_id));
  const deliverable = parseStoredDeliverable(row.deliverable_json, row.run_id);
  const reflection = parseStoredReflection(row.reflection_json, row.run_id);

  if (!includeSteps) {
    return {
      ...summary,
      domain,
      deliverable,
      reflection,
    };
  }

  const stepRows = sql<RunStepRow>`
    SELECT step_name, payload_json, created_at
    FROM run_steps
    WHERE run_id = ${runId}
    ORDER BY created_at ASC, step_name ASC
  `;

  const steps: RunStepRecord[] = stepRows.map((stepRow) => ({
    stepName: parseRunStepName(stepRow.step_name, `run_steps[${runId}]`),
    payload: parseRunStepPayload(stepRow.payload_json, `run_steps[${runId}/${stepRow.step_name}]`),
    createdAt: stepRow.created_at,
  }));

  return {
    ...summary,
    domain,
    deliverable,
    reflection,
    steps,
  };
}

export function getHarnessSnapshot(
  sql: SqlQueryFn,
  domain: string,
  limit: number,
  includeHarness: boolean,
): GetHarnessResponse {
  const activeRows = sql<HarnessVersionRow>`
    SELECT
      version,
      parent_version,
      source_run_id,
      is_active,
      harness_json,
      edits_md,
      edits_json,
      created_at
    FROM harness_versions
    WHERE is_active = 1
    LIMIT 1
  `;
  const activeRow = activeRows[0];
  if (activeRow === undefined || activeRow.harness_json === undefined) {
    throw new Error(`No active harness version found for domain "${domain}".`);
  }

  const countRows = sql<CountRow>`
    SELECT COUNT(*) AS count FROM harness_versions
  `;
  const totalVersions = Number(countRows[0]?.count ?? 0);

  const versionRows = includeHarness
    ? sql<HarnessVersionRow>`
        SELECT
          version,
          parent_version,
          source_run_id,
          is_active,
          harness_json,
          edits_md,
          edits_json,
          created_at
        FROM harness_versions
        ORDER BY version DESC
        LIMIT ${limit}
      `
    : sql<HarnessVersionRow>`
        SELECT
          version,
          parent_version,
          source_run_id,
          is_active,
          edits_md,
          edits_json,
          created_at
        FROM harness_versions
        ORDER BY version DESC
        LIMIT ${limit}
      `;

  const current: CurrentHarnessInfo = {
    version: activeRow.version,
    parentVersion: activeRow.parent_version,
    sourceRunId: activeRow.source_run_id,
    harness: parseHarnessTree(activeRow.harness_json, activeRow.version),
    editsMd: activeRow.edits_md,
    edits: parseHarnessChanges(activeRow.edits_json, activeRow.version),
    createdAt: activeRow.created_at,
  };

  const versions: HarnessVersionSummary[] = versionRows.map((row) => {
    const base: HarnessVersionSummary = {
      version: row.version,
      parentVersion: row.parent_version,
      sourceRunId: row.source_run_id,
      isActive: row.is_active === 1,
      editsMd: row.edits_md,
      edits: parseHarnessChanges(row.edits_json, row.version),
      createdAt: row.created_at,
    };
    if (includeHarness && row.harness_json !== undefined) {
      return {
        ...base,
        harness: parseHarnessTree(row.harness_json, row.version),
      };
    }
    return base;
  });

  return {
    domain,
    current,
    totalVersions,
    versions,
  };
}

export function listLibraryEntries(sql: SqlQueryFn, limit: number): readonly LibraryEntry[] {
  const rows = sql<LibraryEntryRow>`
    SELECT
      entry_id,
      source_run_id,
      harness_version_before,
      harness_version_after,
      cue,
      lesson,
      evidence,
      confidence,
      created_at
    FROM library_entries
    ORDER BY CASE confidence
      WHEN 'high' THEN 1
      WHEN 'medium' THEN 2
      ELSE 3
    END ASC,
    created_at DESC,
    id DESC
    LIMIT ${limit}
  `;

  return rows.map(toLibraryEntry);
}

export function getRunExecutionContextSnapshot(
  sql: SqlQueryFn,
  domain: string,
  runId: string,
): RunExecutionContext {
  const runRows = sql<RunContextRow>`
    SELECT
      run_id,
      task_id,
      status,
      input_json,
      solver_model,
      improver_model,
      max_tool_turns,
      base_harness_version
    FROM runs
    WHERE run_id = ${runId}
    LIMIT 1
  `;
  const runRow = runRows[0];
  if (runRow === undefined) {
    throw new Error(`Run "${runId}" not found.`);
  }
  if (runRow.base_harness_version === null) {
    throw new Error(
      `Run "${runId}" does not have an assigned base_harness_version (status: "${runRow.status}").`,
    );
  }

  const harnessRows = sql<HarnessVersionRow>`
    SELECT
      version,
      parent_version,
      source_run_id,
      is_active,
      harness_json,
      edits_md,
      edits_json,
      created_at
    FROM harness_versions
    WHERE version = ${runRow.base_harness_version}
    LIMIT 1
  `;
  const harnessRow = harnessRows[0];
  if (harnessRow === undefined || harnessRow.harness_json === undefined) {
    throw new Error(
      `Base harness version ${runRow.base_harness_version} for run "${runId}" not found.`,
    );
  }

  const libraryEntries = listLibraryEntries(sql, AGENT_CONSTANTS.EXECUTION_CONTEXT_LIBRARY_LIMIT);

  return {
    runId: runRow.run_id,
    domain,
    taskId: runRow.task_id,
    config: {
      solverModel: runRow.solver_model,
      improverModel: runRow.improver_model,
      maxToolTurns: runRow.max_tool_turns,
    },
    input: parseRunInput(runRow.input_json, runRow.run_id),
    baseHarnessVersion: harnessRow.version,
    baseHarness: parseHarnessTree(harnessRow.harness_json, harnessRow.version),
    libraryEntries,
  };
}

export function upsertRunStepAndAggregateTokens(
  sql: SqlQueryFn,
  runId: string,
  stepName: RunStepName,
  payloadJson: string,
  nowIso: string,
  leaseExpiresAt?: number,
): void {
  const runRows = sql<{ readonly run_id: string }>`
    SELECT run_id FROM runs WHERE run_id = ${runId} LIMIT 1
  `;
  if (runRows.length === 0) {
    throw new Error(`Cannot save step "${stepName}": run "${runId}" not found.`);
  }

  sql`
    INSERT INTO run_steps (run_id, step_name, payload_json, created_at)
    VALUES (${runId}, ${stepName}, ${payloadJson}, ${nowIso})
    ON CONFLICT(run_id, step_name) DO UPDATE SET
      payload_json = excluded.payload_json,
      created_at = excluded.created_at
  `;

  const stepRows = sql<{ readonly step_name: string; readonly payload_json: string }>`
    SELECT step_name, payload_json
    FROM run_steps
    WHERE run_id = ${runId}
  `;

  const aggregatedUsage = aggregateRunTokenUsage(stepRows, runId);
  const tokenUsageJson = JSON.stringify(aggregatedUsage);

  if (leaseExpiresAt !== undefined) {
    sql`
      UPDATE runs
      SET
        token_usage_json = ${tokenUsageJson},
        lease_expires_at = CASE
          WHEN status = 'running' THEN MAX(COALESCE(lease_expires_at, 0), ${leaseExpiresAt})
          ELSE lease_expires_at
        END,
        updated_at = ${nowIso}
      WHERE run_id = ${runId}
    `;
  } else {
    sql`
      UPDATE runs
      SET token_usage_json = ${tokenUsageJson}, updated_at = ${nowIso}
      WHERE run_id = ${runId}
    `;
  }
}

export function commitRunResultAtomic(
  sql: SqlQueryFn,
  runId: string,
  payload: CommitRunResultPayload,
  nowIso: string,
): CommitRunAck {
  const runRows = sql<CommitRunRow>`
    SELECT status, base_harness_version, final_harness_version
    FROM runs
    WHERE run_id = ${runId}
    LIMIT 1
  `;
  const runRow = runRows[0];
  if (runRow === undefined) {
    throw new Error(`Cannot commit run "${runId}": run not found.`);
  }

  const status = parseRunStatus(runRow.status, runId);
  if (status === "completed") {
    const finalVersion = runRow.final_harness_version ?? runRow.base_harness_version;
    if (finalVersion === null) {
      throw new Error(`Completed run "${runId}" is missing final_harness_version.`);
    }
    return {
      committed: false,
      alreadyCompleted: true,
      finalHarnessVersion: finalVersion,
    };
  }

  if (status !== "running") {
    throw new Error(
      `Cannot commit run "${runId}" because status is "${status}" (expected "running").`,
    );
  }

  if (runRow.base_harness_version === null) {
    throw new Error(`Cannot commit run "${runId}": base_harness_version is null.`);
  }

  const deliverableStepRows = sql<{ readonly payload_json: string }>`
    SELECT payload_json
    FROM run_steps
    WHERE run_id = ${runId} AND step_name = ${payload.deliverableStepName}
    LIMIT 1
  `;
  const deliverableStepRow = deliverableStepRows[0];
  if (deliverableStepRow === undefined) {
    throw new Error(
      `Cannot commit run "${runId}": deliverable step "${payload.deliverableStepName}" was not saved in run_steps.`,
    );
  }

  const baseVersion = runRow.base_harness_version;
  let finalHarnessVersion = baseVersion;
  let adopted = 0;

  if (payload.decision === "adopt" && payload.candidateHarness !== null && payload.diff !== null) {
    const newVersion = baseVersion + 1;
    const candidateHarnessJson = JSON.stringify(payload.candidateHarness);
    const editsJson = JSON.stringify(payload.diff.changes);

    sql`
      UPDATE harness_versions
      SET is_active = 0
      WHERE is_active = 1
    `;

    sql`
      INSERT INTO harness_versions (
        version,
        parent_version,
        source_run_id,
        is_active,
        harness_json,
        edits_md,
        edits_json,
        created_at
      ) VALUES (
        ${newVersion},
        ${baseVersion},
        ${runId},
        1,
        ${candidateHarnessJson},
        ${payload.diff.editsMd},
        ${editsJson},
        ${nowIso}
      )
    `;

    finalHarnessVersion = newVersion;
    adopted = 1;
  }

  if (payload.libraryAction === "COMMIT" && payload.libraryEntry !== null) {
    const entryId = `lib_${crypto.randomUUID()}`;
    const harnessVersionAfter = adopted === 1 ? finalHarnessVersion : null;

    sql`
      INSERT OR IGNORE INTO library_entries (
        entry_id,
        source_run_id,
        harness_version_before,
        harness_version_after,
        cue,
        lesson,
        evidence,
        confidence,
        created_at
      ) VALUES (
        ${entryId},
        ${runId},
        ${baseVersion},
        ${harnessVersionAfter},
        ${payload.libraryEntry.cue},
        ${payload.libraryEntry.lesson},
        ${payload.libraryEntry.evidence},
        ${payload.libraryEntry.confidence},
        ${nowIso}
      )
    `;
  }

  const reflectionJson = payload.reflection !== null ? JSON.stringify(payload.reflection) : null;

  sql`
    UPDATE runs
    SET
      status = 'completed',
      final_harness_version = ${finalHarnessVersion},
      compose_decision = ${payload.composeDecision},
      decision = ${payload.decision},
      adopted = ${adopted},
      library_action = ${payload.libraryAction},
      deliverable_json = ${deliverableStepRow.payload_json},
      reflection_json = ${reflectionJson},
      completed_at = ${nowIso},
      updated_at = ${nowIso}
    WHERE run_id = ${runId} AND status = 'running'
  `;

  return {
    committed: true,
    alreadyCompleted: false,
    finalHarnessVersion,
  };
}

export function claimNextQueuedRun(
  sql: SqlQueryFn,
  domain: string,
  nowMs: number,
  leaseTimeoutMs: number,
): ClaimedRun | null {
  const runningRows = sql<{ readonly run_id: string }>`
    SELECT run_id FROM runs WHERE status = 'running' LIMIT 1
  `;
  if (runningRows.length > 0) {
    return null;
  }

  const queuedRows = sql<{
    readonly run_id: string;
    readonly task_id: string;
    readonly dispatch_attempts: number;
  }>`
    SELECT run_id, task_id, dispatch_attempts
    FROM runs
    WHERE status = 'queued'
    ORDER BY seq ASC
    LIMIT 1
  `;
  const nextRun = queuedRows[0];
  if (nextRun === undefined) {
    return null;
  }

  const activeHarnessRows = sql<{ readonly version: number }>`
    SELECT version FROM harness_versions WHERE is_active = 1 LIMIT 1
  `;
  const activeHarness = activeHarnessRows[0];
  if (activeHarness === undefined) {
    throw new Error(`No active harness version found for domain "${domain}".`);
  }

  const nowIso = new Date(nowMs).toISOString();
  const leaseExpiresAt = nowMs + leaseTimeoutMs;
  const nextAttempts = nextRun.dispatch_attempts + 1;

  sql`
    UPDATE runs
    SET
      status = 'running',
      workflow_id = ${nextRun.run_id},
      base_harness_version = ${activeHarness.version},
      error_message = NULL,
      started_at = ${nowIso},
      lease_expires_at = ${leaseExpiresAt},
      dispatch_attempts = ${nextAttempts},
      updated_at = ${nowIso}
    WHERE run_id = ${nextRun.run_id} AND status = 'queued'
  `;

  return {
    runId: nextRun.run_id,
    taskId: nextRun.task_id,
    dispatchAttempts: nextAttempts,
  };
}

export function recordDispatchFailure(
  sql: SqlQueryFn,
  runId: string,
  dispatchAttempts: number,
  errorMessage: string,
  nowIso: string,
): DispatchFailureOutcome {
  const rows = sql<{ readonly status: string }>`
    SELECT status FROM runs WHERE run_id = ${runId} LIMIT 1
  `;
  if (rows[0]?.status !== "running") {
    return { shouldRetry: false, transitionedToFailed: false };
  }

  if (dispatchAttempts < AGENT_CONSTANTS.MAX_DISPATCH_ATTEMPTS) {
    sql`
      UPDATE runs
      SET
        status = 'queued',
        workflow_id = NULL,
        base_harness_version = NULL,
        started_at = NULL,
        lease_expires_at = NULL,
        error_message = ${errorMessage},
        updated_at = ${nowIso}
      WHERE run_id = ${runId} AND status = 'running'
    `;
    return { shouldRetry: true, transitionedToFailed: false };
  }

  const terminalError = `Failed to dispatch workflow after ${dispatchAttempts} attempts: ${errorMessage}`;
  sql`
    UPDATE runs
    SET
      status = 'failed',
      error_message = ${terminalError},
      completed_at = ${nowIso},
      updated_at = ${nowIso}
    WHERE run_id = ${runId} AND status = 'running'
  `;
  return { shouldRetry: false, transitionedToFailed: true };
}

export function isRunStillRunning(sql: SqlQueryFn, runId: string): boolean {
  const rows = sql<{ readonly status: string }>`
    SELECT status FROM runs WHERE run_id = ${runId} LIMIT 1
  `;
  return rows[0]?.status === "running";
}

export function updateRunningStepProgress(
  sql: SqlQueryFn,
  runId: string,
  step: RunPhaseStep,
  nowIso: string,
  leaseExpiresAt?: number,
): void {
  if (leaseExpiresAt !== undefined) {
    sql`
      UPDATE runs
      SET
        current_step = ${step},
        lease_expires_at = MAX(COALESCE(lease_expires_at, 0), ${leaseExpiresAt}),
        updated_at = ${nowIso}
      WHERE run_id = ${runId} AND status = 'running'
    `;
  } else {
    sql`
      UPDATE runs
      SET current_step = ${step}, updated_at = ${nowIso}
      WHERE run_id = ${runId} AND status = 'running'
    `;
  }
}

export function failRunningRun(
  sql: SqlQueryFn,
  runId: string,
  errorMessage: string,
  nowIso: string,
): boolean {
  const rows = sql<{ readonly status: string }>`
    SELECT status FROM runs WHERE run_id = ${runId} AND status = 'running' LIMIT 1
  `;
  if (rows.length === 0) {
    return false;
  }

  sql`
    UPDATE runs
    SET
      status = 'failed',
      error_message = ${errorMessage},
      completed_at = ${nowIso},
      updated_at = ${nowIso}
    WHERE run_id = ${runId} AND status = 'running'
  `;
  return true;
}

export function snapshotReconcileTarget(
  sql: SqlQueryFn,
  targetRunId: string | undefined,
): ReconcileSnapshot {
  if (targetRunId !== undefined) {
    // Strict runId match so stale watchdogs never interfere with a subsequent running run.
    const targetRows = sql<ActiveRunSnapshotRow>`
      SELECT run_id, workflow_id, lease_expires_at
      FROM runs
      WHERE run_id = ${targetRunId} AND status = 'running'
      LIMIT 1
    `;
    const target = targetRows[0];
    if (target !== undefined) {
      return { kind: "active", run: target };
    }

    const anyRunning = sql<{ readonly run_id: string }>`
      SELECT run_id FROM runs WHERE status = 'running' LIMIT 1
    `;
    if (anyRunning.length > 0) {
      return { kind: "noop" };
    }

    const anyQueued = sql<{ readonly run_id: string }>`
      SELECT run_id FROM runs WHERE status = 'queued' LIMIT 1
    `;
    return anyQueued.length > 0 ? { kind: "pump_queued" } : { kind: "noop" };
  }

  const runningRows = sql<ActiveRunSnapshotRow>`
    SELECT run_id, workflow_id, lease_expires_at
    FROM runs
    WHERE status = 'running'
    LIMIT 1
  `;
  const running = runningRows[0];
  if (running !== undefined) {
    return { kind: "active", run: running };
  }

  const anyQueued = sql<{ readonly run_id: string }>`
    SELECT run_id FROM runs WHERE status = 'queued' LIMIT 1
  `;
  return anyQueued.length > 0 ? { kind: "pump_queued" } : { kind: "noop" };
}
