import {
  computeSha256Hex,
  diffHarnesses,
  type HarnessCustomTool,
  type HarnessTree,
  type RunConfig,
  type RunConfigOverrides,
  type RunConfigPatch,
  validateHarness,
} from "../harness";
import type { LibraryEntry } from "../improver";
import { mergeDomainConfigOverrides, resolveEffectiveConfig, toRunConfigOverrides } from "./config";
import {
  extractCustomToolInvocationsFromDeliverableStep,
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
  type CompletedRunReflectionRow,
  type CountRow,
  type CurrentHarnessInfo,
  type CustomToolCandidate,
  type CustomToolInvocationAggRow,
  type CustomToolInvocationSample,
  type CustomToolInvocationSampleRow,
  type CustomToolStatsRow,
  type DispatchFailureOutcome,
  type DomainConfigRow,
  type GetHarnessResponse,
  type GetToolCandidatesResponse,
  type HarnessVersionRow,
  type HarnessVersionSummary,
  type InsertedQueuedRun,
  type LibraryEntryRow,
  type MarkToolGraduatedInput,
  type MarkToolGraduatedResult,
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

  const customToolInvocations =
    payload.customToolInvocations !== undefined
      ? payload.customToolInvocations
      : extractCustomToolInvocationsFromDeliverableStep(deliverableStepRow.payload_json, runId);

  if (customToolInvocations.length > 0) {
    const touchedToolHashes = new Map<
      string,
      { readonly toolName: string; readonly codeHash: string }
    >();

    for (const invocation of customToolInvocations) {
      const okInt = invocation.ok ? 1 : 0;
      const failInt = invocation.ok ? 0 : 1;
      const outputJson = invocation.outputJson ?? null;
      const errorText = invocation.error ?? null;
      const durationMs = Math.max(0, Math.round(invocation.durationMs));

      sql`
        INSERT INTO custom_tool_invocations (
          run_id,
          tool_name,
          code_hash,
          args_json,
          ok,
          output_json,
          error,
          duration_ms,
          created_at
        ) VALUES (
          ${runId},
          ${invocation.toolName},
          ${invocation.codeHash},
          ${invocation.argsJson},
          ${okInt},
          ${outputJson},
          ${errorText},
          ${durationMs},
          ${nowIso}
        )
      `;

      sql`
        INSERT INTO custom_tool_stats (
          tool_name,
          code_hash,
          total_calls,
          success_calls,
          failure_calls,
          total_duration_ms,
          created_at,
          updated_at
        ) VALUES (
          ${invocation.toolName},
          ${invocation.codeHash},
          1,
          ${okInt},
          ${failInt},
          ${durationMs},
          ${nowIso},
          ${nowIso}
        )
        ON CONFLICT(tool_name, code_hash) DO UPDATE SET
          total_calls = custom_tool_stats.total_calls + 1,
          success_calls = custom_tool_stats.success_calls + excluded.success_calls,
          failure_calls = custom_tool_stats.failure_calls + excluded.failure_calls,
          total_duration_ms = custom_tool_stats.total_duration_ms + excluded.total_duration_ms,
          updated_at = excluded.updated_at
      `;

      touchedToolHashes.set(`${invocation.toolName}\0${invocation.codeHash}`, {
        toolName: invocation.toolName,
        codeHash: invocation.codeHash,
      });
    }

    for (const { toolName, codeHash } of touchedToolHashes.values()) {
      sql`
        DELETE FROM custom_tool_invocations
        WHERE tool_name = ${toolName}
          AND code_hash = ${codeHash}
          AND id NOT IN (
            SELECT id
            FROM custom_tool_invocations
            WHERE tool_name = ${toolName} AND code_hash = ${codeHash}
            ORDER BY id DESC
            LIMIT ${AGENT_CONSTANTS.MAX_INVOCATIONS_PER_TOOL_HASH}
          )
      `;
    }
  }

  if (adopted === 1 && payload.candidateHarness !== null) {
    pruneStaleCustomToolHistory(sql, payload.candidateHarness);
  }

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

const HARNESS_HISTORY_BATCH_SIZE = 20;

const SENSITIVE_SAMPLE_PATTERNS: readonly RegExp[] = [
  /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----/,
  /AIza[0-9A-Za-z_-]{35}/,
  /(?:^|[^A-Za-z0-9_-])sk-[A-Za-z0-9_-]{20,}/,
  /(?:^|[^A-Za-z0-9_])ghp_[A-Za-z0-9]{30,}/,
  /(?:^|[^A-Za-z0-9_])github_pat_[A-Za-z0-9_]*/,
  /\bBearer\s+[A-Za-z0-9._~+/-]{20,}=*/i,
];

function containsSensitiveSampleSecret(text: string): boolean {
  for (const pattern of SENSITIVE_SAMPLE_PATTERNS) {
    if (pattern.test(text)) {
      return true;
    }
  }
  return false;
}

function isValidJsonString(raw: string): boolean {
  try {
    JSON.parse(raw);
    return true;
  } catch {
    return false;
  }
}

function setOwnProperty<T>(record: Record<string, T>, key: string, value: T): void {
  Object.defineProperty(record, key, {
    value,
    enumerable: true,
    writable: true,
    configurable: true,
  });
}

function pruneStaleCustomToolHistory(sql: SqlQueryFn, activeHarness: HarnessTree): void {
  const activeTools = activeHarness.customTools ?? {};
  const activePairs = new Set<string>();
  for (const toolName of Object.keys(activeTools)) {
    const tool = Object.hasOwn(activeTools, toolName) ? activeTools[toolName] : undefined;
    if (tool === undefined) {
      continue;
    }
    activePairs.add(`${toolName}\0${computeSha256Hex(tool.code)}`);
  }

  if (activePairs.size === 0) {
    sql`DELETE FROM custom_tool_invocations`;
    sql`DELETE FROM custom_tool_stats`;
    return;
  }

  const invocationPairs = sql<{ readonly tool_name: string; readonly code_hash: string }>`
    SELECT DISTINCT tool_name, code_hash FROM custom_tool_invocations
  `;
  for (const pair of invocationPairs) {
    if (!activePairs.has(`${pair.tool_name}\0${pair.code_hash}`)) {
      sql`
        DELETE FROM custom_tool_invocations
        WHERE tool_name = ${pair.tool_name} AND code_hash = ${pair.code_hash}
      `;
    }
  }

  const statPairs = sql<{ readonly tool_name: string; readonly code_hash: string }>`
    SELECT tool_name, code_hash FROM custom_tool_stats
  `;
  for (const pair of statPairs) {
    if (!activePairs.has(`${pair.tool_name}\0${pair.code_hash}`)) {
      sql`
        DELETE FROM custom_tool_stats
        WHERE tool_name = ${pair.tool_name} AND code_hash = ${pair.code_hash}
      `;
    }
  }
}

interface StatQualifiedTool {
  readonly toolName: string;
  readonly tool: HarnessCustomTool;
  readonly codeHash: string;
  readonly totalCalls: number;
  readonly successCalls: number;
  readonly failureCalls: number;
  readonly avgDurationMs: number;
}

interface ToolIntroductionMeta {
  readonly version: number;
  readonly sourceRunId: string | null;
  readonly createdAt: string;
}

type RunInputsCacheEntry =
  | { readonly kind: "ok"; readonly inputs: Readonly<Record<string, string>> | undefined }
  | { readonly kind: "sensitive" };

export function listToolCandidates(
  sql: SqlQueryFn,
  domain: string,
  options: { readonly minSuccesses: number; readonly maxFailureRate: number },
  staticToolNames: ReadonlySet<string>,
): GetToolCandidatesResponse {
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

  const activeHarness = parseHarnessTree(activeRow.harness_json, activeRow.version);
  const activeCustomTools = activeHarness.customTools ?? {};
  const eligibleToolNames = Object.keys(activeCustomTools)
    .filter((name) => {
      if (staticToolNames.has(name)) {
        return false;
      }
      const tool = Object.hasOwn(activeCustomTools, name) ? activeCustomTools[name] : undefined;
      return tool !== undefined && tool.graduated !== true;
    })
    .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));

  if (eligibleToolNames.length === 0) {
    return { domain, candidates: [] };
  }

  // Filter by lifetime stats first so we skip harness_versions & runs scans when no tool qualifies.
  const statQualifiedTools: StatQualifiedTool[] = [];
  for (const toolName of eligibleToolNames) {
    const tool = activeCustomTools[toolName];
    if (tool === undefined) {
      continue;
    }

    const codeHash = computeSha256Hex(tool.code);

    const statsRows = sql<CustomToolStatsRow>`
      SELECT total_calls, success_calls, failure_calls, total_duration_ms
      FROM custom_tool_stats
      WHERE tool_name = ${toolName} AND code_hash = ${codeHash}
      LIMIT 1
    `;
    const statsRow = statsRows[0];

    let totalCalls: number;
    let successCalls: number;
    let failureCalls: number;
    let avgDurationMs: number;

    if (statsRow !== undefined) {
      totalCalls = Number(statsRow.total_calls);
      successCalls = Number(statsRow.success_calls);
      failureCalls = Number(statsRow.failure_calls);
      avgDurationMs =
        totalCalls > 0
          ? Math.round((Number(statsRow.total_duration_ms) / totalCalls) * 100) / 100
          : 0;
    } else {
      const aggRows = sql<CustomToolInvocationAggRow>`
        SELECT
          COUNT(*) AS total_calls,
          COALESCE(SUM(CASE WHEN ok = 1 THEN 1 ELSE 0 END), 0) AS success_calls,
          COALESCE(SUM(CASE WHEN ok = 0 THEN 1 ELSE 0 END), 0) AS failure_calls,
          AVG(duration_ms) AS avg_duration_ms
        FROM custom_tool_invocations
        WHERE tool_name = ${toolName} AND code_hash = ${codeHash}
      `;
      const agg = aggRows[0];
      totalCalls = Number(agg?.total_calls ?? 0);
      successCalls = Number(agg?.success_calls ?? 0);
      failureCalls = Number(agg?.failure_calls ?? 0);
      avgDurationMs =
        totalCalls > 0 ? Math.round(Number(agg?.avg_duration_ms ?? 0) * 100) / 100 : 0;
    }

    if (successCalls < options.minSuccesses) {
      continue;
    }

    const failureRate = totalCalls > 0 ? failureCalls / totalCalls : 1;
    if (failureRate > options.maxFailureRate) {
      continue;
    }

    statQualifiedTools.push({
      toolName,
      tool,
      codeHash,
      totalCalls,
      successCalls,
      failureCalls,
      avgDurationMs,
    });
  }

  if (statQualifiedTools.length === 0) {
    return { domain, candidates: [] };
  }

  // Incrementally walk harness_versions backwards and stop as soon as every tool's intro version is found.
  const introducedByTool = new Map<string, ToolIntroductionMeta>();
  const codeHashByTool = new Map<string, string>();
  const unresolvedTools = new Set<string>();
  for (const item of statQualifiedTools) {
    introducedByTool.set(item.toolName, {
      version: activeRow.version,
      sourceRunId: activeRow.source_run_id,
      createdAt: activeRow.created_at,
    });
    codeHashByTool.set(item.toolName, item.codeHash);
    unresolvedTools.add(item.toolName);
  }

  let cursorVersion = activeRow.version;
  while (unresolvedTools.size > 0) {
    const batchRows = sql<{
      readonly version: number;
      readonly source_run_id: string | null;
      readonly harness_json: string;
      readonly created_at: string;
    }>`
      SELECT version, source_run_id, harness_json, created_at
      FROM harness_versions
      WHERE version < ${cursorVersion}
      ORDER BY version DESC
      LIMIT ${HARNESS_HISTORY_BATCH_SIZE}
    `;
    if (batchRows.length === 0) {
      break;
    }

    for (const row of batchRows) {
      cursorVersion = row.version;
      const parsed = parseHarnessTree(row.harness_json, row.version);
      const rowTools = parsed.customTools ?? {};
      for (const toolName of [...unresolvedTools]) {
        const expectedHash = codeHashByTool.get(toolName);
        const rowTool = Object.hasOwn(rowTools, toolName) ? rowTools[toolName] : undefined;
        if (rowTool !== undefined && computeSha256Hex(rowTool.code) === expectedHash) {
          introducedByTool.set(toolName, {
            version: row.version,
            sourceRunId: row.source_run_id,
            createdAt: row.created_at,
          });
        } else {
          unresolvedTools.delete(toolName);
        }
      }
      if (unresolvedTools.size === 0) {
        break;
      }
    }
  }

  const introSeqByTool = new Map<string, number | null>();
  const introCreatedAtByTool = new Map<string, string>();
  let minIntroducedRunSeq: number | null = null;
  let minIntroducedCreatedAt: string | null = null;
  let allHaveRunSeq = true;

  for (const item of statQualifiedTools) {
    const intro = introducedByTool.get(item.toolName);
    let introducedRunSeq: number | null = null;
    if (intro?.sourceRunId !== null && intro?.sourceRunId !== undefined) {
      const runSeqRows = sql<{ readonly seq: number }>`
        SELECT seq FROM runs WHERE run_id = ${intro.sourceRunId} LIMIT 1
      `;
      if (runSeqRows[0] !== undefined) {
        introducedRunSeq = Number(runSeqRows[0].seq);
      }
    }
    const introducedCreatedAt = intro?.createdAt ?? activeRow.created_at;
    introSeqByTool.set(item.toolName, introducedRunSeq);
    introCreatedAtByTool.set(item.toolName, introducedCreatedAt);

    if (introducedRunSeq !== null) {
      minIntroducedRunSeq =
        minIntroducedRunSeq === null
          ? introducedRunSeq
          : Math.min(minIntroducedRunSeq, introducedRunSeq);
    } else {
      allHaveRunSeq = false;
      if (minIntroducedCreatedAt === null) {
        minIntroducedCreatedAt = introducedCreatedAt;
      } else if (introducedCreatedAt < minIntroducedCreatedAt) {
        minIntroducedCreatedAt = introducedCreatedAt;
      }
    }
  }

  let completedReflectionRows: readonly CompletedRunReflectionRow[];
  if (allHaveRunSeq && minIntroducedRunSeq !== null) {
    completedReflectionRows = sql<CompletedRunReflectionRow>`
      SELECT seq, run_id, reflection_json, created_at
      FROM runs
      WHERE status = 'completed'
        AND reflection_json IS NOT NULL
        AND reflection_json LIKE '%tool:%'
        AND seq >= ${minIntroducedRunSeq}
      ORDER BY seq ASC
    `;
  } else if (minIntroducedRunSeq !== null && minIntroducedCreatedAt !== null) {
    completedReflectionRows = sql<CompletedRunReflectionRow>`
      SELECT seq, run_id, reflection_json, created_at
      FROM runs
      WHERE status = 'completed'
        AND reflection_json IS NOT NULL
        AND reflection_json LIKE '%tool:%'
        AND (seq >= ${minIntroducedRunSeq} OR created_at >= ${minIntroducedCreatedAt})
      ORDER BY seq ASC
    `;
  } else if (minIntroducedCreatedAt !== null) {
    completedReflectionRows = sql<CompletedRunReflectionRow>`
      SELECT seq, run_id, reflection_json, created_at
      FROM runs
      WHERE status = 'completed'
        AND reflection_json IS NOT NULL
        AND reflection_json LIKE '%tool:%'
        AND created_at >= ${minIntroducedCreatedAt}
      ORDER BY seq ASC
    `;
  } else {
    completedReflectionRows = sql<CompletedRunReflectionRow>`
      SELECT seq, run_id, reflection_json, created_at
      FROM runs
      WHERE status = 'completed'
        AND reflection_json IS NOT NULL
        AND reflection_json LIKE '%tool:%'
      ORDER BY seq ASC
    `;
  }

  const parsedReflections: Array<{
    readonly seq: number;
    readonly runId: string;
    readonly createdAt: string;
    readonly reflection: ReturnType<typeof parseStoredReflection>;
  }> = [];
  for (const row of completedReflectionRows) {
    try {
      const reflection = parseStoredReflection(row.reflection_json, row.run_id);
      if (reflection !== null) {
        parsedReflections.push({
          seq: row.seq,
          runId: row.run_id,
          createdAt: row.created_at,
          reflection,
        });
      }
    } catch {
      // Skip individual corrupted reflection_json rows rather than failing the whole candidates query.
    }
  }

  const runInputsCache = new Map<string, RunInputsCacheEntry>();
  const readRunSampleInputs = (runId: string): RunInputsCacheEntry => {
    const cached = runInputsCache.get(runId);
    if (cached !== undefined) {
      return cached;
    }
    const runInputRows = sql<{ readonly input_json: string }>`
      SELECT input_json
      FROM runs
      WHERE run_id = ${runId}
      LIMIT 1
    `;
    const inputJson = runInputRows[0]?.input_json;
    if (inputJson === undefined) {
      const entry: RunInputsCacheEntry = { kind: "ok", inputs: undefined };
      runInputsCache.set(runId, entry);
      return entry;
    }

    let parsedFiles: Readonly<Record<string, string>>;
    try {
      parsedFiles = parseRunInput(inputJson, runId).files;
    } catch {
      const entry: RunInputsCacheEntry = { kind: "ok", inputs: undefined };
      runInputsCache.set(runId, entry);
      return entry;
    }

    const keys = Object.keys(parsedFiles);
    if (keys.length === 0) {
      const entry: RunInputsCacheEntry = { kind: "ok", inputs: undefined };
      runInputsCache.set(runId, entry);
      return entry;
    }

    const serializedInputs = JSON.stringify(parsedFiles);
    if (containsSensitiveSampleSecret(serializedInputs)) {
      const entry: RunInputsCacheEntry = { kind: "sensitive" };
      runInputsCache.set(runId, entry);
      return entry;
    }

    if (serializedInputs.length > AGENT_CONSTANTS.MAX_CANDIDATE_SAMPLE_INPUTS_CHARS) {
      const entry: RunInputsCacheEntry = { kind: "ok", inputs: undefined };
      runInputsCache.set(runId, entry);
      return entry;
    }

    const entry: RunInputsCacheEntry = { kind: "ok", inputs: parsedFiles };
    runInputsCache.set(runId, entry);
    return entry;
  };

  const candidates: CustomToolCandidate[] = [];

  for (const item of statQualifiedTools) {
    const { toolName, tool, codeHash, totalCalls, successCalls, failureCalls, avgDurationMs } =
      item;
    const introducedRunSeq = introSeqByTool.get(toolName) ?? null;
    const introducedCreatedAt = introCreatedAtByTool.get(toolName) ?? activeRow.created_at;

    const toolChangeId = `tool:${toolName}`;
    let helpedRuns = 0;
    let hurtAfterIntro = false;

    for (const entry of parsedReflections) {
      const reflection = entry.reflection;
      if (reflection === null || !Array.isArray(reflection.attributions)) {
        continue;
      }
      const isAtOrAfterIntro =
        introducedRunSeq !== null
          ? entry.seq >= introducedRunSeq
          : entry.createdAt >= introducedCreatedAt;
      if (!isAtOrAfterIntro) {
        continue;
      }

      let runHelped = false;
      for (const attr of reflection.attributions) {
        if (attr.changeId !== toolChangeId) {
          continue;
        }
        if (attr.verdict === "hurt") {
          hurtAfterIntro = true;
          break;
        }
        if (attr.verdict === "helped") {
          runHelped = true;
        }
      }
      if (hurtAfterIntro) {
        break;
      }
      if (runHelped) {
        helpedRuns += 1;
      }
    }

    if (hurtAfterIntro || helpedRuns < 1) {
      continue;
    }

    const sampleRows = sql<CustomToolInvocationSampleRow>`
      SELECT run_id, args_json, output_json, created_at
      FROM custom_tool_invocations
      WHERE tool_name = ${toolName}
        AND code_hash = ${codeHash}
        AND ok = 1
        AND output_json IS NOT NULL
        AND LENGTH(args_json) <= ${AGENT_CONSTANTS.MAX_CANDIDATE_SAMPLE_JSON_CHARS}
        AND LENGTH(output_json) <= ${AGENT_CONSTANTS.MAX_CANDIDATE_SAMPLE_JSON_CHARS}
      ORDER BY id DESC
      LIMIT ${AGENT_CONSTANTS.MAX_INVOCATIONS_PER_TOOL_HASH}
    `;

    const samples: CustomToolInvocationSample[] = [];
    for (const row of sampleRows) {
      if (samples.length >= AGENT_CONSTANTS.MAX_CANDIDATE_SAMPLES) {
        break;
      }
      if (row.output_json === null) {
        continue;
      }
      if (!isValidJsonString(row.args_json) || !isValidJsonString(row.output_json)) {
        continue;
      }
      if (
        containsSensitiveSampleSecret(row.args_json) ||
        containsSensitiveSampleSecret(row.output_json)
      ) {
        continue;
      }
      const sampleInputsEntry = readRunSampleInputs(row.run_id);
      if (sampleInputsEntry.kind === "sensitive") {
        continue;
      }
      samples.push({
        argsJson: row.args_json,
        outputJson: row.output_json,
        runId: row.run_id,
        createdAt: row.created_at,
        ...(sampleInputsEntry.inputs !== undefined ? { inputs: sampleInputsEntry.inputs } : {}),
      });
    }

    candidates.push({
      name: toolName,
      description: tool.description,
      argsSchema: tool.argsSchema,
      code: tool.code,
      codeHash,
      stats: {
        totalCalls,
        successCalls,
        failureCalls,
        avgDurationMs,
        helpedRuns,
      },
      samples,
    });
  }

  return {
    domain,
    candidates,
  };
}

export function markToolGraduatedAtomic(
  sql: SqlQueryFn,
  domain: string,
  input: MarkToolGraduatedInput,
  nowIso: string,
): MarkToolGraduatedResult {
  const runningRows = sql<{ readonly run_id: string }>`
    SELECT run_id FROM runs WHERE status = 'running' LIMIT 1
  `;
  const runningRow = runningRows[0];
  if (runningRow !== undefined) {
    return {
      ok: false,
      reason: "run_in_progress",
      message: `Cannot mark tool "${input.toolName}" as graduated while run "${runningRow.run_id}" is running.`,
    };
  }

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

  const activeHarness = parseHarnessTree(activeRow.harness_json, activeRow.version);
  const activeCustomTools = activeHarness.customTools ?? {};
  const existingTool = Object.hasOwn(activeCustomTools, input.toolName)
    ? activeCustomTools[input.toolName]
    : undefined;
  if (existingTool === undefined) {
    return {
      ok: false,
      reason: "tool_not_found",
      message: `Custom tool "${input.toolName}" was not found in active harness v${activeRow.version}.`,
    };
  }

  const actualCodeHash = computeSha256Hex(existingTool.code);
  if (actualCodeHash !== input.expectedCodeHash) {
    return {
      ok: false,
      reason: "code_hash_mismatch",
      message: `Custom tool "${input.toolName}" codeHash mismatch: expected "${input.expectedCodeHash}", actual "${actualCodeHash}".`,
    };
  }

  const removeTool = input.removeFromCustomTools !== false;
  if (!removeTool && existingTool.graduated === true) {
    return {
      ok: false,
      reason: "already_graduated",
      message: `Custom tool "${input.toolName}" is already marked as graduated in active harness v${activeRow.version}.`,
    };
  }

  const nextCustomTools: Record<string, HarnessCustomTool> = {};
  for (const key of Object.keys(activeCustomTools)) {
    const tool = Object.hasOwn(activeCustomTools, key) ? activeCustomTools[key] : undefined;
    if (tool === undefined) {
      continue;
    }
    if (key === input.toolName) {
      if (!removeTool) {
        setOwnProperty(nextCustomTools, key, {
          description: tool.description,
          argsSchema: tool.argsSchema,
          code: tool.code,
          graduated: true,
        });
      }
      continue;
    }
    setOwnProperty(nextCustomTools, key, tool);
  }

  const nextHarness: HarnessTree = {
    system: activeHarness.system,
    skills: activeHarness.skills,
    hooks: activeHarness.hooks,
    customTools: nextCustomTools,
  };

  const validation = validateHarness(nextHarness);
  if (!validation.ok) {
    throw new Error(
      `Graduating tool "${input.toolName}" produced an invalid harness: ${validation.issues.map((i) => i.message).join("; ")}`,
    );
  }

  const diff = diffHarnesses(activeHarness, nextHarness);
  const prNote = input.prUrl !== undefined ? `Graduation PR: ${input.prUrl}` : "";
  const editsMd =
    prNote.length > 0
      ? diff.editsMd.length > 0
        ? `${diff.editsMd}\n\n${prNote}`
        : prNote
      : diff.editsMd;

  const previousVersion = activeRow.version;
  const newVersion = previousVersion + 1;
  const nextHarnessJson = JSON.stringify(nextHarness);
  const editsJson = JSON.stringify(diff.changes);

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
      ${previousVersion},
      NULL,
      1,
      ${nextHarnessJson},
      ${editsMd},
      ${editsJson},
      ${nowIso}
    )
  `;

  pruneStaleCustomToolHistory(sql, nextHarness);

  return {
    ok: true,
    domain,
    toolName: input.toolName,
    previousVersion,
    newVersion,
    graduatedAt: nowIso,
  };
}
