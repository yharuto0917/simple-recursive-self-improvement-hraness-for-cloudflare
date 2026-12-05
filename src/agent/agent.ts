import { Agent } from "agents";
import type { WorkflowStatus } from "agents/workflows";
import type { RunConfigPatch } from "../harness";
import { listStaticCustomToolNames } from "../tools";
import {
  buildDomainConfigResponse,
  resolveDefaultConfig,
  resolveLeaseTimeoutMs,
  toRunConfigOverrides,
  validateDomainConfigPatch,
  validateTaskConfigPatch,
} from "./config";
import {
  copyStringRecord,
  extractScheduledRunId,
  formatErrorMessage,
  isPlainRecord,
  isRunPhaseStep,
  isRunStepName,
  validateCommitPayload,
  validateLimit,
  validateMaxFailureRate,
} from "./mappers";
import {
  claimNextQueuedRun,
  commitRunResultAtomic,
  failRunningRun,
  getHarnessSnapshot,
  getRunDetail,
  getRunExecutionContextSnapshot,
  insertQueuedRun,
  isRunStillRunning,
  listLibraryEntries,
  listRunSummaries,
  listToolCandidates,
  markToolGraduatedAtomic,
  readDomainConfigRow,
  readRunQueueState,
  recordDispatchFailure,
  snapshotReconcileTarget,
  updateRunningStepProgress,
  upsertDomainConfig,
  upsertRunStepAndAggregateTokens,
} from "./repository";
import { initializeAgentSchemaAndSeed, type SqlParam, type SqlQueryFn } from "./schema";
import {
  AGENT_CONSTANTS,
  type CommitRunAck,
  type CommitRunResultPayload,
  type DomainConfigResponse,
  type EnqueueTaskInput,
  type EnqueueTaskResponse,
  type GetHarnessOptions,
  type GetHarnessResponse,
  type GetLibraryOptions,
  type GetLibraryResponse,
  type GetRunOptions,
  type GetToolCandidatesOptions,
  type GetToolCandidatesResponse,
  type HarnessWorkflowParams,
  type ListRunsOptions,
  type ListRunsResponse,
  type MarkToolGraduatedInput,
  type MarkToolGraduatedResult,
  type ReconcileActiveRunPayload,
  type RunDetailResponse,
  type RunExecutionContext,
  type RunStepName,
} from "./types";

export class DomainHarnessAgent extends Agent<Env> {
  override async onStart(): Promise<void> {
    const nowIso = new Date().toISOString();
    const hasPendingRuns = this.runInTx((sql) => initializeAgentSchemaAndSeed(sql, nowIso));
    if (hasPendingRuns) {
      await this.schedule(
        AGENT_CONSTANTS.RECOVERY_DELAY_SECONDS,
        "reconcileActiveRun",
        {},
        { idempotent: true },
      );
    }
  }

  private async ensureInitialized(): Promise<void> {
    await this.lifecycle.start();
  }

  private runInTx<T>(fn: (sql: SqlQueryFn) => T): T {
    const querySql: SqlQueryFn = <Row = Record<string, SqlParam>>(
      strings: TemplateStringsArray,
      ...values: SqlParam[]
    ): Row[] => this.sql<Row>(strings, ...values);
    return this.ctx.storage.transactionSync(() => fn(querySql));
  }

  private async cancelWatchdogForRun(runId: string): Promise<void> {
    const schedules = await this.listSchedules();
    for (const schedule of schedules) {
      if (
        schedule.callback === "reconcileActiveRun" &&
        extractScheduledRunId(schedule.payload) === runId
      ) {
        await this.cancelSchedule(schedule.id);
      }
    }
  }

  private async cancelPumpQueueSchedules(): Promise<void> {
    const schedules = await this.listSchedules();
    for (const schedule of schedules) {
      if (schedule.callback === "pumpQueue") {
        await this.cancelSchedule(schedule.id);
      }
    }
  }

  async enqueueTask(input: EnqueueTaskInput): Promise<EnqueueTaskResponse> {
    await this.ensureInitialized();

    if (typeof input.taskId !== "string" || input.taskId.trim().length === 0) {
      throw new Error("enqueueTask requires a non-empty string taskId.");
    }
    if (typeof input.prompt !== "string" || input.prompt.trim().length === 0) {
      throw new Error("enqueueTask requires a non-empty string prompt.");
    }

    const requestPatch = validateTaskConfigPatch(input.config);
    const sanitizedFiles = copyStringRecord(input.files, "files");
    const defaults = resolveDefaultConfig(this.env);
    const runId = `run_${crypto.randomUUID()}`;
    const createdAt = new Date().toISOString();
    const inputJson = JSON.stringify({
      prompt: input.prompt,
      files: sanitizedFiles,
    });

    const inserted = this.runInTx((sql) =>
      insertQueuedRun(sql, {
        runId,
        taskId: input.taskId,
        inputJson,
        defaults,
        requestPatch,
        createdAt,
      }),
    );

    await this.pumpQueue();

    const currentState = this.runInTx((sql) => readRunQueueState(sql, runId, inserted.seq));

    return {
      runId,
      domain: this.name,
      taskId: input.taskId,
      status: currentState.status,
      queuePosition: currentState.queuePosition,
      effectiveConfig: inserted.effectiveConfig,
      createdAt,
    };
  }

  async listRuns(options?: ListRunsOptions): Promise<ListRunsResponse> {
    await this.ensureInitialized();

    const limit = validateLimit(
      options?.limit,
      AGENT_CONSTANTS.DEFAULT_RUNS_LIMIT,
      AGENT_CONSTANTS.MIN_RUNS_LIMIT,
      AGENT_CONSTANTS.MAX_RUNS_LIMIT,
      "limit",
    );

    const runs = this.runInTx((sql) => listRunSummaries(sql, limit));
    return {
      domain: this.name,
      count: runs.length,
      runs,
    };
  }

  async getRun(runId: string, options?: GetRunOptions): Promise<RunDetailResponse | null> {
    await this.ensureInitialized();
    const includeSteps = options?.includeSteps === true;
    return this.runInTx((sql) => getRunDetail(sql, this.name, runId, includeSteps));
  }

  async getHarness(options?: GetHarnessOptions): Promise<GetHarnessResponse> {
    await this.ensureInitialized();

    const limit = validateLimit(
      options?.limit,
      AGENT_CONSTANTS.DEFAULT_HARNESS_LIMIT,
      AGENT_CONSTANTS.MIN_HARNESS_LIMIT,
      AGENT_CONSTANTS.MAX_HARNESS_LIMIT,
      "limit",
    );
    const includeHarness = options?.includeHarness === true;

    return this.runInTx((sql) => getHarnessSnapshot(sql, this.name, limit, includeHarness));
  }

  async getLibrary(options?: GetLibraryOptions): Promise<GetLibraryResponse> {
    await this.ensureInitialized();

    const limit = validateLimit(
      options?.limit,
      AGENT_CONSTANTS.DEFAULT_LIBRARY_LIMIT,
      AGENT_CONSTANTS.MIN_LIBRARY_LIMIT,
      AGENT_CONSTANTS.MAX_LIBRARY_LIMIT,
      "limit",
    );

    const entries = this.runInTx((sql) => listLibraryEntries(sql, limit));
    return {
      domain: this.name,
      count: entries.length,
      entries,
    };
  }

  async getConfig(): Promise<DomainConfigResponse> {
    await this.ensureInitialized();
    const row = this.runInTx((sql) => readDomainConfigRow(sql));
    return buildDomainConfigResponse(
      this.name,
      this.env,
      toRunConfigOverrides(row),
      row?.updated_at ?? null,
    );
  }

  async updateConfig(patch: RunConfigPatch): Promise<DomainConfigResponse> {
    await this.ensureInitialized();
    const validatedPatch = validateDomainConfigPatch(patch);
    const nowIso = new Date().toISOString();
    const nextOverrides = this.runInTx((sql) => upsertDomainConfig(sql, validatedPatch, nowIso));
    return buildDomainConfigResponse(this.name, this.env, nextOverrides, nowIso);
  }

  async getToolCandidates(options?: GetToolCandidatesOptions): Promise<GetToolCandidatesResponse> {
    await this.ensureInitialized();

    const minSuccesses = validateLimit(
      options?.minSuccesses,
      AGENT_CONSTANTS.DEFAULT_MIN_SUCCESSES,
      AGENT_CONSTANTS.MIN_SUCCESSES_MIN,
      AGENT_CONSTANTS.MIN_SUCCESSES_MAX,
      "minSuccesses",
    );
    const maxFailureRate = validateMaxFailureRate(
      options?.maxFailureRate,
      AGENT_CONSTANTS.DEFAULT_MAX_FAILURE_RATE,
      "maxFailureRate",
    );
    const staticToolNames = new Set(listStaticCustomToolNames());

    return this.runInTx((sql) =>
      listToolCandidates(sql, this.name, { minSuccesses, maxFailureRate }, staticToolNames),
    );
  }

  async markToolGraduated(input: MarkToolGraduatedInput): Promise<MarkToolGraduatedResult> {
    await this.ensureInitialized();

    if (typeof input.toolName !== "string" || input.toolName.trim().length === 0) {
      throw new Error("markToolGraduated requires a non-empty string toolName.");
    }
    if (typeof input.expectedCodeHash !== "string" || input.expectedCodeHash.trim().length === 0) {
      throw new Error("markToolGraduated requires a non-empty string expectedCodeHash.");
    }

    const nowIso = new Date().toISOString();
    return this.runInTx((sql) => markToolGraduatedAtomic(sql, this.name, input, nowIso));
  }

  async getRunExecutionContext(runId: string): Promise<RunExecutionContext> {
    await this.ensureInitialized();
    return this.runInTx((sql) => getRunExecutionContextSnapshot(sql, this.name, runId));
  }

  async saveRunStep(runId: string, stepName: RunStepName, payload: unknown): Promise<void> {
    await this.ensureInitialized();

    if (!isRunStepName(stepName)) {
      throw new Error(`Invalid run step name "${String(stepName)}" for run "${runId}".`);
    }

    const payloadJson = JSON.stringify(payload);
    if (payloadJson === undefined) {
      throw new Error(
        `Step payload for "${stepName}" on run "${runId}" must be JSON-serializable and defined.`,
      );
    }

    const nowMs = Date.now();
    const nowIso = new Date(nowMs).toISOString();
    const renewedLeaseExpiresAt = nowMs + resolveLeaseTimeoutMs(this.env);
    this.runInTx((sql) =>
      upsertRunStepAndAggregateTokens(
        sql,
        runId,
        stepName,
        payloadJson,
        nowIso,
        renewedLeaseExpiresAt,
      ),
    );
  }

  async commitRunResult(runId: string, payload: CommitRunResultPayload): Promise<CommitRunAck> {
    await this.ensureInitialized();
    validateCommitPayload(runId, payload);
    const nowIso = new Date().toISOString();
    return this.runInTx((sql) => commitRunResultAtomic(sql, runId, payload, nowIso));
  }

  async pumpQueue(): Promise<void> {
    await this.ensureInitialized();

    const leaseTimeoutMs = resolveLeaseTimeoutMs(this.env);
    const nowMs = Date.now();

    // Phase 1: Atomically claim oldest queued run inside transactionSync (sync only, no await).
    const claimed = this.runInTx((sql) =>
      claimNextQueuedRun(sql, this.name, nowMs, leaseTimeoutMs),
    );
    if (claimed === null) {
      return;
    }

    // Phase 2: Async I/O outside transactionSync to launch the Workflow instance.
    try {
      const workflowParams: HarnessWorkflowParams = {
        runId: claimed.runId,
        domain: this.name,
      };
      await this.runWorkflow(AGENT_CONSTANTS.WORKFLOW_BINDING_NAME, workflowParams, {
        id: claimed.runId,
        agentBinding: AGENT_CONSTANTS.AGENT_BINDING_NAME,
        metadata: {
          domain: this.name,
          runId: claimed.runId,
          taskId: claimed.taskId,
        },
      });
    } catch (error: unknown) {
      const errorMessage = formatErrorMessage(error, "Failed to start HarnessWorkflow");
      const nowIso = new Date().toISOString();
      const outcome = this.runInTx((sql) =>
        recordDispatchFailure(sql, claimed.runId, claimed.dispatchAttempts, errorMessage, nowIso),
      );

      if (outcome.shouldRetry) {
        // Cancel any in-flight/pending pumpQueue job first so idempotent schedule() creates a fresh
        // future job instead of deduplicating onto an executing job that will be deleted on return.
        await this.cancelPumpQueueSchedules();
        await this.schedule(
          AGENT_CONSTANTS.DISPATCH_RETRY_DELAY_SECONDS,
          "pumpQueue",
          {},
          { idempotent: true },
        );
        return;
      }

      if (outcome.transitionedToFailed) {
        await this.pumpQueue();
      }
      return;
    }

    const stillRunning = this.runInTx((sql) => isRunStillRunning(sql, claimed.runId));
    if (stillRunning) {
      await this.schedule(
        AGENT_CONSTANTS.WATCHDOG_DELAY_SECONDS,
        "reconcileActiveRun",
        { runId: claimed.runId },
        { idempotent: true },
      );
    }
  }

  override async onWorkflowProgress(
    _workflowName: string,
    workflowId: string,
    progress: unknown,
  ): Promise<void> {
    if (!isPlainRecord(progress) || !isRunPhaseStep(progress.step)) {
      return;
    }

    const step = progress.step;
    const nowMs = Date.now();
    const nowIso = new Date(nowMs).toISOString();
    const renewedLeaseExpiresAt = nowMs + resolveLeaseTimeoutMs(this.env);
    this.runInTx((sql) =>
      updateRunningStepProgress(sql, workflowId, step, nowIso, renewedLeaseExpiresAt),
    );
  }

  override async onWorkflowComplete(
    _workflowName: string,
    workflowId: string,
    _result?: unknown,
  ): Promise<void> {
    const nowIso = new Date().toISOString();

    // Failsafe BEFORE cancelling watchdog: never leave an uncommitted completed workflow holding the running lock.
    this.runInTx((sql) =>
      failRunningRun(sql, workflowId, "Workflow completed without commit", nowIso),
    );

    await this.cancelWatchdogForRun(workflowId);
    await this.pumpQueue();
  }

  override async onWorkflowError(
    _workflowName: string,
    workflowId: string,
    error: string,
  ): Promise<void> {
    const errorMessage = formatErrorMessage(error, "Workflow failed with an unknown error");
    const nowIso = new Date().toISOString();

    this.runInTx((sql) => failRunningRun(sql, workflowId, errorMessage, nowIso));
    await this.cancelWatchdogForRun(workflowId);
    await this.pumpQueue();
  }

  async reconcileActiveRun(payload?: ReconcileActiveRunPayload): Promise<void> {
    await this.ensureInitialized();

    const targetRunId = extractScheduledRunId(payload);
    const snapshot = this.runInTx((sql) => snapshotReconcileTarget(sql, targetRunId));

    if (snapshot.kind === "noop") {
      return;
    }

    if (snapshot.kind === "pump_queued") {
      await this.pumpQueue();
      return;
    }

    const activeRun = snapshot.run;
    const workflowId = activeRun.workflow_id ?? activeRun.run_id;
    const leaseExpired =
      activeRun.lease_expires_at !== null && Date.now() > activeRun.lease_expires_at;

    let workflowStatus: WorkflowStatus | "unknown" = "unknown";
    let workflowErrorDetail: string | null = null;

    try {
      const statusResult = await this.getWorkflowStatus(
        AGENT_CONSTANTS.WORKFLOW_BINDING_NAME,
        workflowId,
      );
      workflowStatus = statusResult.status;
      if (statusResult.error?.message) {
        workflowErrorDetail = statusResult.error.message;
      }
    } catch (error: unknown) {
      workflowStatus = "unknown";
      workflowErrorDetail = formatErrorMessage(error, "Failed to query workflow status");
    }

    const isTerminalAbnormal =
      workflowStatus === "errored" ||
      workflowStatus === "terminated" ||
      workflowStatus === "unknown";
    const isCompleteUncommitted = workflowStatus === "complete";
    const shouldFail = leaseExpired || isTerminalAbnormal || isCompleteUncommitted;

    if (shouldFail) {
      // Re-verify run is still running after async getWorkflowStatus to avoid racing with commitRunResult.
      const stillRunningBeforeTerminate = this.runInTx((sql) =>
        isRunStillRunning(sql, activeRun.run_id),
      );
      if (!stillRunningBeforeTerminate) {
        return;
      }

      try {
        await this.terminateWorkflow(workflowId);
      } catch (error: unknown) {
        console.warn(
          `[DomainHarnessAgent:${this.name}] Best-effort terminateWorkflow failed for run "${activeRun.run_id}" (workflow status "${workflowStatus}"): ${formatErrorMessage(error, "unknown error")}`,
        );
      }

      let failureReason: string;
      if (leaseExpired) {
        failureReason = `Run lease expired (workflow status: ${workflowStatus})`;
      } else if (isCompleteUncommitted) {
        failureReason = "Workflow completed without commit";
      } else {
        failureReason =
          workflowErrorDetail !== null
            ? `Workflow entered "${workflowStatus}" state: ${workflowErrorDetail}`
            : `Workflow entered "${workflowStatus}" state`;
      }

      const nowIso = new Date().toISOString();
      const transitionedToFailed = this.runInTx((sql) =>
        failRunningRun(sql, activeRun.run_id, failureReason, nowIso),
      );

      if (transitionedToFailed) {
        await this.cancelWatchdogForRun(activeRun.run_id);
        await this.pumpQueue();
      }
      return;
    }

    const stillRunning = this.runInTx((sql) => isRunStillRunning(sql, activeRun.run_id));
    if (stillRunning) {
      // Cancel the currently-executing watchdog job first so idempotent schedule() inserts a
      // fresh 60s job instead of deduplicating onto the in-flight job deleted upon return.
      await this.cancelWatchdogForRun(activeRun.run_id);
      await this.schedule(
        AGENT_CONSTANTS.WATCHDOG_DELAY_SECONDS,
        "reconcileActiveRun",
        { runId: activeRun.run_id },
        { idempotent: true },
      );
    }
  }
}
