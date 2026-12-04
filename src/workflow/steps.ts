import { NonRetryableError } from "cloudflare:workflows";
import type { AgentWorkflowStep } from "agents/workflows";
import type { DomainHarnessAgent } from "../agent";
import { type RolloutResult, runRollout } from "../executor";
import type { HarnessTree } from "../harness";
import {
  type ComposeResult,
  composeHarness,
  type ProposeResult,
  proposeHarness,
  type ReflectEvaluation,
  reflectOnRollout,
} from "../improver";
import { createGeminiLlmClient, type LlmClient } from "../llm";
import {
  buildRunSharedPrefix,
  createSkippedComposeResult,
  formatWorkflowErrorMessage,
  isNonRetryableLlmError,
  projectContextForWorkflowState,
  projectRolloutForWorkflowState,
} from "./state";
import {
  type CommitRunAck,
  type CommitRunResultPayload,
  DO_RPC_STEP_CONFIG,
  LLM_STEP_CONFIG,
  type ProposeBranch,
  type RunStepName,
  WORKFLOW_STEP_NAMES,
  type WorkflowRunContextState,
  type WorkflowStepName,
} from "./types";

export type HarnessAgentStub = DurableObjectStub<DomainHarnessAgent>;

export type RolloutRunStepName = Extract<
  RunStepName,
  "base-rollout" | "probe-inv" | "probe-dom" | "final-rollout"
>;

export interface ExecuteRolloutStepOptions {
  readonly workflowStepName: WorkflowStepName;
  readonly runStepName: RolloutRunStepName;
  readonly ctxState: WorkflowRunContextState;
  readonly harness: HarnessTree;
}

export interface ExecuteProposeStepOptions {
  readonly branch: ProposeBranch;
  readonly ctxState: WorkflowRunContextState;
  readonly baseRollout: RolloutResult;
}

export interface ExecuteComposeStepOptions {
  readonly ctxState: WorkflowRunContextState;
  readonly baseRollout: RolloutResult;
  readonly invResult: ProposeResult;
  readonly invRollout: RolloutResult;
  readonly domResult: ProposeResult;
  readonly domRollout: RolloutResult;
}

export interface ExecuteReflectStepOptions {
  readonly ctxState: WorkflowRunContextState;
  readonly baseRollout: RolloutResult;
  readonly composeResult: ComposeResult;
  readonly finalRollout: RolloutResult;
}

function createStepLlmClient(env: Env): LlmClient {
  const apiKey = typeof env.GEMINI_API_KEY === "string" ? env.GEMINI_API_KEY : "";
  return createGeminiLlmClient(apiKey);
}

export function runLlmStep<T extends Rpc.Serializable<T>>(
  step: AgentWorkflowStep,
  name: string,
  fn: () => Promise<T>,
): Promise<T> {
  return step.do(name, LLM_STEP_CONFIG, async () => {
    try {
      return await fn();
    } catch (err: unknown) {
      if (isNonRetryableLlmError(err)) {
        const message =
          err instanceof Error && err.message.trim().length > 0
            ? err.message
            : formatWorkflowErrorMessage(err);
        throw new NonRetryableError(message);
      }
      throw err;
    }
  });
}

export function loadContextStep(
  step: AgentWorkflowStep,
  agent: HarnessAgentStub,
  runId: string,
): Promise<WorkflowRunContextState> {
  return step.do(WORKFLOW_STEP_NAMES.LOAD_CONTEXT, DO_RPC_STEP_CONFIG, async () => {
    const ctx = await agent.getRunExecutionContext(runId);
    return projectContextForWorkflowState(ctx);
  });
}

export function executeRolloutStep(
  step: AgentWorkflowStep,
  agent: HarnessAgentStub,
  env: Env,
  opts: ExecuteRolloutStepOptions,
): Promise<RolloutResult> {
  return runLlmStep(step, opts.workflowStepName, async () => {
    const inputs = opts.ctxState.filesOmitted
      ? (await agent.getRunExecutionContext(opts.ctxState.runId)).input.files
      : opts.ctxState.input.files;

    const llm = createStepLlmClient(env);
    const rollout = await runRollout({
      llm,
      harness: opts.harness,
      task: opts.ctxState.input.prompt,
      inputs,
      model: opts.ctxState.config.solverModel,
      maxToolTurns: opts.ctxState.config.maxToolTurns,
    });

    await agent.saveRunStep(opts.ctxState.runId, opts.runStepName, rollout);
    return projectRolloutForWorkflowState(rollout);
  });
}

export function executeProposeStep(
  step: AgentWorkflowStep,
  agent: HarnessAgentStub,
  env: Env,
  opts: ExecuteProposeStepOptions,
): Promise<ProposeResult> {
  const workflowStepName: WorkflowStepName =
    opts.branch === "inv" ? WORKFLOW_STEP_NAMES.PROPOSE_INV : WORKFLOW_STEP_NAMES.PROPOSE_DOM;
  const runStepName: RunStepName = opts.branch === "inv" ? "propose-inv" : "propose-dom";
  const role: "INV" | "DOM" = opts.branch === "inv" ? "INV" : "DOM";

  return runLlmStep(step, workflowStepName, async () => {
    const llm = createStepLlmClient(env);
    const sharedPrefix = buildRunSharedPrefix(opts.ctxState, opts.baseRollout);
    const result = await proposeHarness({
      llm,
      model: opts.ctxState.config.improverModel,
      role,
      baseHarness: opts.ctxState.baseHarness,
      sharedPrefix,
    });

    await agent.saveRunStep(opts.ctxState.runId, runStepName, result);
    return result;
  });
}

export function executeComposeStep(
  step: AgentWorkflowStep,
  agent: HarnessAgentStub,
  env: Env,
  opts: ExecuteComposeStepOptions,
): Promise<ComposeResult> {
  if (!opts.invResult.diff.hasChanges && !opts.domResult.diff.hasChanges) {
    return step.do(WORKFLOW_STEP_NAMES.COMPOSE, DO_RPC_STEP_CONFIG, async () => {
      const result = createSkippedComposeResult(opts.ctxState.baseHarness);
      await agent.saveRunStep(opts.ctxState.runId, "compose", result);
      return result;
    });
  }

  return runLlmStep(step, WORKFLOW_STEP_NAMES.COMPOSE, async () => {
    const llm = createStepLlmClient(env);
    const sharedPrefix = buildRunSharedPrefix(opts.ctxState, opts.baseRollout);
    const result = await composeHarness({
      llm,
      model: opts.ctxState.config.improverModel,
      baseHarness: opts.ctxState.baseHarness,
      sharedPrefix,
      invResult: opts.invResult,
      invRollout: opts.invRollout,
      domResult: opts.domResult,
      domRollout: opts.domRollout,
    });

    await agent.saveRunStep(opts.ctxState.runId, "compose", result);
    return result;
  });
}

export function executeReflectStep(
  step: AgentWorkflowStep,
  agent: HarnessAgentStub,
  env: Env,
  opts: ExecuteReflectStepOptions,
): Promise<ReflectEvaluation> {
  return runLlmStep(step, WORKFLOW_STEP_NAMES.REFLECT, async () => {
    const llm = createStepLlmClient(env);
    const sharedPrefix = buildRunSharedPrefix(opts.ctxState, opts.baseRollout);
    const result = await reflectOnRollout({
      llm,
      model: opts.ctxState.config.improverModel,
      sharedPrefix,
      composeResult: opts.composeResult,
      baseRollout: opts.baseRollout,
      finalRollout: opts.finalRollout,
    });

    await agent.saveRunStep(opts.ctxState.runId, "reflect", result);
    return result;
  });
}

export function commitRunStep(
  step: AgentWorkflowStep,
  agent: HarnessAgentStub,
  runId: string,
  payload: CommitRunResultPayload,
): Promise<CommitRunAck> {
  return step.do(
    WORKFLOW_STEP_NAMES.COMMIT,
    DO_RPC_STEP_CONFIG,
    async (): Promise<CommitRunAck> => {
      const ack = await agent.commitRunResult(runId, payload);
      return {
        committed: ack.committed,
        alreadyCompleted: ack.alreadyCompleted,
        finalHarnessVersion: ack.finalHarnessVersion,
      };
    },
  );
}
