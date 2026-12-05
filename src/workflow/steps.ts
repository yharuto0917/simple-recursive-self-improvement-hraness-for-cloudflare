import { NonRetryableError } from "cloudflare:workflows";
import type { Content, FunctionDeclaration } from "@google/genai";
import type { AgentWorkflowStep } from "agents/workflows";
import type { DomainHarnessAgent } from "../agent";
import {
  buildImproverInputFilesPrefixContents,
  buildSharedInputPrefixContents,
  computeInputFileInlineStatuses,
  EXECUTOR_FUNCTION_DECLARATIONS,
  type InputInlineStatus,
  type RolloutResult,
  runRollout,
} from "../executor";
import type { HarnessTree } from "../harness";
import {
  type ComposeResult,
  composeHarness,
  IMPROVER_FUNCTION_DECLARATIONS,
  type ProposeResult,
  proposeHarness,
  type ReflectEvaluation,
  reflectOnRollout,
  type UnifiedImproverPoolConfig,
} from "../improver";
import { createGeminiLlmClient, type LlmClient } from "../llm";
import { STATIC_UNIFIED_SYSTEM_INSTRUCTION } from "../prompts";
import { createToolSandboxRunner } from "../sandbox/runner";
import type { CustomToolSandboxRunner } from "../sandbox/types";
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
  ROLLOUT_SOFT_MAX_DURATION_MS,
  ROLLOUT_STEP_CONFIG,
  type RunStepName,
  WORKFLOW_STEP_NAMES,
  type WorkflowRunContextState,
  type WorkflowStepName,
  type WorkflowStepPolicy,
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

export const UNIFIED_FUNCTION_DECLARATIONS: readonly FunctionDeclaration[] = Object.freeze([
  ...EXECUTOR_FUNCTION_DECLARATIONS,
  ...IMPROVER_FUNCTION_DECLARATIONS,
]);

export function isUnifiedCachePoolEnabled(ctxState: WorkflowRunContextState): boolean {
  return ctxState.config.solverModel === ctxState.config.improverModel;
}

function createStepLlmClient(env: Env): LlmClient {
  const apiKey = typeof env.GEMINI_API_KEY === "string" ? env.GEMINI_API_KEY : "";
  return createGeminiLlmClient(apiKey);
}

function createStepSandboxRunner(env: Env, domain: string): CustomToolSandboxRunner | undefined {
  if (env.TOOL_SANDBOX === undefined || env.TOOL_SANDBOX === null) {
    return undefined;
  }
  return createToolSandboxRunner(env.TOOL_SANDBOX, domain);
}

async function resolveRunInputFiles(
  agent: HarnessAgentStub,
  ctxState: WorkflowRunContextState,
): Promise<Readonly<Record<string, string>>> {
  return ctxState.filesOmitted
    ? (await agent.getRunExecutionContext(ctxState.runId)).input.files
    : ctxState.input.files;
}

interface ResolvedImproverInputs {
  readonly unifiedPool?: UnifiedImproverPoolConfig;
  readonly inputPrefixContents?: readonly Content[];
  readonly inputInlineStatus?: Readonly<Record<string, InputInlineStatus>>;
}

async function resolveImproverInputs(
  agent: HarnessAgentStub,
  ctxState: WorkflowRunContextState,
): Promise<ResolvedImproverInputs> {
  if (isUnifiedCachePoolEnabled(ctxState)) {
    const inputs = await resolveRunInputFiles(agent, ctxState);
    return {
      unifiedPool: {
        systemInstruction: STATIC_UNIFIED_SYSTEM_INSTRUCTION,
        tools: UNIFIED_FUNCTION_DECLARATIONS,
        inputPrefixContents: buildSharedInputPrefixContents(ctxState.input.prompt, inputs),
      },
    };
  }

  if (Object.keys(ctxState.inputFileLengths).length === 0) {
    return {};
  }

  const inputInlineStatus = computeInputFileInlineStatuses(ctxState.inputFileLengths);
  const hasAnyInlinedFile = Object.values(inputInlineStatus).some((status) => status === "inlined");
  if (!hasAnyInlinedFile) {
    // Avoid an unnecessary DO RPC when every input file exceeds the inline threshold,
    // while still annotating Section 3 so the Improver knows those files were omitted.
    return { inputInlineStatus };
  }

  const inputs = await resolveRunInputFiles(agent, ctxState);
  const inputPrefixContents = buildImproverInputFilesPrefixContents(inputs);
  return {
    ...(inputPrefixContents.length > 0 ? { inputPrefixContents } : {}),
    inputInlineStatus,
  };
}

export function runLlmStep<T extends Rpc.Serializable<T>>(
  step: AgentWorkflowStep,
  name: string,
  fn: () => Promise<T>,
  stepConfig: WorkflowStepPolicy = LLM_STEP_CONFIG,
): Promise<T> {
  return step.do(name, stepConfig, async () => {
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
  return runLlmStep(
    step,
    opts.workflowStepName,
    async () => {
      const inputs = await resolveRunInputFiles(agent, opts.ctxState);
      const unified = isUnifiedCachePoolEnabled(opts.ctxState);

      const llm = createStepLlmClient(env);
      const sandboxRunner = createStepSandboxRunner(env, opts.ctxState.domain);
      const rollout = await runRollout({
        llm,
        harness: opts.harness,
        task: opts.ctxState.input.prompt,
        inputs,
        model: opts.ctxState.config.solverModel,
        maxToolTurns: opts.ctxState.config.maxToolTurns,
        maxDurationMs: ROLLOUT_SOFT_MAX_DURATION_MS,
        ...(sandboxRunner !== undefined ? { sandboxRunner } : {}),
        ...(unified
          ? {
              systemInstructionOverride: STATIC_UNIFIED_SYSTEM_INSTRUCTION,
              toolsOverride: UNIFIED_FUNCTION_DECLARATIONS,
            }
          : {}),
      });

      await agent.saveRunStep(opts.ctxState.runId, opts.runStepName, rollout);
      return projectRolloutForWorkflowState(rollout);
    },
    ROLLOUT_STEP_CONFIG,
  );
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
    const improverInputs = await resolveImproverInputs(agent, opts.ctxState);
    const sharedPrefix = buildRunSharedPrefix(
      opts.ctxState,
      opts.baseRollout,
      improverInputs.inputInlineStatus,
    );
    const result = await proposeHarness({
      llm,
      model: opts.ctxState.config.improverModel,
      role,
      baseHarness: opts.ctxState.baseHarness,
      sharedPrefix,
      ...(improverInputs.inputPrefixContents !== undefined
        ? { inputPrefixContents: improverInputs.inputPrefixContents }
        : {}),
      ...(improverInputs.unifiedPool !== undefined
        ? { unifiedPool: improverInputs.unifiedPool }
        : {}),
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
    const improverInputs = await resolveImproverInputs(agent, opts.ctxState);
    const sharedPrefix = buildRunSharedPrefix(
      opts.ctxState,
      opts.baseRollout,
      improverInputs.inputInlineStatus,
    );
    const result = await composeHarness({
      llm,
      model: opts.ctxState.config.improverModel,
      baseHarness: opts.ctxState.baseHarness,
      sharedPrefix,
      baseRollout: opts.baseRollout,
      invResult: opts.invResult,
      invRollout: opts.invRollout,
      domResult: opts.domResult,
      domRollout: opts.domRollout,
      ...(improverInputs.inputPrefixContents !== undefined
        ? { inputPrefixContents: improverInputs.inputPrefixContents }
        : {}),
      ...(improverInputs.unifiedPool !== undefined
        ? { unifiedPool: improverInputs.unifiedPool }
        : {}),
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
    const improverInputs = await resolveImproverInputs(agent, opts.ctxState);
    const sharedPrefix = buildRunSharedPrefix(
      opts.ctxState,
      opts.baseRollout,
      improverInputs.inputInlineStatus,
    );
    const result = await reflectOnRollout({
      llm,
      model: opts.ctxState.config.improverModel,
      sharedPrefix,
      composeResult: opts.composeResult,
      baseRollout: opts.baseRollout,
      finalRollout: opts.finalRollout,
      ...(improverInputs.inputPrefixContents !== undefined
        ? { inputPrefixContents: improverInputs.inputPrefixContents }
        : {}),
      ...(improverInputs.unifiedPool !== undefined
        ? { unifiedPool: improverInputs.unifiedPool }
        : {}),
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
