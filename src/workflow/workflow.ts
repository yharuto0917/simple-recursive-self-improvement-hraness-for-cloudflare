import { AgentWorkflow, type AgentWorkflowEvent, type AgentWorkflowStep } from "agents/workflows";
import type { DomainHarnessAgent } from "../agent";
import type { RolloutResult } from "../executor";
import type { RunDecision } from "../improver";
import {
  buildKeepBaseCommitPayload,
  buildPostReflectCommitPayload,
  formatWorkflowErrorMessage,
  shouldSkipFinalAndReflect,
} from "./state";
import {
  commitRunStep,
  executeComposeStep,
  executeProposeStep,
  executeReflectStep,
  executeRolloutStep,
  loadContextStep,
} from "./steps";
import {
  type HarnessWorkflowParams,
  type HarnessWorkflowProgress,
  WORKFLOW_STEP_NAMES,
  type WorkflowOutcomeSummary,
} from "./types";

export class HarnessWorkflow extends AgentWorkflow<
  DomainHarnessAgent,
  HarnessWorkflowParams,
  HarnessWorkflowProgress,
  Env
> {
  override async run(
    event: AgentWorkflowEvent<HarnessWorkflowParams>,
    step: AgentWorkflowStep,
  ): Promise<void> {
    const { runId } = event.payload;

    try {
      // Step 0: Load execution context; ctxState.config is the Single Source of Truth for all steps.
      const ctxState = await loadContextStep(step, this.agent, runId);

      // Step 1: Base rollout
      await this.reportProgress({ step: "base-rollout" });
      const baseRollout = await executeRolloutStep(step, this.agent, this.env, {
        workflowStepName: WORKFLOW_STEP_NAMES.BASE_ROLLOUT,
        runStepName: "base-rollout",
        ctxState,
        harness: ctxState.baseHarness,
      });

      // Step 2: Propose INV & DOM in parallel (never call reportProgress/reportComplete/sendEvent/mergeAgentState inside Promise.all)
      await this.reportProgress({ step: "propose" });
      const [invProp, domProp] = await Promise.all([
        executeProposeStep(step, this.agent, this.env, {
          branch: "inv",
          ctxState,
          baseRollout,
        }),
        executeProposeStep(step, this.agent, this.env, {
          branch: "dom",
          ctxState,
          baseRollout,
        }),
      ]);

      // Step 3: Probe rollouts for changed proposals only; reuse baseRollout for unchanged branches.
      let invRollout: RolloutResult = baseRollout;
      let domRollout: RolloutResult = baseRollout;
      if (invProp.diff.hasChanges && domProp.diff.hasChanges) {
        await this.reportProgress({ step: "probe" });
        [invRollout, domRollout] = await Promise.all([
          executeRolloutStep(step, this.agent, this.env, {
            workflowStepName: WORKFLOW_STEP_NAMES.PROBE_INV,
            runStepName: "probe-inv",
            ctxState,
            harness: invProp.harness,
          }),
          executeRolloutStep(step, this.agent, this.env, {
            workflowStepName: WORKFLOW_STEP_NAMES.PROBE_DOM,
            runStepName: "probe-dom",
            ctxState,
            harness: domProp.harness,
          }),
        ]);
      } else if (invProp.diff.hasChanges) {
        await this.reportProgress({ step: "probe" });
        invRollout = await executeRolloutStep(step, this.agent, this.env, {
          workflowStepName: WORKFLOW_STEP_NAMES.PROBE_INV,
          runStepName: "probe-inv",
          ctxState,
          harness: invProp.harness,
        });
      } else if (domProp.diff.hasChanges) {
        await this.reportProgress({ step: "probe" });
        domRollout = await executeRolloutStep(step, this.agent, this.env, {
          workflowStepName: WORKFLOW_STEP_NAMES.PROBE_DOM,
          runStepName: "probe-dom",
          ctxState,
          harness: domProp.harness,
        });
      }

      // Step 4: Compose candidate harness (skips LLM if neither INV nor DOM changed)
      await this.reportProgress({ step: "compose" });
      const composeResult = await executeComposeStep(step, this.agent, this.env, {
        ctxState,
        baseRollout,
        invResult: invProp,
        invRollout,
        domResult: domProp,
        domRollout,
      });

      // Step 5 & 6: KEEP_BASE fast path vs Final Rollout + Reflect + atomic commit
      let decision: RunDecision;
      if (shouldSkipFinalAndReflect(composeResult)) {
        const commitPayload = buildKeepBaseCommitPayload(composeResult);
        await commitRunStep(step, this.agent, runId, commitPayload);
        decision = commitPayload.decision;
      } else {
        await this.reportProgress({ step: "final-rollout" });
        const finalRollout = await executeRolloutStep(step, this.agent, this.env, {
          workflowStepName: WORKFLOW_STEP_NAMES.FINAL_ROLLOUT,
          runStepName: "final-rollout",
          ctxState,
          harness: composeResult.candidateHarness,
        });

        await this.reportProgress({ step: "reflect" });
        const reflectEval = await executeReflectStep(step, this.agent, this.env, {
          ctxState,
          baseRollout,
          composeResult,
          finalRollout,
        });

        const commitPayload = buildPostReflectCommitPayload(composeResult, reflectEval);
        await commitRunStep(step, this.agent, runId, commitPayload);
        decision = commitPayload.decision;
      }

      const outcome: WorkflowOutcomeSummary = { runId, decision };
      await step.reportComplete(outcome);
    } catch (err: unknown) {
      await step.reportError(formatWorkflowErrorMessage(err));
      throw err;
    }
  }
}
