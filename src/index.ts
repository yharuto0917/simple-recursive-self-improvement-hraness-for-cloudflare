import { AgentWorkflow, type AgentWorkflowEvent, type AgentWorkflowStep } from "agents/workflows";
import { Hono } from "hono";
import type { DomainHarnessAgent, HarnessWorkflowParams, HarnessWorkflowProgress } from "./agent";
import type { RolloutResult } from "./executor";
import {
  type HttpEnv,
  handleEnqueueTask,
  handleGetConfig,
  handleGetHarness,
  handleGetLibrary,
  handleGetRun,
  handleHttpError,
  handleListRuns,
  handleNotFound,
  handlePatchConfig,
  methodNotAllowed,
  requireDomainAgent,
} from "./http";
import { createEmptyTokenUsageSummary } from "./llm";

export { DomainHarnessAgent } from "./agent";

const STUB_RETRY_DELAY_MS = 500;

function createMinimalStubRollout(): RolloutResult {
  return {
    status: "submitted",
    submitted: true,
    finalSummary: "Stub rollout completed.",
    artifacts: {},
    trajectory: "",
    metrics: {
      turns: 0,
      toolCalls: 0,
      toolErrors: 0,
      hookBlocks: 0,
      loadedSkills: [],
      compactionCount: 0,
      tokenUsage: createEmptyTokenUsageSummary(),
    },
  };
}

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
      await step.do(
        "stub-execute",
        { retries: { limit: 1, delay: STUB_RETRY_DELAY_MS } },
        async () => {
          await this.agent.getRunExecutionContext(runId);
          await this.agent.saveRunStep(runId, "base-rollout", createMinimalStubRollout());
        },
      );
      await step.do("step-6-commit", async () => {
        await this.agent.commitRunResult(runId, {
          decision: "keep_base",
          composeDecision: "KEEP_BASE",
          deliverableStepName: "base-rollout",
          candidateHarness: null,
          diff: null,
          reflection: null,
          libraryAction: "NO_ENTRY",
          libraryEntry: null,
        });
      });
      await step.reportComplete({ runId, decision: "keep_base" });
    } catch (err: unknown) {
      await step.reportError(err instanceof Error ? err.message : String(err));
      throw err;
    }
  }
}

const app = new Hono<HttpEnv>();

app
  .post("/domains/:domain/tasks", requireDomainAgent, handleEnqueueTask)
  .all("/domains/:domain/tasks", methodNotAllowed("POST"))
  .get("/domains/:domain/runs", requireDomainAgent, handleListRuns)
  .all("/domains/:domain/runs", methodNotAllowed("GET"))
  .get("/domains/:domain/runs/:runId", requireDomainAgent, handleGetRun)
  .all("/domains/:domain/runs/:runId", methodNotAllowed("GET"))
  .get("/domains/:domain/harness", requireDomainAgent, handleGetHarness)
  .all("/domains/:domain/harness", methodNotAllowed("GET"))
  .get("/domains/:domain/library", requireDomainAgent, handleGetLibrary)
  .all("/domains/:domain/library", methodNotAllowed("GET"))
  .get("/domains/:domain/config", requireDomainAgent, handleGetConfig)
  .patch("/domains/:domain/config", requireDomainAgent, handlePatchConfig)
  .all("/domains/:domain/config", methodNotAllowed("GET", "PATCH"));

app.notFound(handleNotFound);
app.onError(handleHttpError);

export default {
  fetch: (request: Request, env: Env, ctx: ExecutionContext): Response | Promise<Response> =>
    app.fetch(request, env, ctx),
} satisfies ExportedHandler<Env>;
