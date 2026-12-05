import { Hono } from "hono";
import {
  type HttpEnv,
  handleEnqueueTask,
  handleGetConfig,
  handleGetHarness,
  handleGetLibrary,
  handleGetRun,
  handleGetToolCandidates,
  handleHttpError,
  handleListRuns,
  handleMarkToolGraduated,
  handleNotFound,
  handlePatchConfig,
  methodNotAllowed,
  requireDomainAgent,
} from "./http";

export { DomainHarnessAgent } from "./agent";
export { ToolSandbox } from "./sandbox";
export { HarnessWorkflow } from "./workflow";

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
  .all("/domains/:domain/config", methodNotAllowed("GET", "PATCH"))
  .get("/domains/:domain/tools/candidates", requireDomainAgent, handleGetToolCandidates)
  .all("/domains/:domain/tools/candidates", methodNotAllowed("GET"))
  .post(
    "/domains/:domain/tools/:toolName/mark-graduated",
    requireDomainAgent,
    handleMarkToolGraduated,
  )
  .all("/domains/:domain/tools/:toolName/mark-graduated", methodNotAllowed("POST"));

app.notFound(handleNotFound);
app.onError(handleHttpError);

export default {
  fetch: (request: Request, env: Env, ctx: ExecutionContext): Response | Promise<Response> =>
    app.fetch(request, env, ctx),
} satisfies ExportedHandler<Env>;
