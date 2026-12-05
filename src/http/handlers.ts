import type { Context } from "hono";
import { AGENT_CONSTANTS } from "../agent";
import type { HttpEnv } from "./middleware";
import {
  errorResponse,
  HTTP_BODY_LIMITS,
  jsonResponse,
  readJsonBodyWithByteLimit,
  runLocationHeader,
} from "./responses";
import {
  parseBooleanQueryParam,
  parseIntQueryParam,
  parseNumberQueryParam,
  validateConfigPatchBody,
  validateEnqueueTaskBody,
  validateMarkToolGraduatedBody,
  validateRunIdParam,
  validateToolNameParam,
} from "./validators";

export async function handleEnqueueTask(c: Context<HttpEnv, string>): Promise<Response> {
  const bodyResult = await readJsonBodyWithByteLimit(
    c.req.raw,
    HTTP_BODY_LIMITS.MAX_TASK_BODY_BYTES,
  );
  if (!bodyResult.ok) {
    return errorResponse(bodyResult.status, bodyResult.code, bodyResult.message);
  }

  const inputValidation = validateEnqueueTaskBody(bodyResult.data);
  if (!inputValidation.ok) {
    return errorResponse(400, inputValidation.code, inputValidation.message);
  }

  const agent = await c.var.getAgent();
  const enqueued = await agent.enqueueTask(inputValidation.value);

  return jsonResponse(enqueued, 202, runLocationHeader(c.var.domain, enqueued.runId));
}

export async function handleListRuns(c: Context<HttpEnv, string>): Promise<Response> {
  const searchParams = new URL(c.req.url).searchParams;
  const limitValidation = parseIntQueryParam(
    searchParams,
    "limit",
    AGENT_CONSTANTS.DEFAULT_RUNS_LIMIT,
    AGENT_CONSTANTS.MIN_RUNS_LIMIT,
    AGENT_CONSTANTS.MAX_RUNS_LIMIT,
  );
  if (!limitValidation.ok) {
    return errorResponse(400, limitValidation.code, limitValidation.message);
  }

  const agent = await c.var.getAgent();
  const result = await agent.listRuns({ limit: limitValidation.value });
  return jsonResponse(result, 200);
}

export async function handleGetRun(c: Context<HttpEnv, string>): Promise<Response> {
  const runIdValidation = validateRunIdParam(c.req.param("runId") ?? "");
  if (!runIdValidation.ok) {
    return errorResponse(400, runIdValidation.code, runIdValidation.message);
  }

  const searchParams = new URL(c.req.url).searchParams;
  const includeStepsValidation = parseBooleanQueryParam(searchParams, "includeSteps", false);
  if (!includeStepsValidation.ok) {
    return errorResponse(400, includeStepsValidation.code, includeStepsValidation.message);
  }

  const agent = await c.var.getAgent();
  const run = await agent.getRun(runIdValidation.value, {
    includeSteps: includeStepsValidation.value,
  });
  if (run === null) {
    return errorResponse(
      404,
      "RUN_NOT_FOUND",
      `Run "${runIdValidation.value}" was not found in domain "${c.var.domain}".`,
    );
  }

  return jsonResponse(run, 200);
}

export async function handleGetHarness(c: Context<HttpEnv, string>): Promise<Response> {
  const searchParams = new URL(c.req.url).searchParams;
  const limitValidation = parseIntQueryParam(
    searchParams,
    "limit",
    AGENT_CONSTANTS.DEFAULT_HARNESS_LIMIT,
    AGENT_CONSTANTS.MIN_HARNESS_LIMIT,
    AGENT_CONSTANTS.MAX_HARNESS_LIMIT,
  );
  if (!limitValidation.ok) {
    return errorResponse(400, limitValidation.code, limitValidation.message);
  }

  const includeHarnessValidation = parseBooleanQueryParam(searchParams, "includeHarness", false);
  if (!includeHarnessValidation.ok) {
    return errorResponse(400, includeHarnessValidation.code, includeHarnessValidation.message);
  }

  const agent = await c.var.getAgent();
  const result = await agent.getHarness({
    limit: limitValidation.value,
    includeHarness: includeHarnessValidation.value,
  });
  return jsonResponse(result, 200);
}

export async function handleGetLibrary(c: Context<HttpEnv, string>): Promise<Response> {
  const searchParams = new URL(c.req.url).searchParams;
  const limitValidation = parseIntQueryParam(
    searchParams,
    "limit",
    AGENT_CONSTANTS.DEFAULT_LIBRARY_LIMIT,
    AGENT_CONSTANTS.MIN_LIBRARY_LIMIT,
    AGENT_CONSTANTS.MAX_LIBRARY_LIMIT,
  );
  if (!limitValidation.ok) {
    return errorResponse(400, limitValidation.code, limitValidation.message);
  }

  const agent = await c.var.getAgent();
  const result = await agent.getLibrary({ limit: limitValidation.value });
  return jsonResponse(result, 200);
}

export async function handleGetConfig(c: Context<HttpEnv, string>): Promise<Response> {
  const agent = await c.var.getAgent();
  const result = await agent.getConfig();
  return jsonResponse(result, 200);
}

export async function handlePatchConfig(c: Context<HttpEnv, string>): Promise<Response> {
  const bodyResult = await readJsonBodyWithByteLimit(
    c.req.raw,
    HTTP_BODY_LIMITS.MAX_CONFIG_BODY_BYTES,
  );
  if (!bodyResult.ok) {
    return errorResponse(bodyResult.status, bodyResult.code, bodyResult.message);
  }

  const patchValidation = validateConfigPatchBody(bodyResult.data);
  if (!patchValidation.ok) {
    return errorResponse(400, patchValidation.code, patchValidation.message);
  }

  const agent = await c.var.getAgent();
  const result = await agent.updateConfig(patchValidation.value);
  return jsonResponse(result, 200);
}

export async function handleGetToolCandidates(c: Context<HttpEnv, string>): Promise<Response> {
  const searchParams = new URL(c.req.url).searchParams;
  const minSuccessesValidation = parseIntQueryParam(
    searchParams,
    "minSuccesses",
    AGENT_CONSTANTS.DEFAULT_MIN_SUCCESSES,
    AGENT_CONSTANTS.MIN_SUCCESSES_MIN,
    AGENT_CONSTANTS.MIN_SUCCESSES_MAX,
  );
  if (!minSuccessesValidation.ok) {
    return errorResponse(400, minSuccessesValidation.code, minSuccessesValidation.message);
  }

  const maxFailureRateValidation = parseNumberQueryParam(
    searchParams,
    "maxFailureRate",
    AGENT_CONSTANTS.DEFAULT_MAX_FAILURE_RATE,
    0,
    1,
  );
  if (!maxFailureRateValidation.ok) {
    return errorResponse(400, maxFailureRateValidation.code, maxFailureRateValidation.message);
  }

  const agent = await c.var.getAgent();
  const result = await agent.getToolCandidates({
    minSuccesses: minSuccessesValidation.value,
    maxFailureRate: maxFailureRateValidation.value,
  });
  return jsonResponse(result, 200);
}

export async function handleMarkToolGraduated(c: Context<HttpEnv, string>): Promise<Response> {
  const toolNameValidation = validateToolNameParam(c.req.param("toolName") ?? "");
  if (!toolNameValidation.ok) {
    return errorResponse(400, toolNameValidation.code, toolNameValidation.message);
  }

  const bodyResult = await readJsonBodyWithByteLimit(
    c.req.raw,
    HTTP_BODY_LIMITS.MAX_GRADUATE_BODY_BYTES,
  );
  if (!bodyResult.ok) {
    return errorResponse(bodyResult.status, bodyResult.code, bodyResult.message);
  }

  const bodyValidation = validateMarkToolGraduatedBody(bodyResult.data);
  if (!bodyValidation.ok) {
    return errorResponse(400, bodyValidation.code, bodyValidation.message);
  }

  const agent = await c.var.getAgent();
  const result = await agent.markToolGraduated({
    toolName: toolNameValidation.value,
    ...bodyValidation.value,
  });

  if (!result.ok) {
    if (result.reason === "tool_not_found") {
      return errorResponse(404, "TOOL_NOT_FOUND", result.message);
    }
    return errorResponse(409, "CONFLICT", result.message);
  }

  return jsonResponse(
    {
      domain: result.domain,
      toolName: result.toolName,
      previousVersion: result.previousVersion,
      newVersion: result.newVersion,
      graduatedAt: result.graduatedAt,
    },
    200,
  );
}
