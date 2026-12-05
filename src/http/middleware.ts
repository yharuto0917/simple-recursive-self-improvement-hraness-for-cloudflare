import { getAgentByName } from "agents";
import type { ErrorHandler, Handler, MiddlewareHandler, NotFoundHandler } from "hono";
import type { DomainHarnessAgent } from "../agent";
import { allowHeader, errorResponse, toErrorResponse } from "./responses";
import { validateDomainParam } from "./validators";

export type DomainAgentStub = Pick<
  DomainHarnessAgent,
  | "enqueueTask"
  | "listRuns"
  | "getRun"
  | "getHarness"
  | "getLibrary"
  | "getConfig"
  | "updateConfig"
  | "getToolCandidates"
  | "markToolGraduated"
>;
export type ResolveDomainAgent = () => Promise<DomainAgentStub>;

export interface HttpVariables {
  readonly domain: string;
  readonly getAgent: ResolveDomainAgent;
}

export interface HttpEnv {
  Bindings: Env;
  Variables: HttpVariables;
}

export const requireDomainAgent: MiddlewareHandler<HttpEnv> = async (c, next) => {
  const rawDomain = c.req.param("domain") ?? "";
  const domainValidation = validateDomainParam(rawDomain);
  if (!domainValidation.ok) {
    return errorResponse(400, domainValidation.code, domainValidation.message);
  }

  const domain = domainValidation.value;
  let cachedAgent: DomainAgentStub | undefined;

  c.set("domain", domain);
  c.set("getAgent", async () => {
    if (cachedAgent === undefined) {
      cachedAgent = await getAgentByName(c.env.DOMAIN_HARNESS_AGENT, domain);
    }
    return cachedAgent;
  });

  await next();
};

export function methodNotAllowed(...allowedMethods: readonly string[]): Handler<HttpEnv> {
  const headers = allowHeader(allowedMethods);
  return (c) =>
    errorResponse(
      405,
      "METHOD_NOT_ALLOWED",
      `Method "${c.req.method}" is not allowed for "${c.req.path}".`,
      headers,
    );
}

export const handleNotFound: NotFoundHandler<HttpEnv> = (c) =>
  errorResponse(404, "NOT_FOUND", `Route "${c.req.path}" was not found.`);

export const handleHttpError: ErrorHandler<HttpEnv> = (err) => toErrorResponse(err);
