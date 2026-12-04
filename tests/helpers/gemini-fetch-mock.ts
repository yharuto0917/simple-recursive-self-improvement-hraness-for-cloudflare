import { vi } from "vitest";
import { IMPROVER_TOOL_NAMES, type ImproverToolName } from "../../src/improver";
import {
  combineRunTokenUsage,
  type RunTokenUsage,
  SHARED_PREFIX_ACK_TEXT,
  summarizeTokenUsages,
  type TokenUsage,
} from "../../src/llm";
import { SHARED_IMPROVER_SYSTEM_INSTRUCTION } from "../../src/prompts";

export const GEMINI_API_ORIGIN = "https://generativelanguage.googleapis.com/";

const MODEL_PATH_REGEX = /\/models\/([^/:?]+):generateContent(?:[?#]|$)/;
const TASK_PROMPT_SOLVER_LEGACY_REGEX = /^## Task\n([\s\S]*?)\n\n## Available Input Files/;
const TASK_PROMPT_IMPROVER_REGEX =
  /<untrusted_data kind="task_prompt">\n([\s\S]*?)\n<\/untrusted_data>/;
const IMPROVER_CONTEXT_OPEN_PREFIX = "<improver_context>\n";
const IMPROVER_CONTEXT_CLOSE_SUFFIX = "\n</improver_context>";
const IMPROVER_TOOL_NAME_SET: ReadonlySet<string> = new Set<string>(
  Object.values(IMPROVER_TOOL_NAMES),
);

export type GeminiRequestKind = "tool-turn" | "unified-improver" | "json";
export type ImproverRoleKind = "inv" | "dom" | "compose" | "reflect" | "other";

export interface GeminiUsageMetadata {
  readonly promptTokenCount: number;
  readonly cachedContentTokenCount?: number;
  readonly candidatesTokenCount: number;
  readonly thoughtsTokenCount?: number;
  readonly totalTokenCount?: number;
}

export interface RecordedGeminiRequest {
  readonly index: number;
  readonly url: string;
  readonly pathname: string;
  readonly method: string;
  readonly model: string;
  readonly kind: GeminiRequestKind;
  readonly improverRole: ImproverRoleKind | null;
  readonly expectedImproverToolName: ImproverToolName | null;
  readonly systemInstruction: string;
  readonly prompt: string;
  readonly sharedPrefix: string | null;
  readonly rolePrompt: string | null;
  readonly harnessInstructions: string | null;
  readonly taskPrompt: string | null;
  readonly turnIndex: number;
  readonly toolNames: readonly string[];
  readonly toolCallingMode: string | null;
  readonly inputPrefixContents: readonly unknown[];
  readonly rawBody: Readonly<Record<string, unknown>>;
  readonly contents: readonly unknown[];
}

export interface MockFunctionCallSpec {
  readonly id?: string;
  readonly name: string;
  readonly args?: Readonly<Record<string, unknown>>;
}

export interface MockToolTurnResponseOptions {
  readonly text?: string;
  readonly functionCalls?: readonly MockFunctionCallSpec[];
  readonly thoughtText?: string;
  readonly thoughtSignature?: string;
  readonly finishReason?: string;
  readonly usageMetadata: GeminiUsageMetadata;
}

export interface DeferredGate {
  readonly entered: Promise<void>;
  isEntered(): boolean;
  isReleased(): boolean;
  wait(): Promise<void>;
  release(): void;
  reject(error: unknown): void;
}

export type GeminiMockHandler = (req: RecordedGeminiRequest) => Response | Promise<Response>;

export interface GeminiFetchMockHandle extends Disposable {
  readonly requests: readonly RecordedGeminiRequest[];
  trackGate(gate: DeferredGate): DeferredGate;
  restore(): void;
}

export interface KeepBaseMockOptions {
  readonly gateFirstSolverCall?: boolean;
  readonly gatePredicate?: (req: RecordedGeminiRequest) => DeferredGate | undefined;
  readonly solverUsage?: GeminiUsageMetadata;
  readonly improverUsage?: GeminiUsageMetadata;
  readonly summaryPrefix?: string;
}

export interface KeepBaseGeminiMockHandle extends GeminiFetchMockHandle {
  readonly firstGate?: DeferredGate;
}

export const DEFAULT_KEEP_BASE_SOLVER_USAGE: GeminiUsageMetadata = Object.freeze({
  promptTokenCount: 120,
  cachedContentTokenCount: 0,
  candidatesTokenCount: 30,
  thoughtsTokenCount: 10,
});

export const DEFAULT_KEEP_BASE_IMPROVER_USAGE: GeminiUsageMetadata = Object.freeze({
  promptTokenCount: 240,
  cachedContentTokenCount: 120,
  candidatesTokenCount: 40,
  thoughtsTokenCount: 20,
});

const DEFAULT_API_ERROR_STATUS: Readonly<Record<number, string>> = Object.freeze({
  400: "INVALID_ARGUMENT",
  401: "UNAUTHENTICATED",
  403: "PERMISSION_DENIED",
  404: "NOT_FOUND",
  429: "RESOURCE_EXHAUSTED",
  500: "INTERNAL",
  503: "UNAVAILABLE",
});

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function resolveRequestUrl(input: RequestInfo | URL): string {
  if (typeof input === "string") {
    return input;
  }
  if (input instanceof URL) {
    return input.toString();
  }
  return input.url;
}

function resolveRequestMethod(input: RequestInfo | URL, init?: RequestInit): string {
  if (typeof init?.method === "string" && init.method.length > 0) {
    return init.method.toUpperCase();
  }
  if (input instanceof Request) {
    return input.method.toUpperCase();
  }
  return "GET";
}

async function readRequestBodyText(input: RequestInfo | URL, init?: RequestInit): Promise<string> {
  const body = init?.body;
  if (typeof body === "string") {
    return body;
  }
  if (body instanceof Uint8Array) {
    return new TextDecoder().decode(body);
  }
  if (body instanceof ArrayBuffer) {
    return new TextDecoder().decode(new Uint8Array(body));
  }
  if (input instanceof Request) {
    return await input.clone().text();
  }
  return "";
}

function extractTextFromPartsContainer(container: unknown): string {
  if (!isRecord(container) || !Array.isArray(container.parts)) {
    return "";
  }
  let text = "";
  for (const part of container.parts) {
    if (isRecord(part) && typeof part.text === "string") {
      text += part.text;
    }
  }
  return text;
}

function hasFunctionCallPart(container: unknown): boolean {
  if (!isRecord(container) || !Array.isArray(container.parts)) {
    return false;
  }
  return container.parts.some((p) => isRecord(p) && p.functionCall !== undefined);
}

function hasFunctionResponsePart(container: unknown): boolean {
  if (!isRecord(container) || !Array.isArray(container.parts)) {
    return false;
  }
  return container.parts.some((p) => isRecord(p) && p.functionResponse !== undefined);
}

function extractDeclaredToolNames(rawBody: Readonly<Record<string, unknown>>): readonly string[] {
  if (!Array.isArray(rawBody.tools)) {
    return [];
  }
  const names: string[] = [];
  for (const toolEntry of rawBody.tools) {
    if (!isRecord(toolEntry) || !Array.isArray(toolEntry.functionDeclarations)) {
      continue;
    }
    for (const decl of toolEntry.functionDeclarations) {
      if (isRecord(decl) && typeof decl.name === "string") {
        names.push(decl.name);
      }
    }
  }
  return names;
}

function extractToolCallingMode(rawBody: Readonly<Record<string, unknown>>): string | null {
  if (!isRecord(rawBody.toolConfig)) {
    return null;
  }
  const fnConfig = rawBody.toolConfig.functionCallingConfig;
  if (!isRecord(fnConfig) || typeof fnConfig.mode !== "string") {
    return null;
  }
  return fnConfig.mode;
}

function hasSharedPrefixJsonTail(contents: readonly unknown[]): boolean {
  if (contents.length < 3 || (contents.length - 3) % 2 !== 0) {
    return false;
  }
  const sharedTurn = contents[contents.length - 3];
  const ackTurn = contents[contents.length - 2];
  const roleTurn = contents[contents.length - 1];
  if (!isRecord(sharedTurn) || !isRecord(ackTurn) || !isRecord(roleTurn)) {
    return false;
  }
  if (sharedTurn.role !== "user" || ackTurn.role !== "model" || roleTurn.role !== "user") {
    return false;
  }
  return extractTextFromPartsContainer(ackTurn) === SHARED_PREFIX_ACK_TEXT;
}

function findImproverContextTurnIndex(contents: readonly unknown[]): number {
  if (contents.length < 3) {
    return -1;
  }
  const candidateIdx = contents.length - 3;
  const ctxTurn = contents[candidateIdx];
  const ackTurn = contents[candidateIdx + 1];
  const deltaTurn = contents[candidateIdx + 2];
  if (!isRecord(ctxTurn) || !isRecord(ackTurn) || !isRecord(deltaTurn)) {
    return -1;
  }
  if (ctxTurn.role !== "user" || ackTurn.role !== "model" || deltaTurn.role !== "user") {
    return -1;
  }
  if (
    hasFunctionResponsePart(ctxTurn) ||
    hasFunctionCallPart(ackTurn) ||
    hasFunctionResponsePart(deltaTurn)
  ) {
    return -1;
  }
  const ctxText = extractTextFromPartsContainer(ctxTurn);
  if (
    ctxText.startsWith(IMPROVER_CONTEXT_OPEN_PREFIX) &&
    ctxText.endsWith(IMPROVER_CONTEXT_CLOSE_SUFFIX)
  ) {
    return candidateIdx;
  }
  return -1;
}

function findHarnessInstructionsTurnIndex(contents: readonly unknown[]): number {
  for (let i = 2; i < contents.length; i += 2) {
    const prevModel = contents[i - 1];
    const currUser = contents[i];
    if (!isRecord(prevModel) || !isRecord(currUser)) {
      return -1;
    }
    if (prevModel.role !== "model" || currUser.role !== "user") {
      return -1;
    }
    if (hasFunctionCallPart(prevModel) || hasFunctionResponsePart(currUser)) {
      return -1;
    }
    const text = extractTextFromPartsContainer(currUser);
    if (text.startsWith("<harness_instructions>\n")) {
      return i;
    }
  }
  return -1;
}

export function extractModelFromGeminiUrl(url: string): string {
  const parsed = new URL(url);
  const match = MODEL_PATH_REGEX.exec(parsed.pathname);
  if (match === null || match[1] === undefined) {
    throw new Error(`Unable to extract Gemini model name from URL "${url}".`);
  }
  return decodeURIComponent(match[1]);
}

function detectImproverRole(prompt: string): ImproverRoleKind {
  if (prompt.includes("## Role Directive: INV ")) {
    return "inv";
  }
  if (prompt.includes("## Role Directive: DOM ")) {
    return "dom";
  }
  if (prompt.includes("## Role Directive: Compose ")) {
    return "compose";
  }
  if (prompt.includes("## Role Directive: Reflect ")) {
    return "reflect";
  }
  return "other";
}

function resolveExpectedImproverToolName(role: ImproverRoleKind): ImproverToolName | null {
  switch (role) {
    case "inv":
    case "dom":
      return IMPROVER_TOOL_NAMES.PROPOSE;
    case "compose":
      return IMPROVER_TOOL_NAMES.COMPOSE;
    case "reflect":
      return IMPROVER_TOOL_NAMES.REFLECT;
    case "other":
      return null;
  }
}

function extractSharedPrefixFromImproverContext(contextText: string): string {
  const inner =
    contextText.startsWith(IMPROVER_CONTEXT_OPEN_PREFIX) &&
    contextText.endsWith(IMPROVER_CONTEXT_CLOSE_SUFFIX)
      ? contextText.slice(
          IMPROVER_CONTEXT_OPEN_PREFIX.length,
          contextText.length - IMPROVER_CONTEXT_CLOSE_SUFFIX.length,
        )
      : contextText;
  const sysPrefix = `${SHARED_IMPROVER_SYSTEM_INSTRUCTION}\n\n`;
  if (inner.startsWith(sysPrefix)) {
    return inner.slice(sysPrefix.length);
  }
  return inner;
}

function extractTaskPromptFromSolverPrompt(prompt: string): string | null {
  const legacyMatch = TASK_PROMPT_SOLVER_LEGACY_REGEX.exec(prompt);
  if (legacyMatch?.[1] !== undefined) {
    return legacyMatch[1];
  }
  const lastUntrustedClose = prompt.lastIndexOf("</untrusted_data>");
  const searchFrom = Math.max(lastUntrustedClose, 0);
  const availableIdx = prompt.indexOf("## Available Input Files\n", searchFrom);
  if (availableIdx === -1) {
    return null;
  }
  const taskMarker = "\n\n## Task\n";
  const taskIdx = prompt.indexOf(taskMarker, availableIdx);
  if (taskIdx === -1) {
    return null;
  }
  return prompt.slice(taskIdx + taskMarker.length);
}

function extractTaskPrompt(kind: GeminiRequestKind, prompt: string): string | null {
  if (kind === "tool-turn") {
    return extractTaskPromptFromSolverPrompt(prompt);
  }
  const match = TASK_PROMPT_IMPROVER_REGEX.exec(prompt);
  return match?.[1] ?? null;
}

export function extractSharedPrefixFromImproverPrompt(
  prompt: string,
  role: Exclude<ImproverRoleKind, "other">,
): string {
  let marker: string;
  switch (role) {
    case "inv":
      marker = "\n\n## Role Directive: INV ";
      break;
    case "dom":
      marker = "\n\n## Role Directive: DOM ";
      break;
    case "compose":
      marker = "\n\n## Probe Comparison";
      break;
    case "reflect":
      marker = "\n\n## Candidate Decision & Final Rollout Observation";
      break;
  }

  const idx = prompt.indexOf(marker);
  if (idx === -1) {
    throw new Error(`Could not locate marker "${marker}" in ${role} improver prompt.`);
  }
  return prompt.slice(0, idx);
}

export function usageMetadataToTokenUsage(meta: GeminiUsageMetadata): TokenUsage {
  return {
    promptTokens: meta.promptTokenCount,
    cachedContentTokens: meta.cachedContentTokenCount ?? 0,
    outputTokens: meta.candidatesTokenCount,
    thoughtTokens: meta.thoughtsTokenCount ?? 0,
  };
}

export function expectedKeepBaseRunTokenUsage(options?: {
  readonly solverUsage?: GeminiUsageMetadata;
  readonly improverUsage?: GeminiUsageMetadata;
}): RunTokenUsage {
  const solverMeta = options?.solverUsage ?? DEFAULT_KEEP_BASE_SOLVER_USAGE;
  const improverMeta = options?.improverUsage ?? DEFAULT_KEEP_BASE_IMPROVER_USAGE;

  const solver = summarizeTokenUsages([usageMetadataToTokenUsage(solverMeta)]);
  // Keep-base default mock returns no-op patches for both INV and DOM -> 2 improver calls, compose skipped (0 tokens)
  const improver = summarizeTokenUsages([
    usageMetadataToTokenUsage(improverMeta),
    usageMetadataToTokenUsage(improverMeta),
  ]);
  return combineRunTokenUsage(solver, improver);
}

const GATE_POLL_INTERVAL_MS = 10;

async function pollUntil(
  predicate: () => boolean,
  timeoutMs: number,
  label: string,
): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!predicate()) {
    if (Date.now() >= deadline) {
      throw new Error(`Timed out waiting for deferred gate (${label}) after ${timeoutMs}ms.`);
    }
    await new Promise<void>((resolve) => {
      setTimeout(resolve, GATE_POLL_INTERVAL_MS);
    });
  }
}

export function createDeferredGate(timeoutMs = 15_000): DeferredGate {
  let enteredFlag = false;
  let releasedFlag = false;
  let hasRejection = false;
  let rejectionError: unknown;

  return {
    get entered(): Promise<void> {
      // Poll in the caller's own workerd IoContext so cross-context Promise resolution never stalls.
      return pollUntil(() => enteredFlag, timeoutMs, "entered");
    },
    isEntered(): boolean {
      return enteredFlag;
    },
    isReleased(): boolean {
      return releasedFlag;
    },
    async wait(): Promise<void> {
      enteredFlag = true;
      await pollUntil(() => releasedFlag, timeoutMs, "released");
      if (hasRejection) {
        throw rejectionError;
      }
    },
    release(): void {
      if (releasedFlag) {
        return;
      }
      releasedFlag = true;
    },
    reject(error: unknown): void {
      if (releasedFlag) {
        return;
      }
      hasRejection = true;
      rejectionError = error;
      releasedFlag = true;
    },
  };
}

function buildUsageMetadataBody(meta: GeminiUsageMetadata): Record<string, number> {
  const cached = meta.cachedContentTokenCount ?? 0;
  const thoughts = meta.thoughtsTokenCount ?? 0;
  const total =
    meta.totalTokenCount ?? meta.promptTokenCount + meta.candidatesTokenCount + thoughts;
  return {
    promptTokenCount: meta.promptTokenCount,
    ...(meta.cachedContentTokenCount !== undefined ? { cachedContentTokenCount: cached } : {}),
    candidatesTokenCount: meta.candidatesTokenCount,
    ...(meta.thoughtsTokenCount !== undefined ? { thoughtsTokenCount: thoughts } : {}),
    totalTokenCount: total,
  };
}

export function buildGeminiToolTurnResponse(options: MockToolTurnResponseOptions): Response {
  const parts: Record<string, unknown>[] = [];

  if (options.thoughtText !== undefined) {
    parts.push({
      thought: true,
      text: options.thoughtText,
      ...(options.thoughtSignature !== undefined
        ? { thoughtSignature: options.thoughtSignature }
        : {}),
    });
  }

  if (options.text !== undefined && options.text.length > 0) {
    parts.push({ text: options.text });
  }

  const calls = options.functionCalls ?? [];
  for (let idx = 0; idx < calls.length; idx += 1) {
    const call = calls[idx];
    if (call === undefined) {
      continue;
    }
    const attachSig =
      idx === 0 && options.thoughtText === undefined && options.thoughtSignature !== undefined;
    parts.push({
      functionCall: {
        ...(call.id !== undefined ? { id: call.id } : {}),
        name: call.name,
        args: call.args ?? {},
      },
      ...(attachSig ? { thoughtSignature: options.thoughtSignature } : {}),
    });
  }

  if (parts.length === 0) {
    parts.push({ text: "" });
  }

  return new Response(
    JSON.stringify({
      candidates: [
        {
          finishReason: options.finishReason ?? "STOP",
          content: {
            role: "model",
            parts,
          },
        },
      ],
      usageMetadata: buildUsageMetadataBody(options.usageMetadata),
    }),
    {
      status: 200,
      headers: { "content-type": "application/json" },
    },
  );
}

export function buildGeminiJsonResponse(
  payload: unknown,
  usageMetadata: GeminiUsageMetadata,
): Response {
  return new Response(
    JSON.stringify({
      candidates: [
        {
          finishReason: "STOP",
          content: {
            role: "model",
            parts: [{ text: JSON.stringify(payload) }],
          },
        },
      ],
      usageMetadata: buildUsageMetadataBody(usageMetadata),
    }),
    {
      status: 200,
      headers: { "content-type": "application/json" },
    },
  );
}

export function buildGeminiImproverResponse(
  req: RecordedGeminiRequest,
  payload: Readonly<Record<string, unknown>>,
  usageMetadata: GeminiUsageMetadata,
): Response {
  if (req.kind === "unified-improver") {
    if (req.expectedImproverToolName === null) {
      throw new Error(
        `Cannot build unified-improver response without expectedImproverToolName (role=${String(req.improverRole)}).`,
      );
    }
    return buildGeminiToolTurnResponse({
      functionCalls: [
        {
          id: `fc-${req.expectedImproverToolName}-${req.index}`,
          name: req.expectedImproverToolName,
          args: payload,
        },
      ],
      usageMetadata,
    });
  }
  return buildGeminiJsonResponse(payload, usageMetadata);
}

export function buildGeminiErrorResponse(
  status: number,
  message: string,
  apiStatus?: string,
): Response {
  const resolvedStatus = apiStatus ?? DEFAULT_API_ERROR_STATUS[status] ?? "ERROR";
  return new Response(
    JSON.stringify({
      error: {
        code: status,
        message,
        status: resolvedStatus,
      },
    }),
    {
      status,
      headers: { "content-type": "application/json" },
    },
  );
}

export function installGeminiFetchMock(handler: GeminiMockHandler): GeminiFetchMockHandle {
  const originalFetch = globalThis.fetch;
  const recorded: RecordedGeminiRequest[] = [];
  const trackedGates = new Set<DeferredGate>();
  let restored = false;

  const spy = vi
    .spyOn(globalThis, "fetch")
    .mockImplementation(async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
      const url = resolveRequestUrl(input);
      if (!url.startsWith(GEMINI_API_ORIGIN)) {
        return await Reflect.apply(originalFetch, globalThis, [input, init]);
      }

      const parsedUrl = new URL(url);
      const method = resolveRequestMethod(input, init);
      const model = extractModelFromGeminiUrl(url);
      const rawText = await readRequestBodyText(input, init);
      let rawBody: Record<string, unknown> = {};
      if (rawText.trim().length > 0) {
        const parsed: unknown = JSON.parse(rawText);
        if (isRecord(parsed)) {
          rawBody = parsed;
        }
      }

      const systemInstruction = extractTextFromPartsContainer(rawBody.systemInstruction);
      const contents = Array.isArray(rawBody.contents) ? rawBody.contents : [];
      const generationConfig = isRecord(rawBody.generationConfig)
        ? rawBody.generationConfig
        : undefined;
      const toolNames = extractDeclaredToolNames(rawBody);
      const toolCallingMode = extractToolCallingMode(rawBody);
      const hasImproverTools = toolNames.some((name) => IMPROVER_TOOL_NAME_SET.has(name));
      const improverContextIndex =
        generationConfig?.responseMimeType !== "application/json" && hasImproverTools
          ? findImproverContextTurnIndex(contents)
          : -1;

      const kind: GeminiRequestKind =
        generationConfig?.responseMimeType === "application/json"
          ? "json"
          : improverContextIndex !== -1
            ? "unified-improver"
            : "tool-turn";

      let prompt: string;
      let sharedPrefix: string | null = null;
      let rolePrompt: string | null = null;
      let harnessInstructions: string | null = null;
      let improverRole: ImproverRoleKind | null = null;
      let expectedImproverToolName: ImproverToolName | null = null;
      let taskPrompt: string | null = null;
      let turnIndex = 0;
      let inputPrefixContents: readonly unknown[] = [];

      if (kind === "json") {
        if (hasSharedPrefixJsonTail(contents)) {
          const tailStart = contents.length - 3;
          inputPrefixContents = contents.slice(0, tailStart);
          sharedPrefix = extractTextFromPartsContainer(contents[tailStart]);
          rolePrompt = extractTextFromPartsContainer(contents[tailStart + 2]);
          prompt = `${sharedPrefix}\n\n${rolePrompt}`;
          improverRole = detectImproverRole(rolePrompt);
          expectedImproverToolName = resolveExpectedImproverToolName(improverRole);
          taskPrompt = extractTaskPrompt(kind, sharedPrefix);
        } else {
          prompt = extractTextFromPartsContainer(contents[0]);
          rolePrompt = prompt;
          improverRole = detectImproverRole(prompt);
          expectedImproverToolName = resolveExpectedImproverToolName(improverRole);
          taskPrompt = extractTaskPrompt(kind, prompt);
        }
      } else if (kind === "unified-improver") {
        inputPrefixContents = contents.slice(0, improverContextIndex);
        const contextText = extractTextFromPartsContainer(contents[improverContextIndex]);
        sharedPrefix = extractSharedPrefixFromImproverContext(contextText);
        rolePrompt = extractTextFromPartsContainer(contents[improverContextIndex + 2]);
        prompt = `${sharedPrefix}\n\n${rolePrompt}`;
        improverRole = detectImproverRole(rolePrompt);
        expectedImproverToolName = resolveExpectedImproverToolName(improverRole);
        taskPrompt = extractTaskPrompt(kind, sharedPrefix);
      } else {
        const harnessIndex = findHarnessInstructionsTurnIndex(contents);
        if (harnessIndex !== -1) {
          inputPrefixContents = contents.slice(0, harnessIndex);
          prompt = extractTextFromPartsContainer(contents[harnessIndex - 2]);
          harnessInstructions = extractTextFromPartsContainer(contents[harnessIndex]);
          turnIndex = Math.floor(Math.max(0, contents.length - (harnessIndex + 1)) / 2);
        } else {
          prompt = extractTextFromPartsContainer(contents[0]);
          turnIndex = Math.floor(Math.max(0, contents.length - 1) / 2);
        }
        taskPrompt = extractTaskPrompt(kind, prompt);
      }

      const req: RecordedGeminiRequest = {
        index: recorded.length,
        url,
        pathname: parsedUrl.pathname,
        method,
        model,
        kind,
        improverRole,
        expectedImproverToolName,
        systemInstruction,
        prompt,
        sharedPrefix,
        rolePrompt,
        harnessInstructions,
        taskPrompt,
        turnIndex,
        toolNames,
        toolCallingMode,
        inputPrefixContents,
        rawBody,
        contents,
      };
      recorded.push(req);

      return await handler(req);
    });

  const restore = (): void => {
    if (restored) {
      return;
    }
    restored = true;
    for (const gate of trackedGates) {
      gate.release();
    }
    trackedGates.clear();
    spy.mockRestore();
  };

  return {
    requests: recorded,
    trackGate(gate: DeferredGate): DeferredGate {
      trackedGates.add(gate);
      return gate;
    },
    restore,
    [Symbol.dispose](): void {
      restore();
    },
  };
}

export function installKeepBaseGeminiMock(options?: KeepBaseMockOptions): KeepBaseGeminiMockHandle {
  const solverUsage = options?.solverUsage ?? DEFAULT_KEEP_BASE_SOLVER_USAGE;
  const improverUsage = options?.improverUsage ?? DEFAULT_KEEP_BASE_IMPROVER_USAGE;
  const summaryPrefix = options?.summaryPrefix ?? "Keep-base rollout completed";
  const firstGate = options?.gateFirstSolverCall === true ? createDeferredGate() : undefined;

  let firstSolverGated = false;

  const baseHandle = installGeminiFetchMock(async (req): Promise<Response> => {
    if (req.kind === "tool-turn" && firstGate !== undefined && !firstSolverGated) {
      firstSolverGated = true;
      await firstGate.wait();
    } else if (options?.gatePredicate !== undefined) {
      const gate = options.gatePredicate(req);
      if (gate !== undefined) {
        baseHandle.trackGate(gate);
        await gate.wait();
      }
    }

    if (req.kind === "tool-turn") {
      const taskLabel = req.taskPrompt ?? `call-${req.index}`;
      return buildGeminiToolTurnResponse({
        text: `Submitting deliverable for: ${taskLabel}`,
        functionCalls: [
          {
            id: `fc-submit-${req.index}`,
            name: "submit_deliverable",
            args: { summary: `${summaryPrefix}: ${taskLabel}` },
          },
        ],
        usageMetadata: solverUsage,
      });
    }

    if (req.improverRole === "inv" || req.improverRole === "dom") {
      return buildGeminiImproverResponse(
        req,
        {
          hypothesis: "Base harness already satisfies observed task behavior.",
          patch: {
            rationale: "No changes required.",
            system: null,
            skillOps: [],
            hookOps: [],
          },
        },
        improverUsage,
      );
    }

    if (req.improverRole === "compose") {
      return buildGeminiImproverResponse(
        req,
        {
          decision: "KEEP_BASE",
          reasoning: "No improvements over base harness.",
          patch: null,
        },
        improverUsage,
      );
    }

    return buildGeminiImproverResponse(
      req,
      {
        adoptCandidate: false,
        adoptReasoning: "Keep base harness.",
        attributions: [],
        libraryAction: "NO_ENTRY",
        libraryEntry: null,
      },
      improverUsage,
    );
  });

  if (firstGate !== undefined) {
    baseHandle.trackGate(firstGate);
  }

  return {
    requests: baseHandle.requests,
    ...(firstGate !== undefined ? { firstGate } : {}),
    trackGate: baseHandle.trackGate,
    restore: baseHandle.restore,
    [Symbol.dispose](): void {
      baseHandle.restore();
    },
  };
}
