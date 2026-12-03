import {
  ApiError,
  type Content,
  type FunctionCall,
  FunctionCallingConfigMode,
  type FunctionDeclaration,
  type GenerateContentConfig,
  GoogleGenAI,
  type HttpOptions,
  type HttpRetryOptions,
  type Part,
  type Schema,
} from "@google/genai";

export interface TokenUsage {
  readonly promptTokens: number;
  readonly cachedContentTokens: number;
  readonly outputTokens: number;
  readonly thoughtTokens: number;
}

export interface TokenUsageSummary extends TokenUsage {
  readonly uncachedPromptTokens: number;
  readonly totalTokens: number;
  readonly cacheHitRate: number;
  readonly llmCalls: number;
  readonly cacheHitCalls: number;
}

export interface RunTokenUsage extends TokenUsageSummary {
  readonly solver: TokenUsageSummary;
  readonly improver: TokenUsageSummary;
}

export interface LlmToolTurnRequest {
  readonly model: string;
  readonly systemInstruction: string;
  readonly contents: readonly Content[];
  readonly functionDeclarations: readonly FunctionDeclaration[];
  readonly temperature?: number;
}

export interface LlmToolTurnResponse {
  readonly modelContent: Content;
  readonly text: string;
  readonly functionCalls: readonly FunctionCall[];
  readonly finishReason?: string;
  readonly usage: TokenUsage;
}

export interface LlmJsonRequest {
  readonly model: string;
  readonly systemInstruction: string;
  readonly prompt: string;
  readonly responseSchema: Schema;
  readonly temperature?: number;
}

export interface LlmJsonResponse {
  readonly rawText: string;
  readonly parsed: unknown;
  readonly usage: TokenUsage;
}

export interface LlmClient {
  generateToolTurn(req: LlmToolTurnRequest): Promise<LlmToolTurnResponse>;
  generateJson(req: LlmJsonRequest): Promise<LlmJsonResponse>;
}

export interface LlmApiErrorOptions {
  readonly status?: number;
  readonly retryable: boolean;
  readonly cause?: unknown;
}

export class LlmApiError extends Error {
  readonly status?: number;
  readonly retryable: boolean;
  override readonly cause?: unknown;

  constructor(message: string, options: LlmApiErrorOptions) {
    super(message, options.cause !== undefined ? { cause: options.cause } : undefined);
    this.name = "LlmApiError";
    this.status = options.status;
    this.retryable = options.retryable;
    this.cause = options.cause;
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

export interface LlmJsonParseErrorOptions {
  readonly rawText: string;
  readonly usage?: TokenUsage;
  readonly cause?: unknown;
}

export class LlmJsonParseError extends Error {
  readonly rawText: string;
  readonly usage?: TokenUsage;
  override readonly cause?: unknown;

  constructor(message: string, options: LlmJsonParseErrorOptions) {
    super(message, options.cause !== undefined ? { cause: options.cause } : undefined);
    this.name = "LlmJsonParseError";
    this.rawText = options.rawText;
    this.usage = options.usage;
    this.cause = options.cause;
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

export interface CreateGeminiLlmClientOptions {
  readonly timeoutMs?: number;
  readonly retryOptions?: HttpRetryOptions;
  readonly fetch?: HttpOptions["fetch"];
}

export const DEFAULT_GEMINI_TIMEOUT_MS = 60_000;

export const DEFAULT_GEMINI_RETRY_STATUS_CODES: readonly number[] = Object.freeze([
  408, 429, 500, 502, 503, 504,
]);

export const DEFAULT_GEMINI_RETRY_OPTIONS = Object.freeze({
  attempts: 3,
  initialDelay: 0.5,
  maxDelay: 8,
  expBase: 2,
  jitter: 1,
  httpStatusCodes: DEFAULT_GEMINI_RETRY_STATUS_CODES,
});

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function normalizeTokenCount(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
    return 0;
  }
  return value;
}

function buildTokenUsageSummary(totals: {
  readonly promptTokens: number;
  readonly cachedContentTokens: number;
  readonly outputTokens: number;
  readonly thoughtTokens: number;
  readonly llmCalls: number;
  readonly cacheHitCalls: number;
}): TokenUsageSummary {
  const promptTokens = normalizeTokenCount(totals.promptTokens);
  const cachedContentTokens = normalizeTokenCount(totals.cachedContentTokens);
  const outputTokens = normalizeTokenCount(totals.outputTokens);
  const thoughtTokens = normalizeTokenCount(totals.thoughtTokens);
  const llmCalls = normalizeTokenCount(totals.llmCalls);
  const cacheHitCalls = normalizeTokenCount(totals.cacheHitCalls);
  const uncachedPromptTokens = Math.max(0, promptTokens - cachedContentTokens);
  const totalTokens = promptTokens + outputTokens + thoughtTokens;
  const cacheHitRate =
    promptTokens > 0
      ? Math.round(Math.min(1, cachedContentTokens / promptTokens) * 10_000) / 10_000
      : 0;

  return {
    promptTokens,
    cachedContentTokens,
    outputTokens,
    thoughtTokens,
    uncachedPromptTokens,
    totalTokens,
    cacheHitRate,
    llmCalls,
    cacheHitCalls,
  };
}

export function extractTokenUsage(usageMetadata: unknown): TokenUsage {
  if (!isRecord(usageMetadata)) {
    return {
      promptTokens: 0,
      cachedContentTokens: 0,
      outputTokens: 0,
      thoughtTokens: 0,
    };
  }

  return {
    promptTokens: normalizeTokenCount(usageMetadata.promptTokenCount),
    cachedContentTokens: normalizeTokenCount(usageMetadata.cachedContentTokenCount),
    outputTokens: normalizeTokenCount(usageMetadata.candidatesTokenCount),
    thoughtTokens: normalizeTokenCount(usageMetadata.thoughtsTokenCount),
  };
}

export function createEmptyTokenUsageSummary(): TokenUsageSummary {
  return {
    promptTokens: 0,
    cachedContentTokens: 0,
    outputTokens: 0,
    thoughtTokens: 0,
    uncachedPromptTokens: 0,
    totalTokens: 0,
    cacheHitRate: 0,
    llmCalls: 0,
    cacheHitCalls: 0,
  };
}

export function summarizeTokenUsages(usages: readonly TokenUsage[]): TokenUsageSummary {
  let promptTokens = 0;
  let cachedContentTokens = 0;
  let outputTokens = 0;
  let thoughtTokens = 0;
  let cacheHitCalls = 0;

  for (const usage of usages) {
    const prompt = normalizeTokenCount(usage.promptTokens);
    const cached = normalizeTokenCount(usage.cachedContentTokens);
    const output = normalizeTokenCount(usage.outputTokens);
    const thought = normalizeTokenCount(usage.thoughtTokens);

    promptTokens += prompt;
    cachedContentTokens += cached;
    outputTokens += output;
    thoughtTokens += thought;
    if (cached > 0) {
      cacheHitCalls += 1;
    }
  }

  return buildTokenUsageSummary({
    promptTokens,
    cachedContentTokens,
    outputTokens,
    thoughtTokens,
    llmCalls: usages.length,
    cacheHitCalls,
  });
}

export function mergeTokenUsageSummaries(
  summaries: readonly TokenUsageSummary[],
): TokenUsageSummary {
  let promptTokens = 0;
  let cachedContentTokens = 0;
  let outputTokens = 0;
  let thoughtTokens = 0;
  let llmCalls = 0;
  let cacheHitCalls = 0;

  for (const summary of summaries) {
    promptTokens += normalizeTokenCount(summary.promptTokens);
    cachedContentTokens += normalizeTokenCount(summary.cachedContentTokens);
    outputTokens += normalizeTokenCount(summary.outputTokens);
    thoughtTokens += normalizeTokenCount(summary.thoughtTokens);
    llmCalls += normalizeTokenCount(summary.llmCalls);
    cacheHitCalls += normalizeTokenCount(summary.cacheHitCalls);
  }

  return buildTokenUsageSummary({
    promptTokens,
    cachedContentTokens,
    outputTokens,
    thoughtTokens,
    llmCalls,
    cacheHitCalls,
  });
}

export function createEmptyRunTokenUsage(): RunTokenUsage {
  return {
    ...createEmptyTokenUsageSummary(),
    solver: createEmptyTokenUsageSummary(),
    improver: createEmptyTokenUsageSummary(),
  };
}

export function combineRunTokenUsage(
  solver: TokenUsageSummary,
  improver: TokenUsageSummary,
): RunTokenUsage {
  const combined = mergeTokenUsageSummaries([solver, improver]);
  return {
    ...combined,
    solver,
    improver,
  };
}

export function extractHttpStatus(error: unknown): number | undefined {
  if (error instanceof ApiError) {
    return Number.isInteger(error.status) && error.status >= 100 && error.status <= 599
      ? error.status
      : undefined;
  }

  if (typeof error === "object" && error !== null && "status" in error) {
    const status = (error as { readonly status?: unknown }).status;
    if (typeof status === "number" && Number.isInteger(status) && status >= 100 && status <= 599) {
      return status;
    }
  }

  return undefined;
}

export function isRetryableHttpStatus(status: number | undefined): boolean {
  if (status === undefined) {
    return true;
  }
  if (status === 408 || status === 429) {
    return true;
  }
  if (status >= 500 && status <= 599) {
    return true;
  }
  if (status >= 400 && status <= 499) {
    return false;
  }
  return true;
}

function extractErrorMessage(error: unknown): string {
  if (error instanceof Error && error.message.trim().length > 0) {
    return error.message;
  }
  if (isRecord(error) && typeof error.message === "string" && error.message.trim().length > 0) {
    return error.message;
  }
  if (typeof error === "string" && error.trim().length > 0) {
    return error;
  }
  return "Unknown Gemini API error";
}

export function toLlmApiError(error: unknown, context?: string): LlmApiError {
  if (error instanceof LlmApiError) {
    return error;
  }

  const status = extractHttpStatus(error);
  const retryable = isRetryableHttpStatus(status);
  const detail = extractErrorMessage(error);
  const prefix = context ? `${context}: ` : "";
  const statusSuffix = status !== undefined ? ` (HTTP ${status})` : "";

  return new LlmApiError(`${prefix}${detail}${statusSuffix}`, {
    status,
    retryable,
    cause: error,
  });
}

function extractVisibleTextFromParts(parts: readonly Part[] | undefined): string {
  if (!parts || parts.length === 0) {
    return "";
  }

  let text = "";
  for (const part of parts) {
    if (typeof part.text === "string" && part.thought !== true) {
      text += part.text;
    }
  }
  return text;
}

function extractFunctionCallsFromParts(
  parts: readonly Part[] | undefined,
): readonly FunctionCall[] {
  if (!parts || parts.length === 0) {
    return [];
  }

  const calls: FunctionCall[] = [];
  for (const part of parts) {
    if (part.functionCall !== undefined) {
      calls.push(part.functionCall);
    }
  }
  return calls;
}

export function createGeminiLlmClient(
  apiKey: string,
  options?: CreateGeminiLlmClientOptions,
): LlmClient {
  const trimmedApiKey = apiKey.trim();
  if (trimmedApiKey.length === 0) {
    throw new LlmApiError("Gemini API key must not be empty.", {
      retryable: false,
    });
  }

  const retryOptions: HttpRetryOptions = {
    attempts: options?.retryOptions?.attempts ?? DEFAULT_GEMINI_RETRY_OPTIONS.attempts,
    initialDelay: options?.retryOptions?.initialDelay ?? DEFAULT_GEMINI_RETRY_OPTIONS.initialDelay,
    maxDelay: options?.retryOptions?.maxDelay ?? DEFAULT_GEMINI_RETRY_OPTIONS.maxDelay,
    expBase: options?.retryOptions?.expBase ?? DEFAULT_GEMINI_RETRY_OPTIONS.expBase,
    jitter: options?.retryOptions?.jitter ?? DEFAULT_GEMINI_RETRY_OPTIONS.jitter,
    httpStatusCodes: options?.retryOptions?.httpStatusCodes
      ? [...options.retryOptions.httpStatusCodes]
      : [...DEFAULT_GEMINI_RETRY_STATUS_CODES],
  };

  const httpOptions: HttpOptions = {
    timeout: options?.timeoutMs ?? DEFAULT_GEMINI_TIMEOUT_MS,
    retryOptions,
    ...(options?.fetch !== undefined ? { fetch: options.fetch } : {}),
  };

  const ai = new GoogleGenAI({
    apiKey: trimmedApiKey,
    httpOptions,
  });

  return {
    async generateToolTurn(req: LlmToolTurnRequest): Promise<LlmToolTurnResponse> {
      const config: GenerateContentConfig = {
        systemInstruction: req.systemInstruction,
        tools: [{ functionDeclarations: structuredClone([...req.functionDeclarations]) }],
        toolConfig: {
          functionCallingConfig: {
            mode: FunctionCallingConfigMode.AUTO,
          },
        },
        ...(req.temperature !== undefined ? { temperature: req.temperature } : {}),
      };

      let response: Awaited<ReturnType<typeof ai.models.generateContent>>;
      try {
        response = await ai.models.generateContent({
          model: req.model,
          contents: structuredClone([...req.contents]),
          config,
        });
      } catch (error: unknown) {
        throw toLlmApiError(error, "Gemini generateToolTurn failed");
      }

      const firstCandidate = response.candidates?.[0];
      const rawContent = firstCandidate?.content;
      if (!firstCandidate || !rawContent) {
        const blockReason = response.promptFeedback?.blockReason;
        const detail = blockReason
          ? `Gemini returned no candidate content (blockReason: ${blockReason}).`
          : "Gemini returned no candidate content.";
        throw new LlmApiError(detail, {
          retryable: true,
        });
      }

      const modelContent: Content =
        rawContent.role !== undefined && rawContent.role.length > 0
          ? rawContent
          : { ...rawContent, role: "model" };

      const text = extractVisibleTextFromParts(modelContent.parts);
      const functionCalls = extractFunctionCallsFromParts(modelContent.parts);
      const usage = extractTokenUsage(response.usageMetadata);

      return {
        modelContent,
        text,
        functionCalls,
        ...(firstCandidate.finishReason !== undefined
          ? { finishReason: firstCandidate.finishReason }
          : {}),
        usage,
      };
    },

    async generateJson(req: LlmJsonRequest): Promise<LlmJsonResponse> {
      const config: GenerateContentConfig = {
        systemInstruction: req.systemInstruction,
        responseMimeType: "application/json",
        responseSchema: structuredClone(req.responseSchema),
        ...(req.temperature !== undefined ? { temperature: req.temperature } : {}),
      };

      let response: Awaited<ReturnType<typeof ai.models.generateContent>>;
      try {
        response = await ai.models.generateContent({
          model: req.model,
          contents: [{ role: "user", parts: [{ text: req.prompt }] }],
          config,
        });
      } catch (error: unknown) {
        throw toLlmApiError(error, "Gemini generateJson failed");
      }

      const usage = extractTokenUsage(response.usageMetadata);
      const rawText = extractVisibleTextFromParts(response.candidates?.[0]?.content?.parts);

      if (rawText.trim().length === 0) {
        throw new LlmJsonParseError("Gemini generateJson returned empty text.", {
          rawText,
          usage,
        });
      }

      let parsed: unknown;
      try {
        parsed = JSON.parse(rawText);
      } catch (error: unknown) {
        throw new LlmJsonParseError("Gemini generateJson returned invalid JSON.", {
          rawText,
          usage,
          cause: error,
        });
      }

      return {
        rawText,
        parsed,
        usage,
      };
    },
  };
}
