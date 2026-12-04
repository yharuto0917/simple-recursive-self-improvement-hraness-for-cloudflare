import type {
  Content,
  FunctionCall,
  FunctionDeclaration,
  HttpOptions,
  HttpRetryOptions,
  Schema,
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
  readonly prefixContents?: readonly Content[];
  readonly sharedPrefix?: string;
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

export interface LlmJsonParseErrorOptions {
  readonly rawText: string;
  readonly usage?: TokenUsage;
  readonly cause?: unknown;
}

export interface CreateGeminiLlmClientOptions {
  readonly timeoutMs?: number;
  readonly callTimeoutMs?: number;
  readonly retryOptions?: HttpRetryOptions;
  readonly fetch?: HttpOptions["fetch"];
}

export const SHARED_PREFIX_ACK_TEXT =
  "Understood. I have reviewed the shared run context and am ready for the role-specific instructions.";

export const DEFAULT_GEMINI_TIMEOUT_MS = 180_000;
export const DEFAULT_GEMINI_CALL_TIMEOUT_MS = 240_000;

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
