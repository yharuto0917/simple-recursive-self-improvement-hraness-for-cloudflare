import {
  type Content,
  type FunctionCall,
  FunctionCallingConfigMode,
  type GenerateContentConfig,
  GoogleGenAI,
  type HttpOptions,
  type HttpRetryOptions,
  type Part,
} from "@google/genai";
import { LlmApiError, LlmJsonParseError, toLlmApiError } from "./errors";
import {
  type CreateGeminiLlmClientOptions,
  DEFAULT_GEMINI_RETRY_OPTIONS,
  DEFAULT_GEMINI_RETRY_STATUS_CODES,
  DEFAULT_GEMINI_TIMEOUT_MS,
  type LlmClient,
  type LlmJsonRequest,
  type LlmJsonResponse,
  type LlmToolTurnRequest,
  type LlmToolTurnResponse,
  SHARED_PREFIX_ACK_TEXT,
} from "./types";
import { extractTokenUsage } from "./usage";

export {
  extractHttpStatus,
  isRetryableHttpStatus,
  LlmApiError,
  LlmJsonParseError,
  toLlmApiError,
} from "./errors";
export type {
  CreateGeminiLlmClientOptions,
  LlmApiErrorOptions,
  LlmClient,
  LlmJsonParseErrorOptions,
  LlmJsonRequest,
  LlmJsonResponse,
  LlmToolTurnRequest,
  LlmToolTurnResponse,
  RunTokenUsage,
  TokenUsage,
  TokenUsageSummary,
} from "./types";
export {
  DEFAULT_GEMINI_RETRY_OPTIONS,
  DEFAULT_GEMINI_RETRY_STATUS_CODES,
  DEFAULT_GEMINI_TIMEOUT_MS,
  SHARED_PREFIX_ACK_TEXT,
} from "./types";
export {
  combineRunTokenUsage,
  createEmptyRunTokenUsage,
  createEmptyTokenUsageSummary,
  extractTokenUsage,
  mergeTokenUsageSummaries,
  summarizeTokenUsages,
} from "./usage";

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

      const contents: Content[] =
        req.sharedPrefix !== undefined && req.sharedPrefix.trim().length > 0
          ? [
              { role: "user", parts: [{ text: req.sharedPrefix }] },
              { role: "model", parts: [{ text: SHARED_PREFIX_ACK_TEXT }] },
              { role: "user", parts: [{ text: req.prompt }] },
            ]
          : [{ role: "user", parts: [{ text: req.prompt }] }];

      let response: Awaited<ReturnType<typeof ai.models.generateContent>>;
      try {
        response = await ai.models.generateContent({
          model: req.model,
          contents,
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
