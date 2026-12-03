import { ApiError } from "@google/genai";
import type { LlmApiErrorOptions, LlmJsonParseErrorOptions, TokenUsage } from "./types";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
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
