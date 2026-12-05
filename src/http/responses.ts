const UNSIGNED_INT_REGEX = /^\d+$/;

export const HTTP_BODY_LIMITS = Object.freeze({
  MAX_TASK_BODY_BYTES: 512 * 1024,
  MAX_CONFIG_BODY_BYTES: 16 * 1024,
  MAX_GRADUATE_BODY_BYTES: 16 * 1024,
} as const);

export type ApiErrorCode =
  | "INVALID_DOMAIN"
  | "INVALID_REQUEST"
  | "PAYLOAD_TOO_LARGE"
  | "NOT_FOUND"
  | "RUN_NOT_FOUND"
  | "TOOL_NOT_FOUND"
  | "CONFLICT"
  | "METHOD_NOT_ALLOWED"
  | "INTERNAL_ERROR";

export interface ApiErrorBody {
  readonly error: {
    readonly code: ApiErrorCode;
    readonly message: string;
  };
}

export interface HttpErrorOptions {
  readonly status: number;
  readonly code: ApiErrorCode;
  readonly headers?: Readonly<Record<string, string>>;
  readonly cause?: unknown;
}

export class HttpError extends Error {
  readonly status: number;
  readonly code: ApiErrorCode;
  readonly headers?: Readonly<Record<string, string>>;

  constructor(message: string, options: HttpErrorOptions) {
    super(message, options.cause !== undefined ? { cause: options.cause } : undefined);
    this.name = "HttpError";
    this.status = options.status;
    this.code = options.code;
    if (options.headers !== undefined) {
      this.headers = options.headers;
    }
  }
}

export type ReadJsonBodyResult =
  | { readonly ok: true; readonly data: unknown }
  | {
      readonly ok: false;
      readonly status: 400 | 413;
      readonly code: "INVALID_REQUEST" | "PAYLOAD_TOO_LARGE";
      readonly message: string;
    };

export function allowHeader(methods: readonly string[]): Readonly<Record<string, string>> {
  return { Allow: methods.join(", ") };
}

export function runLocationHeader(domain: string, runId: string): Readonly<Record<string, string>> {
  return { Location: `/domains/${domain}/runs/${runId}` };
}

export function jsonResponse(
  body: unknown,
  status = 200,
  extraHeaders?: Readonly<Record<string, string>>,
): Response {
  const headers = new Headers({
    "content-type": "application/json; charset=utf-8",
  });
  if (extraHeaders !== undefined) {
    for (const [key, value] of Object.entries(extraHeaders)) {
      headers.set(key, value);
    }
  }
  return new Response(JSON.stringify(body), { status, headers });
}

export function errorResponse(
  status: number,
  code: ApiErrorCode,
  message: string,
  extraHeaders?: Readonly<Record<string, string>>,
): Response {
  const payload: ApiErrorBody = { error: { code, message } };
  return jsonResponse(payload, status, extraHeaders);
}

export function toErrorResponse(error: unknown): Response {
  if (error instanceof HttpError) {
    return errorResponse(error.status, error.code, error.message, error.headers);
  }
  const message =
    error instanceof Error && error.message.trim().length > 0
      ? error.message
      : "An unexpected internal error occurred.";
  console.error("[HTTP API] Unhandled request error:", error);
  return errorResponse(500, "INTERNAL_ERROR", message);
}

export async function readJsonBodyWithByteLimit(
  request: Request,
  maxBytes: number,
): Promise<ReadJsonBodyResult> {
  const contentLengthHeader = request.headers.get("content-length");
  if (contentLengthHeader !== null) {
    const trimmedLength = contentLengthHeader.trim();
    if (UNSIGNED_INT_REGEX.test(trimmedLength)) {
      const declaredBytes = Number(trimmedLength);
      if (Number.isFinite(declaredBytes) && declaredBytes > maxBytes) {
        await request.body?.cancel();
        return {
          ok: false,
          status: 413,
          code: "PAYLOAD_TOO_LARGE",
          message: `Request body exceeds maximum allowed size of ${maxBytes} bytes.`,
        };
      }
    }
  }

  if (request.body === null) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_REQUEST",
      message: "Request body is required and must be valid JSON.",
    };
  }

  const reader = request.body.getReader();
  const chunks: Uint8Array[] = [];
  let totalBytes = 0;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (value !== undefined) {
        totalBytes += value.byteLength;
        if (totalBytes > maxBytes) {
          await reader.cancel();
          return {
            ok: false,
            status: 413,
            code: "PAYLOAD_TOO_LARGE",
            message: `Request body exceeds maximum allowed size of ${maxBytes} bytes.`,
          };
        }
        chunks.push(value);
      }
    }
  } finally {
    reader.releaseLock();
  }

  if (totalBytes === 0) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_REQUEST",
      message: "Request body must not be empty.",
    };
  }

  const combined = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }

  let rawText: string;
  try {
    rawText = new TextDecoder("utf-8", { fatal: true, ignoreBOM: false }).decode(combined);
  } catch {
    return {
      ok: false,
      status: 400,
      code: "INVALID_REQUEST",
      message: "Request body must be valid UTF-8.",
    };
  }

  if (rawText.trim().length === 0) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_REQUEST",
      message: "Request body must not be empty.",
    };
  }

  try {
    return { ok: true, data: JSON.parse(rawText) as unknown };
  } catch {
    return {
      ok: false,
      status: 400,
      code: "INVALID_REQUEST",
      message: "Request body must be valid JSON.",
    };
  }
}
