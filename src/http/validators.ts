import type { EnqueueTaskInput } from "../agent";
import {
  type RunConfigPatch,
  validateRuntimeConfigPatch,
  validateVirtualFilename,
} from "../harness";
import type { ApiErrorCode } from "./responses";

export const HTTP_VALIDATION_LIMITS = Object.freeze({
  DOMAIN_REGEX: /^[a-z0-9][a-z0-9_-]{0,63}$/,
  RUN_ID_REGEX: /^run_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/,
  MAX_TASK_ID_CHARS: 128,
  MAX_PROMPT_CHARS: 32_000,
  MAX_FILES_COUNT: 50,
  MAX_SINGLE_FILE_BYTES: 128 * 1024,
  MAX_TOTAL_FILES_BYTES: 384 * 1024,
} as const);

const UNSIGNED_INT_REGEX = /^\d+$/;
// biome-ignore lint/suspicious/noControlCharactersInRegex: Intentionally rejects ASCII control characters in taskId.
const CONTROL_CHAR_REGEX = /[\u0000-\u001f\u007f]/;
const ALLOWED_TASK_BODY_KEYS: ReadonlySet<string> = new Set([
  "taskId",
  "prompt",
  "files",
  "config",
]);
const TEXT_ENCODER = new TextEncoder();

export type ValidationResult<T, Code extends ApiErrorCode = "INVALID_REQUEST"> =
  | { readonly ok: true; readonly value: T }
  | { readonly ok: false; readonly code: Code; readonly message: string };

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return false;
  }
  const proto: unknown = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function setOwnProperty<T>(record: Record<string, T>, key: string, value: T): void {
  Object.defineProperty(record, key, {
    value,
    enumerable: true,
    writable: true,
    configurable: true,
  });
}

export function validateDomainParam(domain: string): ValidationResult<string, "INVALID_DOMAIN"> {
  if (!HTTP_VALIDATION_LIMITS.DOMAIN_REGEX.test(domain)) {
    return {
      ok: false,
      code: "INVALID_DOMAIN",
      message: `Invalid domain "${domain}". Domain must match ${HTTP_VALIDATION_LIMITS.DOMAIN_REGEX.source}.`,
    };
  }
  return { ok: true, value: domain };
}

export function validateRunIdParam(runId: string): ValidationResult<string> {
  if (!HTTP_VALIDATION_LIMITS.RUN_ID_REGEX.test(runId)) {
    return {
      ok: false,
      code: "INVALID_REQUEST",
      message: `Invalid runId "${runId}". Expected format: run_<uuid>.`,
    };
  }
  return { ok: true, value: runId };
}

export function parseIntQueryParam(
  searchParams: URLSearchParams,
  name: string,
  defaultValue: number,
  min: number,
  max: number,
): ValidationResult<number> {
  const values = searchParams.getAll(name);
  if (values.length === 0) {
    return { ok: true, value: defaultValue };
  }
  if (values.length > 1) {
    return {
      ok: false,
      code: "INVALID_REQUEST",
      message: `Query parameter "${name}" must not be specified multiple times.`,
    };
  }

  const raw = values[0];
  if (raw === undefined || !UNSIGNED_INT_REGEX.test(raw)) {
    return {
      ok: false,
      code: "INVALID_REQUEST",
      message: `Query parameter "${name}" must be an integer between ${min} and ${max}.`,
    };
  }

  const parsed = Number(raw);
  if (!Number.isSafeInteger(parsed) || parsed < min || parsed > max) {
    return {
      ok: false,
      code: "INVALID_REQUEST",
      message: `Query parameter "${name}" must be an integer between ${min} and ${max}.`,
    };
  }

  return { ok: true, value: parsed };
}

export function parseBooleanQueryParam(
  searchParams: URLSearchParams,
  name: string,
  defaultValue: boolean,
): ValidationResult<boolean> {
  const values = searchParams.getAll(name);
  if (values.length === 0) {
    return { ok: true, value: defaultValue };
  }
  if (values.length > 1) {
    return {
      ok: false,
      code: "INVALID_REQUEST",
      message: `Query parameter "${name}" must not be specified multiple times.`,
    };
  }

  const raw = values[0];
  if (raw === "true") {
    return { ok: true, value: true };
  }
  if (raw === "false") {
    return { ok: true, value: false };
  }

  return {
    ok: false,
    code: "INVALID_REQUEST",
    message: `Query parameter "${name}" must be "true" or "false".`,
  };
}

export function validateEnqueueTaskBody(raw: unknown): ValidationResult<EnqueueTaskInput> {
  if (!isPlainRecord(raw)) {
    return {
      ok: false,
      code: "INVALID_REQUEST",
      message: "Request body must be a JSON object.",
    };
  }

  for (const key of Object.keys(raw)) {
    if (!ALLOWED_TASK_BODY_KEYS.has(key)) {
      return {
        ok: false,
        code: "INVALID_REQUEST",
        message: `Unknown field "${key}". Allowed fields are: taskId, prompt, files, config.`,
      };
    }
  }

  if (typeof raw.taskId !== "string") {
    return {
      ok: false,
      code: "INVALID_REQUEST",
      message: "taskId must be a non-empty string.",
    };
  }
  if (CONTROL_CHAR_REGEX.test(raw.taskId)) {
    return {
      ok: false,
      code: "INVALID_REQUEST",
      message: "taskId must not contain control characters.",
    };
  }
  const taskId = raw.taskId.trim();
  if (taskId.length < 1 || taskId.length > HTTP_VALIDATION_LIMITS.MAX_TASK_ID_CHARS) {
    return {
      ok: false,
      code: "INVALID_REQUEST",
      message: `taskId must be between 1 and ${HTTP_VALIDATION_LIMITS.MAX_TASK_ID_CHARS} characters after trimming.`,
    };
  }

  if (typeof raw.prompt !== "string") {
    return {
      ok: false,
      code: "INVALID_REQUEST",
      message: "prompt must be a non-empty string.",
    };
  }
  const prompt = raw.prompt.trim();
  if (prompt.length < 1 || prompt.length > HTTP_VALIDATION_LIMITS.MAX_PROMPT_CHARS) {
    return {
      ok: false,
      code: "INVALID_REQUEST",
      message: `prompt must be between 1 and ${HTTP_VALIDATION_LIMITS.MAX_PROMPT_CHARS} characters after trimming.`,
    };
  }

  const files: Record<string, string> = {};
  if (Object.hasOwn(raw, "files") && raw.files !== undefined) {
    if (!isPlainRecord(raw.files)) {
      return {
        ok: false,
        code: "INVALID_REQUEST",
        message: "files must be a plain JSON object mapping filenames to strings.",
      };
    }
    const keys = Object.keys(raw.files);
    if (keys.length > HTTP_VALIDATION_LIMITS.MAX_FILES_COUNT) {
      return {
        ok: false,
        code: "INVALID_REQUEST",
        message: `files must contain at most ${HTTP_VALIDATION_LIMITS.MAX_FILES_COUNT} entries (got ${keys.length}).`,
      };
    }

    let totalFileBytes = 0;
    for (const filename of keys) {
      const nameValidation = validateVirtualFilename(filename);
      if (!nameValidation.ok) {
        return {
          ok: false,
          code: "INVALID_REQUEST",
          message: `Invalid filename "${filename}": ${nameValidation.reason}`,
        };
      }

      const content: unknown = Object.hasOwn(raw.files, filename) ? raw.files[filename] : undefined;
      if (typeof content !== "string") {
        return {
          ok: false,
          code: "INVALID_REQUEST",
          message: `File "${filename}" content must be a string.`,
        };
      }

      const fileBytes = TEXT_ENCODER.encode(content).byteLength;
      if (fileBytes > HTTP_VALIDATION_LIMITS.MAX_SINGLE_FILE_BYTES) {
        return {
          ok: false,
          code: "INVALID_REQUEST",
          message: `File "${filename}" exceeds maximum allowed size of ${HTTP_VALIDATION_LIMITS.MAX_SINGLE_FILE_BYTES} bytes.`,
        };
      }

      totalFileBytes += fileBytes;
      if (totalFileBytes > HTTP_VALIDATION_LIMITS.MAX_TOTAL_FILES_BYTES) {
        return {
          ok: false,
          code: "INVALID_REQUEST",
          message: `Total files size exceeds maximum allowed size of ${HTTP_VALIDATION_LIMITS.MAX_TOTAL_FILES_BYTES} bytes.`,
        };
      }

      setOwnProperty(files, filename, content);
    }
  }

  let config: RunConfigPatch | undefined;
  if (Object.hasOwn(raw, "config") && raw.config !== undefined) {
    const configValidation = validateRuntimeConfigPatch(raw.config, {
      allowNull: false,
      requireNonEmpty: false,
    });
    if (!configValidation.ok) {
      return {
        ok: false,
        code: "INVALID_REQUEST",
        message: configValidation.message,
      };
    }
    config = configValidation.patch;
  }

  return {
    ok: true,
    value: {
      taskId,
      prompt,
      files,
      ...(config !== undefined ? { config } : {}),
    },
  };
}

export function validateConfigPatchBody(raw: unknown): ValidationResult<RunConfigPatch> {
  const patchValidation = validateRuntimeConfigPatch(raw, {
    allowNull: true,
    requireNonEmpty: true,
  });
  if (!patchValidation.ok) {
    return {
      ok: false,
      code: "INVALID_REQUEST",
      message: patchValidation.message,
    };
  }
  return { ok: true, value: patchValidation.patch };
}
