import type { CustomToolExecutionResult } from "../tools/types";
import {
  type CustomToolSandboxRunner,
  SANDBOX_LIMITS,
  type SandboxCustomToolInput,
  type SandboxExecOutputLike,
  type SandboxExecProcessLike,
  type SandboxExecutionDeps,
  type SandboxFileErrorLike,
  type SandboxProtocolErrorLike,
  type ToolSandboxNamespaceLike,
  type ToolSandboxRpcResult,
} from "./types";

const SIGKILL = 9;
const MAX_STDERR_SNIPPET_CHARS = 1_000;
const MAX_ERROR_MESSAGE_CHARS = 4_000;
const MAX_RAW_STDOUT_OVERHEAD_CHARS = 1_024;
const SANDBOX_WORKSPACE_ROOT = "/workspace/exec";
const SANDBOX_IMAGE_KEY = "sandbox";

export function buildSandboxExecArgv(workDir: string): readonly string[] {
  return Object.freeze([
    "node",
    "--disallow-code-generation-from-strings",
    "--permission",
    `--allow-fs-read=${workDir}`,
    `--allow-fs-write=${workDir}/payload.json`,
    "runner.mjs",
  ]);
}

export const SANDBOX_RUNNER_SCRIPT = `import { readFileSync, unlinkSync } from "node:fs";
import { format } from "node:util";

const writeStderr = (...args) => {
  process.stderr.write(\`\${format(...args)}\\n\`);
};

console.log = writeStderr;
console.info = writeStderr;
console.warn = writeStderr;
console.debug = writeStderr;

const emit = (payload) => {
  process.stdout.write(JSON.stringify(payload));
};

const toErrorMessage = (error) => {
  if (error instanceof Error) {
    return error.message || error.name || "Error";
  }
  if (typeof error === "string") {
    return error;
  }
  try {
    return JSON.stringify(error);
  } catch {
    return String(error);
  }
};

try {
  const payloadUrl = new URL("./payload.json", import.meta.url);
  const rawPayload = readFileSync(payloadUrl, "utf8");
  unlinkSync(payloadUrl);
  const payload = JSON.parse(rawPayload);
  const mod = await import("./tool.mjs");
  if (typeof mod.run !== "function") {
    emit({ ok: false, error: 'Custom tool module must export a "run" function.' });
    process.exitCode = 1;
  } else {
    const rawOutput = await mod.run(payload.args, payload.ctx);
    const output = rawOutput === undefined ? null : rawOutput;
    let serialized = null;
    try {
      serialized = JSON.stringify({ ok: true, output });
    } catch (serializationError) {
      emit({
        ok: false,
        error: \`Custom tool output is not JSON-serializable: \${toErrorMessage(serializationError)}\`,
      });
      process.exitCode = 1;
    }
    if (serialized !== null) {
      process.stdout.write(serialized);
    }
  }
} catch (error) {
  emit({ ok: false, error: toErrorMessage(error) });
  process.exitCode = 1;
}
`;

export function clampSandboxTimeoutMs(timeoutMs?: number): number {
  if (timeoutMs === undefined || !Number.isFinite(timeoutMs)) {
    return SANDBOX_LIMITS.DEFAULT_TIMEOUT_MS;
  }
  return Math.min(SANDBOX_LIMITS.MAX_TIMEOUT_MS, Math.max(1, Math.trunc(timeoutMs)));
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function hasOwnString(owner: object, key: string): boolean {
  const descriptor = Object.getOwnPropertyDescriptor(owner, key);
  return descriptor !== undefined && typeof descriptor.value === "string";
}

function defaultIsSandboxFileError(cause: unknown): cause is SandboxFileErrorLike {
  return (
    cause instanceof Error &&
    cause.name === "SandboxFileError" &&
    hasOwnString(cause, "code") &&
    hasOwnString(cause, "operation") &&
    hasOwnString(cause, "path") &&
    hasOwnString(cause, "detail")
  );
}

function defaultIsSandboxProtocolError(cause: unknown): cause is SandboxProtocolErrorLike {
  if (!(cause instanceof Error) || cause.name !== "SandboxProtocolError") {
    return false;
  }
  const code = Object.getOwnPropertyDescriptor(cause, "code")?.value;
  return code === "SANDBOX_PROTOCOL_ERROR" && hasOwnString(cause, "detail");
}

function truncateText(text: string, maxChars: number): string {
  if (text.length <= maxChars) {
    return text;
  }
  return `${text.slice(0, Math.max(0, maxChars - 3))}...`;
}

export function formatSandboxError(
  error: unknown,
  isFileError: (cause: unknown) => cause is SandboxFileErrorLike = defaultIsSandboxFileError,
  isProtocolError: (
    cause: unknown,
  ) => cause is SandboxProtocolErrorLike = defaultIsSandboxProtocolError,
): string {
  if (isFileError(error)) {
    return truncateText(
      `Sandbox file error (${error.code}) during ${error.operation} on "${error.path}": ${error.detail}`,
      MAX_ERROR_MESSAGE_CHARS,
    );
  }
  if (isProtocolError(error)) {
    return truncateText(
      `Sandbox protocol error (${error.code}): ${error.detail}`,
      MAX_ERROR_MESSAGE_CHARS,
    );
  }
  if (error instanceof Error) {
    return truncateText(
      error.message || error.name || "Unknown sandbox error",
      MAX_ERROR_MESSAGE_CHARS,
    );
  }
  return truncateText(String(error), MAX_ERROR_MESSAGE_CHARS);
}

function formatStderrSuffix(stderrText: string): string {
  const trimmed = stderrText.trim();
  if (trimmed.length === 0) {
    return "";
  }
  return `: ${truncateText(trimmed, MAX_STDERR_SNIPPET_CHARS)}`;
}

function parseSandboxExecOutput(
  toolName: string,
  execOutput: SandboxExecOutputLike,
  durationMs: number,
): ToolSandboxRpcResult {
  const decoder = new TextDecoder();
  const stdoutText = decoder.decode(execOutput.stdout).trim();
  const stderrText = decoder.decode(execOutput.stderr);
  const stderrSuffix = formatStderrSuffix(stderrText);

  if (stdoutText.length > SANDBOX_LIMITS.MAX_OUTPUT_CHARS + MAX_RAW_STDOUT_OVERHEAD_CHARS) {
    return {
      ok: false,
      error: `Custom tool "${toolName}" output exceeded maximum size of ${SANDBOX_LIMITS.MAX_OUTPUT_CHARS} characters (${stdoutText.length} raw stdout chars).`,
      durationMs,
    };
  }

  if (stdoutText.length === 0) {
    return {
      ok: false,
      error: `Custom tool "${toolName}" produced no output (exit code ${execOutput.exitCode})${stderrSuffix}`,
      durationMs,
    };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(stdoutText);
  } catch {
    if (execOutput.exitCode !== 0) {
      return {
        ok: false,
        error: `Custom tool "${toolName}" exited with code ${execOutput.exitCode}${stderrSuffix}`,
        durationMs,
      };
    }
    return {
      ok: false,
      error: `Custom tool "${toolName}" returned malformed JSON output${stderrSuffix}`,
      durationMs,
    };
  }

  if (!isRecord(parsed) || typeof parsed.ok !== "boolean") {
    return {
      ok: false,
      error: `Custom tool "${toolName}" returned invalid JSON envelope (exit code ${execOutput.exitCode})${stderrSuffix}`,
      durationMs,
    };
  }

  if (parsed.ok === false) {
    const errorMessage =
      typeof parsed.error === "string" && parsed.error.trim().length > 0
        ? truncateText(parsed.error, MAX_ERROR_MESSAGE_CHARS)
        : `Custom tool "${toolName}" failed (exit code ${execOutput.exitCode})${stderrSuffix}`;
    return {
      ok: false,
      error: errorMessage,
      durationMs,
    };
  }

  if (execOutput.exitCode !== 0) {
    return {
      ok: false,
      error: `Custom tool "${toolName}" exited with non-zero code ${execOutput.exitCode}${stderrSuffix}`,
      durationMs,
    };
  }

  const outputValue = parsed.output === undefined ? null : parsed.output;
  const outputJson = JSON.stringify(outputValue);
  if (outputJson.length > SANDBOX_LIMITS.MAX_OUTPUT_CHARS) {
    return {
      ok: false,
      error: `Custom tool "${toolName}" output exceeded maximum size of ${SANDBOX_LIMITS.MAX_OUTPUT_CHARS} characters (${outputJson.length} chars).`,
      durationMs,
    };
  }

  return {
    ok: true,
    outputJson,
    durationMs,
  };
}

export async function executeCustomToolInContainer(
  input: SandboxCustomToolInput,
  deps: SandboxExecutionDeps,
): Promise<ToolSandboxRpcResult> {
  const {
    container,
    files,
    isFileError = defaultIsSandboxFileError,
    isProtocolError = defaultIsSandboxProtocolError,
    createExecId = () => crypto.randomUUID(),
    now = Date.now,
    warn = (message: string) => console.warn(message),
  } = deps;

  const startedAt = now();
  const elapsedMs = (): number => Math.max(0, Math.round(now() - startedAt));
  const timeoutMs = clampSandboxTimeoutMs(input.timeoutMs);

  let payloadJson: string;
  try {
    payloadJson = JSON.stringify({ args: input.args, ctx: input.ctx });
  } catch (error: unknown) {
    return {
      ok: false,
      error: `Failed to serialize sandbox payload for "${input.name}": ${formatSandboxError(error, isFileError, isProtocolError)}`,
      durationMs: elapsedMs(),
    };
  }

  const execId = createExecId();
  const workDir = `${SANDBOX_WORKSPACE_ROOT}/${execId}`;
  let workspaceInitialized = false;

  try {
    if (!container.running) {
      const sandboxImage = container.images[SANDBOX_IMAGE_KEY];
      if (!sandboxImage) {
        return {
          ok: false,
          error: `Sandbox container image "${SANDBOX_IMAGE_KEY}" is not configured on container.images.`,
          durationMs: elapsedMs(),
        };
      }
      container.start({
        image: sandboxImage,
        instance: "lite",
        enableInternet: false,
      });
      await container.setInactivityTimeout(SANDBOX_LIMITS.INACTIVITY_TIMEOUT_MS);
    }

    workspaceInitialized = true;
    await files.mkdir(workDir, { recursive: true });
    await files.writeFile(`${workDir}/tool.mjs`, input.code);
    await files.writeFile(`${workDir}/payload.json`, payloadJson);
    await files.writeFile(`${workDir}/runner.mjs`, SANDBOX_RUNNER_SCRIPT);

    const controller = new AbortController();
    let timedOut = false;
    let proc: SandboxExecProcessLike | undefined;
    let timerId: ReturnType<typeof setTimeout> | undefined;

    const timeoutPromise = new Promise<never>((_resolve, reject) => {
      timerId = setTimeout(() => {
        timedOut = true;
        const timeoutError = new Error(
          `Custom tool "${input.name}" timed out after ${timeoutMs}ms`,
        );
        controller.abort(timeoutError);
        if (proc !== undefined) {
          try {
            proc.kill(SIGKILL);
          } catch {
            // Process may have already exited; timeout error stays authoritative.
          }
        }
        reject(timeoutError);
      }, timeoutMs);
    });
    // Prevent unhandled rejection if the timer settles after another failure path.
    timeoutPromise.catch(() => {});

    let execOutput: SandboxExecOutputLike;
    try {
      const execPromise = container.exec([...buildSandboxExecArgv(workDir)], {
        cwd: workDir,
        env: { NODE_ENV: "sandbox" },
        signal: controller.signal,
      });
      execPromise.then(
        (startedProc) => {
          if (timedOut) {
            try {
              startedProc.kill(SIGKILL);
            } catch {
              // Ignore kill failures on already-exited processes.
            }
          }
        },
        () => {},
      );

      proc = await Promise.race([execPromise, timeoutPromise]);

      const outputPromise = proc.output();
      outputPromise.catch(() => {});

      execOutput = await Promise.race([outputPromise, timeoutPromise]);
    } finally {
      if (timerId !== undefined) {
        clearTimeout(timerId);
      }
    }

    return parseSandboxExecOutput(input.name, execOutput, elapsedMs());
  } catch (error: unknown) {
    return {
      ok: false,
      error: formatSandboxError(error, isFileError, isProtocolError),
      durationMs: elapsedMs(),
    };
  } finally {
    if (workspaceInitialized) {
      try {
        await files.remove(workDir, { recursive: true, force: true });
      } catch (cleanupError: unknown) {
        warn(
          JSON.stringify({
            level: "warn",
            component: "ToolSandbox",
            event: "workspace_cleanup_failed",
            toolName: input.name,
            workDir,
            error: formatSandboxError(cleanupError, isFileError, isProtocolError),
          }),
        );
        if (typeof container.destroy === "function") {
          try {
            await container.destroy(cleanupError);
          } catch (destroyError: unknown) {
            warn(
              JSON.stringify({
                level: "warn",
                component: "ToolSandbox",
                event: "container_destroy_failed",
                toolName: input.name,
                workDir,
                error: formatSandboxError(destroyError, isFileError, isProtocolError),
              }),
            );
          }
        }
      }
    }
  }
}

export function decodeToolSandboxRpcResult(
  rpcResult: ToolSandboxRpcResult,
  toolName: string,
): CustomToolExecutionResult {
  if (!rpcResult.ok) {
    return {
      ok: false,
      error: rpcResult.error,
      durationMs: rpcResult.durationMs,
    };
  }

  try {
    const output: unknown = JSON.parse(rpcResult.outputJson);
    return {
      ok: true,
      output,
      durationMs: rpcResult.durationMs,
    };
  } catch (error: unknown) {
    return {
      ok: false,
      error: `Failed to decode sandbox output JSON for "${toolName}": ${formatSandboxError(error)}`,
      durationMs: rpcResult.durationMs,
    };
  }
}

export function createToolSandboxRunner(
  namespace: ToolSandboxNamespaceLike,
  domain: string,
): CustomToolSandboxRunner {
  return {
    async execute(input: SandboxCustomToolInput): Promise<CustomToolExecutionResult> {
      const startedAt = Date.now();
      try {
        const stub = namespace.getByName(domain);
        const rpcResult = await stub.executeCustomTool(input);
        return decodeToolSandboxRpcResult(rpcResult, input.name);
      } catch (error: unknown) {
        return {
          ok: false,
          error: `Sandbox RPC error for "${input.name}": ${formatSandboxError(error)}`,
          durationMs: Math.max(0, Date.now() - startedAt),
        };
      }
    },
  };
}
