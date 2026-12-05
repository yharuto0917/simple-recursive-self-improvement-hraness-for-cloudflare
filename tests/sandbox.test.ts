import { execFile } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("cloudflare:workers", () => ({
  DurableObject: class MockDurableObject<E = unknown> {
    protected readonly ctx: unknown;
    protected readonly env: E;

    constructor(ctx: unknown, env: E) {
      this.ctx = ctx;
      this.env = env;
    }
  },
  WorkerEntrypoint: class MockWorkerEntrypoint {},
}));

import { SandboxFileError, SandboxProtocolError } from "@cloudflare/sandbox";
import {
  clampSandboxTimeoutMs,
  createToolSandboxRunner,
  decodeToolSandboxRpcResult,
  executeCustomToolInContainer,
  SANDBOX_EXEC_ARGV,
  SANDBOX_LIMITS,
  SANDBOX_RUNNER_SCRIPT,
  type SandboxContainerLike,
  type SandboxContainerStartOptionsLike,
  type SandboxCustomToolInput,
  type SandboxExecOptionsLike,
  type SandboxExecOutputLike,
  type SandboxExecProcessLike,
  type SandboxFilesLike,
  ToolSandbox,
  type ToolSandboxNamespaceLike,
  type ToolSandboxRpcResult,
} from "../src/sandbox";

const execFileAsync = promisify(execFile);

function encodeUtf8(text: string): ArrayBuffer {
  const bytes = new TextEncoder().encode(text);
  const buffer = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(buffer).set(bytes);
  return buffer;
}

function makeInput(overrides?: Partial<SandboxCustomToolInput>): SandboxCustomToolInput {
  return {
    name: "sum_numbers",
    code: "export function run(args) { return { sum: args.a + args.b }; }",
    args: { a: 2, b: 3 },
    ctx: { inputs: { "data.txt": "hello" } },
    ...overrides,
  };
}

interface FakeContainerRecorder {
  container: SandboxContainerLike;
  startCalls: Array<SandboxContainerStartOptionsLike | undefined>;
  inactivityTimeouts: Array<number | bigint>;
  execCalls: Array<{ cmd: string[]; options?: SandboxExecOptionsLike }>;
  killCalls: Array<number | undefined>;
}

function createFakeContainer(options?: {
  running?: boolean;
  images?: Readonly<Record<string, string>>;
  onExec?: (cmd: string[], opts?: SandboxExecOptionsLike) => Promise<SandboxExecProcessLike>;
}): FakeContainerRecorder {
  let running = options?.running ?? false;
  const startCalls: Array<SandboxContainerStartOptionsLike | undefined> = [];
  const inactivityTimeouts: Array<number | bigint> = [];
  const execCalls: Array<{ cmd: string[]; options?: SandboxExecOptionsLike }> = [];
  const killCalls: Array<number | undefined> = [];

  const container: SandboxContainerLike = {
    get running() {
      return running;
    },
    images: options?.images ?? { sandbox: "registry.local/tool-sandbox:test" },
    start(startOpts) {
      startCalls.push(startOpts);
      running = true;
    },
    async setInactivityTimeout(durationMs) {
      inactivityTimeouts.push(durationMs);
    },
    async exec(cmd, execOpts) {
      execCalls.push({ cmd, options: execOpts });
      if (options?.onExec) {
        return options.onExec(cmd, execOpts);
      }
      return {
        async output(): Promise<SandboxExecOutputLike> {
          return {
            stdout: encodeUtf8(JSON.stringify({ ok: true, output: { sum: 5 } })),
            stderr: encodeUtf8(""),
            exitCode: 0,
          };
        },
        kill(signal) {
          killCalls.push(signal);
        },
      };
    },
  };

  return { container, startCalls, inactivityTimeouts, execCalls, killCalls };
}

interface FakeFilesRecorder {
  files: SandboxFilesLike;
  mkdirCalls: Array<{ path: string; options?: { recursive?: boolean; signal?: AbortSignal } }>;
  writtenFiles: Map<string, string>;
  removeCalls: Array<{
    path: string;
    options?: { recursive?: boolean; force?: boolean; signal?: AbortSignal };
  }>;
}

function createFakeFiles(overrides?: Partial<SandboxFilesLike>): FakeFilesRecorder {
  const mkdirCalls: Array<{
    path: string;
    options?: { recursive?: boolean; signal?: AbortSignal };
  }> = [];
  const writtenFiles = new Map<string, string>();
  const removeCalls: Array<{
    path: string;
    options?: { recursive?: boolean; force?: boolean; signal?: AbortSignal };
  }> = [];

  const files: SandboxFilesLike = {
    async mkdir(path, options) {
      mkdirCalls.push({ path, options });
      if (overrides?.mkdir) {
        await overrides.mkdir(path, options);
      }
    },
    async writeFile(path, content, options) {
      writtenFiles.set(path, content);
      if (overrides?.writeFile) {
        await overrides.writeFile(path, content, options);
      }
    },
    async remove(path, options) {
      removeCalls.push({ path, options });
      if (overrides?.remove) {
        await overrides.remove(path, options);
      }
    },
  };

  return { files, mkdirCalls, writtenFiles, removeCalls };
}

function makeSandboxFileError(
  code: string,
  operation: string,
  path: string,
  detail: string,
): Error {
  const err = new Error(`${operation} '${path}': ${detail}`);
  err.name = "SandboxFileError";
  Object.defineProperties(err, {
    code: { value: code, enumerable: true },
    operation: { value: operation, enumerable: true },
    path: { value: path, enumerable: true },
    detail: { value: detail, enumerable: true },
  });
  return err;
}

function makeSandboxProtocolError(detail: string): Error {
  const err = new Error(detail);
  err.name = "SandboxProtocolError";
  Object.defineProperties(err, {
    code: { value: "SANDBOX_PROTOCOL_ERROR", enumerable: true },
    detail: { value: detail, enumerable: true },
  });
  return err;
}

afterEach(() => {
  vi.useRealTimers();
});

describe("1. Timeout clamping", () => {
  it("defaults to 5000ms and clamps to 1..30000ms", () => {
    expect(clampSandboxTimeoutMs(undefined)).toBe(SANDBOX_LIMITS.DEFAULT_TIMEOUT_MS);
    expect(clampSandboxTimeoutMs(Number.NaN)).toBe(SANDBOX_LIMITS.DEFAULT_TIMEOUT_MS);
    expect(clampSandboxTimeoutMs(Number.POSITIVE_INFINITY)).toBe(SANDBOX_LIMITS.DEFAULT_TIMEOUT_MS);
    expect(clampSandboxTimeoutMs(0)).toBe(1);
    expect(clampSandboxTimeoutMs(-500)).toBe(1);
    expect(clampSandboxTimeoutMs(42.9)).toBe(42);
    expect(clampSandboxTimeoutMs(999_999)).toBe(SANDBOX_LIMITS.MAX_TIMEOUT_MS);
  });
});

describe("2. Container startup, workspace isolation, and exec invariants", () => {
  it("starts cold container with lite instance, internet disabled, 300s inactivity timeout, no secrets, exact argv, and cleans up", async () => {
    const { container, startCalls, inactivityTimeouts, execCalls } = createFakeContainer({
      running: false,
      images: { sandbox: "local/sandbox:1.0.3" },
    });
    const { files, mkdirCalls, writtenFiles, removeCalls } = createFakeFiles();
    let clock = 1_000;

    const result = await executeCustomToolInContainer(makeInput(), {
      container,
      files,
      createExecId: () => "exec-123",
      now: () => {
        clock += 25;
        return clock;
      },
    });

    expect(result).toEqual({
      ok: true,
      outputJson: JSON.stringify({ sum: 5 }),
      durationMs: 25,
    });

    expect(startCalls).toEqual([
      {
        image: "local/sandbox:1.0.3",
        instance: "lite",
        enableInternet: false,
      },
    ]);
    expect(inactivityTimeouts).toEqual([SANDBOX_LIMITS.INACTIVITY_TIMEOUT_MS]);
    expect(mkdirCalls).toEqual([
      { path: "/workspace/exec/exec-123", options: { recursive: true } },
    ]);
    expect(writtenFiles.get("/workspace/exec/exec-123/tool.mjs")).toBe(makeInput().code);
    expect(writtenFiles.get("/workspace/exec/exec-123/payload.json")).toBe(
      JSON.stringify({ args: { a: 2, b: 3 }, ctx: { inputs: { "data.txt": "hello" } } }),
    );
    expect(writtenFiles.get("/workspace/exec/exec-123/runner.mjs")).toBe(SANDBOX_RUNNER_SCRIPT);

    expect(execCalls).toHaveLength(1);
    expect(execCalls[0]?.cmd).toEqual([...SANDBOX_EXEC_ARGV]);
    expect(execCalls[0]?.options?.cwd).toBe("/workspace/exec/exec-123");
    expect(execCalls[0]?.options?.env).toEqual({ NODE_ENV: "sandbox" });
    expect(execCalls[0]?.options?.signal).toBeInstanceOf(AbortSignal);
    expect(execCalls[0]?.options?.signal?.aborted).toBe(false);

    expect(removeCalls).toEqual([
      {
        path: "/workspace/exec/exec-123",
        options: { recursive: true, force: true },
      },
    ]);
  });

  it("reuses already-running container without restarting or resetting inactivity timeout", async () => {
    const { container, startCalls, inactivityTimeouts } = createFakeContainer({ running: true });
    const { files } = createFakeFiles();

    const result = await executeCustomToolInContainer(makeInput(), {
      container,
      files,
      createExecId: () => "warm-1",
    });

    expect(result.ok).toBe(true);
    expect(startCalls).toHaveLength(0);
    expect(inactivityTimeouts).toHaveLength(0);
  });

  it("fails cleanly when container.images.sandbox is missing", async () => {
    const { container, startCalls } = createFakeContainer({ running: false, images: {} });
    const { files, mkdirCalls, removeCalls } = createFakeFiles();

    const result = await executeCustomToolInContainer(makeInput(), {
      container,
      files,
    });

    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.error).toContain('image "sandbox" is not configured');
    }
    expect(startCalls).toHaveLength(0);
    expect(mkdirCalls).toHaveLength(0);
    expect(removeCalls).toHaveLength(0);
  });
});

describe("3. Timeout enforcement, AbortController, proc.kill(9), and cleanup", () => {
  it("aborts signal, kills process with SIGKILL (9), and cleans up when proc.output() hangs", async () => {
    vi.useFakeTimers();

    const killCalls: Array<number | undefined> = [];
    let observedSignal: AbortSignal | undefined;
    const { container } = createFakeContainer({
      running: true,
      onExec: async (_cmd, opts) => {
        observedSignal = opts?.signal;
        return {
          output: () => new Promise<SandboxExecOutputLike>(() => {}),
          kill(sig) {
            killCalls.push(sig);
          },
        };
      },
    });
    const { files, removeCalls } = createFakeFiles();

    const promise = executeCustomToolInContainer(makeInput({ timeoutMs: 250 }), {
      container,
      files,
      createExecId: () => "timeout-1",
    });

    await vi.advanceTimersByTimeAsync(250);
    const result = await promise;

    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.error).toContain("timed out after 250ms");
    }
    expect(observedSignal?.aborted).toBe(true);
    expect(killCalls).toEqual([9]);
    expect(removeCalls).toEqual([
      {
        path: "/workspace/exec/timeout-1",
        options: { recursive: true, force: true },
      },
    ]);
  });

  it("aborts and kills late-resolving exec when container.exec() hangs past timeout", async () => {
    vi.useFakeTimers();

    const killCalls: Array<number | undefined> = [];
    let observedSignal: AbortSignal | undefined;
    let resolveExec: ((proc: SandboxExecProcessLike) => void) | undefined;

    const { container } = createFakeContainer({
      running: true,
      onExec: (_cmd, opts) => {
        observedSignal = opts?.signal;
        return new Promise<SandboxExecProcessLike>((resolve) => {
          resolveExec = resolve;
        });
      },
    });
    const { files, removeCalls } = createFakeFiles();

    const promise = executeCustomToolInContainer(makeInput({ timeoutMs: 100 }), {
      container,
      files,
      createExecId: () => "timeout-exec",
    });

    await vi.advanceTimersByTimeAsync(100);
    const result = await promise;

    resolveExec?.({
      output: () => new Promise<SandboxExecOutputLike>(() => {}),
      kill(sig) {
        killCalls.push(sig);
      },
    });
    // Flush microtasks for both the inner deferred promise and async container.exec().
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();

    expect(result.ok).toBe(false);
    expect(observedSignal?.aborted).toBe(true);
    expect(killCalls).toEqual([9]);
    expect(removeCalls).toHaveLength(1);
  });

  it("logs a structured JSON warning if workspace cleanup throws without losing the primary result", async () => {
    const { container } = createFakeContainer({ running: true });
    const { files } = createFakeFiles({
      remove: async () => {
        throw makeSandboxFileError("EBUSY", "remove", "/workspace/exec/cleanup-1", "device busy");
      },
    });
    const warnings: string[] = [];

    const result = await executeCustomToolInContainer(makeInput(), {
      container,
      files,
      createExecId: () => "cleanup-1",
      warn: (msg) => warnings.push(msg),
    });

    expect(result.ok).toBe(true);
    expect(warnings).toHaveLength(1);
    const parsedWarning = JSON.parse(warnings[0] ?? "{}") as Record<string, unknown>;
    expect(parsedWarning.level).toBe("warn");
    expect(parsedWarning.component).toBe("ToolSandbox");
    expect(parsedWarning.event).toBe("workspace_cleanup_failed");
    expect(parsedWarning.workDir).toBe("/workspace/exec/cleanup-1");
    expect(String(parsedWarning.error)).toContain("EBUSY");
  });
});

describe("4. Output size limits, malformed JSON, and exit codes", () => {
  it("accepts serialized output at exactly 20,000 chars and rejects > 20,000 chars", async () => {
    // JSON string of length 19,998 + 2 surrounding quotes = 20,000 chars.
    const exactString = "a".repeat(SANDBOX_LIMITS.MAX_OUTPUT_CHARS - 2);
    const { container: okContainer } = createFakeContainer({
      running: true,
      onExec: async () => ({
        output: async () => ({
          stdout: encodeUtf8(JSON.stringify({ ok: true, output: exactString })),
          stderr: encodeUtf8(""),
          exitCode: 0,
        }),
        kill() {},
      }),
    });
    const okResult = await executeCustomToolInContainer(makeInput(), {
      container: okContainer,
      files: createFakeFiles().files,
    });
    expect(okResult.ok).toBe(true);
    if (okResult.ok) {
      expect(okResult.outputJson.length).toBe(SANDBOX_LIMITS.MAX_OUTPUT_CHARS);
    }

    const oversizedString = "a".repeat(SANDBOX_LIMITS.MAX_OUTPUT_CHARS - 1);
    const { container: bigContainer } = createFakeContainer({
      running: true,
      onExec: async () => ({
        output: async () => ({
          stdout: encodeUtf8(JSON.stringify({ ok: true, output: oversizedString })),
          stderr: encodeUtf8(""),
          exitCode: 0,
        }),
        kill() {},
      }),
    });
    const bigFiles = createFakeFiles();
    const bigResult = await executeCustomToolInContainer(makeInput(), {
      container: bigContainer,
      files: bigFiles.files,
      createExecId: () => "big-1",
    });

    expect(bigResult.ok).toBe(false);
    if (!bigResult.ok) {
      expect(bigResult.error).toContain("exceeded maximum size of 20000 characters");
    }
    expect(bigFiles.removeCalls).toHaveLength(1);
  });

  it("rejects malformed stdout JSON and non-zero exit codes", async () => {
    const { container: badJsonContainer } = createFakeContainer({
      running: true,
      onExec: async () => ({
        output: async () => ({
          stdout: encodeUtf8("not-json-at-all"),
          stderr: encodeUtf8("debug log"),
          exitCode: 0,
        }),
        kill() {},
      }),
    });
    const badJsonResult = await executeCustomToolInContainer(makeInput(), {
      container: badJsonContainer,
      files: createFakeFiles().files,
    });
    expect(badJsonResult.ok).toBe(false);
    if (!badJsonResult.ok) {
      expect(badJsonResult.error).toContain("malformed JSON");
    }

    const { container: nonZeroContainer } = createFakeContainer({
      running: true,
      onExec: async () => ({
        output: async () => ({
          stdout: encodeUtf8(""),
          stderr: encodeUtf8("ReferenceError: x is not defined"),
          exitCode: 1,
        }),
        kill() {},
      }),
    });
    const nonZeroResult = await executeCustomToolInContainer(makeInput(), {
      container: nonZeroContainer,
      files: createFakeFiles().files,
    });
    expect(nonZeroResult.ok).toBe(false);
    if (!nonZeroResult.ok) {
      expect(nonZeroResult.error).toContain("exit code 1");
      expect(nonZeroResult.error).toContain("ReferenceError");
    }

    const { container: okEnvelopeNonZeroExit } = createFakeContainer({
      running: true,
      onExec: async () => ({
        output: async () => ({
          stdout: encodeUtf8(JSON.stringify({ ok: true, output: 123 })),
          stderr: encodeUtf8("crash on exit"),
          exitCode: 2,
        }),
        kill() {},
      }),
    });
    const mismatchResult = await executeCustomToolInContainer(makeInput(), {
      container: okEnvelopeNonZeroExit,
      files: createFakeFiles().files,
    });
    expect(mismatchResult.ok).toBe(false);
    if (!mismatchResult.ok) {
      expect(mismatchResult.error).toContain("non-zero code 2");
    }
  });
});

describe("5. ToolSandbox DO class and @cloudflare/sandbox error guards", () => {
  it("returns error when ctx.container is not configured", async () => {
    const fakeState = { container: undefined } as unknown as DurableObjectState;
    const sandbox = new ToolSandbox(fakeState, {} as Env);
    const result = await sandbox.executeCustomTool(makeInput());

    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.error).toContain("container binding is not configured");
    }
  });

  it("handles SandboxFileError.is and SandboxProtocolError.is (not instanceof) and still cleans up", async () => {
    const fileErr = makeSandboxFileError(
      "ENOSPC",
      "writeFile",
      "/workspace/exec/x/tool.mjs",
      "no space left on device",
    );
    expect(SandboxFileError.is(fileErr)).toBe(true);

    const protocolErr = makeSandboxProtocolError("sandbox-shim exited with code 127");
    expect(SandboxProtocolError.is(protocolErr)).toBe(true);

    const { container } = createFakeContainer({ running: true });
    const fileErrFiles = createFakeFiles({
      writeFile: async () => {
        throw fileErr;
      },
    });
    const sandboxA = new ToolSandbox(
      { container } as unknown as DurableObjectState,
      {} as Env,
      () => fileErrFiles.files,
    );
    const resA = await sandboxA.executeCustomTool(makeInput());
    expect(resA.ok).toBe(false);
    if (!resA.ok) {
      expect(resA.error).toContain("Sandbox file error (ENOSPC)");
      expect(resA.error).toContain("writeFile");
      expect(resA.error).toContain("no space left on device");
    }
    expect(fileErrFiles.removeCalls).toHaveLength(1);

    const protoErrFiles = createFakeFiles({
      mkdir: async () => {
        throw protocolErr;
      },
    });
    const sandboxB = new ToolSandbox(
      { container } as unknown as DurableObjectState,
      {} as Env,
      () => protoErrFiles.files,
    );
    const resB = await sandboxB.executeCustomTool(makeInput());
    expect(resB.ok).toBe(false);
    if (!resB.ok) {
      expect(resB.error).toContain("Sandbox protocol error (SANDBOX_PROTOCOL_ERROR)");
      expect(resB.error).toContain("sandbox-shim exited with code 127");
    }
    expect(protoErrFiles.removeCalls).toHaveLength(1);
  });
});

describe("6. Real Node runner.mjs execution with --disallow-code-generation-from-strings", () => {
  async function runRunnerInTempDir(
    code: string,
    args: Record<string, unknown>,
    inputs: Record<string, string>,
  ): Promise<{ stdout: string; stderr: string; exitCode: number }> {
    const dir = await mkdtemp(join(tmpdir(), "sandbox-runner-test-"));
    try {
      await writeFile(join(dir, "tool.mjs"), code, "utf8");
      await writeFile(join(dir, "payload.json"), JSON.stringify({ args, ctx: { inputs } }), "utf8");
      await writeFile(join(dir, "runner.mjs"), SANDBOX_RUNNER_SCRIPT, "utf8");

      try {
        const { stdout, stderr } = await execFileAsync(
          process.execPath,
          ["--disallow-code-generation-from-strings", "runner.mjs"],
          {
            cwd: dir,
            env: { NODE_ENV: "sandbox" } as unknown as NodeJS.ProcessEnv,
          },
        );
        return { stdout, stderr, exitCode: 0 };
      } catch (error: unknown) {
        const execErr = error as { stdout?: string; stderr?: string; code?: number };
        return {
          stdout: execErr.stdout ?? "",
          stderr: execErr.stderr ?? "",
          exitCode: typeof execErr.code === "number" ? execErr.code : 1,
        };
      }
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  }

  it("redirects console logs to stderr and returns clean JSON on stdout", async () => {
    const code = `
export async function run(args, ctx) {
  console.log("log line", args.n);
  console.info("info line");
  console.warn("warn line");
  console.debug("debug line");
  return { doubled: args.n * 2, inputLen: ctx.inputs["a.txt"].length };
}
`;
    const run = await runRunnerInTempDir(code, { n: 21 }, { "a.txt": "hello" });
    expect(run.exitCode).toBe(0);
    expect(JSON.parse(run.stdout)).toEqual({
      ok: true,
      output: { doubled: 42, inputLen: 5 },
    });
    expect(run.stderr).toContain("log line 21");
    expect(run.stderr).toContain("info line");
    expect(run.stderr).toContain("warn line");
    expect(run.stderr).toContain("debug line");
  });

  it("blocks eval() under --disallow-code-generation-from-strings and reports structured error", async () => {
    const code = `
export function run() {
  return eval("1 + 1");
}
`;
    const run = await runRunnerInTempDir(code, {}, {});
    expect(run.exitCode).toBe(1);
    const parsed = JSON.parse(run.stdout) as { ok: boolean; error?: string };
    expect(parsed.ok).toBe(false);
    expect(parsed.error).toContain("Code generation from strings disallowed");
  });
});

describe("7. Lazy createToolSandboxRunner and RPC decoding", () => {
  it("does not touch namespace.getByName until execute() is invoked", async () => {
    const getByName = vi.fn((_domain: string) => ({
      executeCustomTool: vi.fn(
        async (_input: SandboxCustomToolInput): Promise<ToolSandboxRpcResult> => ({
          ok: true,
          outputJson: JSON.stringify({ answer: 42 }),
          durationMs: 12,
        }),
      ),
    }));
    const namespace: ToolSandboxNamespaceLike = { getByName };

    const runner = createToolSandboxRunner(namespace, "math-domain");
    expect(getByName).not.toHaveBeenCalled();

    const result = await runner.execute(makeInput());
    expect(getByName).toHaveBeenCalledTimes(1);
    expect(getByName).toHaveBeenCalledWith("math-domain");
    expect(result).toEqual({
      ok: true,
      output: { answer: 42 },
      durationMs: 12,
    });
  });

  it("handles RPC errors and malformed outputJson gracefully", async () => {
    const failingNamespace: ToolSandboxNamespaceLike = {
      getByName: () => ({
        executeCustomTool: async () => {
          throw new Error("DO unavailable");
        },
      }),
    };
    const runner = createToolSandboxRunner(failingNamespace, "demo");
    const errRes = await runner.execute(makeInput());
    expect(errRes.ok).toBe(false);
    if (!errRes.ok) {
      expect(errRes.error).toContain('Sandbox RPC error for "sum_numbers": DO unavailable');
    }

    const decoded = decodeToolSandboxRpcResult(
      { ok: true, outputJson: "{broken", durationMs: 7 },
      "sum_numbers",
    );
    expect(decoded.ok).toBe(false);
    if (!decoded.ok) {
      expect(decoded.error).toContain("Failed to decode sandbox output JSON");
      expect(decoded.durationMs).toBe(7);
    }
  });
});
