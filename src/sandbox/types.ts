import type { CustomToolContext, CustomToolExecutionResult } from "../tools/types";

export const SANDBOX_LIMITS = {
  DEFAULT_TIMEOUT_MS: 5_000,
  MAX_TIMEOUT_MS: 30_000,
  INACTIVITY_TIMEOUT_MS: 300_000,
  MAX_OUTPUT_CHARS: 20_000,
} as const;

export interface SandboxCustomToolInput {
  readonly name: string;
  readonly code: string;
  readonly args: Readonly<Record<string, unknown>>;
  readonly ctx: CustomToolContext;
  readonly timeoutMs?: number;
}

export interface CustomToolSandboxRunner {
  execute(input: SandboxCustomToolInput): Promise<CustomToolExecutionResult>;
}

/**
 * Flat JSRPC-safe return envelope for `ToolSandbox.executeCustomTool`.
 *
 * Cloudflare's `Rpc.Serializable<T>` erases `unknown` branches to `never` and
 * rejects recursive JSON types, so the Durable Object returns serialized
 * `outputJson` and `createToolSandboxRunner` decodes it into
 * `CustomToolExecutionResult`.
 */
export type ToolSandboxRpcResult =
  | {
      readonly ok: true;
      readonly outputJson: string;
      readonly durationMs: number;
    }
  | {
      readonly ok: false;
      readonly error: string;
      readonly durationMs: number;
    };

export interface ToolSandboxStubLike {
  executeCustomTool(input: SandboxCustomToolInput): Promise<ToolSandboxRpcResult>;
}

export interface ToolSandboxNamespaceLike {
  getByName(name: string): ToolSandboxStubLike;
}

export interface SandboxContainerStartOptionsLike {
  readonly image: string;
  readonly instance?: "lite" | "basic" | "standard-1" | "standard-2" | "standard-3" | "standard-4";
  readonly enableInternet?: boolean;
}

export interface SandboxExecOptionsLike {
  readonly cwd?: string;
  readonly env?: Record<string, string>;
  readonly signal?: AbortSignal;
}

export interface SandboxExecOutputLike {
  readonly stdout: ArrayBuffer;
  readonly stderr: ArrayBuffer;
  readonly exitCode: number;
}

export interface SandboxExecProcessLike {
  output(): Promise<SandboxExecOutputLike>;
  kill(signal?: number): void;
}

export interface SandboxContainerLike {
  readonly running: boolean;
  readonly images: Readonly<Record<string, string>>;
  start(options?: SandboxContainerStartOptionsLike): void;
  setInactivityTimeout(durationMs: number | bigint): Promise<void>;
  exec(cmd: string[], options?: SandboxExecOptionsLike): Promise<SandboxExecProcessLike>;
  destroy?(error?: unknown): Promise<void>;
}

export interface SandboxFilesLike {
  mkdir(path: string, options?: { recursive?: boolean; signal?: AbortSignal }): Promise<void>;
  writeFile(path: string, content: string, options?: { signal?: AbortSignal }): Promise<void>;
  remove(
    path: string,
    options?: { recursive?: boolean; force?: boolean; signal?: AbortSignal },
  ): Promise<void>;
}

export interface SandboxFileErrorLike extends Error {
  readonly name: "SandboxFileError";
  readonly code: string;
  readonly operation: string;
  readonly path: string;
  readonly destination?: string;
  readonly detail: string;
}

export interface SandboxProtocolErrorLike extends Error {
  readonly name: "SandboxProtocolError";
  readonly code: "SANDBOX_PROTOCOL_ERROR";
  readonly detail: string;
}

export interface SandboxExecutionDeps {
  readonly container: SandboxContainerLike;
  readonly files: SandboxFilesLike;
  readonly isFileError?: (cause: unknown) => cause is SandboxFileErrorLike;
  readonly isProtocolError?: (cause: unknown) => cause is SandboxProtocolErrorLike;
  readonly createExecId?: () => string;
  readonly now?: () => number;
  readonly warn?: (message: string) => void;
}
