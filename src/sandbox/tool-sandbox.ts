import { DurableObject } from "cloudflare:workers";
import { Files, SandboxFileError, SandboxProtocolError } from "@cloudflare/sandbox";
import { executeCustomToolInContainer } from "./runner";
import type { SandboxCustomToolInput, SandboxFilesLike, ToolSandboxRpcResult } from "./types";

export type ToolSandboxFilesFactory = (container: Container) => SandboxFilesLike;

export class ToolSandbox extends DurableObject<Env> {
  private readonly filesFactory: ToolSandboxFilesFactory;

  constructor(
    ctx: DurableObjectState,
    env: Env,
    filesFactory: ToolSandboxFilesFactory = (container) => new Files(container),
  ) {
    super(ctx, env);
    this.filesFactory = filesFactory;
  }

  async executeCustomTool(input: SandboxCustomToolInput): Promise<ToolSandboxRpcResult> {
    const container = this.ctx.container;
    if (!container) {
      return {
        ok: false,
        error: "ToolSandbox container binding is not configured on this Durable Object.",
        durationMs: 0,
      };
    }

    const files = this.filesFactory(container);
    return executeCustomToolInContainer(input, {
      container,
      files,
      isFileError: SandboxFileError.is,
      isProtocolError: SandboxProtocolError.is,
    });
  }
}
