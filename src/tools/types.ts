export interface CustomToolContext {
  readonly inputs: Readonly<Record<string, string>>;
}

export type CustomToolExecutionResult =
  | {
      readonly ok: true;
      readonly output: unknown;
      readonly durationMs: number;
    }
  | {
      readonly ok: false;
      readonly error: string;
      readonly durationMs: number;
    };

export interface StaticCustomTool {
  readonly name: string;
  readonly description: string;
  readonly argsSchema: string;
  readonly run: (args: unknown, ctx: CustomToolContext) => unknown | Promise<unknown>;
}
