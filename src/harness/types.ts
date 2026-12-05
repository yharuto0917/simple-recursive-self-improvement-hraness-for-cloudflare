export type ToolName =
  | "list_inputs"
  | "read_input"
  | "load_skill"
  | "write_artifact"
  | "submit_deliverable"
  | "run_custom_tool";

export const VALID_TOOL_NAMES: readonly ToolName[] = [
  "list_inputs",
  "read_input",
  "load_skill",
  "write_artifact",
  "submit_deliverable",
  "run_custom_tool",
] as const;

const VALID_TOOL_NAME_SET: ReadonlySet<string> = new Set<string>(VALID_TOOL_NAMES);

export function isToolName(value: unknown): value is ToolName {
  return typeof value === "string" && VALID_TOOL_NAME_SET.has(value);
}

export const RESERVED_CUSTOM_TOOL_NAMES: readonly string[] = Object.freeze([
  ...VALID_TOOL_NAMES,
  "index",
  "registry",
  "types",
] as const);

const RESERVED_CUSTOM_TOOL_NAME_SET: ReadonlySet<string> = new Set<string>(
  RESERVED_CUSTOM_TOOL_NAMES,
);

export function isReservedCustomToolName(name: string): boolean {
  return RESERVED_CUSTOM_TOOL_NAME_SET.has(name);
}

export interface HarnessSkill {
  readonly description: string;
  readonly body: string;
}

export interface RequireJsonKeysRule {
  readonly artifact: string;
  readonly keys: readonly string[];
}

export interface BeforeFinishHook {
  readonly id: string;
  readonly event: "beforeFinish";
  readonly requireToolCalled?: readonly ToolName[];
  readonly requireArtifactNames?: readonly string[];
  readonly requireJsonKeys?: RequireJsonKeysRule;
  readonly blockReason: string;
}

export interface AfterToolHook {
  readonly id: string;
  readonly event: "afterTool";
  readonly toolName?: ToolName;
  readonly matchErrorRegex: string;
  readonly appendHint: string;
}

export type DeclarativeHook = BeforeFinishHook | AfterToolHook;

export interface HarnessCustomTool {
  readonly description: string;
  readonly argsSchema: string;
  readonly code: string;
  readonly graduated?: boolean;
}

export interface HarnessTree {
  readonly system: string;
  readonly skills: Readonly<Record<string, HarnessSkill>>;
  readonly hooks: readonly DeclarativeHook[];
  readonly customTools?: Readonly<Record<string, HarnessCustomTool>>;
}

export interface CustomToolPatchOp {
  readonly op: "upsert" | "delete";
  readonly name: string;
  readonly description?: string;
  readonly argsSchema?: string;
  readonly code?: string;
}

export interface SkillPatchOp {
  readonly op: "upsert" | "delete";
  readonly name: string;
  readonly description?: string;
  readonly body?: string;
}

export interface HookPatchOp {
  readonly op: "upsert" | "delete";
  readonly id: string;
  readonly event?: "beforeFinish" | "afterTool";
  readonly requireToolCalled?: readonly ToolName[];
  readonly requireArtifactNames?: readonly string[];
  readonly requireJsonKeys?: RequireJsonKeysRule;
  readonly blockReason?: string;
  readonly toolName?: ToolName | null;
  readonly matchErrorRegex?: string;
  readonly appendHint?: string;
}

export interface HarnessPatch {
  readonly rationale: string;
  readonly system?: string | null;
  readonly skillOps: readonly SkillPatchOp[];
  readonly hookOps: readonly HookPatchOp[];
  readonly customToolOps?: readonly CustomToolPatchOp[];
}

export interface RunConfig {
  readonly solverModel: string;
  readonly improverModel: string;
  readonly maxToolTurns: number;
}

export interface RunConfigOverrides {
  readonly solverModel: string | null;
  readonly improverModel: string | null;
  readonly maxToolTurns: number | null;
}

export interface RunConfigPatch {
  readonly solverModel?: string | null;
  readonly improverModel?: string | null;
  readonly maxToolTurns?: number | null;
}

export const RUNTIME_CONFIG_LIMITS = {
  MODEL_NAME_REGEX: /^[a-z0-9][a-z0-9._-]{0,127}$/,
  MIN_TOOL_TURNS: 1,
  MAX_TOOL_TURNS: 30,
  DEFAULT_SOLVER_MODEL: "gemini-4-hydrogen",
  DEFAULT_IMPROVER_MODEL: "gemini-4-hydrogen",
  DEFAULT_MAX_TOOL_TURNS: 12,
} as const;

export const HARNESS_LIMITS = {
  MAX_SYSTEM_CHARS: 8_000,
  MAX_SKILLS: 12,
  SKILL_KEY_REGEX: /^[a-z0-9][a-z0-9_-]{0,47}$/,
  MAX_SKILL_DESCRIPTION_CHARS: 300,
  MAX_SKILL_BODY_CHARS: 4_000,
  MAX_SKILLS_TOTAL_CHARS: 24_000,
  MAX_HOOKS: 12,
  HOOK_ID_REGEX: /^[a-z0-9][a-z0-9_-]{0,47}$/,
  MAX_HOOK_TEXT_CHARS: 500,
  MAX_HOOK_REGEX_CHARS: 120,
  MAX_HOOK_ARRAY_ITEMS: 10,
  MAX_JSON_KEY_CHARS: 128,
  MAX_CUSTOM_TOOLS: 8,
  CUSTOM_TOOL_KEY_REGEX: /^[a-z0-9][a-z0-9_-]{0,47}$/,
  MAX_CUSTOM_TOOL_DESCRIPTION_CHARS: 300,
  MAX_CUSTOM_TOOL_ARGS_SCHEMA_CHARS: 1_000,
  MAX_CUSTOM_TOOL_CODE_CHARS: 8_000,
  MAX_CUSTOM_TOOLS_TOTAL_CHARS: 32_000,
  MAX_EDITS_MD_CHARS: 8_000,
  MAX_FILENAME_CHARS: 128,
} as const;

export type HarnessValidationCode =
  | "SYSTEM_EMPTY"
  | "SYSTEM_TOO_LONG"
  | "TOO_MANY_SKILLS"
  | "INVALID_SKILL_KEY"
  | "SKILL_FIELD_EMPTY"
  | "SKILL_FIELD_TOO_LONG"
  | "SKILLS_TOTAL_TOO_LONG"
  | "UNTRIGGERED_SKILL"
  | "TOO_MANY_HOOKS"
  | "INVALID_HOOK_ID"
  | "DUPLICATE_HOOK_ID"
  | "INVALID_HOOK_CONDITION"
  | "UNKNOWN_TOOL_NAME"
  | "INVALID_ARTIFACT_NAME"
  | "INVALID_REGEX"
  | "UNSAFE_REGEX"
  | "HOOK_TEXT_TOO_LONG"
  | "TOO_MANY_CUSTOM_TOOLS"
  | "INVALID_CUSTOM_TOOL_KEY"
  | "CUSTOM_TOOL_FIELD_EMPTY"
  | "CUSTOM_TOOL_FIELD_TOO_LONG"
  | "CUSTOM_TOOLS_TOTAL_TOO_LONG"
  | "UNTRIGGERED_CUSTOM_TOOL"
  | "INVALID_CUSTOM_TOOL_CODE"
  | "UNSAFE_CUSTOM_TOOL_CODE"
  | "INVALID_PATCH_OP";

export interface HarnessValidationIssue {
  readonly code: HarnessValidationCode;
  readonly path: string;
  readonly message: string;
}

export type HarnessValidationResult =
  | { readonly ok: true; readonly issues: readonly [] }
  | { readonly ok: false; readonly issues: readonly HarnessValidationIssue[] };

export type VirtualFilenameValidationResult =
  | { readonly ok: true }
  | { readonly ok: false; readonly reason: string };

export type SafeRegexValidationResult =
  | { readonly ok: true }
  | {
      readonly ok: false;
      readonly code: "INVALID_REGEX" | "UNSAFE_REGEX";
      readonly reason: string;
    };

export type ApplyPatchResult =
  | { readonly ok: true; readonly harness: HarnessTree }
  | { readonly ok: false; readonly issues: readonly HarnessValidationIssue[] };

export interface ValidateRuntimeConfigPatchOptions {
  readonly allowNull: boolean;
  readonly requireNonEmpty: boolean;
}

export type RuntimeConfigPatchValidationResult =
  | { readonly ok: true; readonly patch: RunConfigPatch }
  | { readonly ok: false; readonly message: string };

export type HarnessChangeKind = "added" | "modified" | "removed";

export interface HarnessChange {
  readonly changeId: string;
  readonly kind: HarnessChangeKind;
  readonly summary: string;
  readonly detail: string;
}

export interface HarnessDiff {
  readonly hasChanges: boolean;
  readonly changes: readonly HarnessChange[];
  readonly editsMd: string;
}
