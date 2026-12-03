import {
  type Content,
  type FunctionCall,
  type FunctionDeclaration,
  type Part,
  Type,
} from "@google/genai";
import { type HarnessTree, validateVirtualFilename } from "../harness";
import { EXECUTOR_LIMITS, type InputEntry, type ToolExecutionOutcome } from "./types";

function deepFreezeValue(value: unknown): void {
  if (typeof value !== "object" || value === null) {
    return;
  }
  if (!Object.isFrozen(value)) {
    Object.freeze(value);
  }
  if (Array.isArray(value)) {
    for (const item of value) {
      deepFreezeValue(item);
    }
    return;
  }
  for (const child of Object.values(value)) {
    deepFreezeValue(child);
  }
}

function deepFreeze<T>(value: T): T {
  deepFreezeValue(value);
  return value;
}

export const EXECUTOR_FUNCTION_DECLARATIONS: readonly FunctionDeclaration[] = deepFreeze<
  readonly FunctionDeclaration[]
>([
  {
    name: "list_inputs",
    description:
      "List all available read-only input files in the virtual workspace, sorted by filename with their character counts.",
  },
  {
    name: "read_input",
    description:
      "Read the contents of a read-only input file by its relative filename (up to 20,000 characters).",
    parameters: {
      type: Type.OBJECT,
      properties: {
        name: {
          type: Type.STRING,
          description: "Relative filename of the input file to read (from list_inputs).",
        },
      },
      required: ["name"],
      propertyOrdering: ["name"],
    },
  },
  {
    name: "load_skill",
    description: "Load the full instructions for an available skill by its exact skill name.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        name: {
          type: Type.STRING,
          description: "Exact name of the skill to load.",
        },
      },
      required: ["name"],
      propertyOrdering: ["name"],
    },
  },
  {
    name: "write_artifact",
    description: "Create or overwrite a deliverable artifact file in the virtual workspace.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        name: {
          type: Type.STRING,
          description: "Relative filename for the artifact (e.g. 'report.md' or 'result.json').",
        },
        content: {
          type: Type.STRING,
          description: "Full text content to write to the artifact file.",
        },
      },
      required: ["name", "content"],
      propertyOrdering: ["name", "content"],
    },
  },
  {
    name: "submit_deliverable",
    description:
      "Submit the completed deliverables after all required artifacts are written and verified.",
    parameters: {
      type: Type.OBJECT,
      properties: {
        summary: {
          type: Type.STRING,
          description: "Concise non-empty summary of the completed work and artifacts produced.",
        },
      },
      required: ["summary"],
      propertyOrdering: ["summary"],
    },
  },
]);

export interface VirtualWorkspace {
  readonly sortedInputEntries: readonly InputEntry[];
  readonly inputMap: ReadonlyMap<string, string>;
  readonly skills: HarnessTree["skills"];
  readonly availableSkills: readonly string[];
  readonly artifacts: Map<string, string>;
  currentTotalArtifactChars: number;
  readonly loadedSkillsSet: Set<string>;
  readonly loadedSkills: string[];
}

export function compareStrings(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

export function normalizeInputs(inputs: Readonly<Record<string, string>> | undefined): {
  readonly sortedEntries: readonly InputEntry[];
  readonly inputMap: ReadonlyMap<string, string>;
} {
  if (inputs === undefined) {
    return { sortedEntries: [], inputMap: new Map<string, string>() };
  }
  const sortedEntries: InputEntry[] = Object.entries(inputs)
    .map(([name, content]) => ({ name, content }))
    .sort((a, b) => compareStrings(a.name, b.name));
  const inputMap = new Map<string, string>();
  for (const entry of sortedEntries) {
    inputMap.set(entry.name, entry.content);
  }
  return { sortedEntries, inputMap };
}

export function createVirtualWorkspace(
  inputs: Readonly<Record<string, string>> | undefined,
  skills: HarnessTree["skills"],
): VirtualWorkspace {
  const { sortedEntries, inputMap } = normalizeInputs(inputs);
  const availableSkills = Object.keys(skills).sort(compareStrings);
  return {
    sortedInputEntries: sortedEntries,
    inputMap,
    skills,
    availableSkills,
    artifacts: new Map<string, string>(),
    currentTotalArtifactChars: 0,
    loadedSkillsSet: new Set<string>(),
    loadedSkills: [],
  };
}

export function buildInitialUserContent(
  task: string,
  inputEntries: readonly InputEntry[],
): Content {
  const lines: string[] = ["## Task", task, "", "## Available Input Files"];
  if (inputEntries.length === 0) {
    lines.push("(none)");
  } else {
    for (const entry of inputEntries) {
      lines.push(`- ${entry.name} (${entry.content.length} chars)`);
    }
  }
  return deepFreeze<Content>({
    role: "user",
    parts: [{ text: lines.join("\n") }],
  });
}

export function executeStandardTool(
  workspace: VirtualWorkspace,
  callName: string,
  args: Record<string, unknown> | undefined,
): ToolExecutionOutcome {
  switch (callName) {
    case "list_inputs": {
      return {
        ok: true,
        toolName: "list_inputs",
        output: {
          files: workspace.sortedInputEntries.map((entry) => ({
            name: entry.name,
            chars: entry.content.length,
          })),
        },
      };
    }

    case "read_input": {
      const rawName = args?.name;
      if (typeof rawName !== "string") {
        return {
          ok: false,
          error:
            "Invalid argument: 'name' must be a string. Use list_inputs() to see available files.",
        };
      }
      const validation = validateVirtualFilename(rawName);
      if (!validation.ok) {
        return {
          ok: false,
          error: `Invalid input filename "${rawName}": ${validation.reason} Use list_inputs() to see available files.`,
        };
      }
      const rawContent = workspace.inputMap.get(rawName);
      if (rawContent === undefined) {
        return {
          ok: false,
          error: `Input file "${rawName}" not found. Use list_inputs() to see available files.`,
        };
      }
      const totalChars = rawContent.length;
      const truncated = totalChars > EXECUTOR_LIMITS.MAX_READ_INPUT_CHARS;
      const content = truncated
        ? rawContent.slice(0, EXECUTOR_LIMITS.MAX_READ_INPUT_CHARS)
        : rawContent;
      return {
        ok: true,
        toolName: "read_input",
        output: {
          name: rawName,
          content,
          truncated,
          totalChars,
        },
      };
    }

    case "load_skill": {
      const availableText =
        workspace.availableSkills.length > 0 ? workspace.availableSkills.join(", ") : "(none)";
      const rawName = args?.name;
      if (typeof rawName !== "string" || rawName.length === 0) {
        return {
          ok: false,
          error: `Invalid argument: 'name' must be a non-empty string. Available skills: ${availableText}.`,
        };
      }
      if (!Object.hasOwn(workspace.skills, rawName)) {
        return {
          ok: false,
          error: `Skill "${rawName}" not found. Available skills: ${availableText}.`,
        };
      }
      const skill = workspace.skills[rawName];
      if (skill === undefined) {
        return {
          ok: false,
          error: `Skill "${rawName}" not found. Available skills: ${availableText}.`,
        };
      }
      if (!workspace.loadedSkillsSet.has(rawName)) {
        workspace.loadedSkillsSet.add(rawName);
        workspace.loadedSkills.push(rawName);
      }
      return {
        ok: true,
        toolName: "load_skill",
        output: {
          name: rawName,
          description: skill.description,
          body: skill.body,
        },
      };
    }

    case "write_artifact": {
      const rawName = args?.name;
      const rawContent = args?.content;
      if (typeof rawName !== "string") {
        return {
          ok: false,
          error: "Invalid argument: 'name' must be a string.",
        };
      }
      if (typeof rawContent !== "string") {
        return {
          ok: false,
          error: "Invalid argument: 'content' must be a string.",
        };
      }
      const validation = validateVirtualFilename(rawName);
      if (!validation.ok) {
        return {
          ok: false,
          error: `Invalid artifact filename "${rawName}": ${validation.reason}`,
        };
      }
      if (rawContent.length > EXECUTOR_LIMITS.MAX_SINGLE_ARTIFACT_CHARS) {
        return {
          ok: false,
          error: `Artifact "${rawName}" exceeds maximum single-file size of ${EXECUTOR_LIMITS.MAX_SINGLE_ARTIFACT_CHARS} characters (got ${rawContent.length}).`,
        };
      }
      const existingContent = workspace.artifacts.get(rawName);
      const overwritten = existingContent !== undefined;
      const existingChars = existingContent?.length ?? 0;

      if (!overwritten && workspace.artifacts.size >= EXECUTOR_LIMITS.MAX_ARTIFACTS) {
        return {
          ok: false,
          error: `Cannot create artifact "${rawName}": maximum artifact count (${EXECUTOR_LIMITS.MAX_ARTIFACTS}) reached.`,
        };
      }
      const nextTotalChars =
        workspace.currentTotalArtifactChars - existingChars + rawContent.length;
      if (nextTotalChars > EXECUTOR_LIMITS.MAX_TOTAL_ARTIFACT_CHARS) {
        return {
          ok: false,
          error: `Cannot write artifact "${rawName}": total artifact size would be ${nextTotalChars} characters, exceeding the limit of ${EXECUTOR_LIMITS.MAX_TOTAL_ARTIFACT_CHARS} characters.`,
        };
      }
      workspace.artifacts.set(rawName, rawContent);
      workspace.currentTotalArtifactChars = nextTotalChars;
      return {
        ok: true,
        toolName: "write_artifact",
        output: {
          name: rawName,
          chars: rawContent.length,
          overwritten,
        },
      };
    }

    default: {
      return {
        ok: false,
        error: `Unknown tool "${callName}". Available tools: list_inputs, read_input, load_skill, write_artifact, submit_deliverable.`,
      };
    }
  }
}

export function buildArtifactsRecord(
  artifacts: ReadonlyMap<string, string>,
): Readonly<Record<string, string>> {
  const record: Record<string, string> = {};
  const sortedNames = [...artifacts.keys()].sort(compareStrings);
  for (const name of sortedNames) {
    const content = artifacts.get(name);
    if (content !== undefined) {
      Object.defineProperty(record, name, {
        value: content,
        enumerable: true,
        writable: false,
        configurable: true,
      });
    }
  }
  return record;
}

export function createFunctionResponsePart(
  call: FunctionCall,
  callName: string,
  response: Record<string, unknown>,
): Part {
  return {
    functionResponse: {
      ...(call.id !== undefined ? { id: call.id } : {}),
      name: callName,
      response,
    },
  };
}
