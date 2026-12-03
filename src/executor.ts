import {
  type Content,
  type FunctionCall,
  type FunctionDeclaration,
  type Part,
  Type,
} from "@google/genai";
import {
  type BeforeFinishViolation,
  evaluateAfterToolHooks,
  evaluateBeforeFinishHooks,
  type HarnessTree,
  RUNTIME_CONFIG_LIMITS,
  type ToolName,
  validateVirtualFilename,
} from "./harness";
import {
  type LlmClient,
  type LlmToolTurnRequest,
  summarizeTokenUsages,
  type TokenUsage,
  type TokenUsageSummary,
} from "./llm";

export type RolloutStatus =
  | "submitted"
  | "max_turns_exceeded"
  | "stopped_without_submit"
  | "hook_block_limit_exceeded";

export interface RolloutMetrics {
  readonly turns: number;
  readonly toolCalls: number;
  readonly toolErrors: number;
  readonly hookBlocks: number;
  readonly loadedSkills: readonly string[];
  readonly compactionCount: number;
  readonly tokenUsage: TokenUsageSummary;
}

export interface RolloutResult {
  readonly status: RolloutStatus;
  readonly submitted: boolean;
  readonly finalSummary: string | null;
  readonly artifacts: Readonly<Record<string, string>>;
  readonly trajectory: string;
  readonly metrics: RolloutMetrics;
}

export interface RunRolloutParams {
  readonly llm: LlmClient;
  readonly harness: HarnessTree;
  readonly task: string;
  readonly inputs?: Readonly<Record<string, string>>;
  readonly model: string;
  readonly maxToolTurns?: number;
  readonly temperature?: number;
}

export const SHORT_TERM_MEMORY_LIMITS = Object.freeze({
  COMPACTION_TRIGGER_CHARS: 180_000,
  PRESERVE_HEAD_CONTENTS: 1,
  PRESERVE_TAIL_TURNS: 2,
  COMPACTED_TOOL_OUTPUT_PREVIEW_CHARS: 1_200,
  COMPACTION_MIN_SAVINGS_CHARS: 30_000,
  MAX_COMPACTIONS_PER_ROLLOUT: 2,
} as const);

export const EXECUTOR_LIMITS = Object.freeze({
  MAX_READ_INPUT_CHARS: 20_000,
  MAX_ARTIFACTS: 20,
  MAX_SINGLE_ARTIFACT_CHARS: 100_000,
  MAX_TOTAL_ARTIFACT_CHARS: 200_000,
  MAX_FINISH_HOOK_BLOCKS: 3,
  MAX_FINISH_NUDGES: 2,
  AFTER_TOOL_ERROR_SAMPLE_CHARS: 2_000,
  MAX_TRAJECTORY_CHARS: 16_000,
  TRAJECTORY_HEAD_CHARS: 3_000,
  TRAJECTORY_TAIL_CHARS: 11_000,
  TRAJECTORY_MIDDLE_ALERT_BUDGET_CHARS: 2_000,
  EVENT_MAX_ASSISTANT_CHARS: 1_500,
  EVENT_MAX_ACTION_CHARS: 800,
  EVENT_WRITE_ARTIFACT_PREVIEW_CHARS: 400,
  EVENT_MAX_OBSERVATION_CHARS: 1_500,
  EVENT_OBSERVATION_HEAD_CHARS: 1_200,
  EVENT_OBSERVATION_TAIL_CHARS: 200,
  EVENT_MAX_ERROR_CHARS: 1_000,
} as const);

export type CompactionPhase = "none" | "phase_a" | "phase_b";

export interface CompactionLimits {
  readonly compactionTriggerChars?: number;
  readonly preserveHeadContents?: number;
  readonly preserveTailTurns?: number;
  readonly compactedToolOutputPreviewChars?: number;
  readonly compactionMinSavingsChars?: number;
  readonly maxCompactionsPerRollout?: number;
}

export interface CompactShortTermMemoryResult {
  readonly contents: readonly Content[];
  readonly compacted: boolean;
  readonly phase: CompactionPhase;
  readonly charsBefore: number;
  readonly charsAfter: number;
  readonly savedChars: number;
  readonly compactionCount: number;
}

const COMPACTED_PREVIEW_HEAD_CHARS = 800;
const COMPACTED_PREVIEW_TAIL_CHARS = 200;
const MAX_PHASE_B_SUMMARY_CHARS = 4_000;
const MAX_PHASE_B_TEXT_SNIPPET_CHARS = 120;
const MAX_OBSERVATION_ERROR_HINT_RESERVE_CHARS = 400;
const PHASE_B_USER_CONTINUATION_TEXT =
  "Proceed using the compacted summary and current virtual artifacts.";
const ALREADY_SUBMITTED_ERROR = "Deliverable already submitted";
const HOOK_BLOCK_LIMIT_EXCEEDED_LOG = `[HOOK BLOCK] Maximum beforeFinish block limit (${EXECUTOR_LIMITS.MAX_FINISH_HOOK_BLOCKS}) reached; terminating rollout.`;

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

interface InputEntry {
  readonly name: string;
  readonly content: string;
}

type TrajectoryEventKind =
  | "assistant"
  | "action"
  | "observation"
  | "observation_error"
  | "hook_block";

interface TrajectoryEvent {
  readonly kind: TrajectoryEventKind;
  readonly text: string;
}

type ToolExecutionOutcome =
  | {
      readonly ok: true;
      readonly output: Record<string, unknown>;
      readonly toolName: ToolName;
    }
  | {
      readonly ok: false;
      readonly error: string;
    };

function compareStrings(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return false;
  }
  const proto: unknown = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function normalizeInputs(inputs: Readonly<Record<string, string>> | undefined): {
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

function buildInitialUserContent(task: string, inputEntries: readonly InputEntry[]): Content {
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

function measureContentsChars(contents: readonly Content[]): number {
  return JSON.stringify(contents).length;
}

function buildCompactedPreview(text: string, maxPreviewChars: number): string {
  if (text.length <= maxPreviewChars) {
    return text;
  }
  if (maxPreviewChars >= COMPACTED_PREVIEW_HEAD_CHARS + COMPACTED_PREVIEW_TAIL_CHARS + 64) {
    const omittedChars = text.length - COMPACTED_PREVIEW_HEAD_CHARS - COMPACTED_PREVIEW_TAIL_CHARS;
    const marker = `\n...[compacted ${omittedChars} chars]...\n`;
    const preview = `${text.slice(0, COMPACTED_PREVIEW_HEAD_CHARS)}${marker}${text.slice(-COMPACTED_PREVIEW_TAIL_CHARS)}`;
    if (preview.length <= maxPreviewChars) {
      return preview;
    }
  }
  const fallbackMarker = "\n...[compacted]...\n";
  if (maxPreviewChars <= fallbackMarker.length + 2) {
    return text.slice(0, maxPreviewChars);
  }
  const available = maxPreviewChars - fallbackMarker.length;
  const headLen = Math.ceil(available * 0.8);
  const tailLen = available - headLen;
  return `${text.slice(0, headLen)}${fallbackMarker}${tailLen > 0 ? text.slice(-tailLen) : ""}`;
}

function compactUserPartPhaseA(
  part: Part,
  previewLimit: number,
): { readonly part: Part; readonly changed: boolean } {
  const fnResponse = part.functionResponse;
  if (fnResponse === undefined || fnResponse.response === undefined) {
    return { part, changed: false };
  }

  const toolName = fnResponse.name;
  if (toolName !== "read_input" && toolName !== "load_skill") {
    return { part, changed: false };
  }

  const rawOutput = fnResponse.response.output;
  if (!isPlainObject(rawOutput)) {
    return { part, changed: false };
  }

  const fieldName = toolName === "read_input" ? "content" : "body";
  const rawField = rawOutput[fieldName];
  if (typeof rawField !== "string" || rawField.length <= previewLimit) {
    return { part, changed: false };
  }

  const compactedOutput: Record<string, unknown> = {
    ...rawOutput,
    [fieldName]: buildCompactedPreview(rawField, previewLimit),
    compacted: true,
  };

  const compactedPart: Part = {
    ...part,
    functionResponse: {
      ...fnResponse,
      response: {
        ...fnResponse.response,
        output: compactedOutput,
      },
    },
  };
  return { part: compactedPart, changed: true };
}

function compactUserContentPhaseA(
  content: Content,
  previewLimit: number,
): { readonly content: Content; readonly changed: boolean } {
  if (content.role !== "user" || content.parts === undefined || content.parts.length === 0) {
    return { content, changed: false };
  }

  let anyChanged = false;
  const nextParts: Part[] = content.parts.map((part) => {
    const res = compactUserPartPhaseA(part, previewLimit);
    if (res.changed) {
      anyChanged = true;
    }
    return res.part;
  });

  if (!anyChanged) {
    return { content, changed: false };
  }
  return {
    content: {
      ...content,
      parts: nextParts,
    },
    changed: true,
  };
}

function summarizeFunctionCallForPhaseB(call: FunctionCall): string {
  const name = call.name ?? "unknown";
  const args = call.args;
  if (args === undefined) {
    return `${name}()`;
  }
  if (name === "write_artifact") {
    const fileName = typeof args.name === "string" ? args.name : "?";
    const contentLen = typeof args.content === "string" ? args.content.length : 0;
    return `write_artifact(name=${JSON.stringify(fileName)}, chars=${contentLen})`;
  }
  if (name === "read_input" || name === "load_skill") {
    const targetName = typeof args.name === "string" ? args.name : "?";
    return `${name}(name=${JSON.stringify(targetName)})`;
  }
  if (name === "submit_deliverable") {
    const summaryText = typeof args.summary === "string" ? args.summary : "";
    const snippet = summaryText.length > 60 ? `${summaryText.slice(0, 60)}...` : summaryText;
    return `submit_deliverable(summary=${JSON.stringify(snippet)})`;
  }
  return `${name}()`;
}

function summarizeFunctionResponseForPhaseB(part: Part): string | null {
  const fnResponse = part.functionResponse;
  if (fnResponse === undefined) {
    return null;
  }
  const name = fnResponse.name ?? "unknown";
  const response = fnResponse.response;
  if (response !== undefined && typeof response.error === "string") {
    const errSnippet =
      response.error.length > MAX_PHASE_B_TEXT_SNIPPET_CHARS
        ? `${response.error.slice(0, MAX_PHASE_B_TEXT_SNIPPET_CHARS)}...`
        : response.error;
    return `${name}:error(${errSnippet})`;
  }
  return `${name}:ok`;
}

function summarizeTurnPairForPhaseB(
  turnNumber: number,
  modelContent: Content | undefined,
  userContent: Content | undefined,
): string {
  const modelParts = modelContent?.parts ?? [];
  const userParts = userContent?.parts ?? [];

  const callSummaries: string[] = [];
  const textSnippets: string[] = [];

  for (const part of modelParts) {
    if (part.functionCall !== undefined) {
      callSummaries.push(summarizeFunctionCallForPhaseB(part.functionCall));
    } else if (typeof part.text === "string" && part.text.trim().length > 0) {
      const normalized = part.text.trim().replace(/\s+/g, " ");
      textSnippets.push(
        normalized.length > MAX_PHASE_B_TEXT_SNIPPET_CHARS
          ? `${normalized.slice(0, MAX_PHASE_B_TEXT_SNIPPET_CHARS)}...`
          : normalized,
      );
    }
  }

  const responseSummaries: string[] = [];
  for (const part of userParts) {
    const summary = summarizeFunctionResponseForPhaseB(part);
    if (summary !== null) {
      responseSummaries.push(summary);
    }
  }

  const segments: string[] = [];
  if (callSummaries.length > 0) {
    segments.push(`calls=[${callSummaries.join(", ")}]`);
  }
  if (responseSummaries.length > 0) {
    segments.push(`results=[${responseSummaries.join(", ")}]`);
  }
  if (callSummaries.length === 0 && textSnippets.length > 0) {
    segments.push(`text=${JSON.stringify(textSnippets[0])}`);
  }
  if (segments.length === 0) {
    segments.push("(empty turn)");
  }
  return `Turn ${turnNumber}: ${segments.join("; ")}`;
}

function buildPhaseBSummaryPair(middleContents: readonly Content[]): readonly [Content, Content] {
  const pairCount = Math.floor(middleContents.length / 2);
  const header = `[Compacted earlier turns 1..${pairCount}]`;
  const lines: string[] = [header];
  let currentLength = header.length;

  for (let pairIdx = 0; pairIdx < pairCount; pairIdx += 1) {
    const line = summarizeTurnPairForPhaseB(
      pairIdx + 1,
      middleContents[pairIdx * 2],
      middleContents[pairIdx * 2 + 1],
    );
    const additionLen = 1 + line.length;
    if (currentLength + additionLen > MAX_PHASE_B_SUMMARY_CHARS - 64) {
      const remaining = pairCount - pairIdx;
      lines.push(`... (${remaining} more earlier turn(s) omitted)`);
      break;
    }
    lines.push(line);
    currentLength += additionLen;
  }

  const modelSummary: Content = {
    role: "model",
    parts: [{ text: lines.join("\n") }],
  };
  const userContinuation: Content = {
    role: "user",
    parts: [{ text: PHASE_B_USER_CONTINUATION_TEXT }],
  };
  return [modelSummary, userContinuation];
}

export function compactShortTermMemoryIfNeeded(
  contents: readonly Content[],
  compactionCount: number,
  limits?: CompactionLimits,
): CompactShortTermMemoryResult {
  const triggerChars =
    limits?.compactionTriggerChars ?? SHORT_TERM_MEMORY_LIMITS.COMPACTION_TRIGGER_CHARS;
  const preserveHeadContents =
    limits?.preserveHeadContents ?? SHORT_TERM_MEMORY_LIMITS.PRESERVE_HEAD_CONTENTS;
  const preserveTailTurns =
    limits?.preserveTailTurns ?? SHORT_TERM_MEMORY_LIMITS.PRESERVE_TAIL_TURNS;
  const previewLimit =
    limits?.compactedToolOutputPreviewChars ??
    SHORT_TERM_MEMORY_LIMITS.COMPACTED_TOOL_OUTPUT_PREVIEW_CHARS;
  const minSavingsChars =
    limits?.compactionMinSavingsChars ?? SHORT_TERM_MEMORY_LIMITS.COMPACTION_MIN_SAVINGS_CHARS;
  const maxCompactions =
    limits?.maxCompactionsPerRollout ?? SHORT_TERM_MEMORY_LIMITS.MAX_COMPACTIONS_PER_ROLLOUT;

  const charsBefore = measureContentsChars(contents);

  const unchanged = (): CompactShortTermMemoryResult => ({
    contents,
    compacted: false,
    phase: "none",
    charsBefore,
    charsAfter: charsBefore,
    savedChars: 0,
    compactionCount,
  });

  if (compactionCount >= maxCompactions || charsBefore <= triggerChars) {
    return unchanged();
  }

  const preserveTailContents = preserveTailTurns * 2;
  const compactableEnd = contents.length - preserveTailContents;
  if (compactableEnd <= preserveHeadContents) {
    return unchanged();
  }

  // Phase A: compact only oversized read_input / load_skill functionResponses in earlier user turns.
  // Never mutate head, preserved tail, or any model turn / thoughtSignature.
  let phaseAChanged = false;
  const phaseAContents: Content[] = contents.map((content, idx) => {
    if (idx < preserveHeadContents || idx >= compactableEnd) {
      return content;
    }
    const res = compactUserContentPhaseA(content, previewLimit);
    if (res.changed) {
      phaseAChanged = true;
    }
    return res.content;
  });

  const phaseAChars = phaseAChanged ? measureContentsChars(phaseAContents) : charsBefore;
  const phaseASaved = charsBefore - phaseAChars;

  if (phaseAChars <= triggerChars) {
    if (phaseASaved < minSavingsChars) {
      return unchanged();
    }
    return {
      contents: phaseAContents,
      compacted: true,
      phase: "phase_a",
      charsBefore,
      charsAfter: phaseAChars,
      savedChars: phaseASaved,
      compactionCount: compactionCount + 1,
    };
  }

  // Phase B fallback: only when still > triggerChars after Phase A.
  // Align middle slice to complete (model, user) pairs so role alternation stays valid.
  let phaseBEnd = compactableEnd;
  if ((phaseBEnd - preserveHeadContents) % 2 !== 0) {
    phaseBEnd -= 1;
  }
  if (phaseBEnd <= preserveHeadContents) {
    return unchanged();
  }

  const head = contents.slice(0, preserveHeadContents);
  const middle = contents.slice(preserveHeadContents, phaseBEnd);
  const tail = contents.slice(phaseBEnd);
  const [compactedModel, compactedUser] = buildPhaseBSummaryPair(middle);
  const phaseBContents: readonly Content[] = [...head, compactedModel, compactedUser, ...tail];
  const phaseBChars = measureContentsChars(phaseBContents);
  const phaseBSaved = charsBefore - phaseBChars;

  if (phaseBSaved < minSavingsChars) {
    return unchanged();
  }

  return {
    contents: phaseBContents,
    compacted: true,
    phase: "phase_b",
    charsBefore,
    charsAfter: phaseBChars,
    savedChars: phaseBSaved,
    compactionCount: compactionCount + 1,
  };
}

function formatViolationSummary(violation: BeforeFinishViolation): string {
  return `[hook:${violation.hookId}] ${violation.blockReason} (${violation.details.join(" ")})`;
}

function buildFinishNudgeText(unmetViolations: readonly BeforeFinishViolation[]): string {
  const base =
    "You stopped without calling submit_deliverable. Complete any remaining work and call submit_deliverable(summary) to finish.";
  if (unmetViolations.length === 0) {
    return base;
  }
  const unmetLines = unmetViolations.map((v) => `- ${formatViolationSummary(v)}`);
  return `${base}\nCurrently unmet beforeFinish requirements:\n${unmetLines.join("\n")}`;
}

function truncateHead(text: string, maxChars: number): string {
  if (text.length <= maxChars) {
    return text;
  }
  const suffix = "...[truncated]";
  if (maxChars <= suffix.length) {
    return text.slice(0, maxChars);
  }
  return `${text.slice(0, maxChars - suffix.length)}${suffix}`;
}

function formatAssistantEvent(text: string): TrajectoryEvent {
  return {
    kind: "assistant",
    text: truncateHead(`[ASSISTANT] ${text}`, EXECUTOR_LIMITS.EVENT_MAX_ASSISTANT_CHARS),
  };
}

function formatActionArgsForTrajectory(
  callName: string,
  args: Record<string, unknown> | undefined,
): string {
  if (args === undefined) {
    return "";
  }
  if (callName === "write_artifact") {
    const summarized: Record<string, unknown> = { ...args };
    if (
      typeof summarized.content === "string" &&
      summarized.content.length > EXECUTOR_LIMITS.EVENT_WRITE_ARTIFACT_PREVIEW_CHARS
    ) {
      const fullLen = summarized.content.length;
      const preview = summarized.content.slice(
        0,
        EXECUTOR_LIMITS.EVENT_WRITE_ARTIFACT_PREVIEW_CHARS,
      );
      summarized.content = `${preview}...(${fullLen} chars total)`;
    }
    return JSON.stringify(summarized);
  }
  return JSON.stringify(args);
}

function formatActionEvent(
  callName: string,
  args: Record<string, unknown> | undefined,
): TrajectoryEvent {
  const serialized = formatActionArgsForTrajectory(callName, args);
  return {
    kind: "action",
    text: truncateHead(
      `[ACTION] ${callName}(${serialized})`,
      EXECUTOR_LIMITS.EVENT_MAX_ACTION_CHARS,
    ),
  };
}

function formatObservationEvent(
  callName: string,
  output: Record<string, unknown>,
): TrajectoryEvent {
  const full = `[OBSERVATION] ${callName}: ${JSON.stringify(output)}`;
  if (full.length <= EXECUTOR_LIMITS.EVENT_MAX_OBSERVATION_CHARS) {
    return { kind: "observation", text: full };
  }
  const headChars = EXECUTOR_LIMITS.EVENT_OBSERVATION_HEAD_CHARS;
  const tailChars = EXECUTOR_LIMITS.EVENT_OBSERVATION_TAIL_CHARS;
  const omitted = full.length - headChars - tailChars;
  const marker = `\n...[truncated ${omitted} chars]...\n`;
  const formatted = `${full.slice(0, headChars)}${marker}${full.slice(-tailChars)}`;
  return {
    kind: "observation",
    text:
      formatted.length <= EXECUTOR_LIMITS.EVENT_MAX_OBSERVATION_CHARS
        ? formatted
        : truncateHead(formatted, EXECUTOR_LIMITS.EVENT_MAX_OBSERVATION_CHARS),
  };
}

function formatObservationErrorEvent(
  callName: string,
  errorMessage: string,
  hints: readonly string[],
): TrajectoryEvent {
  const prefix = `[OBSERVATION ERROR] ${callName}: `;
  if (hints.length === 0) {
    return {
      kind: "observation_error",
      text: truncateHead(`${prefix}${errorMessage}`, EXECUTOR_LIMITS.EVENT_MAX_ERROR_CHARS),
    };
  }
  const hintSuffix = ` ${hints.map((hint) => `[HINT] ${hint}`).join(" ")}`;
  const full = `${prefix}${errorMessage}${hintSuffix}`;
  if (full.length <= EXECUTOR_LIMITS.EVENT_MAX_ERROR_CHARS) {
    return { kind: "observation_error", text: full };
  }
  const boundedHintSuffix = truncateHead(hintSuffix, MAX_OBSERVATION_ERROR_HINT_RESERVE_CHARS);
  const errorBudget = Math.max(
    0,
    EXECUTOR_LIMITS.EVENT_MAX_ERROR_CHARS - prefix.length - boundedHintSuffix.length,
  );
  const boundedError = truncateHead(errorMessage, errorBudget);
  return {
    kind: "observation_error",
    text: truncateHead(
      `${prefix}${boundedError}${boundedHintSuffix}`,
      EXECUTOR_LIMITS.EVENT_MAX_ERROR_CHARS,
    ),
  };
}

function formatHookBlockEvent(violation: BeforeFinishViolation): TrajectoryEvent {
  return {
    kind: "hook_block",
    text: truncateHead(
      `[HOOK BLOCK] ${formatViolationSummary(violation)}`,
      EXECUTOR_LIMITS.EVENT_MAX_ERROR_CHARS,
    ),
  };
}

function formatTrajectory(events: readonly TrajectoryEvent[]): string {
  const full = events.map((event) => event.text).join("\n");
  if (full.length <= EXECUTOR_LIMITS.MAX_TRAJECTORY_CHARS) {
    return full;
  }

  // Select head events up to TRAJECTORY_HEAD_CHARS.
  const headParts: string[] = [];
  let headChars = 0;
  let headEndIdx = 0;
  while (headEndIdx < events.length) {
    const candidate = events[headEndIdx];
    if (candidate === undefined) {
      break;
    }
    const nextChars = headChars + (headParts.length > 0 ? 1 : 0) + candidate.text.length;
    if (nextChars > EXECUTOR_LIMITS.TRAJECTORY_HEAD_CHARS) {
      break;
    }
    headParts.push(candidate.text);
    headChars = nextChars;
    headEndIdx += 1;
  }

  // Select tail events up to TRAJECTORY_TAIL_CHARS without overlapping head.
  const tailPartsReversed: string[] = [];
  let tailChars = 0;
  let tailStartIdx = events.length;
  while (tailStartIdx > headEndIdx) {
    const candidate = events[tailStartIdx - 1];
    if (candidate === undefined) {
      break;
    }
    const nextChars = tailChars + (tailPartsReversed.length > 0 ? 1 : 0) + candidate.text.length;
    if (nextChars > EXECUTOR_LIMITS.TRAJECTORY_TAIL_CHARS) {
      break;
    }
    tailPartsReversed.push(candidate.text);
    tailChars = nextChars;
    tailStartIdx -= 1;
  }
  const tailParts = tailPartsReversed.reverse();

  const headText = headParts.join("\n");
  const tailText = tailParts.join("\n");
  const middleEvents = events.slice(headEndIdx, tailStartIdx);

  const separatorCount = (headText.length > 0 ? 1 : 0) + (tailText.length > 0 ? 1 : 0);
  const availableMiddleBudget = Math.max(
    0,
    EXECUTOR_LIMITS.MAX_TRAJECTORY_CHARS - headText.length - tailText.length - separatorCount,
  );
  const middleAlertBudget = Math.min(
    EXECUTOR_LIMITS.TRAJECTORY_MIDDLE_ALERT_BUDGET_CHARS,
    availableMiddleBudget,
  );

  const middleAlerts = middleEvents.filter(
    (event) => event.kind === "observation_error" || event.kind === "hook_block",
  );

  const preservedAlerts: string[] = [];
  // Reserve room for the omission marker header line.
  const markerReserve = 96;
  const alertTextBudget = Math.max(0, middleAlertBudget - markerReserve);
  let usedAlertChars = 0;

  for (const alert of middleAlerts) {
    const sep = preservedAlerts.length > 0 ? 1 : 0;
    if (usedAlertChars + sep + alert.text.length <= alertTextBudget) {
      preservedAlerts.push(alert.text);
      usedAlertChars += sep + alert.text.length;
    } else {
      const remaining = alertTextBudget - usedAlertChars - sep;
      if (remaining >= 80) {
        preservedAlerts.push(truncateHead(alert.text, remaining));
        usedAlertChars += sep + remaining;
      }
      break;
    }
  }

  const omittedCount = middleEvents.length - preservedAlerts.length;
  const omissionMarker =
    preservedAlerts.length > 0
      ? `[... omitted ${omittedCount} middle trajectory event(s); preserved ${preservedAlerts.length} error/block event(s) ...]`
      : `[... omitted ${middleEvents.length} middle trajectory event(s) ...]`;

  const rawMiddleSection =
    preservedAlerts.length > 0
      ? `${omissionMarker}\n${preservedAlerts.join("\n")}`
      : omissionMarker;
  const middleSection =
    rawMiddleSection.length <= availableMiddleBudget
      ? rawMiddleSection
      : truncateHead(rawMiddleSection, availableMiddleBudget);

  const combined = [headText, middleSection, tailText]
    .filter((section) => section.length > 0)
    .join("\n");

  return combined.length <= EXECUTOR_LIMITS.MAX_TRAJECTORY_CHARS
    ? combined
    : combined.slice(0, EXECUTOR_LIMITS.MAX_TRAJECTORY_CHARS);
}

function buildArtifactsRecord(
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

function createFunctionResponsePart(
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

export async function runRollout(params: RunRolloutParams): Promise<RolloutResult> {
  const maxToolTurns = params.maxToolTurns ?? RUNTIME_CONFIG_LIMITS.DEFAULT_MAX_TOOL_TURNS;
  const { sortedEntries: sortedInputEntries, inputMap } = normalizeInputs(params.inputs);
  const availableSkills = Object.keys(params.harness.skills).sort(compareStrings);

  const initialUserContent = buildInitialUserContent(params.task, sortedInputEntries);
  let contents: readonly Content[] = [initialUserContent];

  const artifacts = new Map<string, string>();
  let currentTotalArtifactChars = 0;
  const succeededTools = new Set<ToolName>();
  const loadedSkillsSet = new Set<string>();
  const loadedSkills: string[] = [];
  const trajectoryEvents: TrajectoryEvent[] = [];
  const tokenUsages: TokenUsage[] = [];

  let turns = 0;
  let toolCalls = 0;
  let toolErrors = 0;
  let hookBlocks = 0;
  let finishNudges = 0;
  let compactionCount = 0;
  let submitted = false;
  let finalSummary: string | null = null;

  const buildResult = (status: RolloutStatus): RolloutResult => ({
    status,
    submitted: status === "submitted",
    finalSummary: status === "submitted" ? finalSummary : null,
    artifacts: buildArtifactsRecord(artifacts),
    trajectory: formatTrajectory(trajectoryEvents),
    metrics: {
      turns,
      toolCalls,
      toolErrors,
      hookBlocks,
      loadedSkills: [...loadedSkills],
      compactionCount,
      tokenUsage: summarizeTokenUsages(tokenUsages),
    },
  });

  const executeStandardTool = (
    callName: string,
    args: Record<string, unknown> | undefined,
  ): ToolExecutionOutcome => {
    switch (callName) {
      case "list_inputs": {
        return {
          ok: true,
          toolName: "list_inputs",
          output: {
            files: sortedInputEntries.map((entry) => ({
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
        const rawContent = inputMap.get(rawName);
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
        const availableText = availableSkills.length > 0 ? availableSkills.join(", ") : "(none)";
        const rawName = args?.name;
        if (typeof rawName !== "string" || rawName.length === 0) {
          return {
            ok: false,
            error: `Invalid argument: 'name' must be a non-empty string. Available skills: ${availableText}.`,
          };
        }
        if (!Object.hasOwn(params.harness.skills, rawName)) {
          return {
            ok: false,
            error: `Skill "${rawName}" not found. Available skills: ${availableText}.`,
          };
        }
        const skill = params.harness.skills[rawName];
        if (skill === undefined) {
          return {
            ok: false,
            error: `Skill "${rawName}" not found. Available skills: ${availableText}.`,
          };
        }
        if (!loadedSkillsSet.has(rawName)) {
          loadedSkillsSet.add(rawName);
          loadedSkills.push(rawName);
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
        const existingContent = artifacts.get(rawName);
        const overwritten = existingContent !== undefined;
        const existingChars = existingContent?.length ?? 0;

        if (!overwritten && artifacts.size >= EXECUTOR_LIMITS.MAX_ARTIFACTS) {
          return {
            ok: false,
            error: `Cannot create artifact "${rawName}": maximum artifact count (${EXECUTOR_LIMITS.MAX_ARTIFACTS}) reached.`,
          };
        }
        const nextTotalChars = currentTotalArtifactChars - existingChars + rawContent.length;
        if (nextTotalChars > EXECUTOR_LIMITS.MAX_TOTAL_ARTIFACT_CHARS) {
          return {
            ok: false,
            error: `Cannot write artifact "${rawName}": total artifact size would be ${nextTotalChars} characters, exceeding the limit of ${EXECUTOR_LIMITS.MAX_TOTAL_ARTIFACT_CHARS} characters.`,
          };
        }
        artifacts.set(rawName, rawContent);
        currentTotalArtifactChars = nextTotalChars;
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
  };

  while (turns < maxToolTurns) {
    const compacted = compactShortTermMemoryIfNeeded(contents, compactionCount);
    if (compacted.compacted) {
      contents = compacted.contents;
      compactionCount = compacted.compactionCount;
    }

    const request: LlmToolTurnRequest = {
      model: params.model,
      systemInstruction: params.harness.system,
      contents: [...contents],
      functionDeclarations: EXECUTOR_FUNCTION_DECLARATIONS,
      ...(params.temperature !== undefined ? { temperature: params.temperature } : {}),
    };

    const response = await params.llm.generateToolTurn(request);
    turns += 1;
    tokenUsages.push(response.usage);

    if (response.text.trim().length > 0) {
      trajectoryEvents.push(formatAssistantEvent(response.text));
    }

    if (response.functionCalls.length === 0) {
      finishNudges += 1;
      if (finishNudges > EXECUTOR_LIMITS.MAX_FINISH_NUDGES) {
        return buildResult("stopped_without_submit");
      }
      const unmetViolations = evaluateBeforeFinishHooks(
        params.harness.hooks,
        succeededTools,
        artifacts,
      );
      const nudgeUserContent: Content = {
        role: "user",
        parts: [{ text: buildFinishNudgeText(unmetViolations) }],
      };
      contents = [...contents, response.modelContent, nudgeUserContent];
      continue;
    }

    const functionResponseParts: Part[] = [];

    for (const call of response.functionCalls) {
      const callName = call.name ?? "unknown";
      toolCalls += 1;
      trajectoryEvents.push(formatActionEvent(callName, call.args));

      if (submitted) {
        toolErrors += 1;
        trajectoryEvents.push(formatObservationErrorEvent(callName, ALREADY_SUBMITTED_ERROR, []));
        functionResponseParts.push(
          createFunctionResponsePart(call, callName, { error: ALREADY_SUBMITTED_ERROR }),
        );
        continue;
      }

      if (callName === "submit_deliverable") {
        const rawSummary = call.args?.summary;
        if (typeof rawSummary !== "string" || rawSummary.trim().length === 0) {
          const errorMessage = "summary must be non-empty";
          toolErrors += 1;
          const hints = evaluateAfterToolHooks(
            params.harness.hooks,
            callName,
            errorMessage,
            EXECUTOR_LIMITS.AFTER_TOOL_ERROR_SAMPLE_CHARS,
          );
          trajectoryEvents.push(formatObservationErrorEvent(callName, errorMessage, hints));
          const payload: Record<string, unknown> =
            hints.length > 0 ? { error: errorMessage, hints: [...hints] } : { error: errorMessage };
          functionResponseParts.push(createFunctionResponsePart(call, callName, payload));
          continue;
        }

        const violations = evaluateBeforeFinishHooks(
          params.harness.hooks,
          succeededTools,
          artifacts,
        );
        if (violations.length > 0) {
          hookBlocks += 1;
          for (const violation of violations) {
            trajectoryEvents.push(formatHookBlockEvent(violation));
          }
          if (hookBlocks > EXECUTOR_LIMITS.MAX_FINISH_HOOK_BLOCKS) {
            trajectoryEvents.push({
              kind: "hook_block",
              text: HOOK_BLOCK_LIMIT_EXCEEDED_LOG,
            });
            return buildResult("hook_block_limit_exceeded");
          }
          const blockMessage = `Submission blocked by beforeFinish hook(s):\n${violations
            .map((violation) => `- ${formatViolationSummary(violation)}`)
            .join("\n")}`;
          functionResponseParts.push(
            createFunctionResponsePart(call, callName, { error: blockMessage }),
          );
          continue;
        }

        submitted = true;
        finalSummary = rawSummary;
        succeededTools.add("submit_deliverable");
        const artifactNames = [...artifacts.keys()].sort(compareStrings);
        const submitOutput: Record<string, unknown> = {
          accepted: true,
          summary: rawSummary,
          artifactNames,
        };
        trajectoryEvents.push(formatObservationEvent(callName, submitOutput));
        functionResponseParts.push(
          createFunctionResponsePart(call, callName, { output: submitOutput }),
        );
        continue;
      }

      const outcome = executeStandardTool(callName, call.args);
      if (outcome.ok) {
        succeededTools.add(outcome.toolName);
        trajectoryEvents.push(formatObservationEvent(callName, outcome.output));
        functionResponseParts.push(
          createFunctionResponsePart(call, callName, { output: outcome.output }),
        );
      } else {
        toolErrors += 1;
        const hints = evaluateAfterToolHooks(
          params.harness.hooks,
          callName,
          outcome.error,
          EXECUTOR_LIMITS.AFTER_TOOL_ERROR_SAMPLE_CHARS,
        );
        trajectoryEvents.push(formatObservationErrorEvent(callName, outcome.error, hints));
        const payload: Record<string, unknown> =
          hints.length > 0 ? { error: outcome.error, hints: [...hints] } : { error: outcome.error };
        functionResponseParts.push(createFunctionResponsePart(call, callName, payload));
      }
    }

    const toolResponsesUserContent: Content = {
      role: "user",
      parts: functionResponseParts,
    };
    contents = [...contents, response.modelContent, toolResponsesUserContent];

    if (submitted) {
      return buildResult("submitted");
    }
  }

  return buildResult("max_turns_exceeded");
}
