import type { Content, FunctionCall, Part } from "@google/genai";
import {
  type CompactionLimits,
  type CompactShortTermMemoryResult,
  SHORT_TERM_MEMORY_LIMITS,
} from "./types";

const COMPACTED_PREVIEW_HEAD_CHARS = 800;
const COMPACTED_PREVIEW_TAIL_CHARS = 200;
const MAX_PHASE_B_SUMMARY_CHARS = 4_000;
const MAX_PHASE_B_TEXT_SNIPPET_CHARS = 120;
const PHASE_B_USER_CONTINUATION_TEXT =
  "Proceed using the compacted summary and current virtual artifacts.";

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return false;
  }
  const proto: unknown = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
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
