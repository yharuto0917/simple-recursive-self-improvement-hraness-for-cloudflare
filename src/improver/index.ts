import type { Content } from "@google/genai";
import { escapeInstructionBoundaryTags } from "../executor";
import {
  applyPatchAndValidate,
  diffHarnesses,
  type HarnessDiff,
  type HarnessTree,
  type HarnessValidationIssue,
} from "../harness";
import {
  createEmptyTokenUsageSummary,
  type LlmClient,
  LlmJsonParseError,
  type LlmJsonRequest,
  type LlmJsonResponse,
  type LlmToolTurnRequest,
  type LlmToolTurnResponse,
  summarizeTokenUsages,
  type TokenUsage,
  type TokenUsageSummary,
} from "../llm";
import {
  buildComposeRolePrompt,
  buildProposeRolePrompt,
  buildReflectRolePrompt,
  buildValidationRetryPrompt,
  IMPROVER_SHARED_CONTEXT_ACK_TEXT,
  SHARED_IMPROVER_SYSTEM_INSTRUCTION,
} from "../prompts";
import { evaluateReflectGuards } from "./guards";
import { parseComposeOutput, parseProposeOutput, parseReflectOutput } from "./parsers";
import {
  COMPOSE_RESPONSE_SCHEMA,
  IMPROVER_TOOL_NAMES,
  type ImproverToolName,
  PROPOSE_RESPONSE_SCHEMA,
  REFLECT_RESPONSE_SCHEMA,
} from "./schemas";
import {
  type ComposeDecision,
  type ComposeHarnessParams,
  type ComposeResult,
  MAX_GENERATION_ATTEMPTS,
  type ParseOutputResult,
  type ProposeHarnessParams,
  type ProposeResult,
  type ReflectEvaluation,
  type ReflectOnRolloutParams,
  type UnifiedImproverPoolConfig,
} from "./types";

export { evaluateReflectGuards } from "./guards";
export { parseComposeOutput, parseProposeOutput, parseReflectOutput } from "./parsers";
export type { ImproverToolName } from "./schemas";
export {
  COMPOSE_RESPONSE_SCHEMA,
  IMPROVER_FUNCTION_DECLARATIONS,
  IMPROVER_TOOL_NAMES,
  PROPOSE_RESPONSE_SCHEMA,
  REFLECT_RESPONSE_SCHEMA,
} from "./schemas";
export type {
  AttributionItem,
  AttributionVerdict,
  ComposeDecision,
  ComposeHarnessParams,
  ComposeOutput,
  ComposeResult,
  EvaluateReflectGuardsInput,
  LibraryAction,
  LibraryConfidence,
  LibraryEntry,
  LibraryEntryInput,
  ParseOutputResult,
  ProposeHarnessParams,
  ProposeOutput,
  ProposeResult,
  ReflectEvaluation,
  ReflectGuardDecision,
  ReflectOnRolloutParams,
  ReflectOutput,
  RunDecision,
  UnifiedImproverPoolConfig,
} from "./types";
export { LIBRARY_ENTRY_LIMITS, MAX_GENERATION_ATTEMPTS } from "./types";

const JSON_CODE_FENCE_REGEX = /^```(?:json)?\s*([\s\S]*?)\s*```$/i;
const SKIPPED_COMPOSE_REASONING =
  "Skipped compose LLM call because neither INV nor DOM proposed any harness changes.";

function buildJsonRequest(params: {
  readonly model: string;
  readonly prefixContents?: readonly Content[];
  readonly sharedPrefix: string;
  readonly prompt: string;
  readonly responseSchema: LlmJsonRequest["responseSchema"];
  readonly temperature?: number;
}): LlmJsonRequest {
  return {
    model: params.model,
    systemInstruction: SHARED_IMPROVER_SYSTEM_INSTRUCTION,
    ...(params.prefixContents !== undefined && params.prefixContents.length > 0
      ? { prefixContents: params.prefixContents }
      : {}),
    sharedPrefix: params.sharedPrefix,
    prompt: params.prompt,
    responseSchema: params.responseSchema,
    ...(params.temperature !== undefined ? { temperature: params.temperature } : {}),
  };
}

type JsonCallOutcome =
  | { readonly ok: true; readonly response: LlmJsonResponse }
  | {
      readonly ok: false;
      readonly issues: readonly HarnessValidationIssue[];
      readonly rawText: string;
    };

async function invokeImproverJsonCall(
  llm: LlmClient,
  request: LlmJsonRequest,
  usages: TokenUsage[],
): Promise<JsonCallOutcome> {
  try {
    const response = await llm.generateJson(request);
    usages.push(response.usage);
    return { ok: true, response };
  } catch (error: unknown) {
    if (error instanceof LlmJsonParseError) {
      if (error.usage !== undefined) {
        usages.push(error.usage);
      }
      return {
        ok: false,
        issues: [
          {
            code: "INVALID_PATCH_OP",
            path: "response",
            message: `Failed to parse LLM JSON output: ${error.message}`,
          },
        ],
        rawText: error.rawText,
      };
    }
    throw error;
  }
}

type RetryGenerationOutcome<T> =
  | {
      readonly ok: true;
      readonly value: T;
      readonly attempts: number;
      readonly tokenUsage: TokenUsageSummary;
    }
  | {
      readonly ok: false;
      readonly attempts: number;
      readonly lastIssues: readonly HarnessValidationIssue[];
      readonly tokenUsage: TokenUsageSummary;
    };

async function runValidatedJsonGeneration<T>(params: {
  readonly llm: LlmClient;
  readonly model: string;
  readonly inputPrefixContents?: readonly Content[];
  readonly sharedPrefix: string;
  readonly attempt1Prompt: string;
  readonly responseSchema: LlmJsonRequest["responseSchema"];
  readonly temperature?: number;
  readonly validate: (parsed: unknown) => ParseOutputResult<T>;
}): Promise<RetryGenerationOutcome<T>> {
  const usages: TokenUsage[] = [];
  let currentPrompt = params.attempt1Prompt;
  let lastIssues: readonly HarnessValidationIssue[] = [];
  let lastRawText = "";

  for (let attempt = 1; attempt <= MAX_GENERATION_ATTEMPTS; attempt += 1) {
    const callOutcome = await invokeImproverJsonCall(
      params.llm,
      buildJsonRequest({
        model: params.model,
        ...(params.inputPrefixContents !== undefined
          ? { prefixContents: params.inputPrefixContents }
          : {}),
        sharedPrefix: params.sharedPrefix,
        prompt: currentPrompt,
        responseSchema: params.responseSchema,
        ...(params.temperature !== undefined ? { temperature: params.temperature } : {}),
      }),
      usages,
    );

    if (!callOutcome.ok) {
      lastIssues = callOutcome.issues;
      lastRawText = callOutcome.rawText;
    } else {
      lastRawText = callOutcome.response.rawText;
      const validated = params.validate(callOutcome.response.parsed);
      if (validated.ok) {
        return {
          ok: true,
          value: validated.value,
          attempts: attempt,
          tokenUsage: summarizeTokenUsages(usages),
        };
      }
      lastIssues = validated.issues;
    }

    if (attempt < MAX_GENERATION_ATTEMPTS) {
      currentPrompt = buildValidationRetryPrompt(
        params.attempt1Prompt,
        lastIssues,
        lastRawText.length > 0 ? lastRawText : undefined,
      );
    }
  }

  return {
    ok: false,
    attempts: MAX_GENERATION_ATTEMPTS,
    lastIssues,
    tokenUsage: summarizeTokenUsages(usages),
  };
}

type UnifiedToolExtractionOutcome =
  | {
      readonly ok: true;
      readonly parsed: unknown;
      readonly rawText: string;
    }
  | {
      readonly ok: false;
      readonly issues: readonly HarnessValidationIssue[];
      readonly rawText: string;
    };

function buildImproverContextContent(sharedPrefix: string): Content {
  const safeSharedPrefix = escapeInstructionBoundaryTags(sharedPrefix);
  return {
    role: "user",
    parts: [
      {
        text: `<improver_context>\n${SHARED_IMPROVER_SYSTEM_INSTRUCTION}\n\n${safeSharedPrefix}\n</improver_context>`,
      },
    ],
  };
}

function tryParseFallbackJsonText(
  rawText: string,
): { readonly ok: true; readonly parsed: unknown } | { readonly ok: false } {
  const trimmed = rawText.trim();
  if (trimmed.length === 0) {
    return { ok: false };
  }
  try {
    return { ok: true, parsed: JSON.parse(trimmed) };
  } catch {
    const fenceMatch = JSON_CODE_FENCE_REGEX.exec(trimmed);
    if (fenceMatch !== null && fenceMatch[1] !== undefined) {
      try {
        return { ok: true, parsed: JSON.parse(fenceMatch[1]) };
      } catch {
        return { ok: false };
      }
    }
    return { ok: false };
  }
}

function extractUnifiedToolPayload(
  response: LlmToolTurnResponse,
  expectedToolName: ImproverToolName,
): UnifiedToolExtractionOutcome {
  const matchingCall = response.functionCalls.find((call) => call.name === expectedToolName);
  if (matchingCall !== undefined) {
    if (matchingCall.args === undefined || matchingCall.args === null) {
      return {
        ok: false,
        issues: [
          {
            code: "INVALID_PATCH_OP",
            path: "response",
            message: `Tool call "${expectedToolName}" returned empty or missing arguments. Call "${expectedToolName}" with a complete structured JSON object.`,
          },
        ],
        rawText: JSON.stringify(matchingCall),
      };
    }

    let rawJson: string;
    let parsed: unknown;
    try {
      rawJson = JSON.stringify(matchingCall.args);
      parsed = JSON.parse(rawJson);
    } catch (error: unknown) {
      const detail = error instanceof Error ? error.message : String(error);
      return {
        ok: false,
        issues: [
          {
            code: "INVALID_PATCH_OP",
            path: "response",
            message: `Failed to serialize/parse "${expectedToolName}" tool arguments: ${detail}`,
          },
        ],
        rawText: "",
      };
    }

    return {
      ok: true,
      parsed,
      rawText: rawJson,
    };
  }

  if (response.functionCalls.length > 0) {
    const calledNames = response.functionCalls.map((call) => call.name ?? "unknown");
    const rawCalls = JSON.stringify(
      response.functionCalls.map((call) => ({
        name: call.name ?? "unknown",
        args: call.args ?? null,
      })),
    );
    return {
      ok: false,
      issues: [
        {
          code: "INVALID_PATCH_OP",
          path: "response",
          message: `Model called unexpected tool(s) [${calledNames.join(", ")}] instead of "${expectedToolName}". You must call "${expectedToolName}" exactly once and must not call any other tool.`,
        },
      ],
      rawText: rawCalls,
    };
  }

  const trimmedText = response.text.trim();
  if (trimmedText.length > 0) {
    const fallbackJson = tryParseFallbackJsonText(trimmedText);
    if (fallbackJson.ok) {
      return {
        ok: true,
        parsed: fallbackJson.parsed,
        rawText: trimmedText,
      };
    }
    return {
      ok: false,
      issues: [
        {
          code: "INVALID_PATCH_OP",
          path: "response",
          message: `Model replied with plain text instead of calling "${expectedToolName}". You must call "${expectedToolName}" exactly once with your complete structured output.`,
        },
      ],
      rawText: trimmedText,
    };
  }

  return {
    ok: false,
    issues: [
      {
        code: "INVALID_PATCH_OP",
        path: "response",
        message: `Model did not call "${expectedToolName}" and returned empty text. You must call "${expectedToolName}" exactly once with your complete structured output.`,
      },
    ],
    rawText: "",
  };
}

async function runValidatedUnifiedToolGeneration<T>(params: {
  readonly llm: LlmClient;
  readonly model: string;
  readonly sharedPrefix: string;
  readonly attempt1Prompt: string;
  readonly expectedToolName: ImproverToolName;
  readonly unifiedPool: UnifiedImproverPoolConfig;
  readonly temperature?: number;
  readonly validate: (parsed: unknown) => ParseOutputResult<T>;
}): Promise<RetryGenerationOutcome<T>> {
  const usages: TokenUsage[] = [];
  const improverContextContent = buildImproverContextContent(params.sharedPrefix);
  const improverAckContent: Content = {
    role: "model",
    parts: [{ text: IMPROVER_SHARED_CONTEXT_ACK_TEXT }],
  };
  const attempt1DeltaPrompt = `${params.attempt1Prompt}\n\nCall \`${params.expectedToolName}\` exactly once with your complete structured output. Do not call any other tool.`;

  let currentDeltaPrompt = attempt1DeltaPrompt;
  let lastIssues: readonly HarnessValidationIssue[] = [];
  let lastRawText = "";

  for (let attempt = 1; attempt <= MAX_GENERATION_ATTEMPTS; attempt += 1) {
    const request: LlmToolTurnRequest = {
      model: params.model,
      systemInstruction: params.unifiedPool.systemInstruction,
      contents: [
        ...params.unifiedPool.inputPrefixContents,
        improverContextContent,
        improverAckContent,
        { role: "user", parts: [{ text: escapeInstructionBoundaryTags(currentDeltaPrompt) }] },
      ],
      functionDeclarations: params.unifiedPool.tools,
      ...(params.temperature !== undefined ? { temperature: params.temperature } : {}),
    };

    const response = await params.llm.generateToolTurn(request);
    usages.push(response.usage);

    const extracted = extractUnifiedToolPayload(response, params.expectedToolName);
    if (!extracted.ok) {
      lastIssues = extracted.issues;
      lastRawText = extracted.rawText;
    } else {
      lastRawText = extracted.rawText;
      const validated = params.validate(extracted.parsed);
      if (validated.ok) {
        return {
          ok: true,
          value: validated.value,
          attempts: attempt,
          tokenUsage: summarizeTokenUsages(usages),
        };
      }
      lastIssues = validated.issues;
    }

    if (attempt < MAX_GENERATION_ATTEMPTS) {
      currentDeltaPrompt = buildValidationRetryPrompt(
        attempt1DeltaPrompt,
        lastIssues,
        lastRawText.length > 0 ? lastRawText : undefined,
        params.expectedToolName,
      );
    }
  }

  return {
    ok: false,
    attempts: MAX_GENERATION_ATTEMPTS,
    lastIssues,
    tokenUsage: summarizeTokenUsages(usages),
  };
}

async function runValidatedImproverGeneration<T>(params: {
  readonly llm: LlmClient;
  readonly model: string;
  readonly inputPrefixContents?: readonly Content[];
  readonly sharedPrefix: string;
  readonly attempt1Prompt: string;
  readonly responseSchema: LlmJsonRequest["responseSchema"];
  readonly expectedToolName: ImproverToolName;
  readonly unifiedPool?: UnifiedImproverPoolConfig;
  readonly temperature?: number;
  readonly validate: (parsed: unknown) => ParseOutputResult<T>;
}): Promise<RetryGenerationOutcome<T>> {
  if (params.unifiedPool !== undefined) {
    return runValidatedUnifiedToolGeneration({
      llm: params.llm,
      model: params.model,
      sharedPrefix: params.sharedPrefix,
      attempt1Prompt: params.attempt1Prompt,
      expectedToolName: params.expectedToolName,
      unifiedPool: params.unifiedPool,
      ...(params.temperature !== undefined ? { temperature: params.temperature } : {}),
      validate: params.validate,
    });
  }

  return runValidatedJsonGeneration({
    llm: params.llm,
    model: params.model,
    ...(params.inputPrefixContents !== undefined
      ? { inputPrefixContents: params.inputPrefixContents }
      : {}),
    sharedPrefix: params.sharedPrefix,
    attempt1Prompt: params.attempt1Prompt,
    responseSchema: params.responseSchema,
    ...(params.temperature !== undefined ? { temperature: params.temperature } : {}),
    validate: params.validate,
  });
}

interface ValidatedProposal {
  readonly hypothesis: string;
  readonly harness: HarnessTree;
  readonly diff: HarnessDiff;
}

export async function proposeHarness(params: ProposeHarnessParams): Promise<ProposeResult> {
  const attempt1Prompt = buildProposeRolePrompt(params.role);

  const outcome = await runValidatedImproverGeneration<ValidatedProposal>({
    llm: params.llm,
    model: params.model,
    ...(params.inputPrefixContents !== undefined
      ? { inputPrefixContents: params.inputPrefixContents }
      : {}),
    sharedPrefix: params.sharedPrefix,
    attempt1Prompt,
    responseSchema: PROPOSE_RESPONSE_SCHEMA,
    expectedToolName: IMPROVER_TOOL_NAMES.PROPOSE,
    ...(params.unifiedPool !== undefined ? { unifiedPool: params.unifiedPool } : {}),
    ...(params.temperature !== undefined ? { temperature: params.temperature } : {}),
    validate(parsed) {
      const parsedResult = parseProposeOutput(parsed);
      if (!parsedResult.ok) {
        return parsedResult;
      }

      const applied = applyPatchAndValidate(params.baseHarness, parsedResult.value.patch);
      if (!applied.ok) {
        return { ok: false, issues: applied.issues };
      }

      return {
        ok: true,
        value: {
          hypothesis: parsedResult.value.hypothesis,
          harness: applied.harness,
          diff: diffHarnesses(params.baseHarness, applied.harness),
        },
      };
    },
  });

  if (outcome.ok) {
    return {
      role: params.role,
      hypothesis: outcome.value.hypothesis,
      harness: outcome.value.harness,
      diff: outcome.value.diff,
      attempts: outcome.attempts,
      fallbackUsed: false,
      validationIssues: [],
      tokenUsage: outcome.tokenUsage,
    };
  }

  return {
    role: params.role,
    hypothesis: "Fallback to base harness after validation failed across all attempts.",
    harness: params.baseHarness,
    diff: diffHarnesses(params.baseHarness, params.baseHarness),
    attempts: outcome.attempts,
    fallbackUsed: true,
    validationIssues: outcome.lastIssues,
    tokenUsage: outcome.tokenUsage,
  };
}

interface ValidatedComposeSelection {
  readonly decision: ComposeDecision;
  readonly reasoning: string;
  readonly candidateHarness: HarnessTree;
  readonly diff: HarnessDiff;
}

export function createSkippedComposeResult(baseHarness: HarnessTree): ComposeResult {
  return {
    decision: "KEEP_BASE",
    reasoning: SKIPPED_COMPOSE_REASONING,
    candidateHarness: baseHarness,
    diff: diffHarnesses(baseHarness, baseHarness),
    skippedLlm: true,
    attempts: 0,
    fallbackUsed: false,
    validationIssues: [],
    tokenUsage: createEmptyTokenUsageSummary(),
  };
}

export async function composeHarness(params: ComposeHarnessParams): Promise<ComposeResult> {
  if (!params.invResult.diff.hasChanges && !params.domResult.diff.hasChanges) {
    return createSkippedComposeResult(params.baseHarness);
  }

  const attempt1Prompt = buildComposeRolePrompt({
    invHypothesis: params.invResult.hypothesis,
    invHarness: params.invResult.harness,
    invDiff: params.invResult.diff,
    invRollout: params.invRollout,
    invFallbackUsed: params.invResult.fallbackUsed,
    domHypothesis: params.domResult.hypothesis,
    domHarness: params.domResult.harness,
    domDiff: params.domResult.diff,
    domRollout: params.domRollout,
    domFallbackUsed: params.domResult.fallbackUsed,
    ...(params.baseRollout !== undefined
      ? {
          baselineArtifacts: params.baseRollout.artifacts,
          ...(params.baseRollout.artifactMetadata !== undefined
            ? { baselineArtifactMetadata: params.baseRollout.artifactMetadata }
            : {}),
        }
      : {}),
  });

  const outcome = await runValidatedImproverGeneration<ValidatedComposeSelection>({
    llm: params.llm,
    model: params.model,
    ...(params.inputPrefixContents !== undefined
      ? { inputPrefixContents: params.inputPrefixContents }
      : {}),
    sharedPrefix: params.sharedPrefix,
    attempt1Prompt,
    responseSchema: COMPOSE_RESPONSE_SCHEMA,
    expectedToolName: IMPROVER_TOOL_NAMES.COMPOSE,
    ...(params.unifiedPool !== undefined ? { unifiedPool: params.unifiedPool } : {}),
    ...(params.temperature !== undefined ? { temperature: params.temperature } : {}),
    validate(parsed) {
      const parsedResult = parseComposeOutput(parsed);
      if (!parsedResult.ok) {
        return parsedResult;
      }

      const output = parsedResult.value;
      switch (output.decision) {
        case "KEEP_BASE":
          return {
            ok: true,
            value: {
              decision: "KEEP_BASE",
              reasoning: output.reasoning,
              candidateHarness: params.baseHarness,
              diff: diffHarnesses(params.baseHarness, params.baseHarness),
            },
          };

        case "ADOPT_INV":
          return {
            ok: true,
            value: {
              decision: "ADOPT_INV",
              reasoning: output.reasoning,
              candidateHarness: params.invResult.harness,
              diff: params.invResult.diff,
            },
          };

        case "ADOPT_DOM":
          return {
            ok: true,
            value: {
              decision: "ADOPT_DOM",
              reasoning: output.reasoning,
              candidateHarness: params.domResult.harness,
              diff: params.domResult.diff,
            },
          };

        case "SYNTHESIZE": {
          const patch = output.patch;
          if (patch === undefined || patch === null) {
            return {
              ok: false,
              issues: [
                {
                  code: "INVALID_PATCH_OP",
                  path: "patch",
                  message: 'Compose decision "SYNTHESIZE" requires a non-null "patch" object.',
                },
              ],
            };
          }

          const applied = applyPatchAndValidate(params.baseHarness, patch);
          if (!applied.ok) {
            return { ok: false, issues: applied.issues };
          }

          return {
            ok: true,
            value: {
              decision: "SYNTHESIZE",
              reasoning: output.reasoning,
              candidateHarness: applied.harness,
              diff: diffHarnesses(params.baseHarness, applied.harness),
            },
          };
        }
      }
    },
  });

  if (outcome.ok) {
    return {
      decision: outcome.value.decision,
      reasoning: outcome.value.reasoning,
      candidateHarness: outcome.value.candidateHarness,
      diff: outcome.value.diff,
      skippedLlm: false,
      attempts: outcome.attempts,
      fallbackUsed: false,
      validationIssues: [],
      tokenUsage: outcome.tokenUsage,
    };
  }

  return {
    decision: "KEEP_BASE",
    reasoning: "Fallback to KEEP_BASE after compose validation failed across all attempts.",
    candidateHarness: params.baseHarness,
    diff: diffHarnesses(params.baseHarness, params.baseHarness),
    skippedLlm: false,
    attempts: outcome.attempts,
    fallbackUsed: true,
    validationIssues: outcome.lastIssues,
    tokenUsage: outcome.tokenUsage,
  };
}

export async function reflectOnRollout(params: ReflectOnRolloutParams): Promise<ReflectEvaluation> {
  const attempt1Prompt = buildReflectRolePrompt({
    composeDecision: params.composeResult.decision,
    composeReasoning: params.composeResult.reasoning,
    candidateHarness: params.composeResult.candidateHarness,
    candidateDiff: params.composeResult.diff,
    finalRollout: params.finalRollout,
    baselineArtifacts: params.baseRollout.artifacts,
    ...(params.baseRollout.artifactMetadata !== undefined
      ? { baselineArtifactMetadata: params.baseRollout.artifactMetadata }
      : {}),
  });

  const outcome = await runValidatedImproverGeneration({
    llm: params.llm,
    model: params.model,
    ...(params.inputPrefixContents !== undefined
      ? { inputPrefixContents: params.inputPrefixContents }
      : {}),
    sharedPrefix: params.sharedPrefix,
    attempt1Prompt,
    responseSchema: REFLECT_RESPONSE_SCHEMA,
    expectedToolName: IMPROVER_TOOL_NAMES.REFLECT,
    ...(params.unifiedPool !== undefined ? { unifiedPool: params.unifiedPool } : {}),
    ...(params.temperature !== undefined ? { temperature: params.temperature } : {}),
    validate: parseReflectOutput,
  });

  if (outcome.ok) {
    const guard = evaluateReflectGuards({
      diff: params.composeResult.diff,
      baseRollout: params.baseRollout,
      finalRollout: params.finalRollout,
      reflect: outcome.value,
    });

    return {
      reflection: outcome.value,
      decision: guard.decision,
      adopted: guard.adopted,
      effectiveLibraryAction: guard.effectiveLibraryAction,
      effectiveLibraryEntry: guard.effectiveLibraryEntry,
      guardReasons: guard.guardReasons,
      attempts: outcome.attempts,
      fallbackUsed: false,
      tokenUsage: outcome.tokenUsage,
    };
  }

  const fallbackReasons = [
    `Reflect output failed validation across ${MAX_GENERATION_ATTEMPTS} attempts; falling back to rollback and NO_ENTRY.`,
    ...outcome.lastIssues.map((issue) =>
      issue.path.length > 0
        ? `${issue.code} (${issue.path}): ${issue.message}`
        : `${issue.code}: ${issue.message}`,
    ),
  ];

  return {
    reflection: null,
    decision: "rollback",
    adopted: false,
    effectiveLibraryAction: "NO_ENTRY",
    effectiveLibraryEntry: null,
    guardReasons: fallbackReasons,
    attempts: outcome.attempts,
    fallbackUsed: true,
    tokenUsage: outcome.tokenUsage,
  };
}
