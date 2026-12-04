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
  summarizeTokenUsages,
  type TokenUsage,
  type TokenUsageSummary,
} from "../llm";
import {
  buildComposeRolePrompt,
  buildProposeRolePrompt,
  buildReflectRolePrompt,
  buildValidationRetryPrompt,
  SHARED_IMPROVER_SYSTEM_INSTRUCTION,
} from "../prompts";
import { evaluateReflectGuards } from "./guards";
import { parseComposeOutput, parseProposeOutput, parseReflectOutput } from "./parsers";
import {
  COMPOSE_RESPONSE_SCHEMA,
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
} from "./types";

export { evaluateReflectGuards } from "./guards";
export { parseComposeOutput, parseProposeOutput, parseReflectOutput } from "./parsers";
export {
  COMPOSE_RESPONSE_SCHEMA,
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
} from "./types";
export { LIBRARY_ENTRY_LIMITS, MAX_GENERATION_ATTEMPTS } from "./types";

function buildJsonRequest(params: {
  readonly model: string;
  readonly sharedPrefix: string;
  readonly prompt: string;
  readonly responseSchema: LlmJsonRequest["responseSchema"];
  readonly temperature?: number;
}): LlmJsonRequest {
  return {
    model: params.model,
    systemInstruction: SHARED_IMPROVER_SYSTEM_INSTRUCTION,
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

interface ValidatedProposal {
  readonly hypothesis: string;
  readonly harness: HarnessTree;
  readonly diff: HarnessDiff;
}

export async function proposeHarness(params: ProposeHarnessParams): Promise<ProposeResult> {
  const attempt1Prompt = buildProposeRolePrompt(params.role);

  const outcome = await runValidatedJsonGeneration<ValidatedProposal>({
    llm: params.llm,
    model: params.model,
    sharedPrefix: params.sharedPrefix,
    attempt1Prompt,
    responseSchema: PROPOSE_RESPONSE_SCHEMA,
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

export async function composeHarness(params: ComposeHarnessParams): Promise<ComposeResult> {
  if (!params.invResult.diff.hasChanges && !params.domResult.diff.hasChanges) {
    return {
      decision: "KEEP_BASE",
      reasoning:
        "Skipped compose LLM call because neither INV nor DOM proposed any harness changes.",
      candidateHarness: params.baseHarness,
      diff: diffHarnesses(params.baseHarness, params.baseHarness),
      skippedLlm: true,
      attempts: 0,
      fallbackUsed: false,
      validationIssues: [],
      tokenUsage: createEmptyTokenUsageSummary(),
    };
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
  });

  const outcome = await runValidatedJsonGeneration<ValidatedComposeSelection>({
    llm: params.llm,
    model: params.model,
    sharedPrefix: params.sharedPrefix,
    attempt1Prompt,
    responseSchema: COMPOSE_RESPONSE_SCHEMA,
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
  });

  const outcome = await runValidatedJsonGeneration({
    llm: params.llm,
    model: params.model,
    sharedPrefix: params.sharedPrefix,
    attempt1Prompt,
    responseSchema: REFLECT_RESPONSE_SCHEMA,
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
