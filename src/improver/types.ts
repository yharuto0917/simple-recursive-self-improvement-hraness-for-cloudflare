import type { Content, FunctionDeclaration } from "@google/genai";
import type { RolloutResult } from "../executor";
import type { HarnessDiff, HarnessPatch, HarnessTree, HarnessValidationIssue } from "../harness";
import type { LlmClient, TokenUsageSummary } from "../llm";
import type { LibraryConfidence, LibraryEntryInput } from "../prompts";

export type { LibraryConfidence, LibraryEntry, LibraryEntryInput } from "../prompts";

export type ComposeDecision = "KEEP_BASE" | "ADOPT_INV" | "ADOPT_DOM" | "SYNTHESIZE";
export type AttributionVerdict = "helped" | "hurt" | "no_effect" | "confounded";
export type LibraryAction = "COMMIT" | "NO_ENTRY";
export type RunDecision = "adopt" | "keep_base" | "rollback";

export interface ProposeOutput {
  readonly hypothesis: string;
  readonly patch: HarnessPatch;
}

export interface ProposeResult {
  readonly role: "INV" | "DOM";
  readonly hypothesis: string;
  readonly harness: HarnessTree;
  readonly diff: HarnessDiff;
  readonly attempts: number;
  readonly fallbackUsed: boolean;
  readonly validationIssues: readonly HarnessValidationIssue[];
  readonly tokenUsage: TokenUsageSummary;
}

export interface ComposeOutput {
  readonly decision: ComposeDecision;
  readonly reasoning: string;
  readonly patch?: HarnessPatch | null;
}

export interface ComposeResult {
  readonly decision: ComposeDecision;
  readonly reasoning: string;
  readonly candidateHarness: HarnessTree;
  readonly diff: HarnessDiff;
  readonly skippedLlm: boolean;
  readonly attempts: number;
  readonly fallbackUsed: boolean;
  readonly validationIssues: readonly HarnessValidationIssue[];
  readonly tokenUsage: TokenUsageSummary;
}

export interface AttributionItem {
  readonly changeId: string;
  readonly verdict: AttributionVerdict;
  readonly observation: string;
}

export interface ReflectOutput {
  readonly adoptCandidate: boolean;
  readonly adoptReasoning: string;
  readonly attributions: readonly AttributionItem[];
  readonly libraryAction: LibraryAction;
  readonly libraryEntry?: LibraryEntryInput | null;
}

export interface ReflectEvaluation {
  readonly reflection: ReflectOutput | null;
  readonly decision: RunDecision;
  readonly adopted: boolean;
  readonly effectiveLibraryAction: LibraryAction;
  readonly effectiveLibraryEntry: LibraryEntryInput | null;
  readonly guardReasons: readonly string[];
  readonly attempts: number;
  readonly fallbackUsed: boolean;
  readonly tokenUsage: TokenUsageSummary;
}

export interface UnifiedImproverPoolConfig {
  readonly systemInstruction: string;
  readonly tools: readonly FunctionDeclaration[];
  readonly inputPrefixContents: readonly Content[];
}

export interface ProposeHarnessParams {
  readonly llm: LlmClient;
  readonly model: string;
  readonly role: "INV" | "DOM";
  readonly baseHarness: HarnessTree;
  readonly sharedPrefix: string;
  /** Leading user/model input file turns for JSON-mode (heterogeneous) calls; ignored when `unifiedPool` is set. */
  readonly inputPrefixContents?: readonly Content[];
  readonly temperature?: number;
  readonly unifiedPool?: UnifiedImproverPoolConfig;
}

export interface ComposeHarnessParams {
  readonly llm: LlmClient;
  readonly model: string;
  readonly baseHarness: HarnessTree;
  readonly sharedPrefix: string;
  /** Leading user/model input file turns for JSON-mode (heterogeneous) calls; ignored when `unifiedPool` is set. */
  readonly inputPrefixContents?: readonly Content[];
  readonly baseRollout?: RolloutResult;
  readonly invResult: ProposeResult;
  readonly invRollout: RolloutResult;
  readonly domResult: ProposeResult;
  readonly domRollout: RolloutResult;
  readonly temperature?: number;
  readonly unifiedPool?: UnifiedImproverPoolConfig;
}

export interface ReflectOnRolloutParams {
  readonly llm: LlmClient;
  readonly model: string;
  readonly sharedPrefix: string;
  /** Leading user/model input file turns for JSON-mode (heterogeneous) calls; ignored when `unifiedPool` is set. */
  readonly inputPrefixContents?: readonly Content[];
  readonly composeResult: ComposeResult;
  readonly baseRollout: RolloutResult;
  readonly finalRollout: RolloutResult;
  readonly temperature?: number;
  readonly unifiedPool?: UnifiedImproverPoolConfig;
}

export interface EvaluateReflectGuardsInput {
  readonly diff: HarnessDiff;
  readonly baseRollout: RolloutResult;
  readonly finalRollout: RolloutResult;
  readonly reflect: ReflectOutput;
}

export interface ReflectGuardDecision {
  readonly decision: RunDecision;
  readonly adopted: boolean;
  readonly effectiveLibraryAction: LibraryAction;
  readonly effectiveLibraryEntry: LibraryEntryInput | null;
  readonly guardReasons: readonly string[];
}

export type ParseOutputResult<T> =
  | { readonly ok: true; readonly value: T }
  | { readonly ok: false; readonly issues: readonly HarnessValidationIssue[] };

export const MAX_GENERATION_ATTEMPTS = 2;

export const LIBRARY_ENTRY_LIMITS = Object.freeze({
  MAX_CUE_CHARS: 240,
  MAX_LESSON_CHARS: 500,
  MAX_EVIDENCE_CHARS: 500,
} as const);

export const COMPOSE_DECISIONS: readonly ComposeDecision[] = Object.freeze([
  "KEEP_BASE",
  "ADOPT_INV",
  "ADOPT_DOM",
  "SYNTHESIZE",
] as const);

export const ATTRIBUTION_VERDICTS: readonly AttributionVerdict[] = Object.freeze([
  "helped",
  "hurt",
  "no_effect",
  "confounded",
] as const);

export const LIBRARY_ACTIONS: readonly LibraryAction[] = Object.freeze([
  "COMMIT",
  "NO_ENTRY",
] as const);

export const LIBRARY_CONFIDENCES: readonly LibraryConfidence[] = Object.freeze([
  "high",
  "medium",
  "low",
] as const);
