import { describe, expect, it } from "vitest";
import type { RolloutResult } from "../src/executor";
import {
  applyPatchAndValidate,
  createInitialHarness,
  diffHarnesses,
  type HarnessDiff,
  type HarnessTree,
} from "../src/harness";
import {
  type ComposeResult,
  evaluateReflectGuards,
  type LibraryEntry,
  type LibraryEntryInput,
  type ReflectEvaluation,
  type ReflectOutput,
} from "../src/improver";
import {
  createEmptyTokenUsageSummary,
  LlmApiError,
  LlmJsonParseError,
  toLlmApiError,
} from "../src/llm";
import { buildSharedRunContextPrefix } from "../src/prompts";
import {
  buildKeepBaseCommitPayload,
  buildPostReflectCommitPayload,
  buildRunSharedPrefix,
  createSkippedComposeResult,
  formatWorkflowErrorMessage,
  isNonRetryableLlmError,
  projectContextForWorkflowState,
  projectRolloutForWorkflowState,
  shouldSkipFinalAndReflect,
} from "../src/workflow/state";
import {
  DO_RPC_STEP_CONFIG,
  LLM_STEP_CONFIG,
  type RunExecutionContext,
  WORKFLOW_STATE_LIMITS,
  WORKFLOW_STEP_NAMES,
} from "../src/workflow/types";

const TEXT_ENCODER = new TextEncoder();

function utf8ByteLength(value: unknown): number {
  return TEXT_ENCODER.encode(JSON.stringify(value)).byteLength;
}

function makeLibraryEntry(overrides?: Partial<LibraryEntry>): LibraryEntry {
  return {
    entryId: overrides?.entryId ?? "lib_test_1",
    sourceRunId: overrides?.sourceRunId ?? "run_00000000-0000-0000-0000-000000000001",
    harnessVersionBefore: overrides?.harnessVersionBefore ?? 1,
    harnessVersionAfter: overrides?.harnessVersionAfter ?? 2,
    cue: overrides?.cue ?? "Input contains multiple tabular files",
    lesson: overrides?.lesson ?? "Always inspect every input file via list_inputs and read_input.",
    evidence: overrides?.evidence ?? "Reduced missed fields from 2 to 0 in final rollout.",
    confidence: overrides?.confidence ?? "high",
    createdAt: overrides?.createdAt ?? "2026-01-01T00:00:00.000Z",
  };
}

function makeExecutionContext(overrides?: Partial<RunExecutionContext>): RunExecutionContext {
  return {
    runId: overrides?.runId ?? "run_00000000-0000-0000-0000-000000000010",
    domain: overrides?.domain ?? "demo",
    taskId: overrides?.taskId ?? "task-1",
    config: overrides?.config ?? {
      solverModel: "gemini-4-hydrogen",
      improverModel: "gemini-4-hydrogen",
      maxToolTurns: 12,
    },
    input: overrides?.input ?? {
      prompt: "Analyze the input files and generate a clean report.",
      files: {
        "notes.txt": "hello world",
      },
    },
    baseHarnessVersion: overrides?.baseHarnessVersion ?? 1,
    baseHarness: overrides?.baseHarness ?? createInitialHarness(),
    libraryEntries: overrides?.libraryEntries ?? [makeLibraryEntry()],
  };
}

function makeRollout(overrides?: Partial<RolloutResult>): RolloutResult {
  return {
    status: overrides?.status ?? "submitted",
    submitted: overrides?.submitted ?? true,
    finalSummary: overrides?.finalSummary !== undefined ? overrides.finalSummary : "Completed.",
    artifacts: overrides?.artifacts ?? { "report.md": "# Report\nAll checks passed." },
    trajectory: overrides?.trajectory ?? "[ACTION] list_inputs -> [OBSERVATION] ok",
    metrics: overrides?.metrics ?? {
      turns: 2,
      toolCalls: 3,
      toolErrors: 0,
      hookBlocks: 0,
      loadedSkills: [],
      compactionCount: 0,
      tokenUsage: createEmptyTokenUsageSummary(),
    },
  };
}

function makeCandidateHarnessAndDiff(baseHarness: HarnessTree): {
  readonly candidateHarness: HarnessTree;
  readonly diff: HarnessDiff;
} {
  const applied = applyPatchAndValidate(baseHarness, {
    rationale: "Add beforeFinish hook requiring report.md artifact.",
    system: null,
    skillOps: [],
    hookOps: [
      {
        op: "upsert",
        id: "require-report",
        event: "beforeFinish",
        requireArtifactNames: ["report.md"],
        blockReason: "Must create report.md before submitting.",
      },
    ],
  });
  if (!applied.ok) {
    throw new Error(`Expected valid candidate harness patch: ${JSON.stringify(applied.issues)}`);
  }
  return {
    candidateHarness: applied.harness,
    diff: diffHarnesses(baseHarness, applied.harness),
  };
}

function makeComposeResult(
  baseHarness: HarnessTree,
  overrides?: Partial<ComposeResult>,
): ComposeResult {
  const { candidateHarness, diff } = makeCandidateHarnessAndDiff(baseHarness);
  return {
    decision: overrides?.decision ?? "ADOPT_INV",
    reasoning: overrides?.reasoning ?? "INV hook improved artifact completeness.",
    candidateHarness: overrides?.candidateHarness ?? candidateHarness,
    diff: overrides?.diff ?? diff,
    skippedLlm: overrides?.skippedLlm ?? false,
    attempts: overrides?.attempts ?? 1,
    fallbackUsed: overrides?.fallbackUsed ?? false,
    validationIssues: overrides?.validationIssues ?? [],
    tokenUsage: overrides?.tokenUsage ?? createEmptyTokenUsageSummary(),
  };
}

function makeReflectOutput(overrides?: Partial<ReflectOutput>): ReflectOutput {
  return {
    adoptCandidate: overrides?.adoptCandidate ?? true,
    adoptReasoning: overrides?.adoptReasoning ?? "Candidate hook eliminated missing report errors.",
    attributions: overrides?.attributions ?? [
      {
        changeId: "hook:require-report",
        verdict: "helped",
        observation: "Prevented premature submission before report.md was written.",
      },
    ],
    libraryAction: overrides?.libraryAction ?? "COMMIT",
    libraryEntry:
      overrides?.libraryEntry !== undefined
        ? overrides.libraryEntry
        : {
            cue: "Tasks requiring structured report deliverables",
            lesson: "Enforce required deliverable artifacts with a beforeFinish hook.",
            evidence: "Final rollout produced report.md with zero tool errors.",
            confidence: "high",
          },
  };
}

function makeReflectEvaluation(overrides?: Partial<ReflectEvaluation>): ReflectEvaluation {
  const reflection =
    overrides?.reflection !== undefined ? overrides.reflection : makeReflectOutput();
  return {
    reflection,
    decision: overrides?.decision ?? "adopt",
    adopted: overrides?.adopted ?? true,
    effectiveLibraryAction: overrides?.effectiveLibraryAction ?? "COMMIT",
    effectiveLibraryEntry:
      overrides?.effectiveLibraryEntry !== undefined
        ? overrides.effectiveLibraryEntry
        : (reflection?.libraryEntry ?? null),
    guardReasons: overrides?.guardReasons ?? [],
    attempts: overrides?.attempts ?? 1,
    fallbackUsed: overrides?.fallbackUsed ?? false,
    tokenUsage: overrides?.tokenUsage ?? createEmptyTokenUsageSummary(),
  };
}

describe("workflow/types constants", () => {
  it("exposes all 10 production workflow step names and frozen retry/state configs", () => {
    expect(WORKFLOW_STEP_NAMES).toEqual({
      LOAD_CONTEXT: "step-0-load-context",
      BASE_ROLLOUT: "step-1-base-rollout",
      PROPOSE_INV: "step-2-propose-inv",
      PROPOSE_DOM: "step-2-propose-dom",
      PROBE_INV: "step-3-probe-inv",
      PROBE_DOM: "step-3-probe-dom",
      COMPOSE: "step-4-compose",
      FINAL_ROLLOUT: "step-5-final-rollout",
      REFLECT: "step-6-reflect",
      COMMIT: "step-6-commit",
    });
    expect(Object.isFrozen(WORKFLOW_STEP_NAMES)).toBe(true);

    expect(LLM_STEP_CONFIG).toEqual({
      retries: { limit: 2, delay: "5 seconds", backoff: "exponential" },
      timeout: "5 minutes",
    });
    expect(Object.isFrozen(LLM_STEP_CONFIG)).toBe(true);
    expect(Object.isFrozen(LLM_STEP_CONFIG.retries)).toBe(true);

    expect(DO_RPC_STEP_CONFIG).toEqual({
      retries: { limit: 3, delay: "2 seconds", backoff: "constant" },
      timeout: "1 minute",
    });
    expect(Object.isFrozen(DO_RPC_STEP_CONFIG)).toBe(true);
    expect(Object.isFrozen(DO_RPC_STEP_CONFIG.retries)).toBe(true);

    expect(WORKFLOW_STATE_LIMITS.MAX_INLINE_INPUT_FILES_BYTES).toBe(64 * 1024);
    expect(WORKFLOW_STATE_LIMITS.MAX_WORKFLOW_ARTIFACT_PREVIEW_CHARS).toBeGreaterThan(0);
    expect(WORKFLOW_STATE_LIMITS.MAX_WORKFLOW_ARTIFACTS_TOTAL_CHARS).toBeGreaterThanOrEqual(
      WORKFLOW_STATE_LIMITS.MAX_WORKFLOW_ARTIFACT_PREVIEW_CHARS,
    );
    expect(Object.isFrozen(WORKFLOW_STATE_LIMITS)).toBe(true);
  });
});

describe("projectContextForWorkflowState (1 MiB state limit protection)", () => {
  it("keeps input.files inline when total UTF-8 size is <= 64 KiB (including exact boundary)", () => {
    const halfBoundary = 32 * 1024;
    const files = {
      "b.txt": "b".repeat(halfBoundary),
      "a.txt": "a".repeat(halfBoundary),
    };
    const ctx = makeExecutionContext({
      input: {
        prompt: "Exact 64 KiB input test",
        files,
      },
    });

    const projected = projectContextForWorkflowState(ctx);

    expect(projected.filesOmitted).toBe(false);
    expect(projected.input.files).toEqual(files);
    expect(projected.input.files).not.toBe(ctx.input.files);
    expect(projected.inputFileLengths).toEqual({
      "a.txt": halfBoundary,
      "b.txt": halfBoundary,
    });
    expect(projected.config).toEqual(ctx.config);
    expect(projected.baseHarnessVersion).toBe(ctx.baseHarnessVersion);
    expect(projected.baseHarness).toEqual(ctx.baseHarness);
    expect(projected.libraryEntries).toEqual(ctx.libraryEntries);
  });

  it("omits input.files when total UTF-8 size exceeds 64 KiB by 1 byte", () => {
    const content = "x".repeat(64 * 1024 + 1);
    const ctx = makeExecutionContext({
      input: {
        prompt: "64 KiB + 1 byte boundary",
        files: { "edge.txt": content },
      },
    });

    const projected = projectContextForWorkflowState(ctx);

    expect(projected.filesOmitted).toBe(true);
    expect(projected.input.files).toEqual({});
    expect(projected.inputFileLengths).toEqual({ "edge.txt": 64 * 1024 + 1 });
  });

  it("measures multi-byte UTF-8 size for the 64 KiB threshold while storing JS char lengths", () => {
    // 22,000 Japanese characters = 66,000 UTF-8 bytes (> 65,536), char length = 22,000
    const multibyte = "あ".repeat(22_000);
    const ctx = makeExecutionContext({
      input: {
        prompt: "UTF-8 byte threshold check",
        files: { "jp.txt": multibyte },
      },
    });

    const projected = projectContextForWorkflowState(ctx);

    expect(projected.filesOmitted).toBe(true);
    expect(projected.input.files).toEqual({});
    expect(projected.inputFileLengths).toEqual({ "jp.txt": 22_000 });
  });

  it("shrinks 384 KiB input files to filesOmitted=true + inputFileLengths and stays strictly < 100 KiB", () => {
    const chunkSize = 128 * 1024;
    const ctx = makeExecutionContext({
      input: {
        prompt: "Process three 128 KiB input files.",
        files: {
          "chunk-c.csv": "c".repeat(chunkSize),
          "chunk-a.csv": "a".repeat(chunkSize),
          "chunk-b.csv": "b".repeat(chunkSize),
        },
      },
    });

    expect(utf8ByteLength(ctx)).toBeGreaterThan(384 * 1024);

    const projected = projectContextForWorkflowState(ctx);

    expect(projected.filesOmitted).toBe(true);
    expect(projected.input.files).toEqual({});
    expect(projected.inputFileLengths).toEqual({
      "chunk-a.csv": chunkSize,
      "chunk-b.csv": chunkSize,
      "chunk-c.csv": chunkSize,
    });
    expect(utf8ByteLength(projected)).toBeLessThan(100 * 1024);
  });

  it("handles empty input.files cleanly", () => {
    const ctx = makeExecutionContext({
      input: {
        prompt: "No input files provided.",
        files: {},
      },
    });

    const projected = projectContextForWorkflowState(ctx);

    expect(projected.filesOmitted).toBe(false);
    expect(projected.input.files).toEqual({});
    expect(projected.inputFileLengths).toEqual({});

    const prefix = buildRunSharedPrefix(projected, makeRollout());
    expect(prefix).toContain("(none)");
  });
});

describe("projectRolloutForWorkflowState (200 KiB artifact preview compression & key preservation)", () => {
  it("preserves small rollouts verbatim without truncation", () => {
    const rollout = makeRollout({
      finalSummary: "Short summary.",
      artifacts: {
        "out.json": '{"ok":true}',
        "notes.md": "all good",
      },
    });

    const projected = projectRolloutForWorkflowState(rollout);

    expect(projected).toEqual(rollout);
    expect(projected.artifacts).not.toBe(rollout.artifacts);
    expect(projected.metrics.loadedSkills).not.toBe(rollout.metrics.loadedSkills);
  });

  it("compresses 200 KiB artifacts to preview caps while preserving every artifact key and staying < 100 KiB", () => {
    const artifacts: Record<string, string> = {};
    const expectedKeys: string[] = [];
    for (let i = 1; i <= 10; i += 1) {
      const key = `part-${String(i).padStart(2, "0")}.txt`;
      expectedKeys.push(key);
      artifacts[key] = `${key}:`.padEnd(20 * 1024, String(i % 10));
    }

    const rollout = makeRollout({
      finalSummary: "S".repeat(10_000),
      artifacts,
      trajectory: "T".repeat(32_000),
    });

    expect(utf8ByteLength(rollout)).toBeGreaterThan(200 * 1024);

    const projected = projectRolloutForWorkflowState(rollout);

    expect(Object.keys(projected.artifacts).sort()).toEqual(expectedKeys.sort());

    let totalProjectedArtifactChars = 0;
    for (const key of expectedKeys) {
      const value = projected.artifacts[key];
      expect(typeof value).toBe("string");
      if (value !== undefined) {
        expect(value.length).toBeLessThanOrEqual(
          WORKFLOW_STATE_LIMITS.MAX_WORKFLOW_ARTIFACT_PREVIEW_CHARS,
        );
        totalProjectedArtifactChars += value.length;
      }
    }
    expect(totalProjectedArtifactChars).toBeLessThanOrEqual(
      WORKFLOW_STATE_LIMITS.MAX_WORKFLOW_ARTIFACTS_TOTAL_CHARS,
    );

    expect(projected.finalSummary).not.toBeNull();
    expect(projected.finalSummary?.length).toBeLessThanOrEqual(
      WORKFLOW_STATE_LIMITS.MAX_WORKFLOW_FINAL_SUMMARY_CHARS,
    );
    expect(projected.finalSummary?.endsWith("...[truncated]")).toBe(true);

    expect(projected.trajectory.length).toBeLessThanOrEqual(
      WORKFLOW_STATE_LIMITS.MAX_WORKFLOW_TRAJECTORY_CHARS,
    );
    expect(projected.trajectory).toContain("...[trajectory truncated]...");

    expect(utf8ByteLength(projected)).toBeLessThan(100 * 1024);
  });

  it("handles a single 200 KiB artifact and null finalSummary cleanly", () => {
    const rollout = makeRollout({
      status: "max_turns_exceeded",
      submitted: false,
      finalSummary: null,
      artifacts: {
        "massive.json": "x".repeat(200 * 1024),
      },
    });

    const projected = projectRolloutForWorkflowState(rollout);

    expect(projected.finalSummary).toBeNull();
    expect(Object.keys(projected.artifacts)).toEqual(["massive.json"]);
    expect(projected.artifacts["massive.json"]?.length).toBe(
      WORKFLOW_STATE_LIMITS.MAX_WORKFLOW_ARTIFACT_PREVIEW_CHARS,
    );
    expect(projected.artifacts["massive.json"]?.endsWith("...[truncated]")).toBe(true);
    expect(utf8ByteLength(projected)).toBeLessThan(100 * 1024);
  });
});

describe("buildRunSharedPrefix (deterministic prefix matching for implicit cache)", () => {
  it("produces bit-for-bit identical prefixes across repeated calls and matches buildSharedRunContextPrefix for inline files", () => {
    const fullCtx = makeExecutionContext({
      input: {
        prompt: "Summarize metrics from input CSVs.",
        files: {
          "b.csv": "col1,col2\n1,2\n",
          "a.csv": "id,name\n1,alpha\n",
        },
      },
    });
    const baseRollout = makeRollout();
    const ctxState = projectContextForWorkflowState(fullCtx);

    expect(ctxState.filesOmitted).toBe(false);

    const directPrefix = buildSharedRunContextPrefix({
      baseHarnessVersion: fullCtx.baseHarnessVersion,
      baseHarness: fullCtx.baseHarness,
      task: fullCtx.input.prompt,
      inputs: fullCtx.input.files,
      library: fullCtx.libraryEntries,
      baseRollout,
    });

    const prefix1 = buildRunSharedPrefix(ctxState, baseRollout);
    const prefix2 = buildRunSharedPrefix(ctxState, baseRollout);

    expect(prefix1).toBe(directPrefix);
    expect(prefix2).toBe(prefix1);
    expect(prefix1).toContain("- a.csv (16 chars)");
    expect(prefix1).toContain("- b.csv (14 chars)");
  });

  it("reproduces the exact same prefix bit-for-bit when filesOmitted=true (384 KiB & UTF-8 files)", () => {
    const fullCtx = makeExecutionContext({
      input: {
        prompt: "Extract anomalies from large datasets.",
        files: {
          "z-data.txt": "z".repeat(128 * 1024),
          "a-jp.txt": "あ".repeat(25_000),
          "m-log.txt": "m".repeat(128 * 1024),
        },
      },
    });
    const baseRollout = projectRolloutForWorkflowState(makeRollout());
    const ctxState = projectContextForWorkflowState(fullCtx);

    expect(ctxState.filesOmitted).toBe(true);
    expect(ctxState.input.files).toEqual({});

    const directPrefix = buildSharedRunContextPrefix({
      baseHarnessVersion: fullCtx.baseHarnessVersion,
      baseHarness: fullCtx.baseHarness,
      task: fullCtx.input.prompt,
      inputs: fullCtx.input.files,
      library: fullCtx.libraryEntries,
      baseRollout,
    });

    const invPrefix = buildRunSharedPrefix(ctxState, baseRollout);
    const domPrefix = buildRunSharedPrefix(ctxState, baseRollout);
    const composePrefix = buildRunSharedPrefix(ctxState, baseRollout);
    const reflectPrefix = buildRunSharedPrefix(ctxState, baseRollout);

    expect(invPrefix).toBe(directPrefix);
    expect(domPrefix).toBe(invPrefix);
    expect(composePrefix).toBe(invPrefix);
    expect(reflectPrefix).toBe(invPrefix);
    expect(invPrefix).toContain("- a-jp.txt (25000 chars)");
    expect(invPrefix).toContain(`- m-log.txt (${128 * 1024} chars)`);
    expect(invPrefix).toContain(`- z-data.txt (${128 * 1024} chars)`);
  });
});

describe("workflow branching and commit payload builders", () => {
  it("createSkippedComposeResult returns KEEP_BASE with skippedLlm=true and zero tokenUsage", () => {
    const baseHarness = createInitialHarness();
    const skipped = createSkippedComposeResult(baseHarness);

    expect(skipped.decision).toBe("KEEP_BASE");
    expect(skipped.skippedLlm).toBe(true);
    expect(skipped.attempts).toBe(0);
    expect(skipped.fallbackUsed).toBe(false);
    expect(skipped.validationIssues).toEqual([]);
    expect(skipped.candidateHarness).toEqual(baseHarness);
    expect(skipped.diff).toEqual({
      hasChanges: false,
      changes: [],
      editsMd: "No changes.",
    });
    expect(skipped.tokenUsage).toEqual(createEmptyTokenUsageSummary());
    expect(skipped.reasoning.length).toBeGreaterThan(0);
  });

  it("shouldSkipFinalAndReflect returns true for KEEP_BASE or no diff changes, false otherwise", () => {
    const baseHarness = createInitialHarness();
    const noOpDiff = diffHarnesses(baseHarness, baseHarness);

    expect(shouldSkipFinalAndReflect(createSkippedComposeResult(baseHarness))).toBe(true);
    expect(
      shouldSkipFinalAndReflect(
        makeComposeResult(baseHarness, { decision: "KEEP_BASE", diff: noOpDiff }),
      ),
    ).toBe(true);
    expect(
      shouldSkipFinalAndReflect(makeComposeResult(baseHarness, { decision: "KEEP_BASE" })),
    ).toBe(true);
    expect(
      shouldSkipFinalAndReflect(
        makeComposeResult(baseHarness, { decision: "ADOPT_INV", diff: noOpDiff }),
      ),
    ).toBe(true);
    expect(
      shouldSkipFinalAndReflect(
        makeComposeResult(baseHarness, { decision: "ADOPT_DOM", diff: noOpDiff }),
      ),
    ).toBe(true);
    expect(
      shouldSkipFinalAndReflect(
        makeComposeResult(baseHarness, { decision: "SYNTHESIZE", diff: noOpDiff }),
      ),
    ).toBe(true);

    expect(
      shouldSkipFinalAndReflect(makeComposeResult(baseHarness, { decision: "ADOPT_INV" })),
    ).toBe(false);
    expect(
      shouldSkipFinalAndReflect(makeComposeResult(baseHarness, { decision: "ADOPT_DOM" })),
    ).toBe(false);
    expect(
      shouldSkipFinalAndReflect(makeComposeResult(baseHarness, { decision: "SYNTHESIZE" })),
    ).toBe(false);
  });

  it("buildKeepBaseCommitPayload builds keep_base payload reusing base-rollout without library entry", () => {
    const baseHarness = createInitialHarness();
    const skipped = createSkippedComposeResult(baseHarness);
    const payload = buildKeepBaseCommitPayload(skipped);

    expect(payload).toEqual({
      decision: "keep_base",
      composeDecision: "KEEP_BASE",
      deliverableStepName: "base-rollout",
      candidateHarness: null,
      diff: null,
      reflection: null,
      libraryAction: "NO_ENTRY",
      libraryEntry: null,
    });

    // Preserves composeDecision when skipping due to empty diff on a non-KEEP_BASE decision
    const noOpSynth = makeComposeResult(baseHarness, {
      decision: "SYNTHESIZE",
      candidateHarness: baseHarness,
      diff: diffHarnesses(baseHarness, baseHarness),
    });
    expect(buildKeepBaseCommitPayload(noOpSynth).composeDecision).toBe("SYNTHESIZE");
  });

  it("buildPostReflectCommitPayload builds adopt payload with final-rollout, candidateHarness, diff, and optional library COMMIT", () => {
    const baseHarness = createInitialHarness();
    const composeResult = makeComposeResult(baseHarness, { decision: "SYNTHESIZE" });
    const reflectEval = makeReflectEvaluation({
      decision: "adopt",
      adopted: true,
      effectiveLibraryAction: "COMMIT",
    });

    const adoptCommit = buildPostReflectCommitPayload(composeResult, reflectEval);
    expect(adoptCommit).toEqual({
      decision: "adopt",
      composeDecision: "SYNTHESIZE",
      deliverableStepName: "final-rollout",
      candidateHarness: composeResult.candidateHarness,
      diff: composeResult.diff,
      reflection: reflectEval.reflection,
      libraryAction: "COMMIT",
      libraryEntry: reflectEval.effectiveLibraryEntry,
    });

    const adoptNoEntryEval = makeReflectEvaluation({
      decision: "adopt",
      adopted: true,
      effectiveLibraryAction: "NO_ENTRY",
      effectiveLibraryEntry: null,
    });
    const adoptNoEntry = buildPostReflectCommitPayload(composeResult, adoptNoEntryEval);
    expect(adoptNoEntry.decision).toBe("adopt");
    expect(adoptNoEntry.deliverableStepName).toBe("final-rollout");
    expect(adoptNoEntry.candidateHarness).toEqual(composeResult.candidateHarness);
    expect(adoptNoEntry.diff).toEqual(composeResult.diff);
    expect(adoptNoEntry.libraryAction).toBe("NO_ENTRY");
    expect(adoptNoEntry.libraryEntry).toBeNull();
  });

  it("buildPostReflectCommitPayload builds rollback + COMMIT (counter-example lesson) with base-rollout deliverable", () => {
    const baseHarness = createInitialHarness();
    const composeResult = makeComposeResult(baseHarness, { decision: "ADOPT_DOM" });
    const baseRollout = makeRollout({ submitted: true });
    const finalRollout = makeRollout({
      submitted: true,
      metrics: { ...makeRollout().metrics, toolErrors: 3 },
    });

    const counterExampleEntry: LibraryEntryInput = {
      cue: "Adding overly rigid hooks for exploratory tasks",
      lesson: "Avoid blocking submit on optional artifacts when prompt does not mandate them.",
      evidence: "Final rollout triggered 3 hook blocks without improving output quality.",
      confidence: "medium",
    };
    const reflectOutput = makeReflectOutput({
      adoptCandidate: false,
      attributions: [
        {
          changeId: "hook:require-report",
          verdict: "hurt",
          observation: "Increased tool errors and caused unnecessary retries.",
        },
      ],
      libraryAction: "COMMIT",
      libraryEntry: counterExampleEntry,
    });

    const guard = evaluateReflectGuards({
      diff: composeResult.diff,
      baseRollout,
      finalRollout,
      reflect: reflectOutput,
    });
    const reflectEval = makeReflectEvaluation({
      reflection: reflectOutput,
      decision: guard.decision,
      adopted: guard.adopted,
      effectiveLibraryAction: guard.effectiveLibraryAction,
      effectiveLibraryEntry: guard.effectiveLibraryEntry,
      guardReasons: guard.guardReasons,
    });

    const payload = buildPostReflectCommitPayload(composeResult, reflectEval);

    expect(payload).toEqual({
      decision: "rollback",
      composeDecision: "ADOPT_DOM",
      deliverableStepName: "base-rollout",
      candidateHarness: null,
      diff: null,
      reflection: reflectOutput,
      libraryAction: "COMMIT",
      libraryEntry: counterExampleEntry,
    });
  });

  it("buildPostReflectCommitPayload builds rollback + NO_ENTRY (including validation fallback with reflection=null)", () => {
    const baseHarness = createInitialHarness();
    const composeResult = makeComposeResult(baseHarness, { decision: "ADOPT_INV" });

    // Case 1: Guarded rollback with confounded attributions -> NO_ENTRY
    const confoundedOutput = makeReflectOutput({
      adoptCandidate: true,
      attributions: [
        {
          changeId: "hook:require-report",
          verdict: "confounded",
          observation: "Could not isolate causal effect.",
        },
      ],
      libraryAction: "COMMIT",
    });
    const guard = evaluateReflectGuards({
      diff: composeResult.diff,
      baseRollout: makeRollout(),
      finalRollout: makeRollout(),
      reflect: confoundedOutput,
    });
    const guardedEval = makeReflectEvaluation({
      reflection: confoundedOutput,
      decision: guard.decision,
      adopted: guard.adopted,
      effectiveLibraryAction: guard.effectiveLibraryAction,
      effectiveLibraryEntry: guard.effectiveLibraryEntry,
      guardReasons: guard.guardReasons,
    });

    expect(buildPostReflectCommitPayload(composeResult, guardedEval)).toEqual({
      decision: "rollback",
      composeDecision: "ADOPT_INV",
      deliverableStepName: "base-rollout",
      candidateHarness: null,
      diff: null,
      reflection: confoundedOutput,
      libraryAction: "NO_ENTRY",
      libraryEntry: null,
    });

    // Case 2: Reflect validation fallback (reflection === null)
    const fallbackEval = makeReflectEvaluation({
      reflection: null,
      decision: "rollback",
      adopted: false,
      effectiveLibraryAction: "NO_ENTRY",
      effectiveLibraryEntry: null,
      fallbackUsed: true,
      guardReasons: ["Reflect validation failed."],
    });

    expect(buildPostReflectCommitPayload(composeResult, fallbackEval)).toEqual({
      decision: "rollback",
      composeDecision: "ADOPT_INV",
      deliverableStepName: "base-rollout",
      candidateHarness: null,
      diff: null,
      reflection: null,
      libraryAction: "NO_ENTRY",
      libraryEntry: null,
    });
  });

  it("defensively prevents adopting empty diffs and committing null library entries", () => {
    const baseHarness = createInitialHarness();
    const noDiffCompose = makeComposeResult(baseHarness, {
      decision: "ADOPT_INV",
      candidateHarness: baseHarness,
      diff: diffHarnesses(baseHarness, baseHarness),
    });
    const inconsistentEval = makeReflectEvaluation({
      decision: "adopt",
      adopted: true,
      effectiveLibraryAction: "COMMIT",
      effectiveLibraryEntry: null,
    });

    const payload = buildPostReflectCommitPayload(noDiffCompose, inconsistentEval);
    expect(payload.decision).toBe("rollback");
    expect(payload.deliverableStepName).toBe("base-rollout");
    expect(payload.candidateHarness).toBeNull();
    expect(payload.diff).toBeNull();
    expect(payload.libraryAction).toBe("NO_ENTRY");
    expect(payload.libraryEntry).toBeNull();
  });
});

describe("isNonRetryableLlmError & formatWorkflowErrorMessage", () => {
  it("classifies 400/401/403/404 LlmApiError as non-retryable and 429/500/503 as retryable via LlmApiError.retryable", () => {
    for (const status of [400, 401, 403, 404, 422]) {
      const err = toLlmApiError({ status, message: `HTTP ${status} failure` }, "Gemini call");
      expect(err.retryable).toBe(false);
      expect(isNonRetryableLlmError(err)).toBe(true);
    }

    for (const status of [408, 429, 500, 502, 503, 504]) {
      const err = toLlmApiError({ status, message: `HTTP ${status} failure` }, "Gemini call");
      expect(err.retryable).toBe(true);
      expect(isNonRetryableLlmError(err)).toBe(false);
    }

    // Network error without HTTP status -> retryable
    const networkErr = toLlmApiError(new Error("socket hang up"), "Gemini call");
    expect(networkErr.retryable).toBe(true);
    expect(isNonRetryableLlmError(networkErr)).toBe(false);

    // Empty API key error (no status, retryable=false) -> non-retryable
    const emptyKeyErr = new LlmApiError("Gemini API key must not be empty.", { retryable: false });
    expect(isNonRetryableLlmError(emptyKeyErr)).toBe(true);
  });

  it("relies directly on LlmApiError.retryable instead of duplicating status classification", () => {
    const customNonRetryable500 = new LlmApiError("explicit non-retryable", {
      status: 500,
      retryable: false,
    });
    const customRetryable400 = new LlmApiError("explicit retryable", {
      status: 400,
      retryable: true,
    });

    expect(isNonRetryableLlmError(customNonRetryable500)).toBe(true);
    expect(isNonRetryableLlmError(customRetryable400)).toBe(false);
  });

  it("returns false for non-LlmApiError values", () => {
    expect(isNonRetryableLlmError(new Error("generic error"))).toBe(false);
    expect(isNonRetryableLlmError(new LlmJsonParseError("bad json", { rawText: "{" }))).toBe(false);
    expect(isNonRetryableLlmError({ status: 400, retryable: false })).toBe(false);
    expect(isNonRetryableLlmError("404 Not Found")).toBe(false);
    expect(isNonRetryableLlmError(null)).toBe(false);
    expect(isNonRetryableLlmError(undefined)).toBe(false);
  });

  it("formats workflow error messages safely and bounds excessive lengths", () => {
    expect(formatWorkflowErrorMessage(new Error("  model not found  "))).toBe("model not found");
    expect(
      formatWorkflowErrorMessage(
        new LlmApiError("Gemini generateJson failed: NOT_FOUND (HTTP 404)", {
          status: 404,
          retryable: false,
        }),
      ),
    ).toBe("Gemini generateJson failed: NOT_FOUND (HTTP 404)");

    const blankMessageErr = new TypeError("   ");
    expect(formatWorkflowErrorMessage(blankMessageErr)).toBe("TypeError");

    expect(formatWorkflowErrorMessage("  plain error string  ")).toBe("plain error string");
    expect(formatWorkflowErrorMessage({ message: "rpc timeout" })).toBe("rpc timeout");
    expect(formatWorkflowErrorMessage(503)).toBe("503");

    expect(formatWorkflowErrorMessage("")).toBe("Workflow failed with an unknown error");
    expect(formatWorkflowErrorMessage(null)).toBe("Workflow failed with an unknown error");
    expect(formatWorkflowErrorMessage(undefined)).toBe("Workflow failed with an unknown error");
    expect(formatWorkflowErrorMessage({})).toBe("Workflow failed with an unknown error");

    const circular: Record<string, unknown> = {};
    circular.self = circular;
    expect(formatWorkflowErrorMessage(circular)).toBe("Workflow failed with an unknown error");

    const huge = new Error("E".repeat(5_000));
    const formattedHuge = formatWorkflowErrorMessage(huge);
    expect(formattedHuge.length).toBe(WORKFLOW_STATE_LIMITS.MAX_ERROR_MESSAGE_CHARS);
    expect(formattedHuge.endsWith("...[truncated]")).toBe(true);
  });
});
