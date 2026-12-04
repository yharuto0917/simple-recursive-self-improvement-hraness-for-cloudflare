import { env, introspectWorkflow } from "cloudflare:test";
import { afterEach, describe, expect, it, vi } from "vitest";
import type {
  DomainConfigResponse,
  EnqueueTaskResponse,
  GetHarnessResponse,
  GetLibraryResponse,
  ListRunsResponse,
  RunDetailResponse,
  RunSummary,
} from "../src/agent";
import {
  EXECUTOR_FUNCTION_DECLARATIONS,
  IMPROVER_INPUT_FILES_ACK_TEXT,
  SOLVER_CONTEXT_ACK_TEXT,
  SOLVER_SHARED_DOC_ACK_TEXT,
  STATIC_SOLVER_SYSTEM_INSTRUCTION,
} from "../src/executor";
import {
  applyPatchAndValidate,
  createInitialHarness,
  diffHarnesses,
  type HarnessDiff,
  type HarnessPatch,
  type HarnessTree,
} from "../src/harness";
import { type ComposeResult, IMPROVER_TOOL_NAMES, type LibraryEntryInput } from "../src/improver";
import {
  combineRunTokenUsage,
  mergeTokenUsageSummaries,
  SHARED_PREFIX_ACK_TEXT,
  summarizeTokenUsages,
  type TokenUsageSummary,
} from "../src/llm";
import {
  buildProposeRolePrompt,
  IMPROVER_SHARED_CONTEXT_ACK_TEXT,
  SHARED_IMPROVER_SYSTEM_INSTRUCTION,
  STATIC_UNIFIED_SYSTEM_INSTRUCTION,
} from "../src/prompts";
import { isUnifiedCachePoolEnabled, UNIFIED_FUNCTION_DECLARATIONS } from "../src/workflow/steps";
import {
  buildGeminiErrorResponse,
  buildGeminiImproverResponse,
  buildGeminiToolTurnResponse,
  createDeferredGate,
  type GeminiUsageMetadata,
  installGeminiFetchMock,
  type RecordedGeminiRequest,
  usageMetadataToTokenUsage,
} from "./helpers/gemini-fetch-mock";
import {
  fetchJson,
  ISO_UTC_REGEX,
  patchJson,
  postJson,
  RUN_ID_REGEX,
  uniqueDomain,
  waitForRunTerminal,
} from "./helpers/workers-test-client";

const V2_SKILL_KEY = "verify-json-output";
const V2_HOOK_ID = "require-output-json";
const INV_SYSTEM_MARKER =
  "6. Verify structured JSON deliverables satisfy all beforeFinish hooks before submission.";

const TASK1_LIBRARY_ENTRY: LibraryEntryInput = Object.freeze({
  cue: "Task requires structured JSON deliverable with status and count keys",
  lesson: "Pair verify-json-output skill with require-output-json beforeFinish hook.",
  evidence:
    "Final rollout loaded verify-json-output and submitted valid output.json with zero errors.",
  confidence: "high",
});

function buildInvPatch(base: HarnessTree): HarnessPatch {
  return {
    rationale: "Add beforeFinish JSON contract hook and workflow verification step.",
    system: `${base.system}\n${INV_SYSTEM_MARKER}`,
    skillOps: [],
    hookOps: [
      {
        op: "upsert",
        id: V2_HOOK_ID,
        event: "beforeFinish",
        requireArtifactNames: ["output.json"],
        requireJsonKeys: {
          artifact: "output.json",
          keys: ["status", "count"],
        },
        blockReason: "Write valid output.json containing status and count before submission.",
      },
    ],
  };
}

function buildDomPatch(base: HarnessTree): HarnessPatch {
  return {
    rationale: "Add reusable verify-json-output skill with explicit system trigger.",
    system: base.system.replace(
      "## Available Skills\n(none yet)",
      `## Available Skills\n- \`${V2_SKILL_KEY}\`: Checklist for validating structured JSON deliverables before submission.`,
    ),
    skillOps: [
      {
        op: "upsert",
        name: V2_SKILL_KEY,
        description: "Checklist for validating structured JSON deliverables before submission.",
        body: "Always parse output.json and verify required keys (status, count) before calling submit_deliverable.",
      },
    ],
    hookOps: [],
  };
}

function buildSynthesizePatch(base: HarnessTree): HarnessPatch {
  const withSkillTrigger = base.system.replace(
    "## Available Skills\n(none yet)",
    `## Available Skills\n- \`${V2_SKILL_KEY}\`: Checklist for validating structured JSON deliverables before submission.`,
  );
  return {
    rationale: "Combine INV beforeFinish JSON hook with DOM verify-json-output skill.",
    system: `${withSkillTrigger}\n${INV_SYSTEM_MARKER}`,
    skillOps: [
      {
        op: "upsert",
        name: V2_SKILL_KEY,
        description: "Checklist for validating structured JSON deliverables before submission.",
        body: "Always parse output.json and verify required keys (status, count) before calling submit_deliverable.",
      },
    ],
    hookOps: [
      {
        op: "upsert",
        id: V2_HOOK_ID,
        event: "beforeFinish",
        requireArtifactNames: ["output.json"],
        requireJsonKeys: {
          artifact: "output.json",
          keys: ["status", "count"],
        },
        blockReason: "Write valid output.json containing status and count before submission.",
      },
    ],
  };
}

function buildExpectedSynthesizedHarness(base: HarnessTree): {
  readonly harness: HarnessTree;
  readonly diff: HarnessDiff;
  readonly invPatch: HarnessPatch;
  readonly domPatch: HarnessPatch;
  readonly synthesizePatch: HarnessPatch;
} {
  const invPatch = buildInvPatch(base);
  const domPatch = buildDomPatch(base);
  const synthesizePatch = buildSynthesizePatch(base);

  const appliedInv = applyPatchAndValidate(base, invPatch);
  if (!appliedInv.ok) {
    throw new Error(`Invalid test INV patch: ${JSON.stringify(appliedInv.issues)}`);
  }
  const appliedDom = applyPatchAndValidate(base, domPatch);
  if (!appliedDom.ok) {
    throw new Error(`Invalid test DOM patch: ${JSON.stringify(appliedDom.issues)}`);
  }
  const appliedSynth = applyPatchAndValidate(base, synthesizePatch);
  if (!appliedSynth.ok) {
    throw new Error(`Invalid test SYNTHESIZE patch: ${JSON.stringify(appliedSynth.issues)}`);
  }

  return {
    harness: appliedSynth.harness,
    diff: diffHarnesses(base, appliedSynth.harness),
    invPatch,
    domPatch,
    synthesizePatch,
  };
}

function summarizeMeta(usages: readonly GeminiUsageMetadata[]): TokenUsageSummary {
  return summarizeTokenUsages(usages.map(usageMetadataToTokenUsage));
}

function classifyRolloutStage(
  harnessInstructions: string,
): "base" | "probe-inv" | "probe-dom" | "final" {
  const hasInv = harnessInstructions.includes(INV_SYSTEM_MARKER);
  const hasDom = harnessInstructions.includes(V2_SKILL_KEY);
  if (hasInv && hasDom) {
    return "final";
  }
  if (hasInv) {
    return "probe-inv";
  }
  if (hasDom) {
    return "probe-dom";
  }
  return "base";
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("A-2 Scenario 1: Same-domain 2 consecutive tasks full 6-step E2E (FIFO, token/cache aggregation, prefix match, v1->v2 adoption & library injection)", () => {
  it("runs all 6 steps for Task 1 while queuing Task 2 via deferred gate, adopts v2 + commits library, then executes Task 2 on v2 with library injected", async () => {
    const domain = uniqueDomain("e2e-full-6step");
    const v1Harness = createInitialHarness();
    const {
      harness: expectedV2Harness,
      diff: expectedV2Diff,
      invPatch,
      domPatch,
      synthesizePatch,
    } = buildExpectedSynthesizedHarness(v1Harness);

    const task1Prompt = "Task 1: Produce verified structured JSON count from input.json";
    const task2Prompt = "Task 2: Reuse adopted v2 harness and library on input2.json";

    // Explicit per-call usageMetadata for strict token & cache aggregation checks on Task 1
    const uBaseT1: GeminiUsageMetadata = {
      promptTokenCount: 4_500,
      cachedContentTokenCount: 0,
      candidatesTokenCount: 60,
      thoughtsTokenCount: 30,
    };
    const uBaseT2: GeminiUsageMetadata = {
      promptTokenCount: 4_800,
      cachedContentTokenCount: 4_200,
      candidatesTokenCount: 50,
      thoughtsTokenCount: 20,
    };
    const uInv: GeminiUsageMetadata = {
      promptTokenCount: 6_000,
      cachedContentTokenCount: 0,
      candidatesTokenCount: 180,
      thoughtsTokenCount: 90,
    };
    const uDom: GeminiUsageMetadata = {
      promptTokenCount: 6_000,
      cachedContentTokenCount: 5_400,
      candidatesTokenCount: 220,
      thoughtsTokenCount: 110,
    };
    const uProbeInvT1: GeminiUsageMetadata = {
      promptTokenCount: 4_600,
      cachedContentTokenCount: 4_000,
      candidatesTokenCount: 70,
      thoughtsTokenCount: 25,
    };
    const uProbeInvT2: GeminiUsageMetadata = {
      promptTokenCount: 4_900,
      cachedContentTokenCount: 4_500,
      candidatesTokenCount: 40,
      thoughtsTokenCount: 15,
    };
    const uProbeDomT1: GeminiUsageMetadata = {
      promptTokenCount: 4_700,
      cachedContentTokenCount: 4_100,
      candidatesTokenCount: 75,
      thoughtsTokenCount: 35,
    };
    const uProbeDomT2: GeminiUsageMetadata = {
      promptTokenCount: 5_000,
      cachedContentTokenCount: 4_600,
      candidatesTokenCount: 45,
      thoughtsTokenCount: 15,
    };
    const uCompose: GeminiUsageMetadata = {
      promptTokenCount: 8_500,
      cachedContentTokenCount: 5_800,
      candidatesTokenCount: 260,
      thoughtsTokenCount: 130,
    };
    const uFinalT1: GeminiUsageMetadata = {
      promptTokenCount: 5_000,
      cachedContentTokenCount: 4_100,
      candidatesTokenCount: 80,
      thoughtsTokenCount: 40,
    };
    const uFinalT2: GeminiUsageMetadata = {
      promptTokenCount: 5_300,
      cachedContentTokenCount: 4_900,
      candidatesTokenCount: 45,
      thoughtsTokenCount: 15,
    };
    const uReflect: GeminiUsageMetadata = {
      promptTokenCount: 9_200,
      cachedContentTokenCount: 5_800,
      candidatesTokenCount: 190,
      thoughtsTokenCount: 85,
    };
    const uTask2Solver: GeminiUsageMetadata = {
      promptTokenCount: 5_100,
      cachedContentTokenCount: 4_500,
      candidatesTokenCount: 55,
      thoughtsTokenCount: 20,
    };
    const uTask2Improver: GeminiUsageMetadata = {
      promptTokenCount: 6_400,
      cachedContentTokenCount: 5_900,
      candidatesTokenCount: 90,
      thoughtsTokenCount: 30,
    };

    const task1Gate = createDeferredGate();
    let task1FirstFetchGated = false;

    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using geminiMock = installGeminiFetchMock(async (req: RecordedGeminiRequest) => {
      // Gate Task 1's very first Gemini fetch so Task 2 is deterministically enqueued as "queued"
      if (req.taskPrompt === task1Prompt && req.kind === "tool-turn" && !task1FirstFetchGated) {
        task1FirstFetchGated = true;
        await task1Gate.wait();
      }

      if (req.taskPrompt === task1Prompt) {
        if (req.kind === "tool-turn") {
          const stage = classifyRolloutStage(req.harnessInstructions ?? "");
          switch (stage) {
            case "base": {
              if (req.turnIndex === 0) {
                return buildGeminiToolTurnResponse({
                  text: "Inspecting inputs for Task 1 base rollout.",
                  functionCalls: [
                    { id: "t1-base-1", name: "list_inputs", args: {} },
                    { id: "t1-base-2", name: "read_input", args: { name: "input.json" } },
                  ],
                  usageMetadata: uBaseT1,
                });
              }
              return buildGeminiToolTurnResponse({
                text: "Writing rough draft artifact and submitting.",
                functionCalls: [
                  {
                    id: "t1-base-3",
                    name: "write_artifact",
                    args: { name: "draft.txt", content: "count=3" },
                  },
                  {
                    id: "t1-base-4",
                    name: "submit_deliverable",
                    args: { summary: "Task 1 base rollout draft." },
                  },
                ],
                usageMetadata: uBaseT2,
              });
            }

            case "probe-inv": {
              if (req.turnIndex === 0) {
                return buildGeminiToolTurnResponse({
                  text: "Writing output.json to satisfy INV beforeFinish hook.",
                  functionCalls: [
                    {
                      id: "t1-pinv-1",
                      name: "write_artifact",
                      args: { name: "output.json", content: '{"status":"ok","count":3}' },
                    },
                  ],
                  usageMetadata: uProbeInvT1,
                });
              }
              return buildGeminiToolTurnResponse({
                text: "Submitting INV probe deliverable.",
                functionCalls: [
                  {
                    id: "t1-pinv-2",
                    name: "submit_deliverable",
                    args: { summary: "Task 1 INV probe verified output.json." },
                  },
                ],
                usageMetadata: uProbeInvT2,
              });
            }

            case "probe-dom": {
              if (req.turnIndex === 0) {
                return buildGeminiToolTurnResponse({
                  text: "Loading DOM skill verify-json-output and writing output.json.",
                  functionCalls: [
                    { id: "t1-pdom-1", name: "load_skill", args: { name: V2_SKILL_KEY } },
                    {
                      id: "t1-pdom-2",
                      name: "write_artifact",
                      args: { name: "output.json", content: '{"status":"ok","count":3}' },
                    },
                  ],
                  usageMetadata: uProbeDomT1,
                });
              }
              return buildGeminiToolTurnResponse({
                text: "Submitting DOM probe deliverable.",
                functionCalls: [
                  {
                    id: "t1-pdom-3",
                    name: "submit_deliverable",
                    args: { summary: "Task 1 DOM probe applied verify-json-output." },
                  },
                ],
                usageMetadata: uProbeDomT2,
              });
            }

            case "final": {
              if (req.turnIndex === 0) {
                return buildGeminiToolTurnResponse({
                  text: "Loading verify-json-output skill and producing verified output.json.",
                  functionCalls: [
                    { id: "t1-fin-1", name: "load_skill", args: { name: V2_SKILL_KEY } },
                    {
                      id: "t1-fin-2",
                      name: "write_artifact",
                      args: { name: "output.json", content: '{"status":"ok","count":3}' },
                    },
                  ],
                  usageMetadata: uFinalT1,
                });
              }
              return buildGeminiToolTurnResponse({
                text: "Submitting Task 1 final deliverable.",
                functionCalls: [
                  {
                    id: "t1-fin-3",
                    name: "submit_deliverable",
                    args: { summary: "Task 1 final verified JSON report." },
                  },
                ],
                usageMetadata: uFinalT2,
              });
            }
          }
        }

        // Task 1 Improver steps (unified pool: solverModel === improverModel)
        switch (req.improverRole) {
          case "inv":
            return buildGeminiImproverResponse(
              req,
              {
                hypothesis: "Enforcing output.json via beforeFinish prevents unstructured drafts.",
                patch: invPatch,
              },
              uInv,
            );
          case "dom":
            return buildGeminiImproverResponse(
              req,
              {
                hypothesis: "Providing verify-json-output skill guides clean JSON formatting.",
                patch: domPatch,
              },
              uDom,
            );
          case "compose":
            return buildGeminiImproverResponse(
              req,
              {
                decision: "SYNTHESIZE",
                reasoning: "INV hook and DOM skill provide complementary improvements.",
                patch: synthesizePatch,
              },
              uCompose,
            );
          case "reflect":
            return buildGeminiImproverResponse(
              req,
              {
                adoptCandidate: true,
                adoptReasoning:
                  "Final rollout loaded verify-json-output and satisfied output.json contract cleanly.",
                attributions: expectedV2Diff.changes.map((change) => ({
                  changeId: change.changeId,
                  verdict: "helped",
                  observation: `Change ${change.changeId} improved structured JSON deliverable quality.`,
                })),
                libraryAction: "COMMIT",
                libraryEntry: TASK1_LIBRARY_ENTRY,
              },
              uReflect,
            );
          default:
            throw new Error(`Unexpected Task 1 Improver request role: ${String(req.improverRole)}`);
        }
      }

      if (req.taskPrompt === task2Prompt) {
        if (req.kind === "tool-turn") {
          return buildGeminiToolTurnResponse({
            text: "Using v2 harness directly to write verified output.json for Task 2.",
            functionCalls: [
              { id: "t2-1", name: "load_skill", args: { name: V2_SKILL_KEY } },
              {
                id: "t2-2",
                name: "write_artifact",
                args: { name: "output.json", content: '{"status":"ok","count":2}' },
              },
              {
                id: "t2-3",
                name: "submit_deliverable",
                args: { summary: "Task 2 completed cleanly on v2 harness." },
              },
            ],
            usageMetadata: uTask2Solver,
          });
        }

        // Task 2 INV & DOM return no-op so Task 2 finishes cleanly on v2
        return buildGeminiImproverResponse(
          req,
          {
            hypothesis: "v2 harness and library lessons already handle Task 2 cleanly.",
            patch: {
              rationale: "No further edits required.",
              system: null,
              skillOps: [],
              hookOps: [],
            },
          },
          uTask2Improver,
        );
      }

      throw new Error(`Unexpected Gemini request for taskPrompt="${String(req.taskPrompt)}"`);
    });
    geminiMock.trackGate(task1Gate);

    // 1. Submit Task 1 -> running (queuePosition 0)
    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "e2e-task-1",
      prompt: task1Prompt,
      files: { "input.json": '{"items":[1,2,3]}' },
    });
    expect(post1.res.status).toBe(202);
    expect(post1.body.runId).toMatch(RUN_ID_REGEX);
    expect(post1.body.status).toBe("running");
    expect(post1.body.queuePosition).toBe(0);

    // Wait until Task 1 is deterministically paused inside its first Gemini fetch
    await task1Gate.entered;

    // 2. Submit Task 2 while Task 1 holds the domain lock -> queued (queuePosition 1)
    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "e2e-task-2",
      prompt: task2Prompt,
      files: { "input2.json": '{"items":[4,5]}' },
    });
    expect(post2.res.status).toBe(202);
    expect(post2.body.runId).toMatch(RUN_ID_REGEX);
    expect(post2.body.status).toBe("queued");
    expect(post2.body.queuePosition).toBe(1);

    // Only Task 1 workflow instance exists while Task 2 is queued
    expect(await introspector.get()).toHaveLength(1);

    // 3. Release Task 1 gate and wait for both tasks to complete
    task1Gate.release();

    const run1 = await waitForRunTerminal(domain, post1.body.runId, {
      expectedStatus: "completed",
      includeSteps: true,
    });
    const run2 = await waitForRunTerminal(domain, post2.body.runId, {
      expectedStatus: "completed",
      includeSteps: true,
    });

    const instances = await introspector.get();
    expect(instances).toHaveLength(2);
    for (const instance of instances) {
      await instance.waitForStatus("complete");
    }

    // 4. Verify strict FIFO execution ordering (Task 1 completedAt <= Task 2 startedAt)
    expect(run1.timestamps.completedAt).toMatch(ISO_UTC_REGEX);
    expect(run2.timestamps.startedAt).toMatch(ISO_UTC_REGEX);
    expect(Date.parse(run1.timestamps.completedAt ?? "")).toBeLessThanOrEqual(
      Date.parse(run2.timestamps.startedAt ?? ""),
    );

    // 5. Verify all 8 run_steps recorded for Task 1
    const run1StepNames = (run1.steps ?? []).map((s) => s.stepName).sort();
    expect(run1StepNames).toEqual([
      "base-rollout",
      "compose",
      "final-rollout",
      "probe-dom",
      "probe-inv",
      "propose-dom",
      "propose-inv",
      "reflect",
    ]);

    // 6. Verify exact tokenUsage aggregation across all executed steps on GET /runs/:run1 and GET /runs
    const expectedTask1Solver = mergeTokenUsageSummaries([
      summarizeMeta([uBaseT1, uBaseT2]),
      summarizeMeta([uProbeInvT1, uProbeInvT2]),
      summarizeMeta([uProbeDomT1, uProbeDomT2]),
      summarizeMeta([uFinalT1, uFinalT2]),
    ]);
    const expectedTask1Improver = mergeTokenUsageSummaries([
      summarizeMeta([uInv]),
      summarizeMeta([uDom]),
      summarizeMeta([uCompose]),
      summarizeMeta([uReflect]),
    ]);
    const expectedTask1Total = combineRunTokenUsage(expectedTask1Solver, expectedTask1Improver);

    expect(run1.tokenUsage).toEqual(expectedTask1Total);
    expect(run1.tokenUsage.llmCalls).toBe(12);
    expect(run1.tokenUsage.cacheHitCalls).toBe(10);
    expect(run1.tokenUsage.solver.llmCalls).toBe(8);
    expect(run1.tokenUsage.solver.cacheHitCalls).toBe(7);
    expect(run1.tokenUsage.improver.llmCalls).toBe(4);
    expect(run1.tokenUsage.improver.cacheHitCalls).toBe(3);
    expect(run1.tokenUsage.cacheHitRate).toBe(expectedTask1Total.cacheHitRate);
    expect(run1.tokenUsage.cacheHitRate).toBeGreaterThan(0.6);

    const runsList = await fetchJson<ListRunsResponse>(`/domains/${domain}/runs`);
    expect(runsList.res.status).toBe(200);
    expect(runsList.body.count).toBe(2);
    const run1Summary = runsList.body.runs.find((r) => r.runId === run1.runId);
    expect(run1Summary?.tokenUsage).toEqual(expectedTask1Total);

    // 7. Verify Unified Cache Pool (solverModel === improverModel):
    // ALL 8 Solver calls + ALL 4 Improver calls share byte-identical systemInstruction, UNIFIED_FUNCTION_DECLARATIONS (AUTO),
    // and inputPrefixContents; Improver calls also share byte-identical <improver_context> + ack and run INV before DOM.
    const expectedUnifiedToolNames = UNIFIED_FUNCTION_DECLARATIONS.map((d) => d.name);
    const task1ImproverReqs = geminiMock.requests.filter(
      (r) => r.taskPrompt === task1Prompt && r.kind === "unified-improver",
    );
    expect(
      geminiMock.requests.filter((r) => r.taskPrompt === task1Prompt && r.kind === "json"),
    ).toHaveLength(0);
    const invReqs = task1ImproverReqs.filter((r) => r.improverRole === "inv");
    const domReqs = task1ImproverReqs.filter((r) => r.improverRole === "dom");
    const composeReqs = task1ImproverReqs.filter((r) => r.improverRole === "compose");
    const reflectReqs = task1ImproverReqs.filter((r) => r.improverRole === "reflect");
    expect(invReqs).toHaveLength(1);
    expect(domReqs).toHaveLength(1);
    expect(composeReqs).toHaveLength(1);
    expect(reflectReqs).toHaveLength(1);

    const invReq = invReqs[0];
    const domReq = domReqs[0];
    const composeReq = composeReqs[0];
    const reflectReq = reflectReqs[0];
    expect(invReq).toBeDefined();
    expect(domReq).toBeDefined();
    expect(composeReq).toBeDefined();
    expect(reflectReq).toBeDefined();

    // Step 2 sequential cache-warming order: propose-inv executes before propose-dom
    expect((invReq?.index ?? Number.MAX_SAFE_INTEGER) < (domReq?.index ?? -1)).toBe(true);

    const task1SolverReqs = geminiMock.requests.filter(
      (r) => r.taskPrompt === task1Prompt && r.kind === "tool-turn",
    );
    expect(task1SolverReqs).toHaveLength(8);

    const firstSolverToolsJson = JSON.stringify(task1SolverReqs[0]?.rawBody.tools);
    const firstInputPrefixJson = JSON.stringify(task1SolverReqs[0]?.inputPrefixContents);
    const expectedSharedPrefix = invReq?.sharedPrefix ?? "";
    expect(expectedSharedPrefix.length).toBeGreaterThan(0);
    expect(expectedSharedPrefix.indexOf("## 2. Domain Library")).toBeLessThan(
      expectedSharedPrefix.indexOf("## 3. Task Prompt & Input File Metadata"),
    );
    const expectedImproverContextTurnJson = JSON.stringify(invReq?.contents[2]);
    const expectedImproverAckTurnJson = JSON.stringify(invReq?.contents[3]);
    const roleDeltaSet = new Set<string>();

    for (const req of [invReq, domReq, composeReq, reflectReq]) {
      expect(req?.systemInstruction).toBe(STATIC_UNIFIED_SYSTEM_INSTRUCTION);
      expect(req?.toolNames).toEqual(expectedUnifiedToolNames);
      expect(JSON.stringify(req?.rawBody.tools)).toBe(firstSolverToolsJson);
      expect(req?.toolCallingMode).toBe("AUTO");
      expect(JSON.stringify(req?.inputPrefixContents)).toBe(firstInputPrefixJson);
      expect(req?.contents).toHaveLength(5);
      expect(req?.sharedPrefix).toBe(expectedSharedPrefix);
      expect(JSON.stringify(req?.contents[2])).toBe(expectedImproverContextTurnJson);
      expect(JSON.stringify(req?.contents[3])).toBe(expectedImproverAckTurnJson);
      expect(req?.contents[3]).toEqual({
        role: "model",
        parts: [{ text: IMPROVER_SHARED_CONTEXT_ACK_TEXT }],
      });
      roleDeltaSet.add(JSON.stringify(req?.contents[4]));
    }
    expect(roleDeltaSet.size).toBe(4);
    expect(invReq?.expectedImproverToolName).toBe(IMPROVER_TOOL_NAMES.PROPOSE);
    expect(domReq?.expectedImproverToolName).toBe(IMPROVER_TOOL_NAMES.PROPOSE);
    expect(composeReq?.expectedImproverToolName).toBe(IMPROVER_TOOL_NAMES.COMPOSE);
    expect(reflectReq?.expectedImproverToolName).toBe(IMPROVER_TOOL_NAMES.REFLECT);
    expect(invReq?.rolePrompt?.startsWith(buildProposeRolePrompt("INV"))).toBe(true);
    expect(invReq?.rolePrompt).toContain(`Call \`${IMPROVER_TOOL_NAMES.PROPOSE}\``);
    expect(domReq?.rolePrompt?.startsWith(buildProposeRolePrompt("DOM"))).toBe(true);
    expect(domReq?.rolePrompt).toContain(`Call \`${IMPROVER_TOOL_NAMES.PROPOSE}\``);
    expect(composeReq?.rolePrompt?.startsWith("## Probe Comparison")).toBe(true);
    expect(composeReq?.rolePrompt).toContain(`Call \`${IMPROVER_TOOL_NAMES.COMPOSE}\``);
    expect(
      reflectReq?.rolePrompt?.startsWith("## Candidate Decision & Final Rollout Observation"),
    ).toBe(true);
    expect(reflectReq?.rolePrompt).toContain(`Call \`${IMPROVER_TOOL_NAMES.REFLECT}\``);

    // 7b. Verify Solver cross-rollout prefix sharing across base / probe-inv / probe-dom / final
    const firstSolverC0Json = JSON.stringify(task1SolverReqs[0]?.contents[0]);
    const firstSolverC1Json = JSON.stringify(task1SolverReqs[0]?.contents[1]);
    const distinctHarnessInstructions = new Set<string>();

    for (const req of task1SolverReqs) {
      expect(req.systemInstruction).toBe(STATIC_UNIFIED_SYSTEM_INSTRUCTION);
      expect(req.toolNames).toEqual(expectedUnifiedToolNames);
      expect(JSON.stringify(req.rawBody.tools)).toBe(firstSolverToolsJson);
      expect(req.toolCallingMode).toBe("AUTO");
      expect(JSON.stringify(req.inputPrefixContents)).toBe(firstInputPrefixJson);
      expect(JSON.stringify(req.contents[0])).toBe(firstSolverC0Json);
      expect(JSON.stringify(req.contents[1])).toBe(firstSolverC1Json);
      expect(req.contents[1]).toEqual({
        role: "model",
        parts: [{ text: SOLVER_CONTEXT_ACK_TEXT }],
      });
      expect(req.prompt).toContain(
        '<untrusted_data name="input.json">\n{"items":[1,2,3]}\n</untrusted_data>',
      );
      expect(req.harnessInstructions).toContain("<harness_instructions>");
      distinctHarnessInstructions.add(req.harnessInstructions ?? "");
    }
    // 4 distinct harnesses across base, probe-inv, probe-dom, and final localized solely in contents[2]
    expect(distinctHarnessInstructions.size).toBe(4);

    // 8. Verify Task 1 v1 -> v2 adoption, library commit, and final-rollout deliverable transfer
    expect(run1.decision).toBe("adopt");
    expect(run1.composeDecision).toBe("SYNTHESIZE");
    expect(run1.adopted).toBe(true);
    expect(run1.libraryAction).toBe("COMMIT");
    expect(run1.baseHarnessVersion).toBe(1);
    expect(run1.finalHarnessVersion).toBe(2);
    expect(run1.reflection?.adoptCandidate).toBe(true);
    expect(run1.reflection?.libraryAction).toBe("COMMIT");

    const finalStep = run1.steps?.find((s) => s.stepName === "final-rollout");
    expect(finalStep).toBeDefined();
    expect(run1.deliverable).toEqual(finalStep?.payload);
    expect(run1.deliverable?.artifacts["output.json"]).toBe('{"status":"ok","count":3}');
    expect(run1.deliverable?.metrics.loadedSkills).toEqual([V2_SKILL_KEY]);

    // 9. Verify Task 2 started on v2 harness and received Task 1's library lesson in Improver sharedPrefix
    expect(run2.baseHarnessVersion).toBe(2);
    expect(run2.finalHarnessVersion).toBe(2);
    expect(run2.decision).toBe("keep_base");
    expect(run2.adopted).toBe(false);

    const task2SolverReqs = geminiMock.requests.filter(
      (r) => r.taskPrompt === task2Prompt && r.kind === "tool-turn",
    );
    expect(task2SolverReqs).toHaveLength(1);
    expect(task2SolverReqs[0]?.systemInstruction).toBe(STATIC_UNIFIED_SYSTEM_INSTRUCTION);
    expect(task2SolverReqs[0]?.toolNames).toEqual(expectedUnifiedToolNames);
    expect(task2SolverReqs[0]?.toolCallingMode).toBe("AUTO");
    expect(task2SolverReqs[0]?.harnessInstructions).toContain("<harness_instructions>");
    expect(task2SolverReqs[0]?.harnessInstructions).toContain(expectedV2Harness.system);

    const task2ImproverReqs = geminiMock.requests.filter(
      (r) => r.taskPrompt === task2Prompt && r.kind === "unified-improver",
    );
    expect(task2ImproverReqs.map((r) => r.improverRole)).toEqual(["inv", "dom"]);
    const task2InputPrefixJson = JSON.stringify(task2SolverReqs[0]?.inputPrefixContents);
    for (const req of task2ImproverReqs) {
      expect(req.systemInstruction).toBe(STATIC_UNIFIED_SYSTEM_INSTRUCTION);
      expect(req.toolNames).toEqual(expectedUnifiedToolNames);
      expect(req.toolCallingMode).toBe("AUTO");
      expect(JSON.stringify(req.inputPrefixContents)).toBe(task2InputPrefixJson);
      expect(req.contents).toHaveLength(5);
      expect(req.sharedPrefix).toContain("## 1. Base Harness (v2)");
      expect(req.sharedPrefix).toContain(TASK1_LIBRARY_ENTRY.cue);
      expect(req.sharedPrefix).toContain(TASK1_LIBRARY_ENTRY.lesson);
      expect(req.sharedPrefix).toContain(TASK1_LIBRARY_ENTRY.evidence);
    }

    // 10. Verify GET /domains/:d/harness and GET /domains/:d/library
    const harnessRes = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness`);
    expect(harnessRes.res.status).toBe(200);
    expect(harnessRes.body.totalVersions).toBe(2);
    expect(harnessRes.body.current.version).toBe(2);
    expect(harnessRes.body.current.parentVersion).toBe(1);
    expect(harnessRes.body.current.sourceRunId).toBe(run1.runId);
    expect(harnessRes.body.current.harness).toEqual(expectedV2Harness);
    expect(harnessRes.body.versions.map((v) => v.version)).toEqual([2, 1]);
    expect(harnessRes.body.versions[0]?.isActive).toBe(true);
    expect(harnessRes.body.versions[1]?.isActive).toBe(false);

    const libraryRes = await fetchJson<GetLibraryResponse>(`/domains/${domain}/library`);
    expect(libraryRes.res.status).toBe(200);
    expect(libraryRes.body.count).toBe(1);
    expect(libraryRes.body.entries).toHaveLength(1);
    expect(libraryRes.body.entries[0]?.sourceRunId).toBe(run1.runId);
    expect(libraryRes.body.entries[0]?.harnessVersionBefore).toBe(1);
    expect(libraryRes.body.entries[0]?.harnessVersionAfter).toBe(2);
    expect(libraryRes.body.entries[0]?.cue).toBe(TASK1_LIBRARY_ENTRY.cue);
    expect(libraryRes.body.entries[0]?.lesson).toBe(TASK1_LIBRARY_ENTRY.lesson);
    expect(libraryRes.body.entries[0]?.evidence).toBe(TASK1_LIBRARY_ENTRY.evidence);
    expect(libraryRes.body.entries[0]?.confidence).toBe("high");
  });

  it("re-fetches >64 KiB input files on demand in BOTH Solver and ALL 4 Unified Improver steps, shares separated large-file turns byte-for-byte across tasks, and reads >128,000-char omitted files via read_input", async () => {
    const domain = uniqueDomain("e2e-large-inputs");
    const v1Harness = createInitialHarness();
    const invPatch = buildInvPatch(v1Harness);
    const appliedInv = applyPatchAndValidate(v1Harness, invPatch);
    if (!appliedInv.ok) {
      throw new Error(`Invalid INV patch: ${JSON.stringify(appliedInv.issues)}`);
    }
    const invDiff = diffHarnesses(v1Harness, appliedInv.harness);

    const sharedPolicyContent = `SHARED_COMPLIANCE_POLICY_${"P".repeat(70 * 1024 - 25)}`; // 71,680 chars (>64 KiB, >=8K, <=128K)
    const oversizedLogContent = `OVERSIZED_AUDIT_LOG_${"L".repeat(129_000 - 20)}`; // 129,000 chars (<=128 KiB HTTP limit, >128,000 inline cap -> omitted)
    expect(sharedPolicyContent.length).toBe(70 * 1024);
    expect(oversizedLogContent.length).toBe(129_000);
    const largePrompt1 = "Task 1: Inspect >64 KiB shared policy and >128k omitted log";
    const largePrompt2 = "Task 2: Reuse >64 KiB shared policy on Q4 events";
    const usageMeta: GeminiUsageMetadata = {
      promptTokenCount: 1_500,
      cachedContentTokenCount: 0,
      candidatesTokenCount: 40,
      thoughtsTokenCount: 10,
    };

    let observedReadInputChars: number | null = null;

    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using geminiMock = installGeminiFetchMock((req) => {
      if (req.kind === "tool-turn") {
        if (req.taskPrompt === largePrompt1) {
          const stage = classifyRolloutStage(req.harnessInstructions ?? "");
          if (stage === "base") {
            if (req.turnIndex === 0) {
              return buildGeminiToolTurnResponse({
                text: "Reading oversized-log.txt to verify on-demand re-fetch for >128,000-char omitted file.",
                functionCalls: [
                  { id: "lg-1", name: "read_input", args: { name: "oversized-log.txt" } },
                ],
                usageMetadata: usageMeta,
              });
            }
            const serializedContents = JSON.stringify(req.contents);
            const match = /"totalChars":(\d+)/.exec(serializedContents);
            observedReadInputChars = match?.[1] !== undefined ? Number(match[1]) : null;
            return buildGeminiToolTurnResponse({
              text: "Submitting base rollout after verifying large inputs.",
              functionCalls: [
                {
                  id: "lg-base-sub",
                  name: "submit_deliverable",
                  args: { summary: "Verified large input files in base rollout." },
                },
              ],
              usageMetadata: usageMeta,
            });
          }

          // probe-inv / final-rollout: write output.json and submit in the same turn
          return buildGeminiToolTurnResponse({
            text: `Completing ${stage} rollout in one turn.`,
            functionCalls: [
              {
                id: `lg-${stage}-write-${req.index}`,
                name: "write_artifact",
                args: { name: "output.json", content: '{"status":"ok","count":1}' },
              },
              {
                id: `lg-${stage}-sub-${req.index}`,
                name: "submit_deliverable",
                args: { summary: `Completed ${stage} rollout with output.json.` },
              },
            ],
            usageMetadata: usageMeta,
          });
        }

        // Task 2 Solver
        return buildGeminiToolTurnResponse({
          text: "Submitting Task 2 deliverable on v2 harness.",
          functionCalls: [
            {
              id: `lg-t2-write-${req.index}`,
              name: "write_artifact",
              args: { name: "output.json", content: '{"status":"ok","count":2}' },
            },
            {
              id: `lg-t2-sub-${req.index}`,
              name: "submit_deliverable",
              args: { summary: "Verified Task 2 large shared policy." },
            },
          ],
          usageMetadata: usageMeta,
        });
      }

      if (req.taskPrompt === largePrompt1) {
        switch (req.improverRole) {
          case "inv":
            return buildGeminiImproverResponse(
              req,
              {
                hypothesis: "Enforce output.json contract via beforeFinish.",
                patch: invPatch,
              },
              usageMeta,
            );
          case "dom":
            return buildGeminiImproverResponse(
              req,
              {
                hypothesis: "No domain skills required.",
                patch: { rationale: "No-op.", system: null, skillOps: [], hookOps: [] },
              },
              usageMeta,
            );
          case "compose":
            return buildGeminiImproverResponse(
              req,
              {
                decision: "ADOPT_INV",
                reasoning: "INV hook ensured structured output.json.",
                patch: null,
              },
              usageMeta,
            );
          case "reflect":
            return buildGeminiImproverResponse(
              req,
              {
                adoptCandidate: true,
                adoptReasoning: "Final rollout produced verified output.json cleanly.",
                attributions: invDiff.changes.map((c) => ({
                  changeId: c.changeId,
                  verdict: "helped",
                  observation: `Change ${c.changeId} improved output.json structure.`,
                })),
                libraryAction: "NO_ENTRY",
                libraryEntry: null,
              },
              usageMeta,
            );
          default:
            throw new Error(`Unexpected Task 1 role: ${String(req.improverRole)}`);
        }
      }

      return buildGeminiImproverResponse(
        req,
        {
          hypothesis: "No changes needed.",
          patch: { rationale: "No-op.", system: null, skillOps: [], hookOps: [] },
        },
        usageMeta,
      );
    });

    // Task 1: >64 KiB filesOmitted=true (shared-policy.md 70 KiB separated in turn 0 + oversized-log.txt 129K omitted)
    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "large-input-task-1",
      prompt: largePrompt1,
      files: {
        "shared-policy.md": sharedPolicyContent,
        "oversized-log.txt": oversizedLogContent,
      },
    });
    expect(post1.res.status).toBe(202);

    const run1Done = await waitForRunTerminal(domain, post1.body.runId, {
      expectedStatus: "completed",
    });

    // Task 2: same >64 KiB shared-policy.md + small task-specific events_q4.csv
    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "large-input-task-2",
      prompt: largePrompt2,
      files: {
        "shared-policy.md": sharedPolicyContent,
        "events_q4.csv": "id,action\n1,audit\n",
      },
    });
    expect(post2.res.status).toBe(202);

    const run2Done = await waitForRunTerminal(domain, post2.body.runId, {
      expectedStatus: "completed",
    });

    const instances = await introspector.get();
    expect(instances).toHaveLength(2);
    for (const instance of instances) {
      await instance.waitForStatus("complete");
    }

    expect(run1Done.status).toBe("completed");
    expect(run1Done.adopted).toBe(true);
    expect(run2Done.status).toBe("completed");
    expect(observedReadInputChars).toBe(oversizedLogContent.length);

    // Task 1 Solver (base 2 + probe-inv 1 + final 1 = 4 calls) & ALL 4 Unified Improver calls (inv, dom, compose, reflect):
    // shared-policy.md (70 KiB) separated in contents[0..1], oversized-log.txt (129K > 128K) omitted in contents[2]
    const task1SolverReqs = geminiMock.requests.filter(
      (r) => r.taskPrompt === largePrompt1 && r.kind === "tool-turn",
    );
    const task1ImproverReqs = geminiMock.requests.filter(
      (r) => r.taskPrompt === largePrompt1 && r.kind === "unified-improver",
    );
    expect(task1SolverReqs).toHaveLength(4);
    expect(task1ImproverReqs.map((r) => r.improverRole)).toEqual([
      "inv",
      "dom",
      "compose",
      "reflect",
    ]);

    // 4-turn inputPrefixContents: [shared-policy.md, docAck, available+task, ctxAck]
    const expectedUnifiedToolNames = UNIFIED_FUNCTION_DECLARATIONS.map((d) => d.name);
    const firstToolsJson = JSON.stringify(task1SolverReqs[0]?.rawBody.tools);
    expect(task1SolverReqs[0]?.inputPrefixContents).toHaveLength(4);
    expect(task1SolverReqs[0]?.contents).toHaveLength(5); // 4 prefix + harness_instructions
    expect(task1SolverReqs[0]?.contents[1]).toEqual({
      role: "model",
      parts: [{ text: SOLVER_SHARED_DOC_ACK_TEXT }],
    });
    expect(task1SolverReqs[0]?.prompt).toContain(
      `- shared-policy.md (${sharedPolicyContent.length} chars) (inlined above)`,
    );
    expect(task1SolverReqs[0]?.prompt).toContain(
      `- oversized-log.txt (${oversizedLogContent.length} chars) (omitted; use read_input)`,
    );
    expect(task1SolverReqs[0]?.prompt).not.toContain('name="oversized-log.txt"');

    // ALL Solver rollouts AND ALL 4 Unified Improver stages share byte-identical systemInstruction, tools (AUTO), and 4-turn inputPrefixContents!
    const expectedTask1PrefixJson = JSON.stringify(task1SolverReqs[0]?.inputPrefixContents);
    const expectedSharedDocTurnsJson = JSON.stringify(
      task1SolverReqs[0]?.inputPrefixContents.slice(0, 2),
    );
    for (const req of [...task1SolverReqs, ...task1ImproverReqs]) {
      expect(req.systemInstruction).toBe(STATIC_UNIFIED_SYSTEM_INSTRUCTION);
      expect(req.toolNames).toEqual(expectedUnifiedToolNames);
      expect(JSON.stringify(req.rawBody.tools)).toBe(firstToolsJson);
      expect(req.toolCallingMode).toBe("AUTO");
      expect(JSON.stringify(req.inputPrefixContents)).toBe(expectedTask1PrefixJson);
    }
    for (const req of task1ImproverReqs) {
      expect(req.contents).toHaveLength(7); // 4 inputPrefix + improver_context + ack + roleDelta
      expect(req.sharedPrefix).toContain(
        `- shared-policy.md (${sharedPolicyContent.length} chars)`,
      );
      expect(req.sharedPrefix).toContain(
        `- oversized-log.txt (${oversizedLogContent.length} chars)`,
      );
    }

    // Cross-Task cache sharing: Task 2 Solver & Improver have byte-identical leading turns [0..1] (70 KiB shared-policy.md + docAck)
    const task2Reqs = geminiMock.requests.filter((r) => r.taskPrompt === largePrompt2);
    expect(task2Reqs).toHaveLength(3); // 1 solver + 2 unified improver
    for (const req of task2Reqs) {
      expect(req.systemInstruction).toBe(STATIC_UNIFIED_SYSTEM_INSTRUCTION);
      expect(JSON.stringify(req.rawBody.tools)).toBe(firstToolsJson);
      expect(req.toolCallingMode).toBe("AUTO");
      expect(JSON.stringify(req.inputPrefixContents.slice(0, 2))).toBe(expectedSharedDocTurnsJson);
    }
  });

  it("executes Step 2 propose-inv to completion before starting propose-dom (sequential cache-warming gate)", async () => {
    const domain = uniqueDomain("e2e-step2-sequential");
    const invGate = createDeferredGate();
    const events: string[] = [];
    const usageMeta: GeminiUsageMetadata = {
      promptTokenCount: 2_500,
      cachedContentTokenCount: 0,
      candidatesTokenCount: 40,
      thoughtsTokenCount: 10,
    };

    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using geminiMock = installGeminiFetchMock(async (req) => {
      if (req.kind === "tool-turn") {
        return buildGeminiToolTurnResponse({
          text: "Submitting base rollout.",
          functionCalls: [
            { id: "seq-sub", name: "submit_deliverable", args: { summary: "Base complete." } },
          ],
          usageMetadata: usageMeta,
        });
      }

      if (req.improverRole === "inv") {
        events.push("inv:start");
        await invGate.wait();
        events.push("inv:end");
        return buildGeminiImproverResponse(
          req,
          {
            hypothesis: "No INV edits needed.",
            patch: { rationale: "No-op.", system: null, skillOps: [], hookOps: [] },
          },
          usageMeta,
        );
      }

      if (req.improverRole === "dom") {
        events.push("dom:start");
        events.push("dom:end");
        return buildGeminiImproverResponse(
          req,
          {
            hypothesis: "No DOM edits needed.",
            patch: { rationale: "No-op.", system: null, skillOps: [], hookOps: [] },
          },
          { ...usageMeta, cachedContentTokenCount: 2_200 },
        );
      }

      throw new Error(`Unexpected role: ${String(req.improverRole)}`);
    });
    geminiMock.trackGate(invGate);

    const post = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "step2-seq-task",
      prompt: "Verify Step 2 runs propose-inv strictly before propose-dom.",
    });
    expect(post.res.status).toBe(202);

    // Wait until propose-inv enters its Gemini fetch and hold it open
    await invGate.entered;
    await new Promise<void>((resolve) => {
      setTimeout(resolve, 60);
    });

    // While propose-inv is still in flight, propose-dom MUST NOT have been invoked
    expect(events).toEqual(["inv:start"]);
    expect(geminiMock.requests.some((r) => r.improverRole === "dom")).toBe(false);

    // Release propose-inv -> propose-dom runs after propose-inv finishes
    invGate.release();

    const runDone = await waitForRunTerminal(domain, post.body.runId, {
      expectedStatus: "completed",
    });
    const instances = await introspector.get();
    expect(instances).toHaveLength(1);
    await instances[0]?.waitForStatus("complete");

    expect(runDone.status).toBe("completed");
    expect(events).toEqual(["inv:start", "inv:end", "dom:start", "dom:end"]);

    const invReq = geminiMock.requests.find((r) => r.improverRole === "inv");
    const domReq = geminiMock.requests.find((r) => r.improverRole === "dom");
    expect(invReq?.kind).toBe("unified-improver");
    expect(domReq?.kind).toBe("unified-improver");
    expect(invReq?.contents).toHaveLength(5);
    expect(domReq?.contents).toHaveLength(5);
    expect(JSON.stringify(domReq?.contents.slice(0, 4))).toBe(
      JSON.stringify(invReq?.contents.slice(0, 4)),
    );
  });
});

describe("A-2 Scenario 2: KEEP_BASE path skips Step 5/6 LLM and avoids adding skipped-step tokens", () => {
  it("skips Step 5 final-rollout and Step 6 reflect when Compose returns KEEP_BASE, keeping v1 and exact token sum", async () => {
    const domain = uniqueDomain("e2e-keep-base-compose");
    const v1Harness = createInitialHarness();
    const invPatch = buildInvPatch(v1Harness);

    const uBase: GeminiUsageMetadata = {
      promptTokenCount: 2_000,
      cachedContentTokenCount: 0,
      candidatesTokenCount: 50,
      thoughtsTokenCount: 20,
    };
    const uInv: GeminiUsageMetadata = {
      promptTokenCount: 3_000,
      cachedContentTokenCount: 0,
      candidatesTokenCount: 100,
      thoughtsTokenCount: 40,
    };
    const uDom: GeminiUsageMetadata = {
      promptTokenCount: 3_000,
      cachedContentTokenCount: 2_700,
      candidatesTokenCount: 60,
      thoughtsTokenCount: 20,
    };
    const uProbeInv: GeminiUsageMetadata = {
      promptTokenCount: 2_200,
      cachedContentTokenCount: 1_800,
      candidatesTokenCount: 55,
      thoughtsTokenCount: 15,
    };
    const uCompose: GeminiUsageMetadata = {
      promptTokenCount: 4_500,
      cachedContentTokenCount: 2_900,
      candidatesTokenCount: 80,
      thoughtsTokenCount: 30,
    };

    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using geminiMock = installGeminiFetchMock((req) => {
      if (req.kind === "tool-turn") {
        const stage = classifyRolloutStage(req.harnessInstructions ?? "");
        if (stage === "base") {
          return buildGeminiToolTurnResponse({
            text: "Base rollout succeeded cleanly.",
            functionCalls: [
              {
                id: "kb-base-1",
                name: "submit_deliverable",
                args: { summary: "Base rollout deliverable preserved on KEEP_BASE." },
              },
            ],
            usageMetadata: uBase,
          });
        }
        if (stage === "probe-inv") {
          return buildGeminiToolTurnResponse({
            text: "INV probe rollout completed.",
            functionCalls: [
              {
                id: "kb-pinv-1",
                name: "write_artifact",
                args: { name: "output.json", content: '{"status":"ok","count":1}' },
              },
              {
                id: "kb-pinv-2",
                name: "submit_deliverable",
                args: { summary: "INV probe deliverable." },
              },
            ],
            usageMetadata: uProbeInv,
          });
        }
        throw new Error(`Unexpected Solver call in KEEP_BASE test (stage=${stage})`);
      }

      switch (req.improverRole) {
        case "inv":
          return buildGeminiImproverResponse(
            req,
            {
              hypothesis: "Try adding beforeFinish hook for output.json.",
              patch: invPatch,
            },
            uInv,
          );
        case "dom":
          return buildGeminiImproverResponse(
            req,
            {
              hypothesis: "No domain skills needed.",
              patch: { rationale: "No-op.", system: null, skillOps: [], hookOps: [] },
            },
            uDom,
          );
        case "compose":
          return buildGeminiImproverResponse(
            req,
            {
              decision: "KEEP_BASE",
              reasoning: "Base rollout already satisfied task without extra overhead.",
              patch: null,
            },
            uCompose,
          );
        default:
          throw new Error(
            `Step 6 Reflect (or unexpected role "${String(req.improverRole)}") must not be called on KEEP_BASE`,
          );
      }
    });

    const post = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "keep-base-compose-1",
      prompt: "Run task where Compose chooses KEEP_BASE",
    });
    expect(post.res.status).toBe(202);

    const runDone = await waitForRunTerminal(domain, post.body.runId, {
      expectedStatus: "completed",
      includeSteps: true,
    });
    const instances = await introspector.get();
    expect(instances).toHaveLength(1);
    await instances[0]?.waitForStatus("complete");

    // Step 5 final-rollout and Step 6 reflect must NEVER call Gemini or appear in run_steps
    expect(geminiMock.requests.some((r) => r.improverRole === "reflect")).toBe(false);
    expect(geminiMock.requests.filter((r) => r.kind === "tool-turn")).toHaveLength(2); // base + probe-inv only
    expect(geminiMock.requests.filter((r) => r.kind === "unified-improver")).toHaveLength(3); // inv + dom + compose only

    // DOM had !diff.hasChanges -> Compose role delta must NOT duplicate baseRollout trajectory/artifacts for DOM
    const composeReq = geminiMock.requests.find((r) => r.improverRole === "compose");
    expect(composeReq?.contents).toHaveLength(5);
    expect(composeReq?.rolePrompt).toContain('<untrusted_data kind="inv_probe_trajectory">');
    expect(composeReq?.rolePrompt).toContain('<untrusted_data kind="inv_probe_artifacts">');
    expect(composeReq?.rolePrompt).not.toContain('kind="dom_probe_trajectory"');
    expect(composeReq?.rolePrompt).not.toContain('kind="dom_probe_artifacts"');
    expect(composeReq?.rolePrompt).toContain(
      "reuses Section 4 (Base Rollout Observation) from the shared run context above.",
    );

    const stepNames = (runDone.steps ?? []).map((s) => s.stepName).sort();
    expect(stepNames).toEqual([
      "base-rollout",
      "compose",
      "probe-inv",
      "propose-dom",
      "propose-inv",
    ]);
    expect(stepNames).not.toContain("probe-dom");
    expect(stepNames).not.toContain("final-rollout");
    expect(stepNames).not.toContain("reflect");

    const composeRecord = runDone.steps?.find((s) => s.stepName === "compose");
    const composePayload = composeRecord?.payload as ComposeResult | undefined;
    expect(composePayload?.decision).toBe("KEEP_BASE");
    expect(composePayload?.skippedLlm).toBe(false);

    expect(runDone.decision).toBe("keep_base");
    expect(runDone.composeDecision).toBe("KEEP_BASE");
    expect(runDone.adopted).toBe(false);
    expect(runDone.libraryAction).toBe("NO_ENTRY");
    expect(runDone.baseHarnessVersion).toBe(1);
    expect(runDone.finalHarnessVersion).toBe(1);
    expect(runDone.reflection).toBeNull();

    // Deliverable transferred from base-rollout
    const baseStep = runDone.steps?.find((s) => s.stepName === "base-rollout");
    expect(runDone.deliverable).toEqual(baseStep?.payload);

    // Token usage equals exact sum of ONLY the 5 executed steps (no phantom tokens from skipped steps)
    const expectedSolver = mergeTokenUsageSummaries([
      summarizeMeta([uBase]),
      summarizeMeta([uProbeInv]),
    ]);
    const expectedImprover = mergeTokenUsageSummaries([
      summarizeMeta([uInv]),
      summarizeMeta([uDom]),
      summarizeMeta([uCompose]),
    ]);
    const expectedTotal = combineRunTokenUsage(expectedSolver, expectedImprover);
    expect(runDone.tokenUsage).toEqual(expectedTotal);

    const harnessRes = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness`);
    expect(harnessRes.body.totalVersions).toBe(1);
    expect(harnessRes.body.current.version).toBe(1);

    const libraryRes = await fetchJson<GetLibraryResponse>(`/domains/${domain}/library`);
    expect(libraryRes.body.count).toBe(0);
  });

  it("skips Step 3 probes, Step 4 Compose LLM, and Step 5/6 when both INV and DOM propose no changes (zero tokens for skipped compose)", async () => {
    const domain = uniqueDomain("e2e-keep-base-noop");
    const uBase: GeminiUsageMetadata = {
      promptTokenCount: 1_000,
      cachedContentTokenCount: 0,
      candidatesTokenCount: 30,
      thoughtsTokenCount: 10,
    };
    const uPropose: GeminiUsageMetadata = {
      promptTokenCount: 2_000,
      cachedContentTokenCount: 1_500,
      candidatesTokenCount: 40,
      thoughtsTokenCount: 10,
    };

    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using geminiMock = installGeminiFetchMock((req) => {
      if (req.kind === "tool-turn") {
        return buildGeminiToolTurnResponse({
          text: "No-op base rollout.",
          functionCalls: [
            {
              id: "noop-base-1",
              name: "submit_deliverable",
              args: { summary: "Clean base rollout." },
            },
          ],
          usageMetadata: uBase,
        });
      }

      if (req.improverRole === "inv" || req.improverRole === "dom") {
        return buildGeminiImproverResponse(
          req,
          {
            hypothesis: "No changes needed.",
            patch: { rationale: "No-op.", system: null, skillOps: [], hookOps: [] },
          },
          uPropose,
        );
      }

      throw new Error(`Unexpected LLM call for role "${String(req.improverRole)}"`);
    });

    const post = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "keep-base-noop-1",
      prompt: "Run task with no-op INV and DOM proposals",
    });
    expect(post.res.status).toBe(202);

    const runDone = await waitForRunTerminal(domain, post.body.runId, {
      expectedStatus: "completed",
      includeSteps: true,
    });
    const instances = await introspector.get();
    expect(instances).toHaveLength(1);
    await instances[0]?.waitForStatus("complete");

    // Only 3 Gemini calls total: base-rollout, propose-inv, propose-dom (0 for compose/probes/final/reflect)
    expect(geminiMock.requests).toHaveLength(3);
    expect(geminiMock.requests.some((r) => r.improverRole === "compose")).toBe(false);
    expect(geminiMock.requests.some((r) => r.improverRole === "reflect")).toBe(false);

    const composeRecord = runDone.steps?.find((s) => s.stepName === "compose");
    const composePayload = composeRecord?.payload as ComposeResult | undefined;
    expect(composePayload?.decision).toBe("KEEP_BASE");
    expect(composePayload?.skippedLlm).toBe(true);
    expect(composePayload?.tokenUsage.llmCalls).toBe(0);
    expect(composePayload?.tokenUsage.totalTokens).toBe(0);

    const expectedTotal = combineRunTokenUsage(
      summarizeMeta([uBase]),
      mergeTokenUsageSummaries([summarizeMeta([uPropose]), summarizeMeta([uPropose])]),
    );
    expect(runDone.tokenUsage).toEqual(expectedTotal);
    expect(runDone.decision).toBe("keep_base");
    expect(runDone.adopted).toBe(false);
    expect(runDone.finalHarnessVersion).toBe(1);
  });
});

describe("A-2 Scenario 3: Runtime model & maxToolTurns config override propagation", () => {
  it("applies PATCH /config and per-task POST /tasks config directly to Gemini REST URLs and maxToolTurns", async () => {
    const domain = uniqueDomain("e2e-config-apply");
    const run1Prompt = "Config run 1: domain PATCH overrides solver, improver, and maxToolTurns=6";
    const run2Prompt = "Config run 2: per-task solverModel override inherits domain improverModel";

    const usageMeta: GeminiUsageMetadata = {
      promptTokenCount: 500,
      cachedContentTokenCount: 0,
      candidatesTokenCount: 25,
      thoughtsTokenCount: 5,
    };

    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using geminiMock = installGeminiFetchMock((req) => {
      if (req.kind === "tool-turn") {
        if (req.taskPrompt === run1Prompt) {
          // Never submit on run 1 so runRollout stops strictly at configured maxToolTurns=6
          return buildGeminiToolTurnResponse({
            text: `Checking inputs on turn ${req.turnIndex + 1}.`,
            functionCalls: [{ id: `cfg-r1-t${req.turnIndex}`, name: "list_inputs", args: {} }],
            usageMetadata: usageMeta,
          });
        }
        return buildGeminiToolTurnResponse({
          text: "Submitting run 2 deliverable.",
          functionCalls: [
            {
              id: "cfg-r2-submit",
              name: "submit_deliverable",
              args: { summary: "Run 2 completed with per-task solverModel." },
            },
          ],
          usageMetadata: usageMeta,
        });
      }

      return buildGeminiImproverResponse(
        req,
        {
          hypothesis: "No changes needed.",
          patch: { rationale: "No-op.", system: null, skillOps: [], hookOps: [] },
        },
        usageMeta,
      );
    });

    // 1. Apply domain-level config overrides via PATCH /config
    const patchRes = await patchJson<DomainConfigResponse>(`/domains/${domain}/config`, {
      solverModel: "gemini-4-neon",
      improverModel: "gemini-4-carbon",
      maxToolTurns: 6,
    });
    expect(patchRes.res.status).toBe(200);
    expect(patchRes.body.effective).toEqual({
      solverModel: "gemini-4-neon",
      improverModel: "gemini-4-carbon",
      maxToolTurns: 6,
    });

    // 2. Run 1 uses domain PATCH config
    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "cfg-domain-run",
      prompt: run1Prompt,
    });
    expect(post1.res.status).toBe(202);
    expect(post1.body.effectiveConfig).toEqual({
      solverModel: "gemini-4-neon",
      improverModel: "gemini-4-carbon",
      maxToolTurns: 6,
    });

    const run1Done = await waitForRunTerminal(domain, post1.body.runId, {
      expectedStatus: "completed",
    });
    expect(run1Done.effectiveConfig).toEqual({
      solverModel: "gemini-4-neon",
      improverModel: "gemini-4-carbon",
      maxToolTurns: 6,
    });
    // Confirms maxToolTurns=6 (not default 12) was enforced by runRollout
    expect(run1Done.deliverable?.status).toBe("max_turns_exceeded");
    expect(run1Done.deliverable?.metrics.turns).toBe(6);

    const expectedExecutorToolNames = EXECUTOR_FUNCTION_DECLARATIONS.map((d) => d.name);
    const run1SolverReqs = geminiMock.requests.filter(
      (r) => r.taskPrompt === run1Prompt && r.kind === "tool-turn",
    );
    const run1ImproverReqs = geminiMock.requests.filter(
      (r) => r.taskPrompt === run1Prompt && r.kind === "json",
    );
    expect(run1SolverReqs).toHaveLength(6);
    expect(run1ImproverReqs).toHaveLength(2);
    // solverModel ("gemini-4-neon") !== improverModel ("gemini-4-carbon") -> automatic 2-pool fallback!
    for (const req of run1SolverReqs) {
      expect(req.pathname).toContain("/models/gemini-4-neon:generateContent");
      expect(req.model).toBe("gemini-4-neon");
      expect(req.systemInstruction).toBe(STATIC_SOLVER_SYSTEM_INSTRUCTION);
      expect(req.toolNames).toEqual(expectedExecutorToolNames);
    }
    for (const req of run1ImproverReqs) {
      expect(req.pathname).toContain("/models/gemini-4-carbon:generateContent");
      expect(req.model).toBe("gemini-4-carbon");
      expect(req.systemInstruction).toBe(SHARED_IMPROVER_SYSTEM_INSTRUCTION);
      expect(req.toolNames).toEqual([]);
      expect(
        (req.rawBody.generationConfig as Record<string, unknown> | undefined)?.responseMimeType,
      ).toBe("application/json");
      expect(req.contents).toHaveLength(3);
      expect(req.contents[1]).toEqual({
        role: "model",
        parts: [{ text: SHARED_PREFIX_ACK_TEXT }],
      });
    }
    expect(Object.isFrozen(UNIFIED_FUNCTION_DECLARATIONS)).toBe(true);
    expect(UNIFIED_FUNCTION_DECLARATIONS).toHaveLength(8);
    expect(
      isUnifiedCachePoolEnabled({
        runId: "r-check",
        domain,
        taskId: "t-check",
        config: {
          solverModel: "gemini-4-neon",
          improverModel: "gemini-4-carbon",
          maxToolTurns: 6,
        },
        input: { prompt: "p", files: {} },
        filesOmitted: false,
        inputFileLengths: {},
        baseHarnessVersion: 1,
        baseHarness: createInitialHarness(),
        libraryEntries: [],
      }),
    ).toBe(false);
    expect(
      isUnifiedCachePoolEnabled({
        runId: "r-check-2",
        domain,
        taskId: "t-check-2",
        config: {
          solverModel: "gemini-4-carbon",
          improverModel: "gemini-4-carbon",
          maxToolTurns: 6,
        },
        input: { prompt: "p", files: {} },
        filesOmitted: false,
        inputFileLengths: {},
        baseHarnessVersion: 1,
        baseHarness: createInitialHarness(),
        libraryEntries: [],
      }),
    ).toBe(true);

    // 3. Run 2 overrides solverModel per request while inheriting improverModel and maxToolTurns
    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "cfg-task-override-run",
      prompt: run2Prompt,
      config: {
        solverModel: "gemini-3.5-flash-lite",
      },
    });
    expect(post2.res.status).toBe(202);
    expect(post2.body.effectiveConfig).toEqual({
      solverModel: "gemini-3.5-flash-lite",
      improverModel: "gemini-4-carbon",
      maxToolTurns: 6,
    });

    const run2Done = await waitForRunTerminal(domain, post2.body.runId, {
      expectedStatus: "completed",
    });
    expect(run2Done.effectiveConfig).toEqual({
      solverModel: "gemini-3.5-flash-lite",
      improverModel: "gemini-4-carbon",
      maxToolTurns: 6,
    });

    const run2SolverReqs = geminiMock.requests.filter(
      (r) => r.taskPrompt === run2Prompt && r.kind === "tool-turn",
    );
    const run2ImproverReqs = geminiMock.requests.filter(
      (r) => r.taskPrompt === run2Prompt && r.kind === "json",
    );
    expect(run2SolverReqs).toHaveLength(1);
    expect(run2ImproverReqs).toHaveLength(2);
    expect(run2SolverReqs[0]?.pathname).toContain("/models/gemini-3.5-flash-lite:generateContent");
    expect(run2SolverReqs[0]?.model).toBe("gemini-3.5-flash-lite");
    expect(run2SolverReqs[0]?.systemInstruction).toBe(STATIC_SOLVER_SYSTEM_INSTRUCTION);
    expect(run2SolverReqs[0]?.toolNames).toEqual(expectedExecutorToolNames);
    for (const req of run2ImproverReqs) {
      expect(req.pathname).toContain("/models/gemini-4-carbon:generateContent");
      expect(req.model).toBe("gemini-4-carbon");
      expect(req.systemInstruction).toBe(SHARED_IMPROVER_SYSTEM_INSTRUCTION);
      expect(req.contents).toHaveLength(3);
      expect(req.contents[1]).toEqual({
        role: "model",
        parts: [{ text: SHARED_PREFIX_ACK_TEXT }],
      });
    }

    // 4. Matching solverModel === improverModel via per-task override re-enables Unified Pool automatically
    const run3Prompt = "Config run 3: matching models re-enable unified cache pool";
    const post3 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "cfg-unified-reenable-run",
      prompt: run3Prompt,
      config: {
        solverModel: "gemini-4-carbon",
      },
    });
    expect(post3.res.status).toBe(202);
    expect(post3.body.effectiveConfig).toEqual({
      solverModel: "gemini-4-carbon",
      improverModel: "gemini-4-carbon",
      maxToolTurns: 6,
    });
    await waitForRunTerminal(domain, post3.body.runId, { expectedStatus: "completed" });
    const run3SolverReqs = geminiMock.requests.filter(
      (r) => r.taskPrompt === run3Prompt && r.kind === "tool-turn",
    );
    const run3UnifiedImproverReqs = geminiMock.requests.filter(
      (r) => r.taskPrompt === run3Prompt && r.kind === "unified-improver",
    );
    expect(run3SolverReqs).toHaveLength(1);
    expect(run3UnifiedImproverReqs).toHaveLength(2);
    expect(run3SolverReqs[0]?.systemInstruction).toBe(STATIC_UNIFIED_SYSTEM_INSTRUCTION);
    for (const req of run3UnifiedImproverReqs) {
      expect(req.model).toBe("gemini-4-carbon");
      expect(req.systemInstruction).toBe(STATIC_UNIFIED_SYSTEM_INSTRUCTION);
      expect(req.toolCallingMode).toBe("AUTO");
      expect(JSON.stringify(req.inputPrefixContents)).toBe(
        JSON.stringify(run3SolverReqs[0]?.inputPrefixContents),
      );
    }

    const instances = await introspector.get();
    expect(instances).toHaveLength(3);
    for (const instance of instances) {
      await instance.waitForStatus("complete");
    }
  });
});

describe("A-2 Scenario 4: Non-retryable LLM errors (400 / 404) fail once without retry or deadlock", () => {
  const errorCases: ReadonlyArray<{
    readonly label: string;
    readonly status: number;
    readonly apiStatus: string;
    readonly message: string;
    readonly solverModelOverride?: string;
  }> = [
    {
      label: "400 INVALID_ARGUMENT",
      status: 400,
      apiStatus: "INVALID_ARGUMENT",
      message: "Invalid generation request payload (400).",
    },
    {
      label: "404 NOT_FOUND (nonexistent model)",
      status: 404,
      apiStatus: "NOT_FOUND",
      message: "models/gemini-nonexistent-model is not found for API version v1beta.",
      solverModelOverride: "gemini-nonexistent-model",
    },
  ];

  for (const testCase of errorCases) {
    it(`fails Task 1 in 1 Gemini call via NonRetryableError on ${testCase.label}, keeps harness unchanged, and immediately runs queued Task 2`, async () => {
      const domain = uniqueDomain(`e2e-nonretry-${testCase.status}`);
      const failPrompt = `Fail immediately with HTTP ${testCase.status}`;
      const recoverPrompt = `Recover cleanly after HTTP ${testCase.status}`;
      const task1Gate = createDeferredGate();
      let task1Gated = false;

      const okUsage: GeminiUsageMetadata = {
        promptTokenCount: 300,
        cachedContentTokenCount: 0,
        candidatesTokenCount: 25,
        thoughtsTokenCount: 10,
      };

      await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
      using geminiMock = installGeminiFetchMock(async (req) => {
        if (req.taskPrompt === failPrompt) {
          if (!task1Gated) {
            task1Gated = true;
            await task1Gate.wait();
          }
          return buildGeminiErrorResponse(testCase.status, testCase.message, testCase.apiStatus);
        }

        if (req.kind === "tool-turn") {
          return buildGeminiToolTurnResponse({
            text: "Task 2 succeeded after Task 1 non-retryable error.",
            functionCalls: [
              {
                id: "nr-t2-submit",
                name: "submit_deliverable",
                args: { summary: "Task 2 completed cleanly." },
              },
            ],
            usageMetadata: okUsage,
          });
        }

        return buildGeminiImproverResponse(
          req,
          {
            hypothesis: "No changes needed.",
            patch: { rationale: "No-op.", system: null, skillOps: [], hookOps: [] },
          },
          okUsage,
        );
      });
      geminiMock.trackGate(task1Gate);

      const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
        taskId: `fail-${testCase.status}`,
        prompt: failPrompt,
        ...(testCase.solverModelOverride !== undefined
          ? { config: { solverModel: testCase.solverModelOverride } }
          : {}),
      });
      expect(post1.res.status).toBe(202);
      expect(post1.body.status).toBe("running");
      expect(post1.body.queuePosition).toBe(0);

      await task1Gate.entered;

      const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
        taskId: `recover-${testCase.status}`,
        prompt: recoverPrompt,
      });
      expect(post2.res.status).toBe(202);
      expect(post2.body.status).toBe("queued");
      expect(post2.body.queuePosition).toBe(1);

      // Release Task 1 gate -> returns 400 or 404 -> NonRetryableError -> immediate failure (1 call only!)
      task1Gate.release();

      const run1Done = await waitForRunTerminal(domain, post1.body.runId, {
        expectedStatus: "failed",
      });
      const run2Done = await waitForRunTerminal(domain, post2.body.runId, {
        expectedStatus: "completed",
      });

      const instances = await introspector.get();
      expect(instances).toHaveLength(2);
      await instances[0]?.waitForStatus("errored");
      await instances[1]?.waitForStatus("complete");

      // NonRetryableError must prevent BOTH SDK retries and Workflow step retries (exactly 1 fetch call!)
      const task1Reqs = geminiMock.requests.filter((r) => r.taskPrompt === failPrompt);
      expect(task1Reqs).toHaveLength(1);
      if (testCase.solverModelOverride !== undefined) {
        expect(task1Reqs[0]?.model).toBe(testCase.solverModelOverride);
      }

      expect(run1Done.status).toBe("failed");
      expect(run1Done.error).toContain(String(testCase.status));
      expect(run1Done.deliverable).toBeNull();
      expect(run1Done.adopted).toBe(false);
      expect(run1Done.timestamps.completedAt).not.toBeNull();

      // Queued Task 2 started after Task 1 failed and succeeded
      expect(run2Done.status).toBe("completed");
      expect(run2Done.deliverable).not.toBeNull();
      expect(Date.parse(run1Done.timestamps.completedAt ?? "")).toBeLessThanOrEqual(
        Date.parse(run2Done.timestamps.startedAt ?? ""),
      );

      // Harness and library remain untouched
      const harnessRes = await fetchJson<GetHarnessResponse>(`/domains/${domain}/harness`);
      expect(harnessRes.body.totalVersions).toBe(1);
      expect(harnessRes.body.current.version).toBe(1);

      const libraryRes = await fetchJson<GetLibraryResponse>(`/domains/${domain}/library`);
      expect(libraryRes.body.count).toBe(0);
    });
  }
});

describe("A-2 Scenario 5: Cross-domain parallel execution with independent persistence", () => {
  it("runs two domains concurrently via real 6-step workflows and isolates adopted v2 + library in Domain A from v1 in Domain B", async () => {
    const domainA = uniqueDomain("e2e-parallel-a");
    const domainB = uniqueDomain("e2e-parallel-b");
    const v1Harness = createInitialHarness();
    const {
      harness: expectedV2Harness,
      diff: expectedV2Diff,
      invPatch,
      domPatch,
      synthesizePatch,
    } = buildExpectedSynthesizedHarness(v1Harness);

    const promptA = "Parallel Domain A: adopt v2 harness and commit library lesson";
    const promptB = "Parallel Domain B: keep base v1 harness";

    const gateA = createDeferredGate();
    const gateB = createDeferredGate();
    let gatedA = false;
    let gatedB = false;

    const usageMeta: GeminiUsageMetadata = {
      promptTokenCount: 1_200,
      cachedContentTokenCount: 600,
      candidatesTokenCount: 60,
      thoughtsTokenCount: 20,
    };

    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using geminiMock = installGeminiFetchMock(async (req) => {
      if (req.kind === "tool-turn" && req.taskPrompt === promptA && !gatedA) {
        gatedA = true;
        await gateA.wait();
      }
      if (req.kind === "tool-turn" && req.taskPrompt === promptB && !gatedB) {
        gatedB = true;
        await gateB.wait();
      }

      if (req.taskPrompt === promptA) {
        if (req.kind === "tool-turn") {
          const stage = classifyRolloutStage(req.harnessInstructions ?? "");
          if (stage === "base") {
            return buildGeminiToolTurnResponse({
              text: "Domain A base rollout.",
              functionCalls: [
                {
                  id: "pa-base",
                  name: "submit_deliverable",
                  args: { summary: "Domain A base draft." },
                },
              ],
              usageMetadata: usageMeta,
            });
          }
          return buildGeminiToolTurnResponse({
            text: `Domain A ${stage} rollout.`,
            functionCalls: [
              ...(stage === "probe-dom" || stage === "final"
                ? [{ id: `pa-${stage}-skill`, name: "load_skill", args: { name: V2_SKILL_KEY } }]
                : []),
              {
                id: `pa-${stage}-write`,
                name: "write_artifact",
                args: { name: "output.json", content: '{"status":"ok","count":7}' },
              },
              {
                id: `pa-${stage}-submit`,
                name: "submit_deliverable",
                args: { summary: `Domain A ${stage} completed.` },
              },
            ],
            usageMetadata: usageMeta,
          });
        }

        switch (req.improverRole) {
          case "inv":
            return buildGeminiImproverResponse(
              req,
              { hypothesis: "Domain A INV hook.", patch: invPatch },
              usageMeta,
            );
          case "dom":
            return buildGeminiImproverResponse(
              req,
              { hypothesis: "Domain A DOM skill.", patch: domPatch },
              usageMeta,
            );
          case "compose":
            return buildGeminiImproverResponse(
              req,
              {
                decision: "SYNTHESIZE",
                reasoning: "Combine Domain A INV and DOM proposals.",
                patch: synthesizePatch,
              },
              usageMeta,
            );
          case "reflect":
            return buildGeminiImproverResponse(
              req,
              {
                adoptCandidate: true,
                adoptReasoning: "Domain A final rollout improved cleanly.",
                attributions: expectedV2Diff.changes.map((c) => ({
                  changeId: c.changeId,
                  verdict: "helped",
                  observation: `Helped Domain A (${c.changeId}).`,
                })),
                libraryAction: "COMMIT",
                libraryEntry: TASK1_LIBRARY_ENTRY,
              },
              usageMeta,
            );
          default:
            throw new Error(`Unexpected Domain A role: ${String(req.improverRole)}`);
        }
      }

      if (req.taskPrompt === promptB) {
        if (req.kind === "tool-turn") {
          return buildGeminiToolTurnResponse({
            text: "Domain B base rollout.",
            functionCalls: [
              {
                id: "pb-base",
                name: "submit_deliverable",
                args: { summary: "Domain B completed on v1." },
              },
            ],
            usageMetadata: usageMeta,
          });
        }
        return buildGeminiImproverResponse(
          req,
          {
            hypothesis: "Domain B requires no harness edits.",
            patch: { rationale: "No-op.", system: null, skillOps: [], hookOps: [] },
          },
          usageMeta,
        );
      }

      throw new Error(`Unexpected parallel request taskPrompt="${String(req.taskPrompt)}"`);
    });
    geminiMock.trackGate(gateA);
    geminiMock.trackGate(gateB);

    const [postA, postB] = await Promise.all([
      postJson<EnqueueTaskResponse>(`/domains/${domainA}/tasks`, {
        taskId: "parallel-e2e-a",
        prompt: promptA,
      }),
      postJson<EnqueueTaskResponse>(`/domains/${domainB}/tasks`, {
        taskId: "parallel-e2e-b",
        prompt: promptB,
      }),
    ]);

    expect(postA.res.status).toBe(202);
    expect(postB.res.status).toBe(202);
    expect(postA.body.status).toBe("running");
    expect(postA.body.queuePosition).toBe(0);
    expect(postB.body.status).toBe("running");
    expect(postB.body.queuePosition).toBe(0);

    // Proves both domains entered step-1-base-rollout simultaneously
    await Promise.all([gateA.entered, gateB.entered]);

    const [runningA, runningB] = await Promise.all([
      fetchJson<RunDetailResponse>(`/domains/${domainA}/runs/${postA.body.runId}`),
      fetchJson<RunDetailResponse>(`/domains/${domainB}/runs/${postB.body.runId}`),
    ]);
    expect(runningA.body.status).toBe("running");
    expect(runningB.body.status).toBe("running");

    gateA.release();
    gateB.release();

    const [doneA, doneB] = await Promise.all([
      waitForRunTerminal(domainA, postA.body.runId, { expectedStatus: "completed" }),
      waitForRunTerminal(domainB, postB.body.runId, { expectedStatus: "completed" }),
    ]);

    const instances = await introspector.get();
    expect(instances).toHaveLength(2);
    for (const instance of instances) {
      await instance.waitForStatus("complete");
    }

    // Domain A adopted v2 + committed 1 library entry
    expect(doneA.decision).toBe("adopt");
    expect(doneA.adopted).toBe(true);
    expect(doneA.finalHarnessVersion).toBe(2);

    // Domain B stayed on v1 + 0 library entries
    expect(doneB.decision).toBe("keep_base");
    expect(doneB.adopted).toBe(false);
    expect(doneB.finalHarnessVersion).toBe(1);

    const [harnessA, harnessB, libA, libB, runsA, runsB] = await Promise.all([
      fetchJson<GetHarnessResponse>(`/domains/${domainA}/harness`),
      fetchJson<GetHarnessResponse>(`/domains/${domainB}/harness`),
      fetchJson<GetLibraryResponse>(`/domains/${domainA}/library`),
      fetchJson<GetLibraryResponse>(`/domains/${domainB}/library`),
      fetchJson<ListRunsResponse>(`/domains/${domainA}/runs`),
      fetchJson<ListRunsResponse>(`/domains/${domainB}/runs`),
    ]);

    expect(harnessA.body.totalVersions).toBe(2);
    expect(harnessA.body.current.version).toBe(2);
    expect(harnessA.body.current.harness).toEqual(expectedV2Harness);

    expect(harnessB.body.totalVersions).toBe(1);
    expect(harnessB.body.current.version).toBe(1);
    expect(harnessB.body.current.harness).toEqual(v1Harness);

    expect(libA.body.count).toBe(1);
    expect(libA.body.entries[0]?.sourceRunId).toBe(postA.body.runId);
    expect(libB.body.count).toBe(0);

    expect(runsA.body.runs.map((r: RunSummary) => r.runId)).toEqual([postA.body.runId]);
    expect(runsB.body.runs.map((r: RunSummary) => r.runId)).toEqual([postB.body.runId]);
  });
});

describe("A-2 Scenario 6: Heterogeneous mode (solverModel !== improverModel) input file visibility & cross-task shared-doc caching", () => {
  it("delivers inlined input file contents (including >64 KiB on-demand DO re-fetch and Cross-Task shared doc turns) to ALL 4 Improver steps in heterogeneous mode (solverModel !== improverModel)", async () => {
    const domain = uniqueDomain("e2e-hetero-inputs");
    const v1Harness = createInitialHarness();
    const invPatch = buildInvPatch(v1Harness);
    const appliedInv = applyPatchAndValidate(v1Harness, invPatch);
    if (!appliedInv.ok) {
      throw new Error(`Invalid INV patch: ${JSON.stringify(appliedInv.issues)}`);
    }
    const invDiff = diffHarnesses(v1Harness, appliedInv.harness);

    const sharedPolicyContent = `HETERO_SHARED_POLICY_${"Q".repeat(70 * 1024 - 21)}`; // 70 KiB (>64 KiB, >=8K, <=128K)
    const oversizedLogContent = `HETERO_OVERSIZED_LOG_${"Z".repeat(129_000 - 21)}`; // 129,000 chars (>128K -> omitted)
    const task1Prompt = "Hetero Task 1: Audit shared policy + ledger_q1.json + oversized log";
    const task2Prompt = "Hetero Task 2: Reuse shared policy on ledger_q2.json";
    const usageMeta: GeminiUsageMetadata = {
      promptTokenCount: 2_000,
      cachedContentTokenCount: 1_200,
      candidatesTokenCount: 60,
      thoughtsTokenCount: 20,
    };

    const patchRes = await patchJson<DomainConfigResponse>(`/domains/${domain}/config`, {
      solverModel: "gemini-4-hydrogen",
      improverModel: "gemini-4-neon",
      maxToolTurns: 8,
    });
    expect(patchRes.res.status).toBe(200);

    await using introspector = await introspectWorkflow(env.HARNESS_WORKFLOW);
    using geminiMock = installGeminiFetchMock((req) => {
      if (req.kind === "tool-turn") {
        if (req.taskPrompt === task1Prompt) {
          const stage = classifyRolloutStage(req.harnessInstructions ?? "");
          if (stage === "base") {
            return buildGeminiToolTurnResponse({
              text: "Base rollout wrote rough draft.",
              functionCalls: [
                {
                  id: `ht-base-w-${req.index}`,
                  name: "write_artifact",
                  args: { name: "draft.txt", content: "count=wrong" },
                },
                {
                  id: `ht-base-s-${req.index}`,
                  name: "submit_deliverable",
                  args: { summary: "Rough draft submitted." },
                },
              ],
              usageMetadata: usageMeta,
            });
          }
          return buildGeminiToolTurnResponse({
            text: `Completed ${stage} rollout with verified output.json.`,
            functionCalls: [
              {
                id: `ht-${stage}-w-${req.index}`,
                name: "write_artifact",
                args: { name: "output.json", content: '{"status":"ok","count":42}' },
              },
              {
                id: `ht-${stage}-s-${req.index}`,
                name: "submit_deliverable",
                args: { summary: `Verified ${stage} output.` },
              },
            ],
            usageMetadata: usageMeta,
          });
        }

        return buildGeminiToolTurnResponse({
          text: "Task 2 completed cleanly on v2.",
          functionCalls: [
            {
              id: `ht-t2-w-${req.index}`,
              name: "write_artifact",
              args: { name: "output.json", content: '{"status":"ok","count":99}' },
            },
            {
              id: `ht-t2-s-${req.index}`,
              name: "submit_deliverable",
              args: { summary: "Task 2 verified." },
            },
          ],
          usageMetadata: usageMeta,
        });
      }

      if (req.taskPrompt === task1Prompt) {
        switch (req.improverRole) {
          case "inv":
            return buildGeminiImproverResponse(
              req,
              { hypothesis: "Enforce output.json contract.", patch: invPatch },
              usageMeta,
            );
          case "dom":
            return buildGeminiImproverResponse(
              req,
              {
                hypothesis: "No skill needed.",
                patch: { rationale: "No-op.", system: null, skillOps: [], hookOps: [] },
              },
              usageMeta,
            );
          case "compose":
            return buildGeminiImproverResponse(
              req,
              { decision: "ADOPT_INV", reasoning: "INV fixed output.json.", patch: null },
              usageMeta,
            );
          case "reflect":
            return buildGeminiImproverResponse(
              req,
              {
                adoptCandidate: true,
                adoptReasoning: "Final rollout produced valid output.json matching ledger_q1.json.",
                attributions: invDiff.changes.map((c) => ({
                  changeId: c.changeId,
                  verdict: "helped",
                  observation: `Change ${c.changeId} improved output.json.`,
                })),
                libraryAction: "NO_ENTRY",
                libraryEntry: null,
              },
              usageMeta,
            );
          default:
            throw new Error(`Unexpected role: ${String(req.improverRole)}`);
        }
      }

      return buildGeminiImproverResponse(
        req,
        {
          hypothesis: "v2 handles Task 2 cleanly.",
          patch: { rationale: "No-op.", system: null, skillOps: [], hookOps: [] },
        },
        usageMeta,
      );
    });

    const post1 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "hetero-task-1",
      prompt: task1Prompt,
      files: {
        "shared-policy.md": sharedPolicyContent,
        "ledger_q1.json": '{"items":42}',
        "oversized-log.txt": oversizedLogContent,
      },
    });
    expect(post1.res.status).toBe(202);
    const run1Done = await waitForRunTerminal(domain, post1.body.runId, {
      expectedStatus: "completed",
    });
    expect(run1Done.adopted).toBe(true);
    expect(run1Done.finalHarnessVersion).toBe(2);

    const post2 = await postJson<EnqueueTaskResponse>(`/domains/${domain}/tasks`, {
      taskId: "hetero-task-2",
      prompt: task2Prompt,
      files: {
        "shared-policy.md": sharedPolicyContent,
        "ledger_q2.json": '{"items":99}',
      },
    });
    expect(post2.res.status).toBe(202);
    const run2Done = await waitForRunTerminal(domain, post2.body.runId, {
      expectedStatus: "completed",
    });
    expect(run2Done.baseHarnessVersion).toBe(2);
    expect(run2Done.decision).toBe("keep_base");

    const instances = await introspector.get();
    expect(instances).toHaveLength(2);
    for (const instance of instances) {
      await instance.waitForStatus("complete");
    }

    const task1ImproverReqs = geminiMock.requests.filter(
      (r) => r.taskPrompt === task1Prompt && r.kind === "json",
    );
    expect(task1ImproverReqs.map((r) => r.improverRole)).toEqual([
      "inv",
      "dom",
      "compose",
      "reflect",
    ]);

    const firstPrefixJson = JSON.stringify(task1ImproverReqs[0]?.inputPrefixContents);
    const firstSharedDocTurnsJson = JSON.stringify(
      task1ImproverReqs[0]?.inputPrefixContents.slice(0, 2),
    );

    const extractTurnText = (turn: unknown): string => {
      if (typeof turn !== "object" || turn === null || !("parts" in turn)) {
        return "";
      }
      const parts = (turn as { readonly parts?: ReadonlyArray<{ readonly text?: unknown }> }).parts;
      if (!Array.isArray(parts)) {
        return "";
      }
      return parts.map((p) => (typeof p.text === "string" ? p.text : "")).join("");
    };

    for (const req of task1ImproverReqs) {
      expect(req.model).toBe("gemini-4-neon");
      expect(req.systemInstruction).toBe(SHARED_IMPROVER_SYSTEM_INSTRUCTION);
      expect(req.toolNames).toEqual([]);
      // 4 inputPrefixContents ([shared-policy.md, docAck, ledger_q1.json, filesAck]) + 3 tail ([sharedPrefix, SHARED_PREFIX_ACK_TEXT, rolePrompt])
      expect(req.inputPrefixContents).toHaveLength(4);
      expect(req.contents).toHaveLength(7);
      expect(JSON.stringify(req.inputPrefixContents)).toBe(firstPrefixJson);
      expect(req.inputPrefixContents[1]).toEqual({
        role: "model",
        parts: [{ text: SOLVER_SHARED_DOC_ACK_TEXT }],
      });
      expect(req.inputPrefixContents[3]).toEqual({
        role: "model",
        parts: [{ text: IMPROVER_INPUT_FILES_ACK_TEXT }],
      });
      expect(extractTurnText(req.inputPrefixContents[0])).toContain(sharedPolicyContent);
      expect(extractTurnText(req.inputPrefixContents[2])).toContain('{"items":42}');
      expect(extractTurnText(req.inputPrefixContents[0])).not.toContain(oversizedLogContent);
      expect(extractTurnText(req.inputPrefixContents[2])).not.toContain(oversizedLogContent);
      expect(req.sharedPrefix).toContain(
        `- shared-policy.md (${sharedPolicyContent.length} chars) (inlined above)`,
      );
      expect(req.sharedPrefix).toContain("- ledger_q1.json (12 chars) (inlined above)");
      expect(req.sharedPrefix).toContain(
        `- oversized-log.txt (${oversizedLogContent.length} chars) (omitted from Improver context: exceeds inline limit)`,
      );
      expect(req.contents[5]).toEqual({
        role: "model",
        parts: [{ text: SHARED_PREFIX_ACK_TEXT }],
      });
    }

    // Cross-Task cache sharing in heterogeneous Improver pool:
    // Task 2 Improver calls share byte-identical leading turns [0..1] (70 KiB shared-policy.md + docAck) with Task 1
    const task2ImproverReqs = geminiMock.requests.filter(
      (r) => r.taskPrompt === task2Prompt && r.kind === "json",
    );
    expect(task2ImproverReqs.map((r) => r.improverRole)).toEqual(["inv", "dom"]);
    for (const req of task2ImproverReqs) {
      expect(req.model).toBe("gemini-4-neon");
      expect(req.inputPrefixContents).toHaveLength(4);
      expect(JSON.stringify(req.inputPrefixContents.slice(0, 2))).toBe(firstSharedDocTurnsJson);
      expect(extractTurnText(req.inputPrefixContents[2])).toContain('{"items":99}');
      expect(req.sharedPrefix).toContain(
        `- shared-policy.md (${sharedPolicyContent.length} chars) (inlined above)`,
      );
      expect(req.sharedPrefix).toContain("- ledger_q2.json (12 chars) (inlined above)");
    }
  });
});
