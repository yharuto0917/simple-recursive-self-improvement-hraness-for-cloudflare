import type { Content, Part } from "@google/genai";
import {
  evaluateAfterToolHooks,
  evaluateBeforeFinishHooks,
  RUNTIME_CONFIG_LIMITS,
  type ToolName,
} from "../harness";
import { type LlmToolTurnRequest, summarizeTokenUsages, type TokenUsage } from "../llm";
import { compactShortTermMemoryWithLlm } from "./compaction";
import {
  buildArtifactsRecord,
  buildHarnessInstructionsContent,
  buildSharedInputPrefixContents,
  compareStrings,
  createFunctionResponsePart,
  createVirtualWorkspace,
  EXECUTOR_FUNCTION_DECLARATIONS,
  executeCustomToolCall,
  executeStandardTool,
  STATIC_SOLVER_SYSTEM_INSTRUCTION,
} from "./tools";
import {
  buildFinishNudgeText,
  formatActionEvent,
  formatAssistantEvent,
  formatHookBlockEvent,
  formatObservationErrorEvent,
  formatObservationEvent,
  formatTrajectory,
  formatViolationSummary,
} from "./trajectory";
import {
  type CustomToolInvocationRecord,
  EXECUTOR_LIMITS,
  type RolloutResult,
  type RolloutStatus,
  type RunRolloutParams,
  type TrajectoryEvent,
} from "./types";

export { compactShortTermMemoryIfNeeded, compactShortTermMemoryWithLlm } from "./compaction";
export {
  buildHarnessInstructionsContent,
  buildImproverInputFilesPrefixContents,
  buildInitialUserContent,
  buildSharedInputPrefixContents,
  computeInputFileInlineStatuses,
  EXECUTOR_FUNCTION_DECLARATIONS,
  escapeInstructionBoundaryTags,
  IMPROVER_INPUT_FILES_ACK_CONTENT,
  IMPROVER_INPUT_FILES_ACK_TEXT,
  type InputInlineStatus,
  SOLVER_CONTEXT_ACK_CONTENT,
  SOLVER_CONTEXT_ACK_TEXT,
  SOLVER_SHARED_DOC_ACK_CONTENT,
  SOLVER_SHARED_DOC_ACK_TEXT,
  STATIC_SOLVER_SYSTEM_INSTRUCTION,
} from "./tools";
export type {
  CompactionLimits,
  CompactionPhase,
  CompactionSummarySource,
  CompactShortTermMemoryResult,
  CompactShortTermMemoryWithLlmParams,
  CompactShortTermMemoryWithLlmResult,
  CustomToolInvocationRecord,
  InlineInputOptions,
  InputEntry,
  RolloutArtifactMetadata,
  RolloutMetrics,
  RolloutResult,
  RolloutStatus,
  RunRolloutParams,
} from "./types";
export {
  DEFAULT_MAX_INLINE_INPUT_FILE_CHARS,
  DEFAULT_MAX_INLINE_INPUT_TOTAL_CHARS,
  DEFAULT_MAX_SEPARATE_TURN_FILES,
  DEFAULT_ROLLOUT_MAX_DURATION_MS,
  DEFAULT_SEPARATE_TURN_FILE_MIN_CHARS,
  EXECUTOR_LIMITS,
  SHORT_TERM_MEMORY_LIMITS,
} from "./types";

const ALREADY_SUBMITTED_ERROR = "Deliverable already submitted";
const BATCH_TOOL_ERROR_SUBMIT_REJECTED =
  "Cannot submit deliverable in the same turn after a failed tool call; fix the error first.";
const HOOK_BLOCK_LIMIT_EXCEEDED_LOG = `[HOOK BLOCK] Maximum beforeFinish block limit (${EXECUTOR_LIMITS.MAX_FINISH_HOOK_BLOCKS}) reached; terminating rollout.`;

export async function runRollout(params: RunRolloutParams): Promise<RolloutResult> {
  const maxToolTurns = params.maxToolTurns ?? RUNTIME_CONFIG_LIMITS.DEFAULT_MAX_TOOL_TURNS;
  const now = params.now ?? Date.now;
  const maxDurationMs =
    params.maxDurationMs !== undefined && Number.isFinite(params.maxDurationMs)
      ? Math.max(0, params.maxDurationMs)
      : undefined;
  const startedAt = maxDurationMs !== undefined ? now() : 0;
  const workspace = createVirtualWorkspace(
    params.inputs,
    params.harness.skills,
    params.harness.customTools,
    params.staticTools,
  );

  const sharedPrefixContents = buildSharedInputPrefixContents(
    params.task,
    workspace.sortedInputEntries,
    params.inlineInputOptions,
  );
  const harnessInstructionsContent = buildHarnessInstructionsContent(
    params.harness,
    params.staticTools,
  );
  const initialContents: readonly Content[] = [...sharedPrefixContents, harnessInstructionsContent];
  const initialPrefixLength = initialContents.length;
  let contents: readonly Content[] = initialContents;

  const succeededTools = new Set<ToolName>();
  const trajectoryEvents: TrajectoryEvent[] = [];
  const tokenUsages: TokenUsage[] = [];
  const customToolInvocations: CustomToolInvocationRecord[] = [];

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
    artifacts: buildArtifactsRecord(workspace.artifacts),
    ...(customToolInvocations.length > 0
      ? { customToolInvocations: [...customToolInvocations] }
      : {}),
    trajectory: formatTrajectory(trajectoryEvents),
    metrics: {
      turns,
      toolCalls,
      toolErrors,
      hookBlocks,
      loadedSkills: [...workspace.loadedSkills],
      compactionCount,
      tokenUsage: summarizeTokenUsages(tokenUsages),
    },
  });

  const hasExceededDurationBudget = (): number | null => {
    if (maxDurationMs === undefined) {
      return null;
    }
    const elapsedMs = Math.max(0, now() - startedAt);
    return elapsedMs >= maxDurationMs ? elapsedMs : null;
  };

  const finishWithDurationBudgetExceeded = (elapsedMs: number): RolloutResult => {
    trajectoryEvents.push({
      kind: "observation_error",
      text: `[ROLLOUT BUDGET] Soft duration limit reached (${elapsedMs}ms >= ${maxDurationMs}ms after ${turns} turn(s)); terminating rollout gracefully.`,
    });
    return buildResult("max_turns_exceeded");
  };

  while (turns < maxToolTurns) {
    const elapsedBeforeTurn = hasExceededDurationBudget();
    if (elapsedBeforeTurn !== null) {
      return finishWithDurationBudgetExceeded(elapsedBeforeTurn);
    }

    const compacted = await compactShortTermMemoryWithLlm({
      contents,
      compactionCount,
      llm: params.llm,
      model: params.compactionModel ?? params.model,
      limits: {
        preserveHeadContents: initialPrefixLength,
      },
    });
    if (compacted.llmUsage !== undefined) {
      tokenUsages.push(compacted.llmUsage);
    }
    if (compacted.compacted) {
      contents = compacted.contents;
      compactionCount = compacted.compactionCount;
    }

    const elapsedAfterCompaction = hasExceededDurationBudget();
    if (elapsedAfterCompaction !== null) {
      return finishWithDurationBudgetExceeded(elapsedAfterCompaction);
    }

    const request: LlmToolTurnRequest = {
      model: params.model,
      systemInstruction: params.systemInstructionOverride ?? STATIC_SOLVER_SYSTEM_INSTRUCTION,
      contents: [...contents],
      functionDeclarations: params.toolsOverride ?? EXECUTOR_FUNCTION_DECLARATIONS,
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
        workspace.artifacts,
      );
      const nudgeUserContent: Content = {
        role: "user",
        parts: [{ text: buildFinishNudgeText(unmetViolations) }],
      };
      contents = [...contents, response.modelContent, nudgeUserContent];
      continue;
    }

    const functionResponseParts: Part[] = [];
    let batchHadToolError = false;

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
        if (batchHadToolError) {
          toolErrors += 1;
          const hints = evaluateAfterToolHooks(
            params.harness.hooks,
            callName,
            BATCH_TOOL_ERROR_SUBMIT_REJECTED,
            EXECUTOR_LIMITS.AFTER_TOOL_ERROR_SAMPLE_CHARS,
          );
          trajectoryEvents.push(
            formatObservationErrorEvent(callName, BATCH_TOOL_ERROR_SUBMIT_REJECTED, hints),
          );
          const payload: Record<string, unknown> =
            hints.length > 0
              ? { error: BATCH_TOOL_ERROR_SUBMIT_REJECTED, hints: [...hints] }
              : { error: BATCH_TOOL_ERROR_SUBMIT_REJECTED };
          functionResponseParts.push(createFunctionResponsePart(call, callName, payload));
          continue;
        }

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
          workspace.artifacts,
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
        const artifactNames = [...workspace.artifacts.keys()].sort(compareStrings);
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

      let outcome: ReturnType<typeof executeStandardTool>;
      if (callName === "run_custom_tool") {
        const customCall = await executeCustomToolCall({
          workspace,
          args: call.args,
          ...(params.sandboxRunner !== undefined ? { sandboxRunner: params.sandboxRunner } : {}),
          now,
        });
        if (
          customCall.invocation !== undefined &&
          customToolInvocations.length < EXECUTOR_LIMITS.MAX_CUSTOM_TOOL_INVOCATIONS_PER_ROLLOUT
        ) {
          customToolInvocations.push(customCall.invocation);
        }
        outcome = customCall.outcome;
      } else {
        outcome = executeStandardTool(workspace, callName, call.args);
      }

      if (outcome.ok) {
        succeededTools.add(outcome.toolName);
        trajectoryEvents.push(formatObservationEvent(callName, outcome.output));
        functionResponseParts.push(
          createFunctionResponsePart(call, callName, { output: outcome.output }),
        );
      } else {
        batchHadToolError = true;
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
