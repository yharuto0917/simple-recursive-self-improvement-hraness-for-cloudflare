import type { BeforeFinishViolation } from "../harness";
import { EXECUTOR_LIMITS, type TrajectoryEvent } from "./types";

const MAX_OBSERVATION_ERROR_HINT_RESERVE_CHARS = 400;

export function formatViolationSummary(violation: BeforeFinishViolation): string {
  return `[hook:${violation.hookId}] ${violation.blockReason} (${violation.details.join(" ")})`;
}

export function buildFinishNudgeText(unmetViolations: readonly BeforeFinishViolation[]): string {
  const base =
    "You stopped without calling submit_deliverable. Complete any remaining work and call submit_deliverable(summary) to finish.";
  if (unmetViolations.length === 0) {
    return base;
  }
  const unmetLines = unmetViolations.map((v) => `- ${formatViolationSummary(v)}`);
  return `${base}\nCurrently unmet beforeFinish requirements:\n${unmetLines.join("\n")}`;
}

export function truncateHead(text: string, maxChars: number): string {
  if (text.length <= maxChars) {
    return text;
  }
  const suffix = "...[truncated]";
  if (maxChars <= suffix.length) {
    return text.slice(0, maxChars);
  }
  return `${text.slice(0, maxChars - suffix.length)}${suffix}`;
}

export function formatAssistantEvent(text: string): TrajectoryEvent {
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

export function formatActionEvent(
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

export function formatObservationEvent(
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

export function formatObservationErrorEvent(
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

export function formatHookBlockEvent(violation: BeforeFinishViolation): TrajectoryEvent {
  return {
    kind: "hook_block",
    text: truncateHead(
      `[HOOK BLOCK] ${formatViolationSummary(violation)}`,
      EXECUTOR_LIMITS.EVENT_MAX_ERROR_CHARS,
    ),
  };
}

export function formatTrajectory(events: readonly TrajectoryEvent[]): string {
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
