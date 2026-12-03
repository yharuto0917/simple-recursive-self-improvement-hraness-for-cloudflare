import type { AfterToolHook, BeforeFinishHook, DeclarativeHook, ToolName } from "./types";

const DEFAULT_AFTER_TOOL_ERROR_SAMPLE_CHARS = 2_000;

export interface BeforeFinishViolation {
  readonly hookId: string;
  readonly blockReason: string;
  readonly details: readonly string[];
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return false;
  }
  const proto: unknown = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

/**
 * Evaluates matching `afterTool` declarative hooks against a tool error message
 * and returns deduplicated hints in declaration order.
 */
export function evaluateAfterToolHooks(
  hooks: readonly DeclarativeHook[],
  callName: string,
  errorMessage: string,
  sampleMaxChars: number = DEFAULT_AFTER_TOOL_ERROR_SAMPLE_CHARS,
): readonly string[] {
  const sample = errorMessage.slice(0, sampleMaxChars);
  const seen = new Set<string>();
  const hints: string[] = [];

  for (const hook of hooks) {
    if (hook.event !== "afterTool") {
      continue;
    }
    const afterHook: AfterToolHook = hook;
    if (afterHook.toolName !== undefined && afterHook.toolName !== callName) {
      continue;
    }
    try {
      const regex = new RegExp(afterHook.matchErrorRegex, "i");
      if (regex.test(sample) && !seen.has(afterHook.appendHint)) {
        seen.add(afterHook.appendHint);
        hints.push(afterHook.appendHint);
      }
    } catch {
      // Ignore invalid regex patterns safely so an unvalidated hook never crashes a rollout.
    }
  }

  return hints;
}

function evaluateSingleBeforeFinishHook(
  hook: BeforeFinishHook,
  succeededTools: ReadonlySet<ToolName>,
  artifacts: ReadonlyMap<string, string>,
): BeforeFinishViolation | null {
  const details: string[] = [];

  if (hook.requireToolCalled !== undefined) {
    for (const requiredTool of hook.requireToolCalled) {
      if (!succeededTools.has(requiredTool)) {
        details.push(`Required tool "${requiredTool}" has not succeeded yet.`);
      }
    }
  }

  if (hook.requireArtifactNames !== undefined) {
    for (const requiredArtifact of hook.requireArtifactNames) {
      if (!artifacts.has(requiredArtifact)) {
        details.push(`Required artifact "${requiredArtifact}" has not been written.`);
      }
    }
  }

  if (hook.requireJsonKeys !== undefined) {
    const { artifact, keys } = hook.requireJsonKeys;
    const rawContent = artifacts.get(artifact);
    if (rawContent === undefined) {
      details.push(`Required JSON artifact "${artifact}" does not exist.`);
    } else {
      let parsed: unknown;
      let parseFailed = false;
      try {
        parsed = JSON.parse(rawContent);
      } catch {
        parseFailed = true;
      }

      if (parseFailed) {
        details.push(`Artifact "${artifact}" is not valid JSON.`);
      } else if (!isPlainObject(parsed)) {
        const kind = Array.isArray(parsed) ? "array" : parsed === null ? "null" : typeof parsed;
        details.push(`Artifact "${artifact}" must be a JSON object (got ${kind}).`);
      } else {
        const missingKeys: string[] = [];
        for (const key of keys) {
          if (!(Object.hasOwn(parsed, key) && parsed[key] !== undefined)) {
            missingKeys.push(key);
          }
        }
        if (missingKeys.length > 0) {
          details.push(
            `Artifact "${artifact}" is missing required JSON key(s): ${missingKeys.join(", ")}.`,
          );
        }
      }
    }
  }

  if (details.length === 0) {
    return null;
  }

  return {
    hookId: hook.id,
    blockReason: hook.blockReason,
    details,
  };
}

/**
 * Evaluates all `beforeFinish` declarative hooks without short-circuiting,
 * returning aggregated violations in declaration order.
 */
export function evaluateBeforeFinishHooks(
  hooks: readonly DeclarativeHook[],
  succeededTools: ReadonlySet<ToolName>,
  artifacts: ReadonlyMap<string, string>,
): readonly BeforeFinishViolation[] {
  const violations: BeforeFinishViolation[] = [];
  for (const hook of hooks) {
    if (hook.event !== "beforeFinish") {
      continue;
    }
    const violation = evaluateSingleBeforeFinishHook(hook, succeededTools, artifacts);
    if (violation !== null) {
      violations.push(violation);
    }
  }
  return violations;
}
