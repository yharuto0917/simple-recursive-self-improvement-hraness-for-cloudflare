import {
  type DeclarativeHook,
  HARNESS_LIMITS,
  type HarnessChange,
  type HarnessCustomTool,
  type HarnessDiff,
  type HarnessSkill,
  type HarnessTree,
  type RequireJsonKeysRule,
} from "./types";

const DIFF_CONTEXT_LINES = 2;
const MAX_LCS_CELLS = 250_000;

interface DiffLineOp {
  readonly type: "equal" | "delete" | "insert";
  readonly line: string;
}

function getOwnSkill(
  skills: Readonly<Record<string, HarnessSkill>>,
  key: string,
): HarnessSkill | undefined {
  return Object.hasOwn(skills, key) ? skills[key] : undefined;
}

function getOwnCustomTool(
  customTools: Readonly<Record<string, HarnessCustomTool>>,
  key: string,
): HarnessCustomTool | undefined {
  return Object.hasOwn(customTools, key) ? customTools[key] : undefined;
}

function compareStrings(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function splitLines(text: string): readonly string[] {
  if (text.length === 0) {
    return [];
  }
  return text.split("\n");
}

function computeLineOps(
  beforeLines: readonly string[],
  afterLines: readonly string[],
): readonly DiffLineOp[] {
  let prefix = 0;
  const minLen = Math.min(beforeLines.length, afterLines.length);
  while (prefix < minLen && beforeLines[prefix] === afterLines[prefix]) {
    prefix += 1;
  }

  let suffix = 0;
  while (
    suffix < minLen - prefix &&
    beforeLines[beforeLines.length - 1 - suffix] === afterLines[afterLines.length - 1 - suffix]
  ) {
    suffix += 1;
  }

  const ops: DiffLineOp[] = [];
  for (let i = 0; i < prefix; i += 1) {
    const line = beforeLines[i];
    if (line !== undefined) {
      ops.push({ type: "equal", line });
    }
  }

  const midBefore = beforeLines.slice(prefix, beforeLines.length - suffix);
  const midAfter = afterLines.slice(prefix, afterLines.length - suffix);
  const n = midBefore.length;
  const m = midAfter.length;

  if (n === 0) {
    for (const line of midAfter) {
      ops.push({ type: "insert", line });
    }
  } else if (m === 0) {
    for (const line of midBefore) {
      ops.push({ type: "delete", line });
    }
  } else if (n * m > MAX_LCS_CELLS) {
    for (const line of midBefore) {
      ops.push({ type: "delete", line });
    }
    for (const line of midAfter) {
      ops.push({ type: "insert", line });
    }
  } else {
    const stride = m + 1;
    const dp = new Int32Array((n + 1) * stride);

    for (let i = n - 1; i >= 0; i -= 1) {
      const bLine = midBefore[i];
      for (let j = m - 1; j >= 0; j -= 1) {
        if (bLine === midAfter[j]) {
          dp[i * stride + j] = (dp[(i + 1) * stride + (j + 1)] ?? 0) + 1;
        } else {
          const down = dp[(i + 1) * stride + j] ?? 0;
          const right = dp[i * stride + (j + 1)] ?? 0;
          dp[i * stride + j] = Math.max(down, right);
        }
      }
    }

    let i = 0;
    let j = 0;
    while (i < n && j < m) {
      const bLine = midBefore[i];
      const aLine = midAfter[j];
      if (bLine === aLine && bLine !== undefined) {
        ops.push({ type: "equal", line: bLine });
        i += 1;
        j += 1;
      } else {
        const down = dp[(i + 1) * stride + j] ?? 0;
        const right = dp[i * stride + (j + 1)] ?? 0;
        if (down >= right && bLine !== undefined) {
          ops.push({ type: "delete", line: bLine });
          i += 1;
        } else if (aLine !== undefined) {
          ops.push({ type: "insert", line: aLine });
          j += 1;
        }
      }
    }
    while (i < n) {
      const line = midBefore[i];
      if (line !== undefined) {
        ops.push({ type: "delete", line });
      }
      i += 1;
    }
    while (j < m) {
      const line = midAfter[j];
      if (line !== undefined) {
        ops.push({ type: "insert", line });
      }
      j += 1;
    }
  }

  for (let k = beforeLines.length - suffix; k < beforeLines.length; k += 1) {
    const line = beforeLines[k];
    if (line !== undefined) {
      ops.push({ type: "equal", line });
    }
  }

  return ops;
}

function formatUnifiedLineDiff(
  beforeText: string,
  afterText: string,
): {
  readonly diff: string;
  readonly addedLines: number;
  readonly removedLines: number;
} {
  const ops = computeLineOps(splitLines(beforeText), splitLines(afterText));

  let addedLines = 0;
  let removedLines = 0;
  const keep = new Array<boolean>(ops.length).fill(false);

  for (let idx = 0; idx < ops.length; idx += 1) {
    const op = ops[idx];
    if (op !== undefined && op.type !== "equal") {
      if (op.type === "insert") {
        addedLines += 1;
      } else {
        removedLines += 1;
      }
      const start = Math.max(0, idx - DIFF_CONTEXT_LINES);
      const end = Math.min(ops.length - 1, idx + DIFF_CONTEXT_LINES);
      for (let k = start; k <= end; k += 1) {
        keep[k] = true;
      }
    }
  }

  if (addedLines === 0 && removedLines === 0) {
    return { diff: "", addedLines: 0, removedLines: 0 };
  }

  const output: string[] = [];
  let beforeLineNo = 1;
  let afterLineNo = 1;
  let idx = 0;

  while (idx < ops.length) {
    if (!keep[idx]) {
      const skipped = ops[idx];
      if (skipped !== undefined) {
        if (skipped.type !== "insert") {
          beforeLineNo += 1;
        }
        if (skipped.type !== "delete") {
          afterLineNo += 1;
        }
      }
      idx += 1;
      continue;
    }

    const hunkStartBefore = beforeLineNo;
    const hunkStartAfter = afterLineNo;
    let hunkBeforeCount = 0;
    let hunkAfterCount = 0;
    const hunkLines: string[] = [];

    while (idx < ops.length && keep[idx]) {
      const op = ops[idx];
      if (op !== undefined) {
        if (op.type === "equal") {
          hunkLines.push(` ${op.line}`);
          beforeLineNo += 1;
          afterLineNo += 1;
          hunkBeforeCount += 1;
          hunkAfterCount += 1;
        } else if (op.type === "delete") {
          hunkLines.push(`-${op.line}`);
          beforeLineNo += 1;
          hunkBeforeCount += 1;
        } else {
          hunkLines.push(`+${op.line}`);
          afterLineNo += 1;
          hunkAfterCount += 1;
        }
      }
      idx += 1;
    }

    output.push(
      `@@ -${hunkStartBefore},${hunkBeforeCount} +${hunkStartAfter},${hunkAfterCount} @@`,
    );
    output.push(...hunkLines);
  }

  return { diff: output.join("\n"), addedLines, removedLines };
}

function areStringArraysEqual(
  a: readonly string[] | undefined,
  b: readonly string[] | undefined,
): boolean {
  if (a === undefined && b === undefined) {
    return true;
  }
  if (a === undefined || b === undefined || a.length !== b.length) {
    return false;
  }
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) {
      return false;
    }
  }
  return true;
}

function areRequireJsonKeysEqual(
  a: RequireJsonKeysRule | undefined,
  b: RequireJsonKeysRule | undefined,
): boolean {
  if (a === undefined && b === undefined) {
    return true;
  }
  if (a === undefined || b === undefined) {
    return false;
  }
  return a.artifact === b.artifact && areStringArraysEqual(a.keys, b.keys);
}

function areHooksEqual(a: DeclarativeHook, b: DeclarativeHook): boolean {
  if (a.id !== b.id || a.event !== b.event) {
    return false;
  }
  if (a.event === "beforeFinish" && b.event === "beforeFinish") {
    return (
      a.blockReason === b.blockReason &&
      areStringArraysEqual(a.requireToolCalled, b.requireToolCalled) &&
      areStringArraysEqual(a.requireArtifactNames, b.requireArtifactNames) &&
      areRequireJsonKeysEqual(a.requireJsonKeys, b.requireJsonKeys)
    );
  }
  if (a.event === "afterTool" && b.event === "afterTool") {
    return (
      a.toolName === b.toolName &&
      a.matchErrorRegex === b.matchErrorRegex &&
      a.appendHint === b.appendHint
    );
  }
  return false;
}

function serializeSkillForDiff(skill: HarnessSkill): string {
  return `description: ${skill.description}\n\n${skill.body}`;
}

function serializeCustomToolForDiff(tool: HarnessCustomTool): string {
  const lines: string[] = [
    `description: ${tool.description}`,
    `argsSchema: ${tool.argsSchema}`,
    ...(tool.graduated === true ? ["graduated: true"] : []),
    "",
    tool.code,
  ];
  return lines.join("\n");
}

function serializeHookForDiff(hook: DeclarativeHook): string {
  if (hook.event === "beforeFinish") {
    return JSON.stringify(
      {
        id: hook.id,
        event: hook.event,
        ...(hook.requireToolCalled !== undefined
          ? { requireToolCalled: hook.requireToolCalled }
          : {}),
        ...(hook.requireArtifactNames !== undefined
          ? { requireArtifactNames: hook.requireArtifactNames }
          : {}),
        ...(hook.requireJsonKeys !== undefined
          ? {
              requireJsonKeys: {
                artifact: hook.requireJsonKeys.artifact,
                keys: hook.requireJsonKeys.keys,
              },
            }
          : {}),
        blockReason: hook.blockReason,
      },
      null,
      2,
    );
  }

  return JSON.stringify(
    {
      id: hook.id,
      event: hook.event,
      ...(hook.toolName !== undefined ? { toolName: hook.toolName } : {}),
      matchErrorRegex: hook.matchErrorRegex,
      appendHint: hook.appendHint,
    },
    null,
    2,
  );
}

export function diffHarnesses(before: HarnessTree, after: HarnessTree): HarnessDiff {
  const changes: HarnessChange[] = [];

  if (before.system !== after.system) {
    const { diff, addedLines, removedLines } = formatUnifiedLineDiff(before.system, after.system);
    changes.push({
      changeId: "system",
      kind: "modified",
      summary: `Modified system prompt (+${addedLines}/-${removedLines} lines)`,
      detail: diff,
    });
  }

  const allSkillKeys = Array.from(
    new Set([...Object.keys(before.skills), ...Object.keys(after.skills)]),
  ).sort(compareStrings);

  for (const key of allSkillKeys) {
    const prev = getOwnSkill(before.skills, key);
    const next = getOwnSkill(after.skills, key);

    if (prev === undefined && next !== undefined) {
      const { diff, addedLines } = formatUnifiedLineDiff("", serializeSkillForDiff(next));
      changes.push({
        changeId: `skill:${key}`,
        kind: "added",
        summary: `Added skill "${key}" (+${addedLines} lines)`,
        detail: diff,
      });
    } else if (prev !== undefined && next === undefined) {
      const { diff, removedLines } = formatUnifiedLineDiff(serializeSkillForDiff(prev), "");
      changes.push({
        changeId: `skill:${key}`,
        kind: "removed",
        summary: `Removed skill "${key}" (-${removedLines} lines)`,
        detail: diff,
      });
    } else if (
      prev !== undefined &&
      next !== undefined &&
      (prev.description !== next.description || prev.body !== next.body)
    ) {
      const { diff, addedLines, removedLines } = formatUnifiedLineDiff(
        serializeSkillForDiff(prev),
        serializeSkillForDiff(next),
      );
      changes.push({
        changeId: `skill:${key}`,
        kind: "modified",
        summary: `Modified skill "${key}" (+${addedLines}/-${removedLines} lines)`,
        detail: diff,
      });
    }
  }

  const beforeHooksById = new Map<string, DeclarativeHook>();
  for (const hook of before.hooks) {
    beforeHooksById.set(hook.id, hook);
  }
  const afterHooksById = new Map<string, DeclarativeHook>();
  for (const hook of after.hooks) {
    afterHooksById.set(hook.id, hook);
  }

  const allHookIds = Array.from(
    new Set([...beforeHooksById.keys(), ...afterHooksById.keys()]),
  ).sort(compareStrings);

  for (const id of allHookIds) {
    const prev = beforeHooksById.get(id);
    const next = afterHooksById.get(id);

    if (prev === undefined && next !== undefined) {
      const { diff } = formatUnifiedLineDiff("", serializeHookForDiff(next));
      changes.push({
        changeId: `hook:${id}`,
        kind: "added",
        summary: `Added ${next.event} hook "${id}"`,
        detail: diff,
      });
    } else if (prev !== undefined && next === undefined) {
      const { diff } = formatUnifiedLineDiff(serializeHookForDiff(prev), "");
      changes.push({
        changeId: `hook:${id}`,
        kind: "removed",
        summary: `Removed ${prev.event} hook "${id}"`,
        detail: diff,
      });
    } else if (prev !== undefined && next !== undefined && !areHooksEqual(prev, next)) {
      const { diff, addedLines, removedLines } = formatUnifiedLineDiff(
        serializeHookForDiff(prev),
        serializeHookForDiff(next),
      );
      changes.push({
        changeId: `hook:${id}`,
        kind: "modified",
        summary: `Modified ${next.event} hook "${id}" (+${addedLines}/-${removedLines} lines)`,
        detail: diff,
      });
    }
  }

  const beforeCustomTools = before.customTools ?? {};
  const afterCustomTools = after.customTools ?? {};
  const allCustomToolKeys = Array.from(
    new Set([...Object.keys(beforeCustomTools), ...Object.keys(afterCustomTools)]),
  ).sort(compareStrings);

  for (const key of allCustomToolKeys) {
    const prev = getOwnCustomTool(beforeCustomTools, key);
    const next = getOwnCustomTool(afterCustomTools, key);

    if (prev === undefined && next !== undefined) {
      const { diff, addedLines } = formatUnifiedLineDiff("", serializeCustomToolForDiff(next));
      changes.push({
        changeId: `tool:${key}`,
        kind: "added",
        summary: `Added custom tool "${key}" (+${addedLines} lines)`,
        detail: diff,
      });
    } else if (prev !== undefined && next === undefined) {
      const { diff, removedLines } = formatUnifiedLineDiff(serializeCustomToolForDiff(prev), "");
      changes.push({
        changeId: `tool:${key}`,
        kind: "removed",
        summary: `Removed custom tool "${key}" (-${removedLines} lines)`,
        detail: diff,
      });
    } else if (
      prev !== undefined &&
      next !== undefined &&
      (prev.description !== next.description ||
        prev.argsSchema !== next.argsSchema ||
        prev.code !== next.code ||
        Boolean(prev.graduated) !== Boolean(next.graduated))
    ) {
      const { diff, addedLines, removedLines } = formatUnifiedLineDiff(
        serializeCustomToolForDiff(prev),
        serializeCustomToolForDiff(next),
      );
      changes.push({
        changeId: `tool:${key}`,
        kind: "modified",
        summary: `Modified custom tool "${key}" (+${addedLines}/-${removedLines} lines)`,
        detail: diff,
      });
    }
  }

  if (changes.length === 0) {
    return {
      hasChanges: false,
      changes: [],
      editsMd: "No changes.",
    };
  }

  const rawEditsMd = changes
    .map((change) =>
      [
        `## ${change.changeId} (${change.kind})`,
        change.summary,
        "",
        "```diff",
        change.detail,
        "```",
      ].join("\n"),
    )
    .join("\n\n");

  const truncationSuffix = `\n... (truncated to ${HARNESS_LIMITS.MAX_EDITS_MD_CHARS} chars)`;
  const editsMd =
    rawEditsMd.length > HARNESS_LIMITS.MAX_EDITS_MD_CHARS
      ? `${rawEditsMd.slice(0, HARNESS_LIMITS.MAX_EDITS_MD_CHARS - truncationSuffix.length)}${truncationSuffix}`
      : rawEditsMd;

  return {
    hasChanges: true,
    changes,
    editsMd,
  };
}
