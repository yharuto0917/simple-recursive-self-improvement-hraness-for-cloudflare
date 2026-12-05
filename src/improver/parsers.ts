import {
  type CustomToolPatchOp,
  type HarnessPatch,
  type HarnessValidationIssue,
  type HookPatchOp,
  isToolName,
  type RequireJsonKeysRule,
  type SkillPatchOp,
  type ToolName,
  VALID_TOOL_NAMES,
} from "../harness";
import {
  ATTRIBUTION_VERDICTS,
  type AttributionItem,
  type AttributionVerdict,
  COMPOSE_DECISIONS,
  type ComposeDecision,
  type ComposeOutput,
  LIBRARY_ACTIONS,
  LIBRARY_CONFIDENCES,
  type LibraryAction,
  type LibraryConfidence,
  type LibraryEntryInput,
  type ParseOutputResult,
  type ProposeOutput,
  type ReflectOutput,
} from "./types";

const COMPOSE_DECISION_SET: ReadonlySet<string> = new Set<string>(COMPOSE_DECISIONS);
const ATTRIBUTION_VERDICT_SET: ReadonlySet<string> = new Set<string>(ATTRIBUTION_VERDICTS);
const LIBRARY_ACTION_SET: ReadonlySet<string> = new Set<string>(LIBRARY_ACTIONS);
const LIBRARY_CONFIDENCE_SET: ReadonlySet<string> = new Set<string>(LIBRARY_CONFIDENCES);

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return false;
  }
  const proto: unknown = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function getOwn(record: Record<string, unknown>, key: string): unknown {
  return Object.hasOwn(record, key) ? record[key] : undefined;
}

function pushInvalidOp(issues: HarnessValidationIssue[], path: string, message: string): void {
  issues.push({ code: "INVALID_PATCH_OP", path, message });
}

function pushUnknownToolName(
  issues: HarnessValidationIssue[],
  path: string,
  toolName: string,
): void {
  issues.push({
    code: "UNKNOWN_TOOL_NAME",
    path,
    message: `Unknown tool name "${toolName}". Valid tools: ${VALID_TOOL_NAMES.join(", ")}.`,
  });
}

function invalidRootResult<T>(message: string): ParseOutputResult<T> {
  return {
    ok: false,
    issues: [{ code: "INVALID_PATCH_OP", path: "response", message }],
  };
}

function isComposeDecision(value: unknown): value is ComposeDecision {
  return typeof value === "string" && COMPOSE_DECISION_SET.has(value);
}

function isAttributionVerdict(value: unknown): value is AttributionVerdict {
  return typeof value === "string" && ATTRIBUTION_VERDICT_SET.has(value);
}

function isLibraryAction(value: unknown): value is LibraryAction {
  return typeof value === "string" && LIBRARY_ACTION_SET.has(value);
}

function isLibraryConfidence(value: unknown): value is LibraryConfidence {
  return typeof value === "string" && LIBRARY_CONFIDENCE_SET.has(value);
}

function parseSkillPatchOp(
  raw: unknown,
  opPath: string,
  issues: HarnessValidationIssue[],
): SkillPatchOp | null {
  if (!isPlainRecord(raw)) {
    pushInvalidOp(issues, opPath, "Skill patch operation must be a plain JSON object.");
    return null;
  }

  const op = getOwn(raw, "op");
  const name = getOwn(raw, "name");
  const description = getOwn(raw, "description");
  const body = getOwn(raw, "body");

  let valid = true;

  if (op !== "upsert" && op !== "delete") {
    pushInvalidOp(issues, `${opPath}.op`, 'Skill patch op must be "upsert" or "delete".');
    valid = false;
  }

  if (typeof name !== "string" || name.length === 0) {
    pushInvalidOp(
      issues,
      `${opPath}.name`,
      'Skill patch operation requires a non-empty string "name".',
    );
    valid = false;
  }

  if (op === "delete") {
    if (description !== undefined && description !== null && typeof description !== "string") {
      pushInvalidOp(
        issues,
        `${opPath}.description`,
        'Skill delete "description" must be a string, null, or omitted.',
      );
      valid = false;
    }
    if (body !== undefined && body !== null && typeof body !== "string") {
      pushInvalidOp(
        issues,
        `${opPath}.body`,
        'Skill delete "body" must be a string, null, or omitted.',
      );
      valid = false;
    }
    if (!valid || typeof name !== "string") {
      return null;
    }
    return { op: "delete", name };
  }

  if (op === "upsert") {
    if (typeof description !== "string") {
      pushInvalidOp(
        issues,
        `${opPath}.description`,
        'Skill upsert operation requires a string "description".',
      );
      valid = false;
    }
    if (typeof body !== "string") {
      pushInvalidOp(issues, `${opPath}.body`, 'Skill upsert operation requires a string "body".');
      valid = false;
    }
    if (
      !valid ||
      typeof name !== "string" ||
      typeof description !== "string" ||
      typeof body !== "string"
    ) {
      return null;
    }
    return { op: "upsert", name, description, body };
  }

  return null;
}

function parseToolNameArray(
  raw: unknown,
  fieldPath: string,
  issues: HarnessValidationIssue[],
): readonly ToolName[] | null {
  if (!Array.isArray(raw)) {
    pushInvalidOp(issues, fieldPath, `${fieldPath} must be an array of valid tool names.`);
    return null;
  }

  const parsed: ToolName[] = [];
  let valid = true;

  for (let idx = 0; idx < raw.length; idx += 1) {
    const item: unknown = raw[idx];
    if (typeof item !== "string") {
      pushInvalidOp(
        issues,
        `${fieldPath}[${idx}]`,
        `${fieldPath}[${idx}] must be a string tool name.`,
      );
      valid = false;
    } else if (!isToolName(item)) {
      pushUnknownToolName(issues, `${fieldPath}[${idx}]`, item);
      valid = false;
    } else {
      parsed.push(item);
    }
  }

  return valid ? parsed : null;
}

function parseStringArrayField(
  raw: unknown,
  fieldPath: string,
  issues: HarnessValidationIssue[],
): readonly string[] | null {
  if (!Array.isArray(raw)) {
    pushInvalidOp(issues, fieldPath, `${fieldPath} must be an array of strings.`);
    return null;
  }

  const parsed: string[] = [];
  let valid = true;

  for (let idx = 0; idx < raw.length; idx += 1) {
    const item: unknown = raw[idx];
    if (typeof item !== "string") {
      pushInvalidOp(issues, `${fieldPath}[${idx}]`, `${fieldPath}[${idx}] must be a string.`);
      valid = false;
    } else {
      parsed.push(item);
    }
  }

  return valid ? parsed : null;
}

function parseRequireJsonKeysRule(
  raw: unknown,
  fieldPath: string,
  issues: HarnessValidationIssue[],
): RequireJsonKeysRule | null {
  if (!isPlainRecord(raw)) {
    pushInvalidOp(
      issues,
      fieldPath,
      `${fieldPath} must be an object with { artifact: string, keys: string[] }.`,
    );
    return null;
  }

  const artifact = getOwn(raw, "artifact");
  const keysRaw = getOwn(raw, "keys");
  let valid = true;

  if (typeof artifact !== "string") {
    pushInvalidOp(issues, `${fieldPath}.artifact`, `${fieldPath}.artifact must be a string.`);
    valid = false;
  }

  const keys = parseStringArrayField(keysRaw, `${fieldPath}.keys`, issues);
  if (keys === null) {
    valid = false;
  }

  if (!valid || typeof artifact !== "string" || keys === null) {
    return null;
  }

  return { artifact, keys };
}

function parseBeforeFinishHookUpsert(
  raw: Record<string, unknown>,
  opPath: string,
  validId: string | null,
  issues: HarnessValidationIssue[],
): HookPatchOp | null {
  const blockReason = getOwn(raw, "blockReason");
  const rawRequireToolCalled = getOwn(raw, "requireToolCalled");
  const rawRequireArtifactNames = getOwn(raw, "requireArtifactNames");
  const rawRequireJsonKeys = getOwn(raw, "requireJsonKeys");

  let valid = validId !== null;

  if (typeof blockReason !== "string") {
    pushInvalidOp(
      issues,
      `${opPath}.blockReason`,
      'beforeFinish hook upsert requires a string "blockReason".',
    );
    valid = false;
  }

  let requireToolCalled: readonly ToolName[] | undefined;
  if (rawRequireToolCalled !== undefined && rawRequireToolCalled !== null) {
    const parsedTools = parseToolNameArray(
      rawRequireToolCalled,
      `${opPath}.requireToolCalled`,
      issues,
    );
    if (parsedTools === null) {
      valid = false;
    } else {
      requireToolCalled = parsedTools;
    }
  }

  let requireArtifactNames: readonly string[] | undefined;
  if (rawRequireArtifactNames !== undefined && rawRequireArtifactNames !== null) {
    const parsedArtifacts = parseStringArrayField(
      rawRequireArtifactNames,
      `${opPath}.requireArtifactNames`,
      issues,
    );
    if (parsedArtifacts === null) {
      valid = false;
    } else {
      requireArtifactNames = parsedArtifacts;
    }
  }

  let requireJsonKeys: RequireJsonKeysRule | undefined;
  if (rawRequireJsonKeys !== undefined && rawRequireJsonKeys !== null) {
    const parsedRule = parseRequireJsonKeysRule(
      rawRequireJsonKeys,
      `${opPath}.requireJsonKeys`,
      issues,
    );
    if (parsedRule === null) {
      valid = false;
    } else {
      requireJsonKeys = parsedRule;
    }
  }

  if (!valid || validId === null || typeof blockReason !== "string") {
    return null;
  }

  return {
    op: "upsert",
    id: validId,
    event: "beforeFinish",
    ...(requireToolCalled !== undefined ? { requireToolCalled } : {}),
    ...(requireArtifactNames !== undefined ? { requireArtifactNames } : {}),
    ...(requireJsonKeys !== undefined ? { requireJsonKeys } : {}),
    blockReason,
  };
}

function parseAfterToolHookUpsert(
  raw: Record<string, unknown>,
  opPath: string,
  validId: string | null,
  issues: HarnessValidationIssue[],
): HookPatchOp | null {
  const rawToolName = getOwn(raw, "toolName");
  const matchErrorRegex = getOwn(raw, "matchErrorRegex");
  const appendHint = getOwn(raw, "appendHint");

  let valid = validId !== null;
  let toolName: ToolName | undefined;

  if (rawToolName !== undefined && rawToolName !== null) {
    if (typeof rawToolName !== "string") {
      pushInvalidOp(
        issues,
        `${opPath}.toolName`,
        'afterTool hook "toolName" must be a string, null, or omitted.',
      );
      valid = false;
    } else if (!isToolName(rawToolName)) {
      pushUnknownToolName(issues, `${opPath}.toolName`, rawToolName);
      valid = false;
    } else {
      toolName = rawToolName;
    }
  }

  if (typeof matchErrorRegex !== "string") {
    pushInvalidOp(
      issues,
      `${opPath}.matchErrorRegex`,
      'afterTool hook upsert requires a string "matchErrorRegex".',
    );
    valid = false;
  }

  if (typeof appendHint !== "string") {
    pushInvalidOp(
      issues,
      `${opPath}.appendHint`,
      'afterTool hook upsert requires a string "appendHint".',
    );
    valid = false;
  }

  if (
    !valid ||
    validId === null ||
    typeof matchErrorRegex !== "string" ||
    typeof appendHint !== "string"
  ) {
    return null;
  }

  return {
    op: "upsert",
    id: validId,
    event: "afterTool",
    ...(toolName !== undefined ? { toolName } : {}),
    matchErrorRegex,
    appendHint,
  };
}

function parseHookPatchOp(
  raw: unknown,
  opPath: string,
  issues: HarnessValidationIssue[],
): HookPatchOp | null {
  if (!isPlainRecord(raw)) {
    pushInvalidOp(issues, opPath, "Hook patch operation must be a plain JSON object.");
    return null;
  }

  const op = getOwn(raw, "op");
  const id = getOwn(raw, "id");

  let valid = true;

  if (op !== "upsert" && op !== "delete") {
    pushInvalidOp(issues, `${opPath}.op`, 'Hook patch op must be "upsert" or "delete".');
    valid = false;
  }

  if (typeof id !== "string" || id.length === 0) {
    pushInvalidOp(issues, `${opPath}.id`, 'Hook patch operation requires a non-empty string "id".');
    valid = false;
  }

  if (op === "delete") {
    if (!valid || typeof id !== "string") {
      return null;
    }
    return { op: "delete", id };
  }

  if (op === "upsert") {
    const validId = valid && typeof id === "string" ? id : null;
    const event = getOwn(raw, "event");

    if (event === "beforeFinish") {
      return parseBeforeFinishHookUpsert(raw, opPath, validId, issues);
    }

    if (event === "afterTool") {
      return parseAfterToolHookUpsert(raw, opPath, validId, issues);
    }

    pushInvalidOp(
      issues,
      `${opPath}.event`,
      'Hook upsert requires "event" to be "beforeFinish" or "afterTool".',
    );
    return null;
  }

  return null;
}

function parseCustomToolPatchOp(
  raw: unknown,
  opPath: string,
  issues: HarnessValidationIssue[],
): CustomToolPatchOp | null {
  if (!isPlainRecord(raw)) {
    pushInvalidOp(issues, opPath, "Custom tool patch operation must be a plain JSON object.");
    return null;
  }

  const op = getOwn(raw, "op");
  const name = getOwn(raw, "name");
  const description = getOwn(raw, "description");
  const argsSchema = getOwn(raw, "argsSchema");
  const code = getOwn(raw, "code");

  let valid = true;

  if (op !== "upsert" && op !== "delete") {
    pushInvalidOp(issues, `${opPath}.op`, 'Custom tool patch op must be "upsert" or "delete".');
    valid = false;
  }

  if (typeof name !== "string" || name.length === 0) {
    pushInvalidOp(
      issues,
      `${opPath}.name`,
      'Custom tool patch operation requires a non-empty string "name".',
    );
    valid = false;
  }

  if (op === "delete") {
    if (description !== undefined && description !== null && typeof description !== "string") {
      pushInvalidOp(
        issues,
        `${opPath}.description`,
        'Custom tool delete "description" must be a string, null, or omitted.',
      );
      valid = false;
    }
    if (argsSchema !== undefined && argsSchema !== null && typeof argsSchema !== "string") {
      pushInvalidOp(
        issues,
        `${opPath}.argsSchema`,
        'Custom tool delete "argsSchema" must be a string, null, or omitted.',
      );
      valid = false;
    }
    if (code !== undefined && code !== null && typeof code !== "string") {
      pushInvalidOp(
        issues,
        `${opPath}.code`,
        'Custom tool delete "code" must be a string, null, or omitted.',
      );
      valid = false;
    }
    if (!valid || typeof name !== "string") {
      return null;
    }
    return { op: "delete", name };
  }

  if (op === "upsert") {
    if (typeof description !== "string") {
      pushInvalidOp(
        issues,
        `${opPath}.description`,
        'Custom tool upsert operation requires a string "description".',
      );
      valid = false;
    }
    if (typeof argsSchema !== "string") {
      pushInvalidOp(
        issues,
        `${opPath}.argsSchema`,
        'Custom tool upsert operation requires a string "argsSchema".',
      );
      valid = false;
    }
    if (typeof code !== "string") {
      pushInvalidOp(
        issues,
        `${opPath}.code`,
        'Custom tool upsert operation requires a string "code".',
      );
      valid = false;
    }
    if (
      !valid ||
      typeof name !== "string" ||
      typeof description !== "string" ||
      typeof argsSchema !== "string" ||
      typeof code !== "string"
    ) {
      return null;
    }
    return { op: "upsert", name, description, argsSchema, code };
  }

  return null;
}

function parseHarnessPatch(
  raw: unknown,
  basePath: string,
  issues: HarnessValidationIssue[],
): HarnessPatch | null {
  if (!isPlainRecord(raw)) {
    pushInvalidOp(issues, basePath, `${basePath} must be a plain JSON object.`);
    return null;
  }

  const rationale = getOwn(raw, "rationale");
  const system = getOwn(raw, "system");
  const rawSkillOps = getOwn(raw, "skillOps");
  const rawHookOps = getOwn(raw, "hookOps");
  const rawCustomToolOps = getOwn(raw, "customToolOps");

  let valid = true;

  if (typeof rationale !== "string") {
    pushInvalidOp(issues, `${basePath}.rationale`, `${basePath}.rationale must be a string.`);
    valid = false;
  }

  if (system !== undefined && system !== null && typeof system !== "string") {
    pushInvalidOp(
      issues,
      `${basePath}.system`,
      `${basePath}.system must be a string, null, or omitted.`,
    );
    valid = false;
  }

  const skillOps: SkillPatchOp[] = [];
  if (!Array.isArray(rawSkillOps)) {
    pushInvalidOp(issues, `${basePath}.skillOps`, `${basePath}.skillOps must be an array.`);
    valid = false;
  } else {
    for (let idx = 0; idx < rawSkillOps.length; idx += 1) {
      const parsedOp = parseSkillPatchOp(rawSkillOps[idx], `${basePath}.skillOps[${idx}]`, issues);
      if (parsedOp === null) {
        valid = false;
      } else {
        skillOps.push(parsedOp);
      }
    }
  }

  const hookOps: HookPatchOp[] = [];
  if (!Array.isArray(rawHookOps)) {
    pushInvalidOp(issues, `${basePath}.hookOps`, `${basePath}.hookOps must be an array.`);
    valid = false;
  } else {
    for (let idx = 0; idx < rawHookOps.length; idx += 1) {
      const parsedOp = parseHookPatchOp(rawHookOps[idx], `${basePath}.hookOps[${idx}]`, issues);
      if (parsedOp === null) {
        valid = false;
      } else {
        hookOps.push(parsedOp);
      }
    }
  }

  const customToolOps: CustomToolPatchOp[] = [];
  if (rawCustomToolOps !== undefined) {
    if (!Array.isArray(rawCustomToolOps)) {
      pushInvalidOp(
        issues,
        `${basePath}.customToolOps`,
        `${basePath}.customToolOps must be an array when provided.`,
      );
      valid = false;
    } else {
      for (let idx = 0; idx < rawCustomToolOps.length; idx += 1) {
        const parsedOp = parseCustomToolPatchOp(
          rawCustomToolOps[idx],
          `${basePath}.customToolOps[${idx}]`,
          issues,
        );
        if (parsedOp === null) {
          valid = false;
        } else {
          customToolOps.push(parsedOp);
        }
      }
    }
  }

  if (!valid || typeof rationale !== "string") {
    return null;
  }

  return {
    rationale,
    ...(typeof system === "string" || system === null ? { system } : {}),
    skillOps,
    hookOps,
    customToolOps,
  };
}

export function parseProposeOutput(raw: unknown): ParseOutputResult<ProposeOutput> {
  if (!isPlainRecord(raw)) {
    return invalidRootResult("Propose output must be a plain JSON object.");
  }

  const issues: HarnessValidationIssue[] = [];
  const hypothesis = getOwn(raw, "hypothesis");

  if (typeof hypothesis !== "string" || hypothesis.trim().length === 0) {
    pushInvalidOp(issues, "hypothesis", 'Propose output requires a non-empty string "hypothesis".');
  }

  const patch = parseHarnessPatch(getOwn(raw, "patch"), "patch", issues);

  if (issues.length > 0 || typeof hypothesis !== "string" || patch === null) {
    return { ok: false, issues };
  }

  return {
    ok: true,
    value: {
      hypothesis,
      patch,
    },
  };
}

export function parseComposeOutput(raw: unknown): ParseOutputResult<ComposeOutput> {
  if (!isPlainRecord(raw)) {
    return invalidRootResult("Compose output must be a plain JSON object.");
  }

  const issues: HarnessValidationIssue[] = [];
  const decision = getOwn(raw, "decision");
  const reasoning = getOwn(raw, "reasoning");
  const rawPatch = getOwn(raw, "patch");

  if (!isComposeDecision(decision)) {
    pushInvalidOp(
      issues,
      "decision",
      `Compose "decision" must be one of: ${COMPOSE_DECISIONS.join(", ")}.`,
    );
  }

  if (typeof reasoning !== "string" || reasoning.trim().length === 0) {
    pushInvalidOp(issues, "reasoning", 'Compose output requires a non-empty string "reasoning".');
  }

  let parsedPatch: HarnessPatch | null | undefined;
  if (decision === "SYNTHESIZE") {
    if (rawPatch === undefined || rawPatch === null) {
      pushInvalidOp(
        issues,
        "patch",
        'Compose decision "SYNTHESIZE" requires a non-null "patch" object.',
      );
    } else {
      parsedPatch = parseHarnessPatch(rawPatch, "patch", issues);
    }
  } else if (rawPatch === null) {
    parsedPatch = null;
  } else if (rawPatch !== undefined) {
    parsedPatch = parseHarnessPatch(rawPatch, "patch", issues);
  }

  if (
    issues.length > 0 ||
    !isComposeDecision(decision) ||
    typeof reasoning !== "string" ||
    (decision === "SYNTHESIZE" && (parsedPatch === undefined || parsedPatch === null))
  ) {
    return { ok: false, issues };
  }

  return {
    ok: true,
    value: {
      decision,
      reasoning,
      ...(parsedPatch !== undefined ? { patch: parsedPatch } : {}),
    },
  };
}

function parseAttributionItem(
  raw: unknown,
  itemPath: string,
  issues: HarnessValidationIssue[],
): AttributionItem | null {
  if (!isPlainRecord(raw)) {
    pushInvalidOp(issues, itemPath, "Attribution item must be a plain JSON object.");
    return null;
  }

  const changeId = getOwn(raw, "changeId");
  const verdict = getOwn(raw, "verdict");
  const observation = getOwn(raw, "observation");
  let valid = true;

  if (typeof changeId !== "string" || changeId.trim().length === 0) {
    pushInvalidOp(
      issues,
      `${itemPath}.changeId`,
      'Attribution item requires a non-empty string "changeId".',
    );
    valid = false;
  }

  if (!isAttributionVerdict(verdict)) {
    pushInvalidOp(
      issues,
      `${itemPath}.verdict`,
      `Attribution "verdict" must be one of: ${ATTRIBUTION_VERDICTS.join(", ")}.`,
    );
    valid = false;
  }

  if (typeof observation !== "string") {
    pushInvalidOp(
      issues,
      `${itemPath}.observation`,
      'Attribution item requires a string "observation".',
    );
    valid = false;
  }

  if (
    !valid ||
    typeof changeId !== "string" ||
    !isAttributionVerdict(verdict) ||
    typeof observation !== "string"
  ) {
    return null;
  }

  return { changeId, verdict, observation };
}

function parseLibraryEntryInput(
  raw: unknown,
  entryPath: string,
  issues: HarnessValidationIssue[],
): LibraryEntryInput | null {
  if (!isPlainRecord(raw)) {
    pushInvalidOp(issues, entryPath, "libraryEntry must be a plain JSON object or null.");
    return null;
  }

  const cue = getOwn(raw, "cue");
  const lesson = getOwn(raw, "lesson");
  const evidence = getOwn(raw, "evidence");
  const confidence = getOwn(raw, "confidence");
  let valid = true;

  if (typeof cue !== "string") {
    pushInvalidOp(issues, `${entryPath}.cue`, 'libraryEntry requires a string "cue".');
    valid = false;
  }

  if (typeof lesson !== "string") {
    pushInvalidOp(issues, `${entryPath}.lesson`, 'libraryEntry requires a string "lesson".');
    valid = false;
  }

  if (typeof evidence !== "string") {
    pushInvalidOp(issues, `${entryPath}.evidence`, 'libraryEntry requires a string "evidence".');
    valid = false;
  }

  if (!isLibraryConfidence(confidence)) {
    pushInvalidOp(
      issues,
      `${entryPath}.confidence`,
      `libraryEntry "confidence" must be one of: ${LIBRARY_CONFIDENCES.join(", ")}.`,
    );
    valid = false;
  }

  if (
    !valid ||
    typeof cue !== "string" ||
    typeof lesson !== "string" ||
    typeof evidence !== "string" ||
    !isLibraryConfidence(confidence)
  ) {
    return null;
  }

  return { cue, lesson, evidence, confidence };
}

export function parseReflectOutput(raw: unknown): ParseOutputResult<ReflectOutput> {
  if (!isPlainRecord(raw)) {
    return invalidRootResult("Reflect output must be a plain JSON object.");
  }

  const issues: HarnessValidationIssue[] = [];
  const adoptCandidate = getOwn(raw, "adoptCandidate");
  const adoptReasoning = getOwn(raw, "adoptReasoning");
  const rawAttributions = getOwn(raw, "attributions");
  const libraryAction = getOwn(raw, "libraryAction");
  const rawLibraryEntry = getOwn(raw, "libraryEntry");

  if (typeof adoptCandidate !== "boolean") {
    pushInvalidOp(issues, "adoptCandidate", 'Reflect output requires a boolean "adoptCandidate".');
  }

  if (typeof adoptReasoning !== "string") {
    pushInvalidOp(issues, "adoptReasoning", 'Reflect output requires a string "adoptReasoning".');
  }

  const attributions: AttributionItem[] = [];
  if (!Array.isArray(rawAttributions)) {
    pushInvalidOp(issues, "attributions", 'Reflect output requires an array "attributions".');
  } else {
    for (let idx = 0; idx < rawAttributions.length; idx += 1) {
      const parsedItem = parseAttributionItem(rawAttributions[idx], `attributions[${idx}]`, issues);
      if (parsedItem !== null) {
        attributions.push(parsedItem);
      }
    }
  }

  if (!isLibraryAction(libraryAction)) {
    pushInvalidOp(
      issues,
      "libraryAction",
      `Reflect "libraryAction" must be one of: ${LIBRARY_ACTIONS.join(", ")}.`,
    );
  }

  let libraryEntry: LibraryEntryInput | null | undefined;
  if (rawLibraryEntry === null) {
    libraryEntry = null;
  } else if (rawLibraryEntry !== undefined) {
    libraryEntry = parseLibraryEntryInput(rawLibraryEntry, "libraryEntry", issues);
  }

  if (
    issues.length > 0 ||
    typeof adoptCandidate !== "boolean" ||
    typeof adoptReasoning !== "string" ||
    !isLibraryAction(libraryAction)
  ) {
    return { ok: false, issues };
  }

  return {
    ok: true,
    value: {
      adoptCandidate,
      adoptReasoning,
      attributions,
      libraryAction,
      ...(libraryEntry !== undefined ? { libraryEntry } : {}),
    },
  };
}
