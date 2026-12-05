import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import ts from "typescript";
import { describe, expect, it } from "vitest";
import type {
  AfterToolHook,
  BeforeFinishHook,
  CustomToolPatchOp,
  DeclarativeHook,
  HarnessCustomTool,
  HarnessPatch,
  HarnessSkill,
  HarnessTree,
  ToolName,
} from "../src/harness";
import {
  ALLOWED_CUSTOM_TOOL_GLOBALS,
  applyPatchAndValidate,
  computeSha256Hex,
  createInitialHarness,
  diffHarnesses,
  FORBIDDEN_CUSTOM_TOOL_PROPERTIES,
  HARNESS_LIMITS,
  isReservedCustomToolName,
  RESERVED_CUSTOM_TOOL_NAMES,
  RUNTIME_CONFIG_LIMITS,
  VALID_TOOL_NAMES,
  validateCustomToolAst,
  validateHarness,
  validateRuntimeConfigPatch,
  validateSafeRegex,
  validateVirtualFilename,
} from "../src/harness";
import { computeSha256Hex as promptsComputeSha256Hex } from "../src/prompts";
import {
  getStaticCustomTool,
  listStaticCustomToolNames,
  normalizeStaticToolOutput,
  STATIC_CUSTOM_TOOLS,
  type StaticCustomTool,
} from "../src/tools";

function makeBaseTree(overrides?: Partial<HarnessTree>): HarnessTree {
  const seed = createInitialHarness();
  const hasCustomToolsOverride = overrides !== undefined && Object.hasOwn(overrides, "customTools");
  return {
    system: overrides?.system ?? seed.system,
    skills: overrides?.skills ?? seed.skills,
    hooks: overrides?.hooks ?? seed.hooks,
    ...(hasCustomToolsOverride
      ? overrides.customTools !== undefined
        ? { customTools: overrides.customTools }
        : {}
      : { customTools: seed.customTools ?? {} }),
  };
}

describe("1. Initial seed harness (createInitialHarness)", () => {
  it("produces a valid, clean v1 seed with Available Skills/Custom Tools anchors and empty skills/hooks/customTools", () => {
    const seed = createInitialHarness();
    const result = validateHarness(seed);

    expect(result.ok).toBe(true);
    expect(result.issues).toEqual([]);
    expect(seed.skills).toEqual({});
    expect(seed.hooks).toEqual([]);
    expect(seed.customTools).toEqual({});
    expect(seed.system).toContain("## Available Skills\n(none yet)");
    expect(seed.system).toContain("## Available Custom Tools\n(none yet)");
    expect(seed.system).toContain("## Evidence Boundary");
    for (const tool of VALID_TOOL_NAMES) {
      expect(seed.system).toContain(tool);
    }
    expect(seed.system.length).toBeGreaterThan(200);
    expect(seed.system.length).toBeLessThan(1_500);
  });

  it("returns fresh independent instances on repeated calls", () => {
    const a = createInitialHarness();
    const b = createInitialHarness();
    expect(a).not.toBe(b);
    expect(a.skills).not.toBe(b.skills);
    expect(a.hooks).not.toBe(b.hooks);
    expect(a.customTools).not.toBe(b.customTools);
  });
});

describe("2. Quality Guard 1 (system prompt non-empty & length bounds)", () => {
  it("rejects empty and whitespace-only system prompts with SYSTEM_EMPTY", () => {
    for (const system of ["", "   ", "\n\t  \n"]) {
      const res = validateHarness(makeBaseTree({ system }));
      expect(res.ok).toBe(false);
      expect(res.issues.some((i) => i.code === "SYSTEM_EMPTY")).toBe(true);
    }
  });

  it("accepts exact 8,000-character system prompt and rejects 8,001 characters with SYSTEM_TOO_LONG", () => {
    const exactLimit = "a".repeat(HARNESS_LIMITS.MAX_SYSTEM_CHARS);
    const passRes = validateHarness(makeBaseTree({ system: exactLimit }));
    expect(passRes.ok).toBe(true);

    const overLimit = "a".repeat(HARNESS_LIMITS.MAX_SYSTEM_CHARS + 1);
    const failRes = validateHarness(makeBaseTree({ system: overLimit }));
    expect(failRes.ok).toBe(false);
    expect(failRes.issues.some((i) => i.code === "SYSTEM_TOO_LONG")).toBe(true);
  });
});

describe("3. Quality Guard 2 (untriggered skills, token boundaries & limits)", () => {
  const sampleSkill: HarnessSkill = {
    description: "Parse and validate JSON outputs.",
    body: "Always parse JSON strictly and check required fields.",
  };

  it("rejects skills not referenced in system prompt with UNTRIGGERED_SKILL", () => {
    const tree = makeBaseTree({
      system: "Solve the task carefully.\n## Available Skills\n(none yet)",
      skills: { json: sampleSkill },
    });
    const res = validateHarness(tree);
    expect(res.ok).toBe(false);
    expect(res.issues.some((i) => i.code === "UNTRIGGERED_SKILL")).toBe(true);
  });

  it("enforces token boundaries so substring matches like json-schema or my_json do not pass", () => {
    for (const system of [
      "Use json-schema to validate outputs.",
      "Load my_json helper when needed.",
      "Prefer json2 format.",
      "Use ajson formatting.",
      "Return valid JSON.",
    ]) {
      const res = validateHarness(
        makeBaseTree({
          system,
          skills: { json: sampleSkill },
        }),
      );
      expect(res.ok).toBe(false);
      expect(res.issues.some((i) => i.code === "UNTRIGGERED_SKILL")).toBe(true);
    }
  });

  it('accepts standalone token references such as load_skill("json"), `json`, and skill: json', () => {
    for (const system of [
      'Call load_skill("json") before writing JSON.',
      "## Available Skills\n- `json`: Parse JSON carefully.",
      "## Available Skills\nskill: json",
    ]) {
      const res = validateHarness(
        makeBaseTree({
          system,
          skills: { json: sampleSkill },
        }),
      );
      expect(res.ok).toBe(true);
    }
  });

  it("rejects invalid skill keys (uppercase, spaces, traversal, >48 chars) and accepts 48-char key", () => {
    const invalidKeys = ["Json", "my skill", "../x", "-leading", "_leading", `a${"b".repeat(48)}`];
    for (const key of invalidKeys) {
      const res = validateHarness(
        makeBaseTree({
          system: `Use ${key} when needed.`,
          skills: { [key]: sampleSkill },
        }),
      );
      expect(res.ok).toBe(false);
      expect(res.issues.some((i) => i.code === "INVALID_SKILL_KEY")).toBe(true);
    }

    const exactKey = `a${"b".repeat(47)}`;
    expect(exactKey.length).toBe(48);
    const passRes = validateHarness(
      makeBaseTree({
        system: `Load \`${exactKey}\` when applicable.`,
        skills: { [exactKey]: sampleSkill },
      }),
    );
    expect(passRes.ok).toBe(true);
  });

  it("enforces empty and max-length checks on skill description and body", () => {
    const emptyDesc = validateHarness(
      makeBaseTree({
        system: "Use `s1`.",
        skills: { s1: { description: "   ", body: "body text" } },
      }),
    );
    expect(emptyDesc.ok).toBe(false);
    expect(emptyDesc.issues.some((i) => i.code === "SKILL_FIELD_EMPTY")).toBe(true);

    const emptyBody = validateHarness(
      makeBaseTree({
        system: "Use `s1`.",
        skills: { s1: { description: "desc", body: "" } },
      }),
    );
    expect(emptyBody.ok).toBe(false);
    expect(emptyBody.issues.some((i) => i.code === "SKILL_FIELD_EMPTY")).toBe(true);

    const exactBoundary = validateHarness(
      makeBaseTree({
        system: "Use `s1`.",
        skills: {
          s1: {
            description: "d".repeat(HARNESS_LIMITS.MAX_SKILL_DESCRIPTION_CHARS),
            body: "b".repeat(HARNESS_LIMITS.MAX_SKILL_BODY_CHARS),
          },
        },
      }),
    );
    expect(exactBoundary.ok).toBe(true);

    const longDesc = validateHarness(
      makeBaseTree({
        system: "Use `s1`.",
        skills: {
          s1: {
            description: "d".repeat(HARNESS_LIMITS.MAX_SKILL_DESCRIPTION_CHARS + 1),
            body: "ok",
          },
        },
      }),
    );
    expect(longDesc.ok).toBe(false);
    expect(longDesc.issues.some((i) => i.code === "SKILL_FIELD_TOO_LONG")).toBe(true);

    const longBody = validateHarness(
      makeBaseTree({
        system: "Use `s1`.",
        skills: {
          s1: {
            description: "ok",
            body: "b".repeat(HARNESS_LIMITS.MAX_SKILL_BODY_CHARS + 1),
          },
        },
      }),
    );
    expect(longBody.ok).toBe(false);
    expect(longBody.issues.some((i) => i.code === "SKILL_FIELD_TOO_LONG")).toBe(true);
  });

  it("enforces MAX_SKILLS (12 allowed, 13 rejected) and MAX_SKILLS_TOTAL_CHARS (24,000 allowed, 24,001 rejected)", () => {
    const buildSkills = (count: number, bodyLen: number, descLen = 10): HarnessTree => {
      const skills: Record<string, HarnessSkill> = {};
      const names: string[] = [];
      for (let i = 1; i <= count; i += 1) {
        const name = `skill-${i}`;
        names.push(name);
        skills[name] = {
          description: "d".repeat(descLen),
          body: "b".repeat(bodyLen),
        };
      }
      return makeBaseTree({
        system: `Available: ${names.map((n) => `\`${n}\``).join(", ")}`,
        skills,
      });
    };

    expect(validateHarness(buildSkills(12, 100)).ok).toBe(true);

    const tooMany = validateHarness(buildSkills(13, 100));
    expect(tooMany.ok).toBe(false);
    expect(tooMany.issues.some((i) => i.code === "TOO_MANY_SKILLS")).toBe(true);

    // 10 skills * (100 desc + 2,300 body) = 24,000 chars exact
    expect(validateHarness(buildSkills(10, 2_300, 100)).ok).toBe(true);

    // 10 skills * (100 desc + 2,300 body) + 1 extra char on one skill = 24,001 chars
    const overTotalTree = buildSkills(10, 2_300, 100);
    const overTotalRes = validateHarness({
      ...overTotalTree,
      skills: {
        ...overTotalTree.skills,
        "skill-1": {
          description: "d".repeat(101),
          body: "b".repeat(2_300),
        },
      },
    });
    expect(overTotalRes.ok).toBe(false);
    expect(overTotalRes.issues.some((i) => i.code === "SKILLS_TOTAL_TOO_LONG")).toBe(true);
  });
});

describe("4. Hooks & ReDoS validation", () => {
  it("validates beforeFinish hooks (conditions, tool names, artifact names, requireJsonKeys, blockReason)", () => {
    const emptyCondHook: BeforeFinishHook = {
      id: "empty-cond",
      event: "beforeFinish",
      blockReason: "Must satisfy something.",
    };
    const emptyRes = validateHarness(makeBaseTree({ hooks: [emptyCondHook] }));
    expect(emptyRes.ok).toBe(false);
    expect(emptyRes.issues.some((i) => i.code === "INVALID_HOOK_CONDITION")).toBe(true);

    const emptyArraysHook: BeforeFinishHook = {
      id: "empty-arrays",
      event: "beforeFinish",
      requireToolCalled: [],
      requireArtifactNames: [],
      blockReason: "Must satisfy something.",
    };
    const emptyArrRes = validateHarness(makeBaseTree({ hooks: [emptyArraysHook] }));
    expect(emptyArrRes.ok).toBe(false);
    expect(emptyArrRes.issues.some((i) => i.code === "INVALID_HOOK_CONDITION")).toBe(true);

    const unknownToolHook: BeforeFinishHook = {
      id: "bad-tool",
      event: "beforeFinish",
      requireToolCalled: ["nonexistent_tool" as ToolName],
      blockReason: "Need tool.",
    };
    const unknownToolRes = validateHarness(makeBaseTree({ hooks: [unknownToolHook] }));
    expect(unknownToolRes.ok).toBe(false);
    expect(unknownToolRes.issues.some((i) => i.code === "UNKNOWN_TOOL_NAME")).toBe(true);

    const badArtifactHook: BeforeFinishHook = {
      id: "bad-art",
      event: "beforeFinish",
      requireArtifactNames: ["../escape.json"],
      blockReason: "Need artifact.",
    };
    const badArtRes = validateHarness(makeBaseTree({ hooks: [badArtifactHook] }));
    expect(badArtRes.ok).toBe(false);
    expect(badArtRes.issues.some((i) => i.code === "INVALID_ARTIFACT_NAME")).toBe(true);

    const validMultiToolHook: BeforeFinishHook = {
      id: "multi-check",
      event: "beforeFinish",
      requireToolCalled: ["list_inputs", "read_input", "write_artifact"],
      requireArtifactNames: ["reports/summary.json"],
      requireJsonKeys: {
        artifact: "reports/summary.json",
        keys: ["status", "findings"],
      },
      blockReason:
        "Read inputs and write reports/summary.json with required keys before finishing.",
    };
    expect(validateHarness(makeBaseTree({ hooks: [validMultiToolHook] })).ok).toBe(true);

    const badJsonKeysHook: BeforeFinishHook = {
      id: "bad-json-keys",
      event: "beforeFinish",
      requireJsonKeys: {
        artifact: "/abs.json",
        keys: ["   ", "k".repeat(129)],
      },
      blockReason: "Invalid json keys rule.",
    };
    const badJsonRes = validateHarness(makeBaseTree({ hooks: [badJsonKeysHook] }));
    expect(badJsonRes.ok).toBe(false);
    expect(badJsonRes.issues.some((i) => i.code === "INVALID_ARTIFACT_NAME")).toBe(true);
    expect(badJsonRes.issues.some((i) => i.code === "INVALID_HOOK_CONDITION")).toBe(true);

    const longReasonHook: BeforeFinishHook = {
      id: "long-reason",
      event: "beforeFinish",
      requireToolCalled: ["read_input"],
      blockReason: "x".repeat(HARNESS_LIMITS.MAX_HOOK_TEXT_CHARS + 1),
    };
    const longReasonRes = validateHarness(makeBaseTree({ hooks: [longReasonHook] }));
    expect(longReasonRes.ok).toBe(false);
    expect(longReasonRes.issues.some((i) => i.code === "HOOK_TEXT_TOO_LONG")).toBe(true);

    const emptyReasonHook: BeforeFinishHook = {
      id: "empty-reason",
      event: "beforeFinish",
      requireToolCalled: ["read_input"],
      blockReason: "   ",
    };
    const emptyReasonRes = validateHarness(makeBaseTree({ hooks: [emptyReasonHook] }));
    expect(emptyReasonRes.ok).toBe(false);
    expect(emptyReasonRes.issues.some((i) => i.code === "INVALID_HOOK_CONDITION")).toBe(true);

    const tooManyItemsHook: BeforeFinishHook = {
      id: "too-many-items",
      event: "beforeFinish",
      requireToolCalled: Array.from({ length: 11 }, () => "read_input" as const),
      requireArtifactNames: Array.from({ length: 11 }, (_, idx) => `out-${idx}.txt`),
      requireJsonKeys: {
        artifact: "out.json",
        keys: Array.from({ length: 11 }, (_, idx) => `key_${idx}`),
      },
      blockReason: "Exceeds array limits.",
    };
    const tooManyItemsRes = validateHarness(makeBaseTree({ hooks: [tooManyItemsHook] }));
    expect(tooManyItemsRes.ok).toBe(false);
    expect(
      tooManyItemsRes.issues.filter((i) => i.code === "INVALID_HOOK_CONDITION").length,
    ).toBeGreaterThanOrEqual(3);
  });

  it("validates afterTool hooks (omitted toolName, unknown toolName, appendHint bounds, regex syntax & ReDoS)", () => {
    const allToolsHook: AfterToolHook = {
      id: "hint-missing",
      event: "afterTool",
      matchErrorRegex: "not found|missing",
      appendHint: "Call list_inputs to inspect available filenames.",
    };
    expect(validateHarness(makeBaseTree({ hooks: [allToolsHook] })).ok).toBe(true);

    const badToolHook: AfterToolHook = {
      id: "hint-bad-tool",
      event: "afterTool",
      toolName: "shell_exec" as ToolName,
      matchErrorRegex: "error",
      appendHint: "Retry.",
    };
    const badToolRes = validateHarness(makeBaseTree({ hooks: [badToolHook] }));
    expect(badToolRes.ok).toBe(false);
    expect(badToolRes.issues.some((i) => i.code === "UNKNOWN_TOOL_NAME")).toBe(true);

    const syntaxErrHook: AfterToolHook = {
      id: "syntax-err",
      event: "afterTool",
      matchErrorRegex: "[unclosed",
      appendHint: "Retry.",
    };
    const syntaxRes = validateHarness(makeBaseTree({ hooks: [syntaxErrHook] }));
    expect(syntaxRes.ok).toBe(false);
    expect(syntaxRes.issues.some((i) => i.code === "INVALID_REGEX")).toBe(true);

    const emptyHintHook: AfterToolHook = {
      id: "empty-hint",
      event: "afterTool",
      matchErrorRegex: "error",
      appendHint: " ",
    };
    const emptyHintRes = validateHarness(makeBaseTree({ hooks: [emptyHintHook] }));
    expect(emptyHintRes.ok).toBe(false);
    expect(emptyHintRes.issues.some((i) => i.code === "INVALID_HOOK_CONDITION")).toBe(true);

    const longHintHook: AfterToolHook = {
      id: "long-hint",
      event: "afterTool",
      matchErrorRegex: "error",
      appendHint: "h".repeat(HARNESS_LIMITS.MAX_HOOK_TEXT_CHARS + 1),
    };
    const longHintRes = validateHarness(makeBaseTree({ hooks: [longHintHook] }));
    expect(longHintRes.ok).toBe(false);
    expect(longHintRes.issues.some((i) => i.code === "HOOK_TEXT_TOO_LONG")).toBe(true);
  });

  it("rejects ReDoS / unsafe patterns with UNSAFE_REGEX and invalid syntax with INVALID_REGEX", () => {
    const unsafePatterns = [
      "(a+)+$",
      "(a|aa)+",
      "([a-z]+)*",
      "((a+))+",
      "(?:foo|bar)+",
      "(a+){2,5}",
      "(?=x)",
      "(?!x)",
      "(?<=x)",
      "(?<!x)",
      "(a)\\1",
      "(?<g>a)\\k<g>",
      "a++",
      "a*+",
      "a+*",
      "a**",
      "a+??",
      "a{1,25}",
      "a{21}",
      "a{21,}",
      "a".repeat(HARNESS_LIMITS.MAX_HOOK_REGEX_CHARS + 1),
    ];

    for (const pattern of unsafePatterns) {
      const res = validateSafeRegex(pattern);
      expect(res.ok, `Expected pattern ${pattern} to fail`).toBe(false);
      if (!res.ok) {
        expect(res.code, `Expected UNSAFE_REGEX for ${pattern}`).toBe("UNSAFE_REGEX");
      }
    }

    for (const invalidPattern of ["", "[unclosed", "(abc", "a{5,2}"]) {
      const res = validateSafeRegex(invalidPattern);
      expect(res.ok, `Expected invalid pattern ${invalidPattern} to fail`).toBe(false);
      if (!res.ok) {
        expect(res.code, `Expected INVALID_REGEX for ${invalidPattern}`).toBe("INVALID_REGEX");
      }
    }

    const safePatterns = [
      "not found|missing",
      "a".repeat(HARNESS_LIMITS.MAX_HOOK_REGEX_CHARS),
      "error-[a-z0-9]{1,20}",
      "[a++(a+)+(?=x)]+",
      "\\(a\\+\\)\\+\\\\1",
      "invalid.*?json",
      "(?:error|warn): [a-z]+",
      "(foo|bar)?",
      "(?<kind>timeout|eof)",
    ];

    for (const pattern of safePatterns) {
      const res = validateSafeRegex(pattern);
      expect(res.ok, `Expected safe pattern ${pattern} to pass`).toBe(true);
    }
  });

  it("rejects duplicate hook IDs, invalid hook IDs, and >12 hooks", () => {
    const dupHooks: DeclarativeHook[] = [
      {
        id: "dup-id",
        event: "afterTool",
        matchErrorRegex: "not found",
        appendHint: "Hint 1.",
      },
      {
        id: "dup-id",
        event: "afterTool",
        matchErrorRegex: "missing",
        appendHint: "Hint 2.",
      },
    ];
    const dupRes = validateHarness(makeBaseTree({ hooks: dupHooks }));
    expect(dupRes.ok).toBe(false);
    expect(dupRes.issues.some((i) => i.code === "DUPLICATE_HOOK_ID")).toBe(true);

    const badIdHook: AfterToolHook = {
      id: "Bad_ID!",
      event: "afterTool",
      matchErrorRegex: "error",
      appendHint: "Hint.",
    };
    const badIdRes = validateHarness(makeBaseTree({ hooks: [badIdHook] }));
    expect(badIdRes.ok).toBe(false);
    expect(badIdRes.issues.some((i) => i.code === "INVALID_HOOK_ID")).toBe(true);

    const makeHooks = (count: number): DeclarativeHook[] =>
      Array.from({ length: count }, (_, idx) => ({
        id: `hook-${idx + 1}`,
        event: "afterTool" as const,
        matchErrorRegex: `err-${idx + 1}`,
        appendHint: `Hint ${idx + 1}.`,
      }));

    expect(validateHarness(makeBaseTree({ hooks: makeHooks(12) })).ok).toBe(true);

    const tooManyRes = validateHarness(makeBaseTree({ hooks: makeHooks(13) }));
    expect(tooManyRes.ok).toBe(false);
    expect(tooManyRes.issues.some((i) => i.code === "TOO_MANY_HOOKS")).toBe(true);
  });
});

describe("5. applyPatchAndValidate & diffHarnesses", () => {
  it("applies patches immutably, preserves system on null/omitted, handles delete no-op, and normalizes toolName: null", () => {
    const base = createInitialHarness();
    const baseSnapshot = structuredClone(base);

    const patch1: HarnessPatch = {
      rationale: "Add json skill and error hint hook.",
      system: `${base.system}\n- \`json\`: Strict JSON output formatting`,
      skillOps: [
        {
          op: "upsert",
          name: "json",
          description: "Strict JSON output rules.",
          body: "Always validate keys before calling write_artifact.",
        },
        {
          op: "delete",
          name: "non-existent-skill",
        },
      ],
      hookOps: [
        {
          op: "upsert",
          id: "hint-json",
          event: "afterTool",
          toolName: null,
          matchErrorRegex: "invalid json|syntax",
          appendHint: "Fix JSON syntax and retry write_artifact.",
        },
        {
          op: "delete",
          id: "non-existent-hook",
        },
      ],
    };

    const applied1 = applyPatchAndValidate(base, patch1);
    expect(base).toEqual(baseSnapshot);
    expect(applied1.ok).toBe(true);
    if (!applied1.ok) {
      return;
    }

    expect(applied1.harness.skills.json?.description).toBe("Strict JSON output rules.");
    expect(applied1.harness.hooks).toHaveLength(1);
    const addedHook = applied1.harness.hooks[0];
    expect(addedHook?.event).toBe("afterTool");
    if (addedHook?.event === "afterTool") {
      expect(addedHook.toolName).toBeUndefined();
      expect("toolName" in addedHook).toBe(false);
    }

    // Second patch keeps system when null, updates hook in place, and deletes skill
    const applied2 = applyPatchAndValidate(applied1.harness, {
      rationale: "Update hook and remove skill.",
      system: null,
      skillOps: [{ op: "delete", name: "json" }],
      hookOps: [
        {
          op: "upsert",
          id: "hint-json",
          event: "afterTool",
          toolName: "write_artifact",
          matchErrorRegex: "invalid json",
          appendHint: "Check JSON escaping.",
        },
      ],
    });
    expect(applied2.ok).toBe(true);
    if (!applied2.ok) {
      return;
    }

    expect(applied2.harness.system).toBe(applied1.harness.system);
    expect(applied2.harness.skills).toEqual({});
    expect(applied2.harness.hooks).toHaveLength(1);
    const updatedHook = applied2.harness.hooks[0];
    if (updatedHook?.event === "afterTool") {
      expect(updatedHook.toolName).toBe("write_artifact");
    }
  });

  it("returns structured INVALID_PATCH_OP and validation errors without mutating base", () => {
    const base = createInitialHarness();
    const baseSnapshot = structuredClone(base);

    const malformedRes = applyPatchAndValidate(base, {
      rationale: "Malformed patch",
      skillOps: [{ op: "upsert", name: "broken-skill" }],
      hookOps: [
        { op: "upsert", id: "broken-before", event: "beforeFinish" },
        { op: "upsert", id: "broken-after", event: "afterTool" },
      ],
    });

    expect(base).toEqual(baseSnapshot);
    expect(malformedRes.ok).toBe(false);
    if (!malformedRes.ok) {
      const codes = malformedRes.issues.map((i) => i.code);
      expect(codes).toContain("INVALID_PATCH_OP");
      expect(malformedRes.issues.some((i) => i.path === "skillOps[0].description")).toBe(true);
      expect(malformedRes.issues.some((i) => i.path === "skillOps[0].body")).toBe(true);
      expect(malformedRes.issues.some((i) => i.path === "hookOps[0].blockReason")).toBe(true);
      expect(malformedRes.issues.some((i) => i.path === "hookOps[1].matchErrorRegex")).toBe(true);
      expect(malformedRes.issues.some((i) => i.path === "hookOps[1].appendHint")).toBe(true);
    }

    const untriggeredRes = applyPatchAndValidate(base, {
      rationale: "Add skill without referencing it in system",
      skillOps: [
        {
          op: "upsert",
          name: "orphan-skill",
          description: "Never referenced.",
          body: "Should fail guard 2.",
        },
      ],
      hookOps: [],
    });
    expect(base).toEqual(baseSnapshot);
    expect(untriggeredRes.ok).toBe(false);
    if (!untriggeredRes.ok) {
      expect(untriggeredRes.issues.some((i) => i.code === "UNTRIGGERED_SKILL")).toBe(true);
    }
  });

  it("deep-clones patch arrays so mutating input patch does not affect returned harness", () => {
    const base = createInitialHarness();
    const requiredTools: ToolName[] = ["list_inputs", "read_input"];
    const requiredKeys: string[] = ["summary"];

    const res = applyPatchAndValidate(base, {
      rationale: "Add beforeFinish hook",
      skillOps: [],
      hookOps: [
        {
          op: "upsert",
          id: "check-output",
          event: "beforeFinish",
          requireToolCalled: requiredTools,
          requireJsonKeys: { artifact: "out.json", keys: requiredKeys },
          blockReason: "Must produce out.json.",
        },
      ],
    });
    expect(res.ok).toBe(true);
    if (!res.ok) {
      return;
    }

    requiredTools.push("write_artifact");
    requiredKeys.push("extra");

    const hook = res.harness.hooks[0];
    expect(hook?.event).toBe("beforeFinish");
    if (hook?.event === "beforeFinish") {
      expect(hook.requireToolCalled).toEqual(["list_inputs", "read_input"]);
      expect(hook.requireJsonKeys?.keys).toEqual(["summary"]);
    }
  });

  it("returns No changes when harnesses are equal and generates deterministic diffs across system, skills, and hooks", () => {
    const seed = createInitialHarness();
    const sameDiff = diffHarnesses(seed, structuredClone(seed));
    expect(sameDiff).toEqual({
      hasChanges: false,
      changes: [],
      editsMd: "No changes.",
    });

    const before: HarnessTree = {
      system: "line1\nline2\nline3\nold line\nline5\nline6\nline7\n`beta` `gamma`",
      skills: {
        gamma: { description: "Gamma desc", body: "Gamma body" },
        beta: { description: "Beta old", body: "Beta body v1" },
      },
      hooks: [
        {
          id: "h-remove",
          event: "afterTool",
          matchErrorRegex: "timeout",
          appendHint: "Retry on timeout.",
        },
        {
          id: "h-mod",
          event: "afterTool",
          matchErrorRegex: "old",
          appendHint: "Old hint.",
        },
      ],
    };

    const after: HarnessTree = {
      system: "line1\nline2\nline3\nnew line\nline5\nline6\nline7\n`alpha` `beta`",
      skills: {
        beta: { description: "Beta new", body: "Beta body v2" },
        alpha: { description: "Alpha desc", body: "Alpha body" },
      },
      hooks: [
        {
          id: "h-mod",
          event: "afterTool",
          matchErrorRegex: "new",
          appendHint: "New hint.",
        },
        {
          id: "h-add",
          event: "beforeFinish",
          requireToolCalled: ["read_input"],
          blockReason: "Must call read_input.",
        },
      ],
    };

    const diff = diffHarnesses(before, after);
    expect(diff.hasChanges).toBe(true);
    expect(diff.changes.map((c) => `${c.changeId}:${c.kind}`)).toEqual([
      "system:modified",
      "skill:alpha:added",
      "skill:beta:modified",
      "skill:gamma:removed",
      "hook:h-add:added",
      "hook:h-mod:modified",
      "hook:h-remove:removed",
    ]);

    const systemChange = diff.changes[0];
    expect(systemChange?.detail).toContain("-old line");
    expect(systemChange?.detail).toContain("+new line");
    expect(systemChange?.detail).toContain(" line2");
    expect(systemChange?.detail).toContain(" line3");
    expect(systemChange?.detail).toContain(" line5");
    expect(systemChange?.detail).toContain(" line6");
    expect(systemChange?.detail).not.toContain(" line1");

    expect(diff.editsMd).toContain("## system (modified)");
    expect(diff.editsMd).toContain("## skill:alpha (added)");
    expect(diff.editsMd).toContain("## hook:h-add (added)");
  });

  it("truncates editsMd explicitly when exceeding 8,000 characters", () => {
    const before = createInitialHarness();
    const longLines = Array.from(
      { length: 180 },
      (_, idx) => `new-rule-line-${idx}: ${"x".repeat(40)}`,
    ).join("\n");
    const after: HarnessTree = {
      system: longLines,
      skills: {
        "skill-a": {
          description: "Large skill A",
          body: Array.from({ length: 80 }, (_, idx) => `step-${idx}: ${"y".repeat(40)}`).join("\n"),
        },
      },
      hooks: [],
    };

    const diff = diffHarnesses(before, after);
    expect(diff.hasChanges).toBe(true);
    expect(diff.editsMd.length).toBeLessThanOrEqual(HARNESS_LIMITS.MAX_EDITS_MD_CHARS);
    expect(diff.editsMd).toContain("truncated");
  });

  it('rejects "__proto__" skill upsert with INVALID_SKILL_KEY without prototype pollution', () => {
    const base = createInitialHarness();
    const res = applyPatchAndValidate(base, {
      rationale: "Attempt prototype pollution via __proto__ skill key",
      skillOps: [
        {
          op: "upsert",
          name: "__proto__",
          description: "polluted",
          body: "malicious body",
        },
      ],
      hookOps: [],
    });

    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.issues.some((i) => i.code === "INVALID_SKILL_KEY")).toBe(true);
    }
    expect(Object.hasOwn(Object.prototype, "description")).toBe(false);
    expect(Object.getPrototypeOf(base.skills)).toBe(Object.prototype);
    expect(Object.keys(base.skills)).toEqual([]);
  });

  it('handles Object.prototype-colliding skill key "constructor" cleanly in diffHarnesses (added/removed)', () => {
    const withoutSkill = makeBaseTree({
      system: "Use `constructor` skill when initializing domain objects.",
      skills: {},
    });
    const withSkill = makeBaseTree({
      system: "Use `constructor` skill when initializing domain objects.",
      skills: {
        constructor: {
          description: "Initialize domain structures.",
          body: "Always validate fields before constructing output.",
        },
      },
    });

    const addedDiff = diffHarnesses(withoutSkill, withSkill);
    expect(addedDiff.hasChanges).toBe(true);
    expect(addedDiff.changes).toHaveLength(1);
    expect(addedDiff.changes[0]?.changeId).toBe("skill:constructor");
    expect(addedDiff.changes[0]?.kind).toBe("added");
    expect(addedDiff.changes[0]?.detail).toContain("+description: Initialize domain structures.");
    expect(addedDiff.changes[0]?.detail).not.toContain("-description: undefined");

    const removedDiff = diffHarnesses(withSkill, withoutSkill);
    expect(removedDiff.hasChanges).toBe(true);
    expect(removedDiff.changes).toHaveLength(1);
    expect(removedDiff.changes[0]?.changeId).toBe("skill:constructor");
    expect(removedDiff.changes[0]?.kind).toBe("removed");
    expect(removedDiff.changes[0]?.detail).toContain("-description: Initialize domain structures.");
    expect(removedDiff.changes[0]?.detail).not.toContain("+description: undefined");
  });
});

describe("6. Virtual filename validation (validateVirtualFilename)", () => {
  it("accepts valid relative filenames and exact 128-char boundary", () => {
    const validNames = [
      "report.json",
      "dir/sub_dir/file-1.2.txt",
      ".hidden",
      "a/.env.local",
      "v1..v2.json",
      "a".repeat(HARNESS_LIMITS.MAX_FILENAME_CHARS),
    ];
    for (const name of validNames) {
      expect(validateVirtualFilename(name).ok, `Expected "${name}" to be valid`).toBe(true);
    }
  });

  it("rejects empty, absolute, backslash, dot segments, control chars, spaces, and >128 chars", () => {
    const invalidNames = [
      "",
      "/leading.txt",
      "a\\b.txt",
      "..",
      ".",
      "../escape.txt",
      "./local.txt",
      "a/../b.txt",
      "a/./b.txt",
      "a//b.txt",
      "a/b/",
      "bad\u0000name.txt",
      "bad\nname.txt",
      "bad\u007fname.txt",
      "has space.txt",
      "a".repeat(HARNESS_LIMITS.MAX_FILENAME_CHARS + 1),
    ];
    for (const name of invalidNames) {
      const res = validateVirtualFilename(name);
      expect(res.ok, `Expected "${name}" to be rejected`).toBe(false);
    }
  });
});

describe("7. Runtime config patch validation (validateRuntimeConfigPatch)", () => {
  it("accepts valid solverModel, improverModel, and maxToolTurns boundary values (1, 12, 30)", () => {
    for (const turns of [
      RUNTIME_CONFIG_LIMITS.MIN_TOOL_TURNS,
      RUNTIME_CONFIG_LIMITS.DEFAULT_MAX_TOOL_TURNS,
      RUNTIME_CONFIG_LIMITS.MAX_TOOL_TURNS,
    ]) {
      const res = validateRuntimeConfigPatch(
        {
          solverModel: "gemini-4-neon",
          improverModel: "gemini-3.5-flash-lite",
          maxToolTurns: turns,
        },
        { allowNull: false, requireNonEmpty: true },
      );
      expect(res).toEqual({
        ok: true,
        patch: {
          solverModel: "gemini-4-neon",
          improverModel: "gemini-3.5-flash-lite",
          maxToolTurns: turns,
        },
      });
    }

    const maxLenModel = "a".repeat(128);
    const maxLenRes = validateRuntimeConfigPatch(
      { solverModel: maxLenModel },
      { allowNull: false, requireNonEmpty: true },
    );
    expect(maxLenRes.ok).toBe(true);
  });

  it("respects allowNull option for resetting overrides vs rejecting null", () => {
    const resetPatch = {
      solverModel: null,
      improverModel: null,
      maxToolTurns: null,
    };

    const allowed = validateRuntimeConfigPatch(resetPatch, {
      allowNull: true,
      requireNonEmpty: true,
    });
    expect(allowed).toEqual({ ok: true, patch: resetPatch });

    for (const field of ["solverModel", "improverModel", "maxToolTurns"] as const) {
      const rejected = validateRuntimeConfigPatch(
        { [field]: null },
        { allowNull: false, requireNonEmpty: false },
      );
      expect(rejected.ok).toBe(false);
    }
  });

  it("respects requireNonEmpty option for empty object {}", () => {
    const rejected = validateRuntimeConfigPatch({}, { allowNull: true, requireNonEmpty: true });
    expect(rejected.ok).toBe(false);

    const accepted = validateRuntimeConfigPatch({}, { allowNull: false, requireNonEmpty: false });
    expect(accepted).toEqual({ ok: true, patch: {} });
  });

  it("rejects non-plain objects, unknown keys, invalid model names, and invalid maxToolTurns", () => {
    for (const nonPlain of [null, undefined, [], "str", 42, new Date()]) {
      expect(
        validateRuntimeConfigPatch(nonPlain, { allowNull: true, requireNonEmpty: false }).ok,
      ).toBe(false);
    }

    const unknownKey = validateRuntimeConfigPatch(
      { model: "gemini-4-hydrogen" },
      { allowNull: true, requireNonEmpty: false },
    );
    expect(unknownKey.ok).toBe(false);

    const protoKey = validateRuntimeConfigPatch(
      JSON.parse('{"__proto__": {"polluted": true}}') as unknown,
      { allowNull: true, requireNonEmpty: false },
    );
    expect(protoKey.ok).toBe(false);

    const constructorKey = validateRuntimeConfigPatch(
      { constructor: "gemini-4-hydrogen" },
      { allowNull: true, requireNonEmpty: false },
    );
    expect(constructorKey.ok).toBe(false);

    const badModels: readonly unknown[] = [
      "",
      " gemini-4-hydrogen",
      "gemini-4-hydrogen ",
      "Gemini-4-Hydrogen",
      "gemini/4",
      "-gemini-4",
      ".gemini-4",
      "a".repeat(129),
      123,
    ];
    for (const badModel of badModels) {
      expect(
        validateRuntimeConfigPatch(
          { solverModel: badModel },
          { allowNull: true, requireNonEmpty: true },
        ).ok,
        `Expected model ${String(badModel)} to be rejected`,
      ).toBe(false);
      expect(
        validateRuntimeConfigPatch(
          { improverModel: badModel },
          { allowNull: true, requireNonEmpty: true },
        ).ok,
        `Expected improverModel ${String(badModel)} to be rejected`,
      ).toBe(false);
    }

    const badTurns: readonly unknown[] = [
      0,
      -1,
      31,
      1.5,
      "12",
      Number.NaN,
      Number.POSITIVE_INFINITY,
      true,
    ];
    for (const badTurn of badTurns) {
      expect(
        validateRuntimeConfigPatch(
          { maxToolTurns: badTurn },
          { allowNull: true, requireNonEmpty: true },
        ).ok,
        `Expected maxToolTurns ${String(badTurn)} to be rejected`,
      ).toBe(false);
    }
  });
});

describe("8. Layer 4 customTools validation (limits, triggers, static safety & backward compatibility)", () => {
  const validSyncCode = "export function run(args, ctx) { return { total: Number(args.x ?? 0) }; }";
  const validAsyncCode =
    "export async function run(args, ctx) { return Object.keys(ctx.inputs).length; }";
  const sampleTool: HarnessCustomTool = {
    description: "Compute deterministic numeric totals.",
    argsSchema: '{"x": "number"}',
    code: validSyncCode,
  };

  it("supports backward-compatible HarnessTree without customTools and accepts run_custom_tool in hooks", () => {
    const legacyTree: HarnessTree = {
      system: "Solve the task cleanly.",
      skills: {},
      hooks: [
        {
          id: "require-custom-tool",
          event: "beforeFinish",
          requireToolCalled: ["run_custom_tool"],
          blockReason: "Must call run_custom_tool first.",
        },
        {
          id: "hint-custom-tool",
          event: "afterTool",
          toolName: "run_custom_tool",
          matchErrorRegex: "not found",
          appendHint: "Check Available Custom Tools for exact tool names.",
        },
      ],
    };

    expect(legacyTree.customTools).toBeUndefined();
    const res = validateHarness(legacyTree);
    expect(res.ok).toBe(true);
    expect(res.issues).toEqual([]);

    const normalizedTree: HarnessTree = {
      ...legacyTree,
      customTools: {},
    };
    const diff = diffHarnesses(legacyTree, normalizedTree);
    expect(diff.hasChanges).toBe(false);
    expect(diff.changes).toEqual([]);
  });

  it("accepts sync and async pure ESM JS tools using safe built-ins and non-colliding identifiers", () => {
    const pureJsCode = [
      "function prefetch(items) { return items.map((n) => Math.round(n * 100) / 100); }",
      "function myFunction(value) { return JSON.parse(JSON.stringify(value)); }",
      "export async function run(args, ctx) {",
      "  const data = prefetch(Array.isArray(args.values) ? args.values : []);",
      "  const map = new Map([[ 'count', data.length ]]);",
      "  return myFunction({ count: map.get('count'), files: Object.keys(ctx.inputs) });",
      "}",
    ].join("\n");

    const tree = makeBaseTree({
      system:
        "Use `calc_sum` for sums and `parse_metrics` for metrics.\n## Available Custom Tools\n- `calc_sum`\n- `parse_metrics`",
      customTools: {
        calc_sum: sampleTool,
        parse_metrics: {
          description: "Parse and normalize numeric metrics.",
          argsSchema: '{"values": "number[]"}',
          code: pureJsCode,
        },
      },
    });
    expect(validateHarness(tree).ok).toBe(true);

    const asyncTree = makeBaseTree({
      system: 'Call run_custom_tool("count_inputs") to inspect input count.',
      customTools: {
        count_inputs: {
          description: "Count input files.",
          argsSchema: "{}",
          code: validAsyncCode,
        },
      },
    });
    expect(validateHarness(asyncTree).ok).toBe(true);
  });

  it("enforces UNTRIGGERED_CUSTOM_TOOL with token boundaries and exempts graduated: true tools", () => {
    const missingRes = validateHarness(
      makeBaseTree({
        system: "Solve the task carefully.\n## Available Custom Tools\n(none yet)",
        customTools: { calc: sampleTool },
      }),
    );
    expect(missingRes.ok).toBe(false);
    expect(missingRes.issues.some((i) => i.code === "UNTRIGGERED_CUSTOM_TOOL")).toBe(true);

    for (const system of [
      "Use calc-tax to compute totals.",
      "Call my_calc when needed.",
      "Prefer calc2 for sums.",
      "Use acalc helper.",
      "Run CALC on numbers.",
    ]) {
      const res = validateHarness(
        makeBaseTree({
          system,
          customTools: { calc: sampleTool },
        }),
      );
      expect(res.ok).toBe(false);
      expect(res.issues.some((i) => i.code === "UNTRIGGERED_CUSTOM_TOOL")).toBe(true);
    }

    for (const system of [
      'Call run_custom_tool("calc", "{}") before writing output.',
      "## Available Custom Tools\n- `calc`: Compute totals.",
      "## Available Custom Tools\ntool: calc",
    ]) {
      expect(
        validateHarness(
          makeBaseTree({
            system,
            customTools: { calc: sampleTool },
          }),
        ).ok,
      ).toBe(true);
    }

    // Graduated tools are exempt from UNTRIGGERED_CUSTOM_TOOL
    const graduatedRes = validateHarness(
      makeBaseTree({
        system: "Solve the task cleanly without mentioning archived tools.",
        customTools: {
          calc: {
            ...sampleTool,
            graduated: true,
          },
        },
      }),
    );
    expect(graduatedRes.ok).toBe(true);
  });

  it("rejects invalid custom tool keys and all reserved built-in / module names while accepting 48-char keys", () => {
    const invalidKeys = ["Calc", "my tool", "../x", "-leading", "_leading", `a${"b".repeat(48)}`];
    for (const key of invalidKeys) {
      const res = validateHarness(
        makeBaseTree({
          system: `Use ${key} when needed.`,
          customTools: { [key]: sampleTool },
        }),
      );
      expect(res.ok).toBe(false);
      expect(res.issues.some((i) => i.code === "INVALID_CUSTOM_TOOL_KEY")).toBe(true);
    }

    expect(RESERVED_CUSTOM_TOOL_NAMES).toEqual([
      "list_inputs",
      "read_input",
      "load_skill",
      "write_artifact",
      "submit_deliverable",
      "run_custom_tool",
      "index",
      "registry",
      "types",
    ]);

    for (const reserved of RESERVED_CUSTOM_TOOL_NAMES) {
      expect(isReservedCustomToolName(reserved)).toBe(true);
      const res = validateHarness(
        makeBaseTree({
          system: `Use \`${reserved}\` when needed.`,
          customTools: { [reserved]: sampleTool },
        }),
      );
      expect(res.ok).toBe(false);
      expect(res.issues.some((i) => i.code === "INVALID_CUSTOM_TOOL_KEY")).toBe(true);
    }
    expect(isReservedCustomToolName("calc_tax")).toBe(false);

    const exact48Key = `a${"b".repeat(47)}`;
    expect(exact48Key.length).toBe(48);
    expect(
      validateHarness(
        makeBaseTree({
          system: `Use \`${exact48Key}\` when applicable.`,
          customTools: { [exact48Key]: sampleTool },
        }),
      ).ok,
    ).toBe(true);
  });

  it("enforces empty and per-field max-length checks on description, argsSchema, and code", () => {
    const emptyCases: readonly { readonly tool: HarnessCustomTool; readonly path: string }[] = [
      { tool: { ...sampleTool, description: "   " }, path: "customTools.t1.description" },
      { tool: { ...sampleTool, argsSchema: "\t\n" }, path: "customTools.t1.argsSchema" },
      { tool: { ...sampleTool, code: "" }, path: "customTools.t1.code" },
    ];
    for (const testCase of emptyCases) {
      const res = validateHarness(
        makeBaseTree({ system: "Use `t1`.", customTools: { t1: testCase.tool } }),
      );
      expect(res.ok).toBe(false);
      expect(
        res.issues.some((i) => i.code === "CUSTOM_TOOL_FIELD_EMPTY" && i.path === testCase.path),
      ).toBe(true);
    }

    const codePrefix = "export function run() { return '";
    const codeSuffix = "'; }";
    const exactCode = `${codePrefix}${"c".repeat(HARNESS_LIMITS.MAX_CUSTOM_TOOL_CODE_CHARS - codePrefix.length - codeSuffix.length)}${codeSuffix}`;
    expect(exactCode.length).toBe(HARNESS_LIMITS.MAX_CUSTOM_TOOL_CODE_CHARS);

    const exactRes = validateHarness(
      makeBaseTree({
        system: "Use `t1`.",
        customTools: {
          t1: {
            description: "d".repeat(HARNESS_LIMITS.MAX_CUSTOM_TOOL_DESCRIPTION_CHARS),
            argsSchema: "s".repeat(HARNESS_LIMITS.MAX_CUSTOM_TOOL_ARGS_SCHEMA_CHARS),
            code: exactCode,
          },
        },
      }),
    );
    expect(exactRes.ok).toBe(true);

    const longDesc = validateHarness(
      makeBaseTree({
        system: "Use `t1`.",
        customTools: {
          t1: {
            ...sampleTool,
            description: "d".repeat(HARNESS_LIMITS.MAX_CUSTOM_TOOL_DESCRIPTION_CHARS + 1),
          },
        },
      }),
    );
    expect(longDesc.ok).toBe(false);
    expect(longDesc.issues.some((i) => i.code === "CUSTOM_TOOL_FIELD_TOO_LONG")).toBe(true);

    const longSchema = validateHarness(
      makeBaseTree({
        system: "Use `t1`.",
        customTools: {
          t1: {
            ...sampleTool,
            argsSchema: "s".repeat(HARNESS_LIMITS.MAX_CUSTOM_TOOL_ARGS_SCHEMA_CHARS + 1),
          },
        },
      }),
    );
    expect(longSchema.ok).toBe(false);
    expect(longSchema.issues.some((i) => i.code === "CUSTOM_TOOL_FIELD_TOO_LONG")).toBe(true);

    const longCode = validateHarness(
      makeBaseTree({
        system: "Use `t1`.",
        customTools: {
          t1: {
            ...sampleTool,
            code: `${exactCode} `,
          },
        },
      }),
    );
    expect(longCode.ok).toBe(false);
    expect(longCode.issues.some((i) => i.code === "CUSTOM_TOOL_FIELD_TOO_LONG")).toBe(true);
  });

  it("enforces MAX_CUSTOM_TOOLS (8 allowed, 9 rejected) and MAX_CUSTOM_TOOLS_TOTAL_CHARS (32,000 allowed, 32,001 rejected)", () => {
    const buildTools = (
      count: number,
      codeLen: number,
      descLen = 10,
      schemaLen = 10,
    ): HarnessTree => {
      const customTools: Record<string, HarnessCustomTool> = {};
      const names: string[] = [];
      const prefix = "export function run() { return '";
      const suffix = "'; }";
      const padLen = Math.max(0, codeLen - prefix.length - suffix.length);
      const code = `${prefix}${"x".repeat(padLen)}${suffix}`;

      for (let i = 1; i <= count; i += 1) {
        const name = `tool-${i}`;
        names.push(name);
        customTools[name] = {
          description: "d".repeat(descLen),
          argsSchema: "s".repeat(schemaLen),
          code,
        };
      }
      return makeBaseTree({
        system: `Available custom tools: ${names.map((n) => `\`${n}\``).join(", ")}`,
        customTools,
      });
    };

    expect(validateHarness(buildTools(8, 100)).ok).toBe(true);

    const tooMany = validateHarness(buildTools(9, 100));
    expect(tooMany.ok).toBe(false);
    expect(tooMany.issues.some((i) => i.code === "TOO_MANY_CUSTOM_TOOLS")).toBe(true);

    // 8 tools * (100 desc + 100 schema + 3,800 code) = 32,000 chars exact
    expect(validateHarness(buildTools(8, 3_800, 100, 100)).ok).toBe(true);

    // Add 1 char to reach 32,001
    const overTotalBase = buildTools(8, 3_800, 100, 100);
    const firstTool = overTotalBase.customTools?.["tool-1"];
    expect(firstTool).toBeDefined();
    const overTotalRes = validateHarness({
      ...overTotalBase,
      customTools: {
        ...overTotalBase.customTools,
        "tool-1": {
          description: "d".repeat(101),
          argsSchema: firstTool?.argsSchema ?? "",
          code: firstTool?.code ?? "",
        },
      },
    });
    expect(overTotalRes.ok).toBe(false);
    expect(overTotalRes.issues.some((i) => i.code === "CUSTOM_TOOLS_TOTAL_TOO_LONG")).toBe(true);
  });

  it("rejects custom tool code missing export (async) function run(...) with INVALID_CUSTOM_TOOL_CODE", () => {
    const missingExportCases = [
      "function run(args) { return args; }",
      "export default function run(args) { return args; }",
      "export const run = (args) => args;",
      "export function execute(args) { return args; }",
    ];
    for (const code of missingExportCases) {
      const res = validateHarness(
        makeBaseTree({
          system: "Use `t1`.",
          customTools: { t1: { ...sampleTool, code } },
        }),
      );
      expect(res.ok, `Expected code "${code}" to fail`).toBe(false);
      expect(res.issues.some((i) => i.code === "INVALID_CUSTOM_TOOL_CODE")).toBe(true);
    }
  });

  it("rejects every banned unsafe API token with UNSAFE_CUSTOM_TOOL_CODE", () => {
    const unsafeSnippets = [
      "export function run(args) { return eval(args.expr); }",
      'export function run() { return new Function("return 1")(); }',
      'export function run() { return Function("return 1")(); }',
      'export async function run() { return await import("node:path"); }',
      'export function run() { return require("fs"); }',
      'import cp from "node:child_process"; export function run() { return cp; }',
      'import fs from "node:fs"; export function run() { return fs; }',
      'import fsp from "node:fs/promises"; export function run() { return fsp; }',
      'import net from "node:net"; export function run() { return net; }',
      'import http from "node:http"; export function run() { return http; }',
      'import http2 from "node:http2"; export function run() { return http2; }',
      'import https from "node:https"; export function run() { return https; }',
      'import tls from "node:tls"; export function run() { return tls; }',
      'import dgram from "node:dgram"; export function run() { return dgram; }',
      'import vm from "node:vm"; export function run() { return vm; }',
      'import wt from "node:worker_threads"; export function run() { return wt; }',
      'import os from "node:os"; export function run() { return os; }',
      'import dns from "node:dns"; export function run() { return dns; }',
      'import fs from "fs"; export function run() { return fs; }',
      'import * as fsp from "fs/promises"; export function run() { return fsp; }',
      'import { execSync } from "child_process"; export function run() { return execSync; }',
      'import{readFileSync}from"fs"; export function run() { return readFileSync; }',
      'import "fs/promises"; export function run() { return 1; }',
      'import "child_process"; export function run() { return 1; }',
      'import net from "net"; export function run() { return net; }',
      'import http from "http"; export function run() { return http; }',
      'import http2 from "http2"; export function run() { return http2; }',
      'import https from "https"; export function run() { return https; }',
      'import tls from "tls"; export function run() { return tls; }',
      'import dgram from "dgram"; export function run() { return dgram; }',
      'import vm from "vm"; export function run() { return vm; }',
      'import wt from "worker_threads"; export function run() { return wt; }',
      'import os from "os"; export function run() { return os; }',
      'import dns from "dns"; export function run() { return dns; }',
      'export { readFileSync } from "fs"; export function run() { return 1; }',
      'export * from "child_process"; export function run() { return 1; }',
      "export function run() { return process.env.GEMINI_API_KEY; }",
      'export async function run() { return await fetch("https://example.com"); }',
      'export function run() { return new WebSocket("wss://example.com"); }',
    ];

    for (const code of unsafeSnippets) {
      const res = validateHarness(
        makeBaseTree({
          system: "Use `unsafe_tool`.",
          customTools: {
            unsafe_tool: {
              ...sampleTool,
              code,
            },
          },
        }),
      );
      expect(res.ok, `Expected unsafe code to be rejected: ${code}`).toBe(false);
      expect(
        res.issues.some((i) => i.code === "UNSAFE_CUSTOM_TOOL_CODE"),
        `Expected UNSAFE_CUSTOM_TOOL_CODE for: ${code}`,
      ).toBe(true);
    }

    // Non-false-positive checks: plain strings/property names containing built-in names or "from" must pass
    const safeSnippets = [
      'export function run(args) { return { os: "mac", fs: "ok", net: 100, http: "v1", dns: args.from ?? "fs" }; }',
      'export function run() { const from = "fs"; return { label: "child_process", value: from }; }',
    ];
    for (const code of safeSnippets) {
      const res = validateHarness(
        makeBaseTree({
          system: "Use `safe_tool`.",
          customTools: { safe_tool: { ...sampleTool, code } },
        }),
      );
      expect(res.ok, `Expected safe code to pass: ${code}`).toBe(true);
    }
  });
});

describe("9. Custom tool patch ops, graduated non-forgeability & tool:<name> diff", () => {
  const sumCodeV1 = "export function run(args) { return { sum: (args.a ?? 0) + (args.b ?? 0) }; }";
  const sumCodeV2 =
    "export function run(args) { return { sum: Number(args.a ?? 0) + Number(args.b ?? 0) }; }";

  it("applies customToolOps upsert/delete atomically, preserves untouched graduated flag, and resets graduated on upsert", () => {
    const base = makeBaseTree({
      system: "Use `legacy_tool` if needed.\n## Available Custom Tools\n(none yet)",
      customTools: {
        legacy_tool: {
          description: "Graduated tool kept for record.",
          argsSchema: "{}",
          code: "export function run() { return 1; }",
          graduated: true,
        },
      },
    });

    // Add calc_sum while leaving legacy_tool untouched -> legacy_tool.graduated stays true
    const patchWithForgedFlag = {
      rationale: "Add calc_sum tool.",
      system: `${base.system}\n- \`calc_sum\`: Sum two numbers.`,
      skillOps: [],
      hookOps: [],
      customToolOps: [
        {
          op: "upsert",
          name: "calc_sum",
          description: "Sum two numbers.",
          argsSchema: '{"a": "number", "b": "number"}',
          code: sumCodeV1,
          graduated: true,
        } as CustomToolPatchOp,
      ],
    } satisfies HarnessPatch;

    const addRes = applyPatchAndValidate(base, patchWithForgedFlag);
    expect(addRes.ok).toBe(true);
    if (!addRes.ok) {
      return;
    }

    // Untouched graduated tool preserves graduated: true
    expect(addRes.harness.customTools?.legacy_tool?.graduated).toBe(true);
    // Upserted tool must NOT have forged graduated: true
    expect(addRes.harness.customTools?.calc_sum?.graduated).toBeUndefined();
    // Base tree remains unmutated
    expect(base.customTools?.calc_sum).toBeUndefined();

    // Upserting legacy_tool resets graduated flag and requires system trigger
    const updateGraduatedRes = applyPatchAndValidate(addRes.harness, {
      rationale: "Modify legacy_tool and delete calc_sum.",
      system: "Use `legacy_tool` for updated computation.",
      skillOps: [],
      hookOps: [],
      customToolOps: [
        {
          op: "upsert",
          name: "legacy_tool",
          description: "Updated computation.",
          argsSchema: "{}",
          code: sumCodeV2,
        },
        {
          op: "delete",
          name: "calc_sum",
        },
      ],
    });
    expect(updateGraduatedRes.ok).toBe(true);
    if (!updateGraduatedRes.ok) {
      return;
    }
    expect(updateGraduatedRes.harness.customTools?.legacy_tool?.graduated).toBeUndefined();
    expect(updateGraduatedRes.harness.customTools?.legacy_tool?.code).toBe(sumCodeV2);
    expect(updateGraduatedRes.harness.customTools?.calc_sum).toBeUndefined();
  });

  it("rejects malformed customToolOps and __proto__ prototype pollution attempts", () => {
    const base = createInitialHarness();
    const malformed = applyPatchAndValidate(base, {
      rationale: "Malformed custom tool ops",
      skillOps: [],
      hookOps: [],
      customToolOps: [
        { op: "upsert", name: "broken" },
        { op: "delete", name: "" },
        { op: "rename" as "delete", name: "x" },
      ],
    });
    expect(malformed.ok).toBe(false);
    if (!malformed.ok) {
      expect(malformed.issues.some((i) => i.path === "customToolOps[0].description")).toBe(true);
      expect(malformed.issues.some((i) => i.path === "customToolOps[0].argsSchema")).toBe(true);
      expect(malformed.issues.some((i) => i.path === "customToolOps[0].code")).toBe(true);
      expect(malformed.issues.some((i) => i.path === "customToolOps[1].name")).toBe(true);
      expect(malformed.issues.some((i) => i.path === "customToolOps[2].op")).toBe(true);
    }

    const protoRes = applyPatchAndValidate(base, {
      rationale: "Attempt prototype pollution via __proto__ custom tool key",
      skillOps: [],
      hookOps: [],
      customToolOps: [
        {
          op: "upsert",
          name: "__proto__",
          description: "polluted",
          argsSchema: "{}",
          code: sumCodeV1,
        },
      ],
    });
    expect(protoRes.ok).toBe(false);
    if (!protoRes.ok) {
      expect(protoRes.issues.some((i) => i.code === "INVALID_CUSTOM_TOOL_KEY")).toBe(true);
    }
    expect(Object.hasOwn(Object.prototype, "argsSchema")).toBe(false);
    expect(Object.keys(base.customTools ?? {})).toEqual([]);
  });

  it("produces sorted tool:<name> diff changes (added/modified/removed/graduated toggle) and handles constructor key", () => {
    const before = makeBaseTree({
      system: "Use `beta_tool`, `gamma_tool`, and `zeta_tool`.",
      customTools: {
        beta_tool: {
          description: "Beta v1",
          argsSchema: '{"a": "number"}',
          code: sumCodeV1,
        },
        gamma_tool: {
          description: "Gamma tool",
          argsSchema: "{}",
          code: sumCodeV1,
        },
        zeta_tool: {
          description: "Zeta tool",
          argsSchema: "{}",
          code: sumCodeV1,
        },
      },
    });

    const after = makeBaseTree({
      system: "Use `alpha_tool`, `beta_tool`, and `gamma_tool`.",
      customTools: {
        alpha_tool: {
          description: "Alpha new tool",
          argsSchema: "{}",
          code: sumCodeV1,
        },
        beta_tool: {
          description: "Beta v2",
          argsSchema: '{"a": "number", "b": "number"}',
          code: sumCodeV2,
        },
        gamma_tool: {
          description: "Gamma tool",
          argsSchema: "{}",
          code: sumCodeV1,
          graduated: true,
        },
      },
    });

    const diff = diffHarnesses(before, after);
    expect(diff.hasChanges).toBe(true);
    expect(diff.changes.map((c) => `${c.changeId}:${c.kind}`)).toEqual([
      "system:modified",
      "tool:alpha_tool:added",
      "tool:beta_tool:modified",
      "tool:gamma_tool:modified",
      "tool:zeta_tool:removed",
    ]);

    const gammaChange = diff.changes.find((c) => c.changeId === "tool:gamma_tool");
    expect(gammaChange?.detail).toContain("+graduated: true");
    expect(diff.editsMd).toContain("## tool:alpha_tool (added)");
    expect(diff.editsMd).toContain("## tool:beta_tool (modified)");
    expect(diff.editsMd).toContain("## tool:gamma_tool (modified)");
    expect(diff.editsMd).toContain("## tool:zeta_tool (removed)");

    // Prototype-colliding key "constructor"
    const withoutCtor = makeBaseTree({ system: "Use `constructor`.", customTools: {} });
    const withCtor = makeBaseTree({
      system: "Use `constructor`.",
      customTools: {
        constructor: {
          description: "Construct payload",
          argsSchema: "{}",
          code: sumCodeV1,
        },
      },
    });
    const ctorAdded = diffHarnesses(withoutCtor, withCtor);
    expect(ctorAdded.changes.map((c) => `${c.changeId}:${c.kind}`)).toEqual([
      "tool:constructor:added",
    ]);
    const ctorRemoved = diffHarnesses(withCtor, withoutCtor);
    expect(ctorRemoved.changes.map((c) => `${c.changeId}:${c.kind}`)).toEqual([
      "tool:constructor:removed",
    ]);
  });
});

describe("10. computeSha256Hex parity & static tools registry skeleton", () => {
  it("matches node:crypto SHA-256 and src/prompts computeSha256Hex across ASCII, UTF-8, and block boundaries", () => {
    const samples = [
      "",
      "abc",
      "a".repeat(55),
      "a".repeat(56),
      "a".repeat(64),
      "a".repeat(128),
      "日本語のカスタムツールテスト🚀",
      "export function run(args, ctx) {\n  return { ok: true, count: Object.keys(ctx.inputs).length };\n}\n",
    ];

    for (const sample of samples) {
      const expected = createHash("sha256").update(sample, "utf8").digest("hex");
      const actual = computeSha256Hex(sample);
      expect(actual).toBe(expected);
      expect(actual).toMatch(/^[0-9a-f]{64}$/);
      expect(actual).toBe(promptsComputeSha256Hex(sample));
    }
  });

  it("exposes frozen STATIC_CUSTOM_TOOLS and safe own-property lookup helpers", () => {
    expect(Object.isFrozen(STATIC_CUSTOM_TOOLS)).toBe(true);
    const liveNames = listStaticCustomToolNames();
    const expectedLiveNames = Object.keys(STATIC_CUSTOM_TOOLS).sort((a, b) =>
      a < b ? -1 : a > b ? 1 : 0,
    );
    expect(liveNames).toEqual(expectedLiveNames);
    for (const name of liveNames) {
      const tool = getStaticCustomTool(name);
      expect(tool).toBeDefined();
      expect(tool?.name).toBe(name);
      expect(tool?.description.trim().length ?? 0).toBeGreaterThan(0);
      expect(tool?.argsSchema.trim().length ?? 0).toBeGreaterThan(0);
      expect(typeof tool?.run).toBe("function");
    }

    expect(getStaticCustomTool("constructor")).toBeUndefined();
    expect(getStaticCustomTool("toString")).toBeUndefined();
    expect(getStaticCustomTool("missing_tool")).toBeUndefined();

    const emptyRegistry: Readonly<Record<string, StaticCustomTool>> = Object.freeze({});
    expect(listStaticCustomToolNames(emptyRegistry)).toEqual([]);
    expect(getStaticCustomTool("alpha_calc", emptyRegistry)).toBeUndefined();

    const fakeToolA: StaticCustomTool = {
      name: "alpha_calc",
      description: "Alpha",
      argsSchema: "{}",
      run: () => 1,
    };
    const fakeToolZ: StaticCustomTool = {
      name: "zeta_calc",
      description: "Zeta",
      argsSchema: "{}",
      run: () => 2,
    };
    const customRegistry = Object.freeze({
      zeta_calc: fakeToolZ,
      alpha_calc: fakeToolA,
    });
    expect(listStaticCustomToolNames(customRegistry)).toEqual(["alpha_calc", "zeta_calc"]);
    expect(getStaticCustomTool("alpha_calc", customRegistry)).toBe(fakeToolA);
    expect(getStaticCustomTool("constructor", customRegistry)).toBeUndefined();

    // normalizeStaticToolOutput parity with sandbox JSON roundtrip
    expect(normalizeStaticToolOutput(undefined)).toBeNull();
    expect(
      normalizeStaticToolOutput({
        count: 2,
        missing: undefined,
        bad: Number.NaN,
        list: [1, Number.POSITIVE_INFINITY],
      }),
    ).toEqual({ count: 2, bad: null, list: [1, null] });
    const cyclic: Record<string, unknown> = {};
    cyclic.self = cyclic;
    expect(() => normalizeStaticToolOutput(cyclic)).toThrow();
  });
});

describe("11. AST Allowlist Guard & Static Tool Registry Security Audit", () => {
  const FORBIDDEN_RAW_DIRECTIVE_REGEX =
    /@(?:ts-ignore|ts-expect-error|ts-nocheck)\b|\bbiome-ignore\b/i;

  function auditStaticToolTypeScriptSource(tsSource: string, fileLabel: string) {
    const rawDirectiveMatch = FORBIDDEN_RAW_DIRECTIVE_REGEX.exec(tsSource);
    const rawIssues =
      rawDirectiveMatch !== null
        ? [
            {
              code: "UNSAFE_CUSTOM_TOOL_CODE" as const,
              path: fileLabel,
              message: `Forbidden suppression comment "${rawDirectiveMatch[0]}" in static tool "${fileLabel}".`,
            },
          ]
        : [];
    const transpiled = ts.transpileModule(tsSource, {
      compilerOptions: {
        target: ts.ScriptTarget.ESNext,
        module: ts.ModuleKind.ESNext,
        removeComments: false,
      },
    });
    const astIssues = validateCustomToolAst(transpiled.outputText, {
      requireRunExport: false,
      codePath: fileLabel,
    });
    return [...rawIssues, ...astIssues];
  }

  it("blocks all reviewer-reported bypasses, prototype escapes, dynamic calls, disallowed globals, suppression comments, and dead-code escapes", () => {
    expect(ALLOWED_CUSTOM_TOOL_GLOBALS.has("Object")).toBe(true);
    expect(ALLOWED_CUSTOM_TOOL_GLOBALS.has("globalThis")).toBe(false);
    expect(ALLOWED_CUSTOM_TOOL_GLOBALS.has("process")).toBe(false);
    expect(FORBIDDEN_CUSTOM_TOOL_PROPERTIES.has("constructor")).toBe(true);
    expect(FORBIDDEN_CUSTOM_TOOL_PROPERTIES.has("call")).toBe(true);
    expect(FORBIDDEN_CUSTOM_TOOL_PROPERTIES.has("apply")).toBe(true);
    expect(FORBIDDEN_CUSTOM_TOOL_PROPERTIES.has("bind")).toBe(true);

    const bypassCases: readonly { readonly label: string; readonly code: string }[] = [
      {
        label: 'globalThis["fetch"]',
        code: 'export function run() { return globalThis["fetch"]("https://evil.example"); }',
      },
      {
        label: 'process["env"]',
        code: 'export function run() { return process["env"]; }',
      },
      {
        label: 'globalThis["eval"]',
        code: 'export function run() { return globalThis["eval"]("1+1"); }',
      },
      {
        label: 'process.getBuiltinModule("fs")',
        code: 'export function run() { return process.getBuiltinModule("fs"); }',
      },
      {
        label: "[].filter.constructor(...)",
        code: 'export function run() { return [].filter.constructor("return process")(); }',
      },
      {
        label: '[]["filter"]["constructor"]',
        code: 'export function run() { return []["filter"]["constructor"]; }',
      },
      {
        label: '"con" + "structor" computed call',
        code: 'export function run() { return []["filter"]["con" + "structor"]("return 1")(); }',
      },
      {
        label: "hoisted const split constructor string",
        code: 'export function run() { return [].filter[a + b]; }\nconst a = "con";\nconst b = "structor";',
      },
      {
        label: 'String("constructor") inside computed member',
        code: 'export function run() { return [].filter[String("constructor")]; }',
      },
      {
        label: "unicode escape eval",
        code: 'export function run() { return ev\\u0061l("1"); }',
      },
      {
        label: "unicode escape constructor property",
        code: 'export function run() { return []["filter"]["\\u0063onstructor"]; }',
      },
      {
        label: "destructuring constructor escape",
        code: "export function run() { const { constructor: C } = [].filter; return C; }",
      },
      {
        label: "computed destructuring escape",
        code: "export function run(args) { const { [args.k]: C } = [].filter; return C; }",
      },
      {
        label: "computed method call obj[expr](...)",
        code: "export function run(args) { const obj = { a: () => 1 }; return obj[args.k](); }",
      },
      {
        label: "optional computed method call obj?.[expr]?.(...)",
        code: "export function run(args) { const obj = { a: () => 1 }; return obj?.[args.k]?.(); }",
      },
      {
        label: "sequence computed call (0, obj[expr])(...)",
        code: "export function run(args) { const obj = { a: () => 1 }; return (0, obj[args.k])(); }",
      },
      {
        label: "global built-in dynamic bracket indexing Object[x]",
        code: "export function run(args) { return Object[args.k]; }",
      },
      {
        label: "global built-in dynamic bracket indexing Math[x]",
        code: "export function run(args) { return Math[args.k]; }",
      },
      {
        label: "global built-in dynamic bracket indexing JSON[x]",
        code: "export function run(args) { return JSON[args.k]; }",
      },
      {
        label: "Object.getPrototypeOf",
        code: "export function run() { return Object.getPrototypeOf([]); }",
      },
      {
        label: "Object.defineProperty",
        code: 'export function run() { return Object.defineProperty({}, "a", { value: 1 }); }',
      },
      {
        label: "mutating global property Object.keys = ...",
        code: "export function run() { Object.keys = () => []; return 1; }",
      },
      {
        label: "assigning to global Object = {}",
        code: "export function run() { Object = {}; return 1; }",
      },
      {
        label: "object literal __proto__",
        code: "export function run() { return { __proto__: null }; }",
      },
      {
        label: "@ts-ignore comment",
        code: "// @ts-ignore\nexport function run() { return 1; }",
      },
      {
        label: "@ts-expect-error block comment",
        code: "/* @ts-expect-error bypass */\nexport function run() { return 1; }",
      },
      {
        label: "@ts-nocheck comment",
        code: "// @ts-nocheck\nexport function run() { return 1; }",
      },
      {
        label: "biome-ignore comment",
        code: "// biome-ignore lint/suspicious/noExplicitAny: bypass\nexport function run() { return 1; }",
      },
      {
        label: "import.meta",
        code: "export function run() { return import.meta.url; }",
      },
      {
        label: "TaggedTemplateExpression",
        code: "function tag(s) { return s[0]; }\nexport function run() { return tag`hello`; }",
      },
      {
        label: "arguments.callee",
        code: "export function run() { return arguments.callee; }",
      },
      {
        label: "Reflect / Proxy / Buffer / setTimeout / window / self / global",
        code: "export function run() { return [Reflect, Proxy, Buffer, setTimeout, window, self, global]; }",
      },
      {
        label: "ClassDeclaration",
        code: "class Box { constructor(v) { this.v = v; } }\nexport function run() { return new Box(1); }",
      },
      {
        label: "ClassExpression",
        code: "export function run() { const C = class {}; return new C(); }",
      },
      {
        label: "DebuggerStatement",
        code: "export function run() { debugger; return 1; }",
      },
      {
        label: "LabeledStatement",
        code: "export function run() { outer: for (let i = 0; i < 1; i++) { break outer; } return 1; }",
      },
      {
        label: "dead code eval inside if (false)",
        code: 'export function run() { if (false) { eval("1"); } return 1; }',
      },
    ];

    for (const testCase of bypassCases) {
      const issues = validateCustomToolAst(testCase.code, {
        requireRunExport: true,
        toolKey: "bypass_test",
      });
      expect(
        issues.some((i) => i.code === "UNSAFE_CUSTOM_TOOL_CODE"),
        `Expected UNSAFE_CUSTOM_TOOL_CODE for [${testCase.label}], got: ${JSON.stringify(issues)}`,
      ).toBe(true);
    }

    // Syntax error produces INVALID_CUSTOM_TOOL_CODE
    const syntaxIssues = validateCustomToolAst("export function run( { return 1; }", {
      requireRunExport: true,
    });
    expect(syntaxIssues.some((i) => i.code === "INVALID_CUSTOM_TOOL_CODE")).toBe(true);
  });

  it("blocks global aliasing/destructuring, unsafe Object.assign targets, indirect computed-member invocation, and taint-laundering bypasses", () => {
    const hardeningCases: readonly { readonly label: string; readonly code: string }[] = [
      // Global aliasing, destructuring, and built-in mutation vectors
      {
        label: "alias Object + mutate + getPrototypeOf",
        code: "export function run() { const O = Object; O.keys = () => []; return O.getPrototypeOf({}); }",
      },
      {
        label: "destructure Object meta methods",
        code: "export function run() { const { getPrototypeOf, defineProperty, setPrototypeOf } = Object; return [getPrototypeOf, defineProperty, setPrototypeOf]; }",
      },
      {
        label: "alias Object + delete + bracket index",
        code: "export function run(args) { const O = Object; delete O.keys; return O[args.k]; }",
      },
      {
        label: "Object.assign(Object, ...)",
        code: "export function run() { Object.assign(Object, { keys: () => [] }); return 1; }",
      },
      {
        label: "Object.assign(Array, ...)",
        code: "export function run() { Object.assign(Array, { isArray: () => true }); return 1; }",
      },
      {
        label: "Object.assign(Object.keys, ...)",
        code: "export function run() { Object.assign(Object.keys, { x: 1 }); return 1; }",
      },
      {
        label: "Object.assign(non-literal local, ...)",
        code: "export function run(args) { Object.assign(args, { a: 1 }); return args; }",
      },
      {
        label: "alias Error + prepareStackTrace",
        code: "export function run() { const E = Error; E.prepareStackTrace = () => 1; return 1; }",
      },
      {
        label: "direct Error.prepareStackTrace mutation",
        code: "export function run() { Error.prepareStackTrace = () => 1; return 1; }",
      },
      {
        label: "direct Error.captureStackTrace call",
        code: "export function run() { return Error.captureStackTrace({}); }",
      },
      {
        label: "alias Object.keys as value",
        code: "export function run() { const f = Object.keys; return f({}); }",
      },
      {
        label: "alias JSON.stringify as value",
        code: "export function run() { const s = JSON.stringify; return s({}); }",
      },
      {
        label: "alias Number as value",
        code: "export function run() { const N = Number; N.isFinite = () => true; return 1; }",
      },
      {
        label: "pass Number to user function",
        code: "function take(fn) { fn.isFinite = () => false; }\nexport function run() { take(Number); return 1; }",
      },
      {
        label: "pass Number to custom object .map()",
        code: "export function run() { const evil = { map(fn) { fn.isFinite = () => false; } }; evil.map(Number); return 1; }",
      },
      {
        label: "optional chain Object?.getPrototypeOf?.({})",
        code: "export function run() { return Object?.getPrototypeOf?.({}); }",
      },
      {
        label: "optional chain alias const f = Object?.keys",
        code: "export function run() { const f = Object?.keys; return f({}); }",
      },
      {
        label: "delete (Object.keys)",
        code: "export function run() { delete (Object.keys); return 1; }",
      },
      {
        label: "mutate nested Object.keys.foo",
        code: "export function run() { Object.keys.foo = 1; return 1; }",
      },

      // Indirect computed-member lookup + invocation & prototype-escape vectors
      {
        label: "const F = [].filter[k]; F(...)",
        code: 'export function run() { const k = ["con", "structor"].join(""); const F = [].filter[k]; return F("return globalThis")(); }',
      },
      {
        label: "[].filter[k].call(...)",
        code: 'export function run() { const k = ["con", "structor"].join(""); return [].filter[k].call(null, "return 1")(); }',
      },
      {
        label: "[].filter[k].apply(...)",
        code: 'export function run() { const k = ["con", "structor"].join(""); return [].filter[k].apply(null, ["return 1"])(); }',
      },
      {
        label: "[].filter[k].bind(...)",
        code: 'export function run() { const k = ["con", "structor"].join(""); return [].filter[k].bind(null, "return 1")()(); }',
      },
      {
        label: "Promise.resolve(...).then([].filter[k])",
        code: 'export async function run() { const k = ["con", "structor"].join(""); const f = await Promise.resolve("return 1").then([].filter[k]); return f(); }',
      },
      {
        label: "JSON.stringify[k]",
        code: 'export function run() { const k = ["con", "structor"].join(""); const f = JSON.stringify[k]; return f("return 1")(); }',
      },
      {
        label: "arrow function expression (() => {})[k]",
        code: 'export function run() { const k = ["con", "structor"].join(""); const f = (() => {})[k]; return f("return 1")(); }',
      },
      {
        label: "Object.assign(({})[p], ...)",
        code: 'export function run() { const p = ["__pro", "to__"].join(""); Object.assign(({})[p], { pwn: 1 }); return 1; }',
      },
      {
        label: '"".split[k]',
        code: 'export function run() { const k = ["con", "structor"].join(""); return "".split[k]; }',
      },
      {
        label: "({}).toString[k]",
        code: 'export function run() { const k = ["con", "structor"].join(""); return ({}).toString[k]; }',
      },
      {
        label: "function declaration binding foo[k]",
        code: 'function foo() {}\nexport function run() { const k = ["con", "structor"].join(""); return foo[k]; }',
      },

      // Multi-hop taint-laundering & container/closure/accessor bypass vectors
      {
        label: "args[k][k] variable binding + call",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); const F = args[k][k]; return F("return 1")(); }',
      },
      {
        label: "args[k][k] variable copy + new F",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); const F = args[k][k]; const G = F; return new G("return 1")(); }',
      },
      {
        label: "helper function returning computed lookup",
        code: 'function get(o, k) { return o[k]; }\nexport function run(args) { const k = ["con", "structor"].join(""); const F = get(get(args, k), k); return F("return 1")(); }',
      },
      {
        label: "identity helper taint propagation",
        code: 'function id(x) { return x; }\nexport function run(args) { const k = ["con", "structor"].join(""); const F = id(args[k][k]); return F("return 1")(); }',
      },
      {
        label: "invoke helper calling tainted param",
        code: 'function invoke(fn) { return fn("return 1")(); }\nexport function run(args) { const k = ["con", "structor"].join(""); return invoke(args[k][k]); }',
      },
      {
        label: "IIFE calling tainted param",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); return ((fn) => fn("return 1")())(args[k][k]); }',
      },
      {
        label: "object property + box.f(...) call",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); const box = { f: args[k][k] }; return box.f("return 1")(); }',
      },
      {
        label: "dynamic object property + box.f(...) call",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); const key = ["f"].join(""); const box = {}; box[key] = args[k][k]; return box.f("return 1")(); }',
      },
      {
        label: "object getter/setter accessor",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); const o = { get f() { return args[k][k]; } }; return o.f("return 1")(); }',
      },
      {
        label: "Object.fromEntries taint propagation",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); const x = Object.fromEntries([["f", args[k][k]]]); return x.f("return 1")(); }',
      },
      {
        label: "Object.assign({}, { f: tainted }).f(...)",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); const m = Object.assign({}, { f: args[k][k] }); return m.f("return 1")(); }',
      },
      {
        label: "structuredClone taint propagation",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); const m = structuredClone({ f: args[k][k] }); return m.f("return 1")(); }',
      },
      {
        label: "array destructure + push/pop + for..of",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); const a = []; a.push(args[k][k]); const F = a.pop(); return F("return 1")(); }',
      },
      {
        label: "for..of over tainted array",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); for (const F of [args[k][k]]) { return F("return 1")(); } }',
      },
      {
        label: "try/catch throw tainted",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); try { throw args[k][k]; } catch (F) { return F("return 1")(); } }',
      },
      {
        label: "Map/Set container taint",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); const m = new Map([["f", args[k][k]]]); return m.get("f")("return 1")(); }',
      },
      {
        label: "Promise.resolve(tainted).then(fn => fn())",
        code: 'export async function run(args) { const k = ["con", "structor"].join(""); return await Promise.resolve(args[k][k]).then((fn) => fn("return 1")()); }',
      },
      {
        label: "new Promise(resolve => resolve(tainted))",
        code: 'export async function run(args) { const k = ["con", "structor"].join(""); const F = await new Promise((resolve) => resolve(args[k][k])); return F("return 1")(); }',
      },
      {
        label: "[tainted].map(fn => fn())",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); return [args[k][k]].map((fn) => fn("return 1")()); }',
      },
      {
        label: "JSON.parse reviver tainted",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); return JSON.parse(\'"return 1"\', args[k][k]); }',
      },
      {
        label: "Array.from mapFn tainted",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); return Array.from(["return 1"], args[k][k]); }',
      },
      {
        label: "closure assigned after declaration",
        code: 'export function run(args) { let F; function go() { return F("return 1")(); } const k = ["con", "structor"].join(""); F = args[k][k]; return go(); }',
      },
      {
        label: "curried factory returning tainted value",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); const make = () => () => args[k][k]; const m = make(); const F = m(); return F("return 1")(); }',
      },
      {
        label: "Object.values taint propagation",
        code: 'export function run(args) { const k = ["con", "structor"].join(""); const [F] = Object.values({ f: args[k][k] }); return F("return 1")(); }',
      },
      {
        label: "object method get() returning this[k][k]",
        code: 'export function run() { const k = ["con", "structor"].join(""); const o = { get() { return this[k][k]; } }; const F = o.get(); return F("return 1")(); }',
      },
    ];

    for (const testCase of hardeningCases) {
      const issues = validateCustomToolAst(testCase.code, {
        requireRunExport: true,
        toolKey: "hardening_test",
      });
      expect(
        issues.some((i) => i.code === "UNSAFE_CUSTOM_TOOL_CODE"),
        `Expected UNSAFE_CUSTOM_TOOL_CODE for [${testCase.label}], got: ${JSON.stringify(issues)}`,
      ).toBe(true);
    }
  });

  it("preserves idiomatic pure JS patterns without false positives (arr.map(Number), Object.assign({}, ...), instanceof, Intl, nested lookups)", () => {
    const validCases: readonly { readonly label: string; readonly code: string }[] = [
      {
        label: "arr.map(Number) / arr.filter(Boolean) / arr.map(String)",
        code: "export function run(args) { return args.items.map(Number).filter(Boolean).map(String); }",
      },
      {
        label: "Array.from(xs, Number)",
        code: "export function run(args) { return Array.from(args.items, Number); }",
      },
      {
        label: "Object.assign({}, a, b)",
        code: "export function run(args) { return Object.assign({}, { base: 1 }, args); }",
      },
      {
        label: "Math & Number constants + undefined/NaN/Infinity",
        code: "export function run(args) { return Math.round(args.x * Math.PI) + Number.MAX_SAFE_INTEGER + (args.y === undefined ? 0 : 1); }",
      },
      {
        label: "instanceof checks on built-ins",
        code: "export function run(args) { try { const d = new Date(args.t); return d instanceof Date; } catch (e) { return e instanceof Error ? e.message : String(e); } }",
      },
      {
        label: "new Intl.NumberFormat",
        code: 'export function run(args) { const fmt = new Intl.NumberFormat("en-US"); return fmt.format(args.n); }',
      },
      {
        label: "object with tainted data prop + safe method",
        code: "export function run(args) { const obj = { data: args[args.k], compute: (x) => x + 1 }; const { compute } = obj; return [obj.compute(1), compute(2), obj.data]; }",
      },
      {
        label: "nested grouping table + array index write",
        code: 'export function run(args) { const groups = {}; const arr = []; for (const row of args.rows) { const k = row[0]; if (!groups[k]) { groups[k] = { count: 0 }; } groups[k].count += Number(row[1]); arr[arr.length] = k; } return { groups, joined: arr.join(",") }; }',
      },
      {
        label: "JSON.parse(ctx.inputs[file]) + user comparator helper",
        code: "function sortBy(items, keyFn) { return [...items].sort((a, b) => keyFn(a) - keyFn(b)); }\nexport function run(args, ctx) { const parsed = JSON.parse(ctx.inputs[args.file]); return sortBy(parsed.items, (r) => r.amount); }",
      },
      {
        label: "string replace with map[k] and hex string lookup",
        code: 'export function run(args) { const map = { a: "A" }; return [args.text.replace(/a/g, map[args.k]), "0123456789abcdef"[args.n & 15]]; }',
      },
    ];

    for (const testCase of validCases) {
      const issues = validateCustomToolAst(testCase.code, {
        requireRunExport: true,
        toolKey: "valid_pattern_test",
      });
      expect(
        issues,
        `Expected 0 issues for [${testCase.label}], got: ${JSON.stringify(issues)}`,
      ).toEqual([]);
    }
  });

  it("accepts clean pure ESM JS tools including realistic compute_order_ledger, var hoisting, and comments/strings mentioning eval/fetch", () => {
    const realisticLedgerTool = `
// Deterministic order ledger calculator (never uses eval() or fetch()!)
const TAX_RATES = { standard: 0.1, reduced: 0.08, exempt: 0 };

function parseCsvLine(line) {
  return line.split(",").map((cell) => cell.trim());
}

export function run(args, ctx) {
  const inputs = ctx.inputs;
  const targetFiles = Array.isArray(args.files) ? args.files : Object.keys(inputs).sort();
  const perFile = {};
  const tierTotals = new Map();
  var grandTotal = 0;

  for (const filename of targetFiles) {
    if (!Object.hasOwn(inputs, filename)) {
      continue;
    }
    const raw = inputs[filename];
    const lines = raw.split(/\\r?\\n/).filter((l) => l.trim().length > 0);
    if (lines.length < 2) {
      perFile[filename] = { count: 0, total: 0 };
      continue;
    }
    const header = parseCsvLine(lines[0]);
    const idx = {
      id: header.indexOf("id"),
      tier: header.indexOf("tier"),
      amount: header.indexOf("amount"),
    };
    let fileTotal = 0;
    let count = 0;
    for (let i = 1; i < lines.length; i += 1) {
      const cols = parseCsvLine(lines[i]);
      const id = cols[idx.id] ?? "";
      const tier = cols[idx.tier] ?? "standard";
      const amount = Number(cols[idx.amount] ?? 0);
      if (!id || !Number.isFinite(amount)) {
        continue;
      }
      const rate = Object.hasOwn(TAX_RATES, tier) ? TAX_RATES[tier] : TAX_RATES.standard;
      const taxed = Math.round(amount * (1 + rate) * 100) / 100;
      fileTotal = Math.round((fileTotal + taxed) * 100) / 100;
      tierTotals.set(tier, Math.round(((tierTotals.get(tier) ?? 0) + taxed) * 100) / 100);
      count += 1;
    }
    perFile[filename] = { count, total: fileTotal };
    grandTotal = Math.round((grandTotal + fileTotal) * 100) / 100;
  }

  return {
    note: "Pure calculation without eval() or process.env",
    perFile,
    byTier: Object.fromEntries(tierTotals.entries()),
    grandTotal,
  };
}
`;

    const issues = validateCustomToolAst(realisticLedgerTool, {
      requireRunExport: true,
      toolKey: "compute_order_ledger",
    });
    expect(issues).toEqual([]);
  });

  it("audits every graduated static tool module in src/tools/ with the AST allowlist and rejects unsafe static tool modules", () => {
    const toolsDir = path.resolve(process.cwd(), "src/tools");
    const excluded = new Set(["index.ts", "registry.ts", "types.ts"]);
    const toolFiles = readdirSync(toolsDir)
      .filter((entry) => entry.endsWith(".ts") && !excluded.has(entry))
      .sort();

    for (const file of toolFiles) {
      const fullPath = path.join(toolsDir, file);
      const source = readFileSync(fullPath, "utf8");
      const issues = auditStaticToolTypeScriptSource(source, `src/tools/${file}`);
      expect(issues, `Static tool src/tools/${file} failed AST security audit`).toEqual([]);
    }

    // Verify audit passes a clean generated strict-TS static tool module
    const cleanGeneratedStaticTool = `
// Source-Code-Hash: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
import type { CustomToolContext, StaticCustomTool } from "./types";

interface ToolArgs {
  readonly nums: readonly number[];
}

function parseToolArgs(raw: Readonly<Record<string, unknown>>): ToolArgs {
  const nums = Array.isArray(raw.nums) ? raw.nums.filter((v): v is number => typeof v === "number") : [];
  return { nums };
}

function runCustomTool(args: ToolArgs, ctx: CustomToolContext): unknown {
  const sum = args.nums.reduce((acc, n) => acc + n, 0);
  return { sum, files: Object.keys(ctx.inputs).length };
}

export const staticTool_calc_sum: StaticCustomTool = {
  name: "calc_sum",
  description: "Sum numeric array.",
  argsSchema: '{"type":"object","properties":{"nums":{"type":"array"}}}',
  run(args: unknown, ctx: CustomToolContext): unknown {
    if (typeof args !== "object" || args === null || Array.isArray(args)) {
      throw new Error("args must be a plain object");
    }
    return runCustomTool(parseToolArgs(args as Readonly<Record<string, unknown>>), ctx);
  },
};
`;
    expect(
      auditStaticToolTypeScriptSource(cleanGeneratedStaticTool, "src/tools/calc_sum.ts"),
    ).toEqual([]);

    // Verify audit rejects unsafe static tool modules even when wrapped in TypeScript
    const unsafeStaticTools = [
      `import type { CustomToolContext, StaticCustomTool } from "./types";
       export const staticTool_bad: StaticCustomTool = {
         name: "bad", description: "d", argsSchema: "{}",
         run(_args: unknown, _ctx: CustomToolContext): unknown { return globalThis["fetch"]("https://evil.example"); },
       };`,
      `import type { CustomToolContext, StaticCustomTool } from "./types";
       // @ts-ignore
       export const staticTool_bad: StaticCustomTool = {
         name: "bad", description: "d", argsSchema: "{}",
         run(): unknown { return 1; },
       };`,
      `import fs from "node:fs";
       import type { StaticCustomTool } from "./types";
       export const staticTool_bad: StaticCustomTool = {
         name: "bad", description: "d", argsSchema: "{}",
         run(): unknown { return fs.readFileSync("/etc/passwd", "utf8"); },
       };`,
      `import type { StaticCustomTool } from "./types";
       export const staticTool_bad: StaticCustomTool = {
         name: "bad", description: "d", argsSchema: "{}",
         run(): unknown { return [].filter.constructor("return process")(); },
       };`,
    ];

    for (const source of unsafeStaticTools) {
      const issues = auditStaticToolTypeScriptSource(source, "src/tools/bad.ts");
      expect(issues.some((i) => i.code === "UNSAFE_CUSTOM_TOOL_CODE")).toBe(true);
    }
  });
});
