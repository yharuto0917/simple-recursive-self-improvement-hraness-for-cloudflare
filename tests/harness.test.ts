import { describe, expect, it } from "vitest";
import type {
  AfterToolHook,
  BeforeFinishHook,
  DeclarativeHook,
  HarnessPatch,
  HarnessSkill,
  HarnessTree,
  ToolName,
} from "../src/harness";
import {
  applyPatchAndValidate,
  createInitialHarness,
  diffHarnesses,
  HARNESS_LIMITS,
  RUNTIME_CONFIG_LIMITS,
  VALID_TOOL_NAMES,
  validateHarness,
  validateRuntimeConfigPatch,
  validateSafeRegex,
  validateVirtualFilename,
} from "../src/harness";

function makeBaseTree(overrides?: Partial<HarnessTree>): HarnessTree {
  const seed = createInitialHarness();
  return {
    system: overrides?.system ?? seed.system,
    skills: overrides?.skills ?? seed.skills,
    hooks: overrides?.hooks ?? seed.hooks,
  };
}

describe("1. Initial seed harness (createInitialHarness)", () => {
  it("produces a valid, clean v1 seed with Available Skills anchor and empty skills/hooks", () => {
    const seed = createInitialHarness();
    const result = validateHarness(seed);

    expect(result.ok).toBe(true);
    expect(result.issues).toEqual([]);
    expect(seed.skills).toEqual({});
    expect(seed.hooks).toEqual([]);
    expect(seed.system).toContain("## Available Skills\n(none yet)");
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
