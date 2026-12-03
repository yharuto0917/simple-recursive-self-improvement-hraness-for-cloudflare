import { HARNESS_LIMITS, type SafeRegexValidationResult } from "./types";

const BRACE_QUANTIFIER_REGEX = /^\{(\d+)(?:,(\d*))?\}/;
const NAMED_CAPTURE_GROUP_REGEX = /^\(\?<[A-Za-z_$][A-Za-z0-9_$]*>/;
const REGEXP_MODIFIER_GROUP_REGEX = /^\(\?[ims]*-?[ims]*:/;
const MAX_REGEX_QUANTIFIER_BOUND = 20;

interface RegexGroupFrame {
  hasQuantifier: boolean;
  hasAlternation: boolean;
}

function hasFollowingRepeatingQuantifier(pattern: string, index: number): boolean {
  if (index >= pattern.length) {
    return false;
  }
  const ch = pattern[index];
  if (ch === "+" || ch === "*") {
    return true;
  }
  if (ch === "{") {
    return BRACE_QUANTIFIER_REGEX.test(pattern.slice(index));
  }
  return false;
}

export function validateSafeRegex(pattern: string): SafeRegexValidationResult {
  if (typeof pattern !== "string" || pattern.length === 0) {
    return {
      ok: false,
      code: "INVALID_REGEX",
      reason: "Regex pattern must not be empty.",
    };
  }

  if (pattern.length > HARNESS_LIMITS.MAX_HOOK_REGEX_CHARS) {
    return {
      ok: false,
      code: "UNSAFE_REGEX",
      reason: `Regex pattern length (${pattern.length}) exceeds maximum of ${HARNESS_LIMITS.MAX_HOOK_REGEX_CHARS} characters.`,
    };
  }

  const groupStack: RegexGroupFrame[] = [];
  let inCharClass = false;
  let prevWasQuantifier = false;
  let prevQuantifierWasLazy = false;
  let i = 0;

  while (i < pattern.length) {
    const ch = pattern[i];

    if (inCharClass) {
      if (ch === "\\") {
        i += i + 1 < pattern.length ? 2 : 1;
        continue;
      }
      if (ch === "]") {
        inCharClass = false;
        prevWasQuantifier = false;
        prevQuantifierWasLazy = false;
      }
      i += 1;
      continue;
    }

    if (ch === "\\") {
      if (i + 1 < pattern.length) {
        const next = pattern[i + 1];
        if (next !== undefined && next >= "1" && next <= "9") {
          return {
            ok: false,
            code: "UNSAFE_REGEX",
            reason: `Backreference "\\${next}" is not allowed in hook regexes.`,
          };
        }
        if (next === "k" && pattern[i + 2] === "<") {
          return {
            ok: false,
            code: "UNSAFE_REGEX",
            reason: 'Named backreference "\\k<...>" is not allowed in hook regexes.',
          };
        }
        prevWasQuantifier = false;
        prevQuantifierWasLazy = false;
        i += 2;
        continue;
      }
      i += 1;
      continue;
    }

    if (ch === "[") {
      inCharClass = true;
      prevWasQuantifier = false;
      prevQuantifierWasLazy = false;
      i += 1;
      continue;
    }

    if (ch === "(") {
      prevWasQuantifier = false;
      prevQuantifierWasLazy = false;

      if (pattern[i + 1] === "?") {
        const third = pattern[i + 2];
        const fourth = pattern[i + 3];

        if (third === "=" || third === "!") {
          return {
            ok: false,
            code: "UNSAFE_REGEX",
            reason: `Lookahead "(?${third}...)" is not allowed in hook regexes.`,
          };
        }

        if (third === "<" && (fourth === "=" || fourth === "!")) {
          return {
            ok: false,
            code: "UNSAFE_REGEX",
            reason: `Lookbehind "(?<${fourth}...)" is not allowed in hook regexes.`,
          };
        }

        if (third === ":") {
          groupStack.push({ hasQuantifier: false, hasAlternation: false });
          i += 3;
          continue;
        }

        if (third === "<") {
          const namedMatch = NAMED_CAPTURE_GROUP_REGEX.exec(pattern.slice(i));
          if (namedMatch !== null) {
            groupStack.push({ hasQuantifier: false, hasAlternation: false });
            i += namedMatch[0].length;
            continue;
          }
        }

        const modifierMatch = REGEXP_MODIFIER_GROUP_REGEX.exec(pattern.slice(i));
        if (modifierMatch !== null) {
          groupStack.push({ hasQuantifier: false, hasAlternation: false });
          i += modifierMatch[0].length;
          continue;
        }

        groupStack.push({ hasQuantifier: false, hasAlternation: false });
        i += 2;
        continue;
      }

      groupStack.push({ hasQuantifier: false, hasAlternation: false });
      i += 1;
      continue;
    }

    if (ch === ")") {
      prevWasQuantifier = false;
      prevQuantifierWasLazy = false;
      i += 1;

      const closed = groupStack.pop();
      if (closed !== undefined) {
        const parent = groupStack[groupStack.length - 1];
        if (parent !== undefined) {
          if (closed.hasQuantifier) {
            parent.hasQuantifier = true;
          }
          if (closed.hasAlternation) {
            parent.hasAlternation = true;
          }
        }

        if (
          (closed.hasQuantifier || closed.hasAlternation) &&
          hasFollowingRepeatingQuantifier(pattern, i)
        ) {
          return {
            ok: false,
            code: "UNSAFE_REGEX",
            reason:
              "Nested quantifier or quantified alternation group is not allowed (catastrophic backtracking / ReDoS risk).",
          };
        }
      }
      continue;
    }

    if (ch === "|") {
      const current = groupStack[groupStack.length - 1];
      if (current !== undefined) {
        current.hasAlternation = true;
      }
      prevWasQuantifier = false;
      prevQuantifierWasLazy = false;
      i += 1;
      continue;
    }

    if (ch === "+" || ch === "*") {
      if (prevWasQuantifier) {
        return {
          ok: false,
          code: "UNSAFE_REGEX",
          reason: "Consecutive quantifiers are not allowed in hook regexes.",
        };
      }
      const current = groupStack[groupStack.length - 1];
      if (current !== undefined) {
        current.hasQuantifier = true;
      }
      prevWasQuantifier = true;
      prevQuantifierWasLazy = false;
      i += 1;
      continue;
    }

    if (ch === "?") {
      if (prevWasQuantifier) {
        if (prevQuantifierWasLazy) {
          return {
            ok: false,
            code: "UNSAFE_REGEX",
            reason: "Consecutive quantifiers are not allowed in hook regexes.",
          };
        }
        prevQuantifierWasLazy = true;
        i += 1;
        continue;
      }
      prevWasQuantifier = true;
      prevQuantifierWasLazy = false;
      i += 1;
      continue;
    }

    if (ch === "{") {
      const braceMatch = BRACE_QUANTIFIER_REGEX.exec(pattern.slice(i));
      if (braceMatch !== null) {
        if (prevWasQuantifier) {
          return {
            ok: false,
            code: "UNSAFE_REGEX",
            reason: "Consecutive quantifiers are not allowed in hook regexes.",
          };
        }
        const minText = braceMatch[1];
        const maxText = braceMatch[2];
        const minVal = minText !== undefined ? Number(minText) : 0;
        const maxVal = maxText !== undefined && maxText.length > 0 ? Number(maxText) : undefined;

        if (
          minVal > MAX_REGEX_QUANTIFIER_BOUND ||
          (maxVal !== undefined && maxVal > MAX_REGEX_QUANTIFIER_BOUND)
        ) {
          return {
            ok: false,
            code: "UNSAFE_REGEX",
            reason: `Quantifier "${braceMatch[0]}" exceeds maximum bound of ${MAX_REGEX_QUANTIFIER_BOUND}.`,
          };
        }

        const current = groupStack[groupStack.length - 1];
        if (current !== undefined) {
          current.hasQuantifier = true;
        }
        prevWasQuantifier = true;
        prevQuantifierWasLazy = false;
        i += braceMatch[0].length;
        continue;
      }
    }

    prevWasQuantifier = false;
    prevQuantifierWasLazy = false;
    i += 1;
  }

  try {
    new RegExp(pattern, "i");
  } catch (error: unknown) {
    const detail = error instanceof Error ? error.message : String(error);
    return {
      ok: false,
      code: "INVALID_REGEX",
      reason: `Invalid regular expression syntax: ${detail}`,
    };
  }

  return { ok: true };
}
