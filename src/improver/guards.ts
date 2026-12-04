import {
  type EvaluateReflectGuardsInput,
  LIBRARY_ENTRY_LIMITS,
  type ReflectGuardDecision,
  type RunDecision,
} from "./types";

export function evaluateReflectGuards(input: EvaluateReflectGuardsInput): ReflectGuardDecision {
  const { diff, baseRollout, finalRollout, reflect } = input;
  const guardReasons: string[] = [];

  const hasHurt = reflect.attributions.some((item) => item.verdict === "hurt");
  const hasHelped = reflect.attributions.some((item) => item.verdict === "helped");

  if (!diff.hasChanges) {
    guardReasons.push("Candidate harness has no diff changes compared to base harness.");
  }
  if (!reflect.adoptCandidate) {
    guardReasons.push("Reflect output set adoptCandidate=false.");
  }
  if (hasHurt) {
    guardReasons.push('Reflect attributions contain one or more "hurt" verdicts.');
  }
  if (!hasHelped) {
    guardReasons.push(
      'Reflect attributions contain no "helped" verdict (only no_effect/confounded or empty).',
    );
  }
  if (baseRollout.submitted && !finalRollout.submitted) {
    guardReasons.push(
      "Submission regression: base rollout submitted, but final rollout did not submit.",
    );
  }

  const adopted = guardReasons.length === 0;
  const decision: RunDecision = adopted ? "adopt" : "rollback";

  if (reflect.libraryAction !== "COMMIT") {
    return {
      decision,
      adopted,
      effectiveLibraryAction: "NO_ENTRY",
      effectiveLibraryEntry: null,
      guardReasons,
    };
  }

  const libraryGuardReasons: string[] = [];
  const entry = reflect.libraryEntry ?? null;

  if (entry === null) {
    libraryGuardReasons.push('Library COMMIT blocked: "libraryEntry" is missing or null.');
  } else {
    const emptyFields: string[] = [];
    if (entry.cue.trim().length === 0) {
      emptyFields.push("cue");
    }
    if (entry.lesson.trim().length === 0) {
      emptyFields.push("lesson");
    }
    if (entry.evidence.trim().length === 0) {
      emptyFields.push("evidence");
    }
    if (emptyFields.length > 0) {
      libraryGuardReasons.push(
        `Library COMMIT blocked: required libraryEntry field(s) are empty (${emptyFields.join(", ")}).`,
      );
    }

    if (entry.confidence === "low") {
      libraryGuardReasons.push(
        'Library COMMIT blocked: libraryEntry confidence "low" is not permitted.',
      );
    }

    if (entry.cue.length > LIBRARY_ENTRY_LIMITS.MAX_CUE_CHARS) {
      libraryGuardReasons.push(
        `Library COMMIT blocked: cue length (${entry.cue.length}) exceeds maximum of ${LIBRARY_ENTRY_LIMITS.MAX_CUE_CHARS} characters.`,
      );
    }
    if (entry.lesson.length > LIBRARY_ENTRY_LIMITS.MAX_LESSON_CHARS) {
      libraryGuardReasons.push(
        `Library COMMIT blocked: lesson length (${entry.lesson.length}) exceeds maximum of ${LIBRARY_ENTRY_LIMITS.MAX_LESSON_CHARS} characters.`,
      );
    }
    if (entry.evidence.length > LIBRARY_ENTRY_LIMITS.MAX_EVIDENCE_CHARS) {
      libraryGuardReasons.push(
        `Library COMMIT blocked: evidence length (${entry.evidence.length}) exceeds maximum of ${LIBRARY_ENTRY_LIMITS.MAX_EVIDENCE_CHARS} characters.`,
      );
    }
  }

  if (!hasHelped && !hasHurt) {
    libraryGuardReasons.push(
      'Library COMMIT blocked: attributions contain neither "helped" nor "hurt" (confounded/no_effect only).',
    );
  }

  if (libraryGuardReasons.length > 0 || entry === null) {
    return {
      decision,
      adopted,
      effectiveLibraryAction: "NO_ENTRY",
      effectiveLibraryEntry: null,
      guardReasons: [...guardReasons, ...libraryGuardReasons],
    };
  }

  return {
    decision,
    adopted,
    effectiveLibraryAction: "COMMIT",
    effectiveLibraryEntry: {
      cue: entry.cue,
      lesson: entry.lesson,
      evidence: entry.evidence,
      confidence: entry.confidence,
    },
    guardReasons,
  };
}
