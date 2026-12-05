import { type FunctionDeclaration, type Schema, Type } from "@google/genai";
import { VALID_TOOL_NAMES } from "../harness";
import {
  ATTRIBUTION_VERDICTS,
  COMPOSE_DECISIONS,
  LIBRARY_ACTIONS,
  LIBRARY_CONFIDENCES,
} from "./types";

function deepFreezeValue(value: unknown): void {
  if (typeof value !== "object" || value === null) {
    return;
  }
  if (!Object.isFrozen(value)) {
    Object.freeze(value);
  }
  if (Array.isArray(value)) {
    for (const item of value) {
      deepFreezeValue(item);
    }
    return;
  }
  for (const child of Object.values(value)) {
    deepFreezeValue(child);
  }
}

function deepFreeze<T>(value: T): T {
  deepFreezeValue(value);
  return value;
}

function createHarnessPatchSchema(options?: {
  readonly nullable?: boolean;
  readonly description?: string;
}): Schema {
  return {
    type: Type.OBJECT,
    ...(options?.nullable === true ? { nullable: true } : {}),
    ...(options?.description !== undefined ? { description: options.description } : {}),
    properties: {
      rationale: {
        type: Type.STRING,
        description: "Why this patch addresses observed behavior.",
      },
      system: {
        type: Type.STRING,
        nullable: true,
        description: "Updated system prompt, or null when unchanged.",
      },
      skillOps: {
        type: Type.ARRAY,
        items: {
          type: Type.OBJECT,
          properties: {
            op: {
              type: Type.STRING,
              enum: ["upsert", "delete"],
            },
            name: { type: Type.STRING },
            description: { type: Type.STRING, nullable: true },
            body: { type: Type.STRING, nullable: true },
          },
          required: ["op", "name"],
          propertyOrdering: ["op", "name", "description", "body"],
        },
      },
      hookOps: {
        type: Type.ARRAY,
        items: {
          type: Type.OBJECT,
          properties: {
            op: {
              type: Type.STRING,
              enum: ["upsert", "delete"],
            },
            id: { type: Type.STRING },
            event: {
              type: Type.STRING,
              enum: ["beforeFinish", "afterTool"],
              nullable: true,
            },
            requireToolCalled: {
              type: Type.ARRAY,
              nullable: true,
              items: {
                type: Type.STRING,
                enum: [...VALID_TOOL_NAMES],
              },
            },
            requireArtifactNames: {
              type: Type.ARRAY,
              nullable: true,
              items: { type: Type.STRING },
            },
            requireJsonKeys: {
              type: Type.OBJECT,
              nullable: true,
              properties: {
                artifact: { type: Type.STRING },
                keys: {
                  type: Type.ARRAY,
                  items: { type: Type.STRING },
                },
              },
              required: ["artifact", "keys"],
              propertyOrdering: ["artifact", "keys"],
            },
            blockReason: { type: Type.STRING, nullable: true },
            toolName: {
              type: Type.STRING,
              enum: [...VALID_TOOL_NAMES],
              nullable: true,
            },
            matchErrorRegex: { type: Type.STRING, nullable: true },
            appendHint: { type: Type.STRING, nullable: true },
          },
          required: ["op", "id"],
          propertyOrdering: [
            "op",
            "id",
            "event",
            "requireToolCalled",
            "requireArtifactNames",
            "requireJsonKeys",
            "blockReason",
            "toolName",
            "matchErrorRegex",
            "appendHint",
          ],
        },
      },
      customToolOps: {
        type: Type.ARRAY,
        items: {
          type: Type.OBJECT,
          properties: {
            op: {
              type: Type.STRING,
              enum: ["upsert", "delete"],
            },
            name: { type: Type.STRING },
            description: { type: Type.STRING, nullable: true },
            argsSchema: { type: Type.STRING, nullable: true },
            code: { type: Type.STRING, nullable: true },
          },
          required: ["op", "name"],
          propertyOrdering: ["op", "name", "description", "argsSchema", "code"],
        },
      },
    },
    required: ["rationale", "skillOps", "hookOps", "customToolOps"],
    propertyOrdering: ["rationale", "system", "skillOps", "hookOps", "customToolOps"],
  };
}

export const PROPOSE_RESPONSE_SCHEMA: Schema = deepFreeze<Schema>({
  type: Type.OBJECT,
  properties: {
    hypothesis: {
      type: Type.STRING,
      description: "Falsifiable behavioral hypothesis for this patch.",
    },
    patch: createHarnessPatchSchema(),
  },
  required: ["hypothesis", "patch"],
  propertyOrdering: ["hypothesis", "patch"],
});

export const COMPOSE_RESPONSE_SCHEMA: Schema = deepFreeze<Schema>({
  type: Type.OBJECT,
  properties: {
    decision: {
      type: Type.STRING,
      enum: [...COMPOSE_DECISIONS],
    },
    reasoning: {
      type: Type.STRING,
      description: "Observed behavioral rationale for the decision.",
    },
    patch: createHarnessPatchSchema({
      nullable: true,
      description: "Required when decision is SYNTHESIZE; otherwise null.",
    }),
  },
  required: ["decision", "reasoning"],
  propertyOrdering: ["decision", "reasoning", "patch"],
});

export const REFLECT_RESPONSE_SCHEMA: Schema = deepFreeze<Schema>({
  type: Type.OBJECT,
  properties: {
    adoptCandidate: { type: Type.BOOLEAN },
    adoptReasoning: {
      type: Type.STRING,
      description: "Behavioral comparison between base and final rollouts.",
    },
    attributions: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          changeId: { type: Type.STRING },
          verdict: {
            type: Type.STRING,
            enum: [...ATTRIBUTION_VERDICTS],
          },
          observation: { type: Type.STRING },
        },
        required: ["changeId", "verdict", "observation"],
        propertyOrdering: ["changeId", "verdict", "observation"],
      },
    },
    libraryAction: {
      type: Type.STRING,
      enum: [...LIBRARY_ACTIONS],
    },
    libraryEntry: {
      type: Type.OBJECT,
      nullable: true,
      properties: {
        cue: { type: Type.STRING },
        lesson: { type: Type.STRING },
        evidence: { type: Type.STRING },
        confidence: {
          type: Type.STRING,
          enum: [...LIBRARY_CONFIDENCES],
        },
      },
      required: ["cue", "lesson", "evidence", "confidence"],
      propertyOrdering: ["cue", "lesson", "evidence", "confidence"],
    },
  },
  required: ["adoptCandidate", "adoptReasoning", "attributions", "libraryAction"],
  propertyOrdering: [
    "adoptCandidate",
    "adoptReasoning",
    "attributions",
    "libraryAction",
    "libraryEntry",
  ],
});

export const IMPROVER_TOOL_NAMES = Object.freeze({
  PROPOSE: "submit_propose_output",
  COMPOSE: "submit_compose_output",
  REFLECT: "submit_reflect_output",
} as const);

export type ImproverToolName = (typeof IMPROVER_TOOL_NAMES)[keyof typeof IMPROVER_TOOL_NAMES];

export const IMPROVER_FUNCTION_DECLARATIONS: readonly FunctionDeclaration[] = deepFreeze<
  readonly FunctionDeclaration[]
>([
  {
    name: IMPROVER_TOOL_NAMES.PROPOSE,
    description:
      "Improver-only structured output tool for INV and DOM proposal roles. Submit the falsifiable hypothesis and candidate HarnessPatch.",
    parameters: PROPOSE_RESPONSE_SCHEMA,
  },
  {
    name: IMPROVER_TOOL_NAMES.COMPOSE,
    description:
      "Improver-only structured output tool for the Compose role. Submit the composition decision, observed behavioral reasoning, and optional synthesized HarnessPatch.",
    parameters: COMPOSE_RESPONSE_SCHEMA,
  },
  {
    name: IMPROVER_TOOL_NAMES.REFLECT,
    description:
      "Improver-only structured output tool for the Reflect role. Submit adoption verdict, causal attributions per changeId, and Domain Library curation decision.",
    parameters: REFLECT_RESPONSE_SCHEMA,
  },
]);
