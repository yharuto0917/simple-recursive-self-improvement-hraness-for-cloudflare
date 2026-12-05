export {
  getStaticCustomTool,
  listStaticCustomToolNames,
  STATIC_CUSTOM_TOOLS,
} from "./registry";
export type {
  CustomToolContext,
  CustomToolExecutionResult,
  StaticCustomTool,
} from "./types";

/**
 * Normalizes a static custom tool return value using the exact same JSON
 * roundtrip semantics as sandboxed execution (`undefined` -> `null`, drops
 * non-JSON properties, throws on circular/BigInt values).
 */
export function normalizeStaticToolOutput(raw: unknown): unknown {
  const normalized = raw === undefined ? null : raw;
  return JSON.parse(JSON.stringify(normalized)) as unknown;
}
