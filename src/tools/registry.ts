// BEGIN GENERATED STATIC TOOLS
import type { StaticCustomTool } from "./types";

export const STATIC_CUSTOM_TOOLS: Readonly<Record<string, StaticCustomTool>> = Object.freeze({});
// END GENERATED STATIC TOOLS

function compareStrings(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

export function getStaticCustomTool(
  name: string,
  registry: Readonly<Record<string, StaticCustomTool>> = STATIC_CUSTOM_TOOLS,
): StaticCustomTool | undefined {
  return Object.hasOwn(registry, name) ? registry[name] : undefined;
}

export function listStaticCustomToolNames(
  registry: Readonly<Record<string, StaticCustomTool>> = STATIC_CUSTOM_TOOLS,
): readonly string[] {
  return Object.keys(registry).sort(compareStrings);
}
