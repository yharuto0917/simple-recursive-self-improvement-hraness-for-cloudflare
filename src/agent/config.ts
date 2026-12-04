import {
  RUNTIME_CONFIG_LIMITS,
  type RunConfig,
  type RunConfigOverrides,
  type RunConfigPatch,
  validateRuntimeConfigPatch,
} from "../harness";
import {
  AGENT_CONSTANTS,
  type DomainConfigResponse,
  type DomainConfigRow,
  type RuntimeEnvVars,
} from "./types";

const UNSIGNED_INT_REGEX = /^\d+$/;

function resolveEnvModel(value: unknown, fallback: string): string {
  if (typeof value !== "string") {
    return fallback;
  }
  const trimmed = value.trim();
  if (RUNTIME_CONFIG_LIMITS.MODEL_NAME_REGEX.test(trimmed)) {
    return trimmed;
  }
  return fallback;
}

function parsePositiveIntegerFromEnv(value: unknown): number | null {
  if (typeof value === "number") {
    return Number.isSafeInteger(value) && value >= 1 ? value : null;
  }
  if (typeof value !== "string") {
    return null;
  }
  const trimmed = value.trim();
  if (!UNSIGNED_INT_REGEX.test(trimmed)) {
    return null;
  }
  const parsed = Number(trimmed);
  return Number.isSafeInteger(parsed) && parsed >= 1 ? parsed : null;
}

export function resolveDefaultConfig(env: RuntimeEnvVars): RunConfig {
  const solverModel = resolveEnvModel(env.SOLVER_MODEL, RUNTIME_CONFIG_LIMITS.DEFAULT_SOLVER_MODEL);
  const improverModel = resolveEnvModel(
    env.IMPROVER_MODEL,
    RUNTIME_CONFIG_LIMITS.DEFAULT_IMPROVER_MODEL,
  );
  const parsedTurns = parsePositiveIntegerFromEnv(env.MAX_TOOL_TURNS);
  const maxToolTurns =
    parsedTurns !== null &&
    parsedTurns >= RUNTIME_CONFIG_LIMITS.MIN_TOOL_TURNS &&
    parsedTurns <= RUNTIME_CONFIG_LIMITS.MAX_TOOL_TURNS
      ? parsedTurns
      : RUNTIME_CONFIG_LIMITS.DEFAULT_MAX_TOOL_TURNS;

  return {
    solverModel,
    improverModel,
    maxToolTurns,
  };
}

export function resolveLeaseTimeoutMs(env: RuntimeEnvVars): number {
  const parsedSeconds = parsePositiveIntegerFromEnv(env.RUN_LEASE_TIMEOUT_SECONDS);
  const seconds = parsedSeconds ?? AGENT_CONSTANTS.DEFAULT_RUN_LEASE_TIMEOUT_SECONDS;
  return seconds * 1_000;
}

export function toRunConfigOverrides(row: DomainConfigRow | undefined): RunConfigOverrides {
  return {
    solverModel: row?.solver_model ?? null,
    improverModel: row?.improver_model ?? null,
    maxToolTurns: row?.max_tool_turns ?? null,
  };
}

export function mergeDomainConfigOverrides(
  existing: RunConfigOverrides,
  patch: RunConfigPatch,
): RunConfigOverrides {
  return {
    solverModel: patch.solverModel !== undefined ? patch.solverModel : existing.solverModel,
    improverModel: patch.improverModel !== undefined ? patch.improverModel : existing.improverModel,
    maxToolTurns: patch.maxToolTurns !== undefined ? patch.maxToolTurns : existing.maxToolTurns,
  };
}

export function resolveEffectiveConfig(
  defaults: RunConfig,
  overrides: RunConfigOverrides,
  requestPatch?: RunConfigPatch,
): RunConfig {
  return {
    solverModel: requestPatch?.solverModel ?? overrides.solverModel ?? defaults.solverModel,
    improverModel: requestPatch?.improverModel ?? overrides.improverModel ?? defaults.improverModel,
    maxToolTurns: requestPatch?.maxToolTurns ?? overrides.maxToolTurns ?? defaults.maxToolTurns,
  };
}

export function buildDomainConfigResponse(
  domain: string,
  env: RuntimeEnvVars,
  overrides: RunConfigOverrides,
  updatedAt: string | null,
): DomainConfigResponse {
  const defaults = resolveDefaultConfig(env);
  const effective = resolveEffectiveConfig(defaults, overrides);
  return {
    domain,
    overrides,
    defaults,
    effective,
    updatedAt,
  };
}

export function validateTaskConfigPatch(
  config: RunConfigPatch | undefined,
): RunConfigPatch | undefined {
  if (config === undefined) {
    return undefined;
  }
  const validation = validateRuntimeConfigPatch(config, {
    allowNull: false,
    requireNonEmpty: false,
  });
  if (!validation.ok) {
    throw new Error(`Invalid task config: ${validation.message}`);
  }
  return validation.patch;
}

export function validateDomainConfigPatch(patch: RunConfigPatch): RunConfigPatch {
  const validation = validateRuntimeConfigPatch(patch, {
    allowNull: true,
    requireNonEmpty: true,
  });
  if (!validation.ok) {
    throw new Error(`Invalid domain config patch: ${validation.message}`);
  }
  return validation.patch;
}
