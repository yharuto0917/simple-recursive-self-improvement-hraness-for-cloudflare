import { createInitialHarness } from "../harness";
import type { CountRow } from "./types";

export type SqlParam = string | number | boolean | null;

export type SqlQueryFn = <T = Record<string, SqlParam>>(
  strings: TemplateStringsArray,
  ...values: SqlParam[]
) => T[];

export function initializeAgentSchemaAndSeed(sql: SqlQueryFn, nowIso: string): boolean {
  sql`
    CREATE TABLE IF NOT EXISTS harness_versions (
      version INTEGER PRIMARY KEY,
      parent_version INTEGER REFERENCES harness_versions(version),
      source_run_id TEXT,
      is_active INTEGER NOT NULL DEFAULT 0 CHECK (is_active IN (0, 1)),
      harness_json TEXT NOT NULL,
      edits_md TEXT NOT NULL DEFAULT '',
      edits_json TEXT NOT NULL DEFAULT '[]',
      created_at TEXT NOT NULL
    )
  `;

  sql`
    CREATE UNIQUE INDEX IF NOT EXISTS idx_harness_single_active
      ON harness_versions((1)) WHERE is_active = 1
  `;

  sql`
    CREATE TABLE IF NOT EXISTS library_entries (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      entry_id TEXT NOT NULL UNIQUE,
      source_run_id TEXT NOT NULL UNIQUE,
      harness_version_before INTEGER NOT NULL,
      harness_version_after INTEGER,
      cue TEXT NOT NULL,
      lesson TEXT NOT NULL,
      evidence TEXT NOT NULL,
      confidence TEXT NOT NULL CHECK (confidence IN ('high', 'medium', 'low')),
      created_at TEXT NOT NULL
    )
  `;

  sql`
    CREATE INDEX IF NOT EXISTS idx_library_rank
      ON library_entries(confidence, created_at DESC, id DESC)
  `;

  sql`
    CREATE TABLE IF NOT EXISTS domain_config (
      id INTEGER PRIMARY KEY CHECK (id = 1),
      solver_model TEXT,
      improver_model TEXT,
      max_tool_turns INTEGER CHECK (max_tool_turns IS NULL OR (max_tool_turns >= 1 AND max_tool_turns <= 30)),
      updated_at TEXT NOT NULL
    )
  `;

  sql`
    CREATE TABLE IF NOT EXISTS runs (
      seq INTEGER PRIMARY KEY AUTOINCREMENT,
      run_id TEXT NOT NULL UNIQUE,
      task_id TEXT NOT NULL,
      status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'failed')),
      workflow_id TEXT UNIQUE,
      input_json TEXT NOT NULL,
      solver_model TEXT NOT NULL,
      improver_model TEXT NOT NULL,
      max_tool_turns INTEGER NOT NULL CHECK (max_tool_turns >= 1 AND max_tool_turns <= 30),
      token_usage_json TEXT,
      base_harness_version INTEGER,
      final_harness_version INTEGER,
      compose_decision TEXT CHECK (compose_decision IN ('KEEP_BASE', 'ADOPT_INV', 'ADOPT_DOM', 'SYNTHESIZE')),
      decision TEXT CHECK (decision IN ('adopt', 'keep_base', 'rollback')),
      adopted INTEGER NOT NULL DEFAULT 0 CHECK (adopted IN (0, 1)),
      library_action TEXT CHECK (library_action IN ('COMMIT', 'NO_ENTRY')),
      deliverable_json TEXT,
      reflection_json TEXT,
      current_step TEXT,
      dispatch_attempts INTEGER NOT NULL DEFAULT 0,
      error_message TEXT,
      created_at TEXT NOT NULL,
      started_at TEXT,
      lease_expires_at INTEGER,
      completed_at TEXT,
      updated_at TEXT NOT NULL
    )
  `;

  sql`
    CREATE UNIQUE INDEX IF NOT EXISTS idx_runs_single_running
      ON runs((1)) WHERE status = 'running'
  `;

  sql`
    CREATE INDEX IF NOT EXISTS idx_runs_fifo_queued
      ON runs(seq ASC) WHERE status = 'queued'
  `;

  sql`
    CREATE INDEX IF NOT EXISTS idx_runs_task_id
      ON runs(task_id, seq DESC)
  `;

  sql`
    CREATE TABLE IF NOT EXISTS run_steps (
      run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
      step_name TEXT NOT NULL,
      payload_json TEXT NOT NULL,
      created_at TEXT NOT NULL,
      PRIMARY KEY (run_id, step_name)
    )
  `;

  sql`
    CREATE TABLE IF NOT EXISTS custom_tool_invocations (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
      tool_name TEXT NOT NULL,
      code_hash TEXT NOT NULL,
      args_json TEXT NOT NULL,
      ok INTEGER NOT NULL CHECK (ok IN (0, 1)),
      output_json TEXT,
      error TEXT,
      duration_ms INTEGER NOT NULL,
      created_at TEXT NOT NULL
    )
  `;

  sql`
    CREATE INDEX IF NOT EXISTS idx_custom_tool_invocations_lookup
      ON custom_tool_invocations(tool_name, code_hash, id DESC)
  `;

  sql`
    CREATE TABLE IF NOT EXISTS custom_tool_stats (
      tool_name TEXT NOT NULL,
      code_hash TEXT NOT NULL,
      total_calls INTEGER NOT NULL DEFAULT 0,
      success_calls INTEGER NOT NULL DEFAULT 0,
      failure_calls INTEGER NOT NULL DEFAULT 0,
      total_duration_ms INTEGER NOT NULL DEFAULT 0,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL,
      PRIMARY KEY (tool_name, code_hash)
    )
  `;

  sql`
    INSERT OR IGNORE INTO custom_tool_stats (
      tool_name,
      code_hash,
      total_calls,
      success_calls,
      failure_calls,
      total_duration_ms,
      created_at,
      updated_at
    )
    SELECT
      tool_name,
      code_hash,
      COUNT(*) AS total_calls,
      COALESCE(SUM(CASE WHEN ok = 1 THEN 1 ELSE 0 END), 0) AS success_calls,
      COALESCE(SUM(CASE WHEN ok = 0 THEN 1 ELSE 0 END), 0) AS failure_calls,
      COALESCE(SUM(duration_ms), 0) AS total_duration_ms,
      MIN(created_at) AS created_at,
      MAX(created_at) AS updated_at
    FROM custom_tool_invocations
    GROUP BY tool_name, code_hash
  `;

  const versionCountRows = sql<CountRow>`
    SELECT COUNT(*) AS count FROM harness_versions
  `;
  const versionCount = Number(versionCountRows[0]?.count ?? 0);
  if (versionCount === 0) {
    const initialHarnessJson = JSON.stringify(createInitialHarness());
    sql`
      INSERT OR IGNORE INTO harness_versions (
        version,
        parent_version,
        source_run_id,
        is_active,
        harness_json,
        edits_md,
        edits_json,
        created_at
      ) VALUES (1, NULL, NULL, 1, ${initialHarnessJson}, '', '[]', ${nowIso})
    `;
  }

  const pendingRows = sql<{ readonly run_id: string }>`
    SELECT run_id FROM runs WHERE status IN ('running', 'queued') LIMIT 1
  `;
  return pendingRows.length > 0;
}
