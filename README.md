# Simple Recursive Self-Improvement Harness for Cloudflare (`harness-squared-cf`)

[English](README.md) | [日本語](README.ja.md)

A domain-scoped recursive self-improvement harness built on Cloudflare Workers, Durable Objects, Cloudflare Workflows, and `@cloudflare/sandbox`. It executes tasks with an LLM solver, proposes and probes harness improvements (invariant vs. domain-specific branches), composes winning variants, reflects on outcomes, and supports graduating validated sandbox custom tools into static TypeScript.

## Architecture Overview

- **`DomainHarnessAgent` (`src/agent/`)**: Durable Object (via `agents` SDK) that manages per-domain state: active harness versions, run records, reflection library lessons, runtime config overrides, and custom tool execution statistics.
- **`HarnessWorkflow` (`src/workflow/`)**: 6-step recursive self-improvement workflow (`AgentWorkflow`):
  1. `base-rollout`: Executes the task using the current base harness.
  2. `propose`: Sequentially proposes invariant (`inv`) and domain-specific (`dom`) improvements (sequentially ordered to warm Gemini implicit prefix caching).
  3. `probe`: Evaluates changed proposals in parallel (`probe-inv`, `probe-dom`).
  4. `compose`: Merges or selects the best candidate harness (with a `KEEP_BASE` fast path when no improvement is needed).
  5. `final-rollout`: Executes the composed candidate harness.
  6. `reflect` & commit: Extracts lessons into the domain library and atomically commits the run and new harness version.
- **`ToolSandbox` (`src/sandbox/`)**: Isolated container runtime powered by `@cloudflare/sandbox` and Cloudflare Containers (`Dockerfile`) with AST allowlist guards (`src/harness/ast-guard.ts`) for safely running LLM-authored JavaScript tools and tracking graduation candidates.
- **Go CLI & Interactive TUI (`cli/`)**: `cf-rsi-harness` built with Go, Cobra, and Bubble Tea v2 for enqueueing runs, inspecting diffs/libraries, managing config, graduating sandbox tools to static TypeScript, and monitoring runs in a live TUI dashboard.

## Tech Stack

- **Runtime & Infrastructure**: Cloudflare Workers, Durable Objects (SQLite), Cloudflare Workflows, Cloudflare Containers (`@cloudflare/sandbox`)
- **Backend & AI**: TypeScript, Hono, `@google/genai`, `agents`, `acorn`, `zod`
- **CLI / TUI**: Go 1.26, Cobra, Bubble Tea v2, Lip Gloss v2
- **Tooling & Testing**: Wrangler, Vitest (`@cloudflare/vitest-plugin`), Biome

## Prerequisites

- Node.js 22+ and npm (or pnpm)
- Cloudflare account with Workers, Durable Objects, Workflows, and Containers enabled (for deployment / container sandbox)
- Gemini API key (`GEMINI_API_KEY`)
- Go 1.26+ (if building `cli/cf-rsi-harness` from source)

## Setup & Local Development

1. **Install dependencies**:
   ```bash
   npm install
   ```

2. **Configure environment variables**:
   Copy `.dev.vars.example` to `.dev.vars` and set your `GEMINI_API_KEY`:
   ```bash
   cp .dev.vars.example .dev.vars
   ```
   `.dev.vars` example:
   ```dotenv
   GEMINI_API_KEY="your-gemini-api-key"

   # Optional overrides for wrangler.jsonc vars:
   # SOLVER_MODEL="gemini-4-hydrogen"
   # IMPROVER_MODEL="gemini-4-hydrogen"
   # MAX_TOOL_TURNS="12"
   ```

3. **Start the local Workers dev server**:
   ```bash
   npm run dev
   ```
   By default, Wrangler serves the API at `http://127.0.0.1:8787`.

4. **Deploy to Cloudflare**:
   Set the required secret and deploy:
   ```bash
   npx wrangler secret put GEMINI_API_KEY
   npm run deploy
   ```

## HTTP API Endpoints

All endpoints are scoped by `:domain` (`src/index.ts`):

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/domains/:domain/tasks` | Enqueue a task run |
| `GET` | `/domains/:domain/runs` | List runs for a domain |
| `GET` | `/domains/:domain/runs/:runId` | Get run status, metrics, and optional step payloads |
| `GET` | `/domains/:domain/harness` | Get active harness and version history |
| `GET` | `/domains/:domain/library` | List accumulated reflection lessons |
| `GET` | `/domains/:domain/config` | Get effective runtime config and overrides |
| `PATCH` | `/domains/:domain/config` | Update domain-level runtime config overrides |
| `GET` | `/domains/:domain/tools/candidates` | List custom sandbox tools eligible for graduation |
| `POST` | `/domains/:domain/tools/:toolName/mark-graduated` | Mark a custom tool as graduated |

## CLI & TUI (`cf-rsi-harness`)

`cf-rsi-harness` is a Go CLI and interactive TUI dashboard for operating the Workers HTTP API, monitoring runs, inspecting harness diffs, managing domain config, and graduating validated sandbox tools into static TypeScript.

### Build & Run

```bash
cd cli
go build -o bin/cf-rsi-harness ./cmd/cf-rsi-harness

# Or run directly without building a binary
go run ./cmd/cf-rsi-harness --help
```

### Global Flags, Precedence & Exit Codes

Flags take precedence over environment variables, which take precedence over defaults (`Flag > Env > Default`):

| Flag | Short | Env Variable | Default | Description |
| --- | --- | --- | --- | --- |
| `--api-url` | `-u` | `HARNESS_API_URL` | `http://127.0.0.1:8787` | Workers HTTP API base URL |
| `--domain` | `-d` | `HARNESS_DOMAIN` | `default` | Target domain name |
| `--json` | `-j` | — | `false` | Output formatted JSON to stdout (not supported on `tui` or `run --watch`) |
| `--timeout` | `-t` | `HARNESS_TIMEOUT` | `30s` | Per-request HTTP timeout |

Exit codes:
- `0`: Success (or run `completed` when using `run --wait`)
- `1`: Runtime, network, API error, or run `failed` when using `run --wait`
- `2`: Invalid CLI arguments, flags, or input validation error

### Subcommands & Examples

#### 1. `run` — Enqueue a task run

```bash
# Enqueue with an inline prompt and wait until completion
cf-rsi-harness run --prompt "Analyze sales.csv and summarize anomalies" \
  --file data/sales.csv=samples/sales.csv \
  --wait

# Read prompt from a file (or "-" for stdin), attach a directory of files, and watch in TUI
cf-rsi-harness run --prompt-file task.md --files-dir ./inputs --watch

# Override models or tool turns for this single run only
cf-rsi-harness run --task-id my-task-01 --prompt "..." \
  --solver-model gemini-4-neon --improver-model gemini-4-carbon --max-tool-turns 16
```

Key flags:
- `--task-id`: Custom task identifier (default: `task-YYYYMMDD-HHMMSS`)
- `--prompt` / `--prompt-file`: Prompt string or file path (`-` reads stdin; mutually exclusive)
- `--file <virtual-name>=<local-path>`: Attach input file (repeatable)
- `--files-dir <dir>`: Recursively attach files (skips hidden files and symlinks)
- `--solver-model`, `--improver-model`, `--max-tool-turns` (`1..30`): Per-run overrides
- `--wait`: Poll until completion (exits `0` on `completed`, `1` on `failed`)
- `--watch` (`-w`): Enqueue and immediately open the interactive TUI pinned to the new run (requires a TTY)
- `--poll-interval`: Polling interval for `--wait` and `--watch` (default: `2s`)

#### 2. `runs` — List runs and inspect details

```bash
# List recent runs (1..100)
cf-rsi-harness runs --limit 20

# Inspect a specific run, including persisted workflow step payloads
cf-rsi-harness runs get <runId> --steps
```

#### 3. `harness` & `library` — Inspect harness versions, diffs & lessons

```bash
# Show active harness and recent versions
cf-rsi-harness harness --limit 20

# Show colored diff for a specific harness version
cf-rsi-harness harness --diff 5

# Include full harness trees for historical versions
cf-rsi-harness harness --include-harness --json

# List accumulated reflection lessons
cf-rsi-harness library --limit 50
```

#### 4. `config` — Inspect or override domain runtime settings

```bash
# View defaults, overrides, and effective config
cf-rsi-harness config get

# Set domain-level overrides
cf-rsi-harness config set --solver-model gemini-4-neon --max-tool-turns 16

# Reset specific overrides (or omit flags to reset all overrides back to defaults)
cf-rsi-harness config reset --solver-model
cf-rsi-harness config reset
```

#### 5. `tools` — Graduate sandbox custom tools to static TypeScript

The `tools` subcommands implement the DO-to-static-TypeScript graduation pipeline:

```bash
# 1. List eligible custom tools in the domain
cf-rsi-harness tools candidates --min-successes 5 --max-failure-rate 0.1

# 2. Preview generated files without writing to disk
cf-rsi-harness tools graduate <toolName> --dry-run

# 3. Generate src/tools/<toolName>.ts, tests/tools/<toolName>.test.ts, and update src/tools/registry.ts
cf-rsi-harness tools graduate <toolName> --repo-root .

# 4. Optionally create a branch, run static checks (Biome + tsc), commit, push, and open a PR via `gh`
cf-rsi-harness tools graduate <toolName> --open-pr --base dev --include-samples --run-generated-tests

# 5. After the PR is merged & deployed, synchronize the DO HarnessTree
cf-rsi-harness tools mark-graduated <toolName> --pr-url https://github.com/org/repo/pull/123
```

Notes:
- `tools graduate --include-samples` embeds recorded DO invocation samples into the generated Vitest file (opt-in so you can review for PII/secrets first).
- `tools mark-graduated` automatically reads `// Source-Code-Hash: <sha256>` from `src/tools/<toolName>.ts` unless `--code-hash` is provided, and removes the tool from DO `customTools` unless `--keep-custom-tool` is passed.

#### 6. `tui` — Interactive Terminal Dashboard

Launch the Bubble Tea v2 dashboard (requires an interactive TTY):

```bash
cf-rsi-harness tui
cf-rsi-harness tui --domain default --run-id <runId> --poll-interval 2s
```

**Tabs & Subtabs:**
- `[1] Runs`: Run list + detail pane with 6 subtabs (`Overview`, `Base`, `INV`, `DOM`, `Compose`, `Final`)
- `[2] Harness`: Harness version history + detail pane with 5 subtabs (`Diff`, `System`, `Skills`, `Hooks`, `Tools` — lazily fetches graduation candidates)
- `[3] Library`: Accumulated reflection lessons list + detail pane

**Keybindings:**
- `1` / `2` / `3`: Switch main tabs (`Runs` / `Harness` / `Library`)
- `Tab`: Toggle focus between list pane and detail pane
- `Enter`: Select item and focus detail pane
- `[` / `h` and `]` / `l`: Switch subtabs (in `Runs` and `Harness`)
- `j` / `↓` and `k` / `↑`: Move selection (list pane) or scroll line-by-line (detail pane)
- `Space` / `PgDn`, `PgUp`, `Ctrl+D`, `Ctrl+U`: Page / half-page scroll
- `r`: Refresh all domain data immediately
- `m`: Open the Config modal (`Tab`/`↓`, `Shift+Tab`/`↑` to navigate fields, `Ctrl+R` to reset, `Enter` to save, `Esc` to close)
- `?`: Toggle help overlay (`Esc` to close)
- `q`: Quit TUI

## Testing, Linting & Typechecking

```bash
# Run Biome lint & format check
npm run lint

# Format code with Biome
npm run format

# Generate Wrangler types and run TypeScript typechecks
npm run typecheck

# Run all Vitest tests (unit + workers)
npm test

# Run unit tests or Workers integration tests individually
npm run test:unit
npm run test:workers

# Run full check (lint + typecheck + test)
npm run check
```

For the Go CLI:

```bash
cd cli && go test ./...
```

## Project Structure

```text
.
├── src/
│   ├── index.ts          # Hono router & Worker/DO/Workflow exports
│   ├── agent/            # DomainHarnessAgent Durable Object & persistence
│   ├── workflow/         # HarnessWorkflow 6-step orchestration
│   ├── executor/         # Solver execution, compaction, trajectory & tools
│   ├── improver/         # Proposal, composition & reflection logic
│   ├── harness/          # Harness schema, diffing, AST guard & hooks
│   ├── sandbox/          # ToolSandbox (@cloudflare/sandbox) container runner
│   ├── tools/            # Static TypeScript tool registry
│   ├── http/             # HTTP handlers, middleware & validators
│   └── llm/              # Gemini API client, usage & error handling
├── cli/                  # Go CLI & Bubble Tea v2 TUI (cf-rsi-harness)
├── tests/                # Vitest unit & Workers integration/E2E tests
├── Dockerfile            # Container image for @cloudflare/sandbox
└── wrangler.jsonc        # Cloudflare Workers, DO, Workflows & Containers config
```

## License

[Apache License 2.0](LICENSE)
