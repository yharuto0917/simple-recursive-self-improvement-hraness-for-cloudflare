package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
)

const initialRegistryTemplate = `// BEGIN GENERATED STATIC TOOLS
import type { StaticCustomTool } from "./types";

export const STATIC_CUSTOM_TOOLS: Readonly<Record<string, StaticCustomTool>> = Object.freeze({});
// END GENERATED STATIC TOOLS

export function getStaticCustomTool(name: string): StaticCustomTool | undefined {
  return STATIC_CUSTOM_TOOLS[name];
}

export function listStaticCustomToolNames(): readonly string[] {
  return Object.keys(STATIC_CUSTOM_TOOLS);
}
`

func writeTempRegistry(t *testing.T, root string, content string) string {
	t.Helper()
	regPath := filepath.Join(root, "src", "tools", "registry.ts")
	if err := os.MkdirAll(filepath.Dir(regPath), 0o755); err != nil {
		t.Fatalf("mkdir registry dir: %v", err)
	}
	if err := os.WriteFile(regPath, []byte(content), 0o644); err != nil {
		t.Fatalf("write registry.ts: %v", err)
	}
	return regPath
}

func sampleCandidate(name string, code string) api.ToolCandidate {
	return api.ToolCandidate{
		Name:        name,
		Description: "Compute deterministic sum of numeric inputs.",
		ArgsSchema:  `{"values":"number[]"}`,
		Code:        code,
		CodeHash:    api.ComputeCodeHash(code),
		Stats: api.ToolCandidateStats{
			TotalCalls:    6,
			SuccessCalls:  5,
			FailureCalls:  1,
			AvgDurationMs: 14.2,
			HelpedRuns:    2,
		},
		Samples: []api.ToolInvocationSample{
			{
				ArgsJSON:   `{"values":[1,2,3],"note":"line1\nline2 \"quoted\" ` + "`backtick`" + ` ${tpl}"}`,
				OutputJSON: `{"sum":6,"count":3}`,
				RunID:      testRunID,
				CreatedAt:  "2026-12-05T01:00:00Z",
			},
			{
				ArgsJSON:   `{"truncated":`, // truncated invalid JSON (>4000 chars scenario)
				OutputJSON: `{"sum":0}`,
				RunID:      testRunID,
				CreatedAt:  "2026-12-05T01:01:00Z",
			},
		},
	}
}

func TestStaticToolIdentifierBijectiveAndSafe(t *testing.T) {
	t.Parallel()

	ids := map[string]string{}
	names := []string{"alpha", "a-b", "a_b", "a_d_b", "2fa-calc", "default", "class"}
	for _, n := range names {
		id := StaticToolIdentifier(n)
		if !strings.HasPrefix(id, "staticTool_") {
			t.Errorf("StaticToolIdentifier(%q) = %q, want staticTool_ prefix", n, id)
		}
		if prev, dup := ids[id]; dup {
			t.Errorf("identifier collision: %q and %q both map to %q", prev, n, id)
		}
		ids[id] = n
	}
}

func TestToolsCandidatesCommand(t *testing.T) {
	t.Parallel()

	code := `export function run(args, ctx) {
  const values = Array.isArray(args.values) ? args.values : [];
  return { sum: values.length, inputs: Object.keys(ctx.inputs).length };
}`
	cand := sampleCandidate("csv-sum", code)

	var seenMin, seenMax string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.URL.Path != "/domains/demo/tools/candidates" {
			http.Error(w, "unexpected route", http.StatusNotFound)
			return
		}
		seenMin = r.URL.Query().Get("minSuccesses")
		seenMax = r.URL.Query().Get("maxFailureRate")
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(api.ToolCandidatesResponse{
			Domain:     "demo",
			Candidates: []api.ToolCandidate{cand},
		})
	}))
	defer srv.Close()

	// Default flags omit query params and render table
	var stdout, stderr bytes.Buffer
	exitCode := Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "tools", "candidates",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if exitCode != ExitSuccess {
		t.Fatalf("tools candidates failed: code=%d stderr=%q", exitCode, stderr.String())
	}
	if seenMin != "" || seenMax != "" {
		t.Fatalf("expected empty query params when flags omitted, got min=%q max=%q", seenMin, seenMax)
	}
	out := stdout.String()
	for _, want := range []string{"TOOL", "SUCCESS", "FAIL", "RATE", "HELPED", "SAMPLES", "csv-sum", "83.3%", cand.CodeHash[:12]} {
		if !strings.Contains(out, want) {
			t.Fatalf("candidates output missing %q in:\n%s", want, out)
		}
	}

	// Explicit --max-failure-rate 0 and --min-successes 5 with --json
	stdout.Reset()
	stderr.Reset()
	exitCode = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "--json", "tools", "candidates",
		"--min-successes", "5", "--max-failure-rate", "0",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if exitCode != ExitSuccess {
		t.Fatalf("tools candidates --json failed: code=%d stderr=%q", exitCode, stderr.String())
	}
	if seenMin != "5" || seenMax != "0" {
		t.Fatalf("expected minSuccesses=5 & maxFailureRate=0, got min=%q max=%q", seenMin, seenMax)
	}
	var decoded api.ToolCandidatesResponse
	if err := json.Unmarshal(stdout.Bytes(), &decoded); err != nil {
		t.Fatalf("invalid candidates JSON: %v", err)
	}
	if len(decoded.Candidates) != 1 || decoded.Candidates[0].Name != "csv-sum" {
		t.Fatalf("unexpected decoded candidates: %+v", decoded)
	}
}

func TestToolsGraduateDryRunWriteAndIdempotentRegistry(t *testing.T) {
	t.Parallel()

	codeA := `export function run(args) {
  const nums = Array.isArray(args.values) ? args.values : [];
  let sum = 0;
  for (const item of nums) {
    if (typeof item === "number") {
      sum += item;
    }
  }
  return { sum, count: nums.length };
}`
	codeZ := `export async function run(args, ctx) {
  return {
    keys: Object.keys(ctx.inputs),
    hasArgs: Object.keys(args).length > 0,
  };
}`
	candAlpha := sampleCandidate("alpha", codeA)
	candCsv := sampleCandidate("csv-sum", codeA)
	candZebra := sampleCandidate("zebra_calc", codeZ)
	// Add a long-JSON sample to exercise chunked JSON.parse formatting (<100 cols).
	candZebra.Samples = []api.ToolInvocationSample{
		{
			ArgsJSON:   `{"longFieldOne":"` + strings.Repeat("a", 60) + `","longFieldTwo":"` + strings.Repeat("b", 60) + `"}`,
			OutputJSON: `{"keys":[],"hasArgs":true}`,
			RunID:      testRunID,
			CreatedAt:  "2026-12-05T01:02:00Z",
		},
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/domains/demo/tools/candidates" {
			http.Error(w, "not found", http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(api.ToolCandidatesResponse{
			Domain:     "demo",
			Candidates: []api.ToolCandidate{candAlpha, candCsv, candZebra},
		})
	}))
	defer srv.Close()

	repoRoot := t.TempDir()
	regPath := writeTempRegistry(t, repoRoot, initialRegistryTemplate)

	// 1. --dry-run does not write any files and outputs preview
	var stdout, stderr bytes.Buffer
	exitCode := Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "tools", "graduate", "csv-sum",
		"--repo-root", repoRoot, "--dry-run",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if exitCode != ExitSuccess {
		t.Fatalf("tools graduate --dry-run failed: code=%d stderr=%q", exitCode, stderr.String())
	}
	if _, err := os.Stat(filepath.Join(repoRoot, "src", "tools", "csv-sum.ts")); !os.IsNotExist(err) {
		t.Fatalf("--dry-run must not write src/tools/csv-sum.ts")
	}
	if !strings.Contains(stdout.String(), "staticTool_csv_d_sum") || !strings.Contains(stdout.String(), "Skipped 1 truncated or non-JSON") {
		t.Fatalf("unexpected dry-run preview:\n%s", stdout.String())
	}

	// 2. Graduate zebra_calc, then alpha, then csv-sum (out-of-order) -> verify alphabetical & Biome natural ordering
	for _, name := range []string{"zebra_calc", "alpha", "csv-sum"} {
		stdout.Reset()
		stderr.Reset()
		exitCode = Execute(context.Background(), []string{
			"--api-url", srv.URL, "--domain", "demo", "tools", "graduate", name,
			"--repo-root", repoRoot,
		}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
		if exitCode != ExitSuccess {
			t.Fatalf("tools graduate %s failed: code=%d stderr=%q", name, exitCode, stderr.String())
		}
	}

	// Verify generated files exist and contain zero `any` or `@ts-nocheck`
	for _, rel := range []string{
		"src/tools/alpha.ts",
		"src/tools/csv-sum.ts",
		"src/tools/zebra_calc.ts",
		"tests/tools/alpha.test.ts",
		"tests/tools/csv-sum.test.ts",
		"tests/tools/zebra_calc.test.ts",
		"src/tools/registry.ts",
	} {
		raw, err := os.ReadFile(filepath.Join(repoRoot, filepath.FromSlash(rel)))
		if err != nil {
			t.Fatalf("expected generated file %s: %v", rel, err)
		}
		text := string(raw)
		if strings.Contains(text, ": any") || strings.Contains(text, "as any") || strings.Contains(text, "@ts-nocheck") {
			t.Errorf("%s contains forbidden any/@ts-nocheck:\n%s", rel, text)
		}
	}

	// Verify registry.ts preserves helpers below marker and interleaves ./types alphabetically
	regBytes1, err := os.ReadFile(regPath)
	if err != nil {
		t.Fatalf("read registry.ts: %v", err)
	}
	regText1 := string(regBytes1)
	wantOrder := []string{
		`import { staticTool_alpha } from "./alpha";`,
		`import { staticTool_csv_d_sum } from "./csv-sum";`,
		`import type { StaticCustomTool } from "./types";`,
		`import { staticTool_zebra__calc } from "./zebra_calc";`,
	}
	lastPos := -1
	for _, line := range wantOrder {
		pos := strings.Index(regText1, line)
		if pos <= lastPos {
			t.Fatalf("registry import %q missing or out of order in:\n%s", line, regText1)
		}
		lastPos = pos
	}
	for _, wantProp := range []string{
		"  alpha: staticTool_alpha,",
		`  "csv-sum": staticTool_csv_d_sum,`,
		"  zebra_calc: staticTool_zebra__calc,",
		"export function getStaticCustomTool",
		"export function listStaticCustomToolNames",
	} {
		if !strings.Contains(regText1, wantProp) {
			t.Fatalf("registry.ts missing %q in:\n%s", wantProp, regText1)
		}
	}

	// 3. Idempotency: re-running `tools graduate alpha` yields byte-for-byte identical registry.ts
	stdout.Reset()
	exitCode = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "tools", "graduate", "alpha",
		"--repo-root", repoRoot,
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if exitCode != ExitSuccess {
		t.Fatalf("second tools graduate alpha failed: code=%d stderr=%q", exitCode, stderr.String())
	}
	regBytes2, err := os.ReadFile(regPath)
	if err != nil {
		t.Fatalf("re-read registry.ts: %v", err)
	}
	if string(regBytes2) != regText1 {
		t.Fatalf("registry.ts is not idempotent!\n--- before ---\n%s\n--- after ---\n%s", regText1, string(regBytes2))
	}

	// 4. Verify async tool signature wrapping and chunked JSON.parse in zebra_calc
	zebraTool, _ := os.ReadFile(filepath.Join(repoRoot, "src", "tools", "zebra_calc.ts"))
	if !strings.Contains(string(zebraTool), "async function runCustomTool(\n") {
		t.Fatalf("expected multi-line async runCustomTool signature in zebra_calc.ts:\n%s", string(zebraTool))
	}
	zebraTest, _ := os.ReadFile(filepath.Join(repoRoot, "tests", "tools", "zebra_calc.test.ts"))
	if !strings.Contains(string(zebraTest), `.join("")`) {
		t.Fatalf("expected chunked JSON.parse for long sample in zebra_calc.test.ts:\n%s", string(zebraTest))
	}
}

func TestToolsGraduateOpenPRWorkflowAndSafetyGates(t *testing.T) {
	t.Parallel()

	code := `export function run(args) { return { ok: Boolean(args) }; }`
	cand := sampleCandidate("csv-sum", code)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(api.ToolCandidatesResponse{
			Domain:     "demo",
			Candidates: []api.ToolCandidate{cand},
		})
	}))
	t.Cleanup(srv.Close)

	t.Run("happy path runs clean-check, branch, npm run check, commit, push, gh pr create", func(t *testing.T) {
		t.Parallel()
		repoRoot := t.TempDir()
		writeTempRegistry(t, repoRoot, initialRegistryTemplate)

		type cmdCall struct {
			name  string
			args  []string
			stdin string
		}
		var calls []cmdCall
		fakeRun := func(_ context.Context, _ string, stdin io.Reader, name string, args ...string) ([]byte, error) {
			var stdinStr string
			if stdin != nil {
				b, _ := io.ReadAll(stdin)
				stdinStr = string(b)
			}
			calls = append(calls, cmdCall{name: name, args: append([]string(nil), args...), stdin: stdinStr})

			if name == "git" && len(args) > 0 && args[0] == "status" {
				return []byte(""), nil
			}
			if name == "git" && len(args) > 0 && args[0] == "rev-parse" {
				return []byte("dev\n"), nil
			}
			if name == "gh" {
				return []byte("Warning: gh telemetry notice on stderr\nhttps://github.com/org/repo/pull/123\n"), nil
			}
			return []byte("ok\n"), nil
		}

		var stdout, stderr bytes.Buffer
		exitCode := Execute(context.Background(), []string{
			"--api-url", srv.URL, "--domain", "demo", "--json",
			"tools", "graduate", "csv-sum",
			"--repo-root", repoRoot, "--open-pr",
		}, Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			HTTPClient: srv.Client(),
			RunCommand: fakeRun,
		})
		if exitCode != ExitSuccess {
			t.Fatalf("--open-pr failed: code=%d stderr=%q", exitCode, stderr.String())
		}

		var res ToolGraduateResult
		if err := json.Unmarshal(stdout.Bytes(), &res); err != nil {
			t.Fatalf("invalid graduate JSON: %v", err)
		}
		if res.PRURL != "https://github.com/org/repo/pull/123" || res.Branch != "feat/graduate-tool-csv-sum" || res.BaseBranch != "dev" {
			t.Fatalf("unexpected graduate result: %+v", res)
		}

		// Verify exact command sequence and NO auto-merge / NO deploy
		wantCmds := []string{
			"git status --porcelain",
			"git rev-parse --abbrev-ref HEAD",
			"git checkout -b feat/graduate-tool-csv-sum",
			"npm run check",
			"git add -- src/tools/csv-sum.ts tests/tools/csv-sum.test.ts src/tools/registry.ts",
			"git commit -m",
			"git push -u origin feat/graduate-tool-csv-sum",
			"gh pr create --base dev --head feat/graduate-tool-csv-sum",
		}
		if len(calls) != len(wantCmds) {
			t.Fatalf("command call count = %d, want %d: %+v", len(calls), len(wantCmds), calls)
		}
		for i, prefix := range wantCmds {
			got := calls[i].name + " " + strings.Join(calls[i].args, " ")
			if !strings.HasPrefix(got, prefix) {
				t.Errorf("call[%d] = %q, want prefix %q", i, got, prefix)
			}
		}
		ghCall := calls[len(calls)-1]
		for _, wantBody := range []string{"csv-sum", cand.CodeHash, "83.3%", "2 runs", "mark-graduated"} {
			if !strings.Contains(ghCall.stdin, wantBody) {
				t.Errorf("PR body missing %q:\n%s", wantBody, ghCall.stdin)
			}
		}
	})

	t.Run("dirty working tree aborts BEFORE writing files", func(t *testing.T) {
		t.Parallel()
		repoRoot := t.TempDir()
		writeTempRegistry(t, repoRoot, initialRegistryTemplate)

		fakeRun := func(_ context.Context, _ string, _ io.Reader, name string, args ...string) ([]byte, error) {
			if name == "git" && len(args) > 0 && args[0] == "status" {
				return []byte(" M src/index.ts\n"), nil
			}
			return nil, errors.New("should not run after dirty tree")
		}

		var stdout, stderr bytes.Buffer
		exitCode := Execute(context.Background(), []string{
			"--api-url", srv.URL, "--domain", "demo",
			"tools", "graduate", "csv-sum",
			"--repo-root", repoRoot, "--open-pr",
		}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client(), RunCommand: fakeRun})
		if exitCode != ExitRuntimeError {
			t.Fatalf("expected exit 1 on dirty working tree, got %d", exitCode)
		}
		if _, err := os.Stat(filepath.Join(repoRoot, "src", "tools", "csv-sum.ts")); !os.IsNotExist(err) {
			t.Fatalf("dirty tree must abort BEFORE writing src/tools/csv-sum.ts")
		}
	})

	t.Run("npm run check failure stops BEFORE commit, push, and gh pr create", func(t *testing.T) {
		t.Parallel()
		repoRoot := t.TempDir()
		writeTempRegistry(t, repoRoot, initialRegistryTemplate)

		var sawCommitOrGH bool
		fakeRun := func(_ context.Context, _ string, _ io.Reader, name string, args ...string) ([]byte, error) {
			if name == "git" && len(args) > 0 && args[0] == "status" {
				return []byte(""), nil
			}
			if name == "git" && len(args) > 0 && args[0] == "rev-parse" {
				return []byte("dev\n"), nil
			}
			if name == "npm" {
				return []byte("TS2339: Property does not exist"), errors.New("exit status 1")
			}
			if name == "gh" || (name == "git" && len(args) > 0 && (args[0] == "commit" || args[0] == "push")) {
				sawCommitOrGH = true
			}
			return []byte("ok"), nil
		}

		var stdout, stderr bytes.Buffer
		exitCode := Execute(context.Background(), []string{
			"--api-url", srv.URL, "--domain", "demo",
			"tools", "graduate", "csv-sum",
			"--repo-root", repoRoot, "--open-pr",
		}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client(), RunCommand: fakeRun})
		if exitCode != ExitRuntimeError {
			t.Fatalf("expected exit 1 when npm run check fails, got %d", exitCode)
		}
		if sawCommitOrGH {
			t.Fatalf("must NOT run commit/push/gh pr create when npm run check fails")
		}
		if !strings.Contains(stderr.String(), "npm run check") {
			t.Fatalf("expected npm run check failure detail on stderr, got %q", stderr.String())
		}
	})

	t.Run("open-pr reads registry.ts AFTER git checkout -b from base branch", func(t *testing.T) {
		t.Parallel()
		repoRoot := t.TempDir()
		// Prior branch has a stale/different registry (empty); base branch `dev` already has `existing_base_tool`.
		regPath := writeTempRegistry(t, repoRoot, initialRegistryTemplate)
		baseRegistry, err := UpdateRegistryContent(initialRegistryTemplate, "existing_base_tool")
		if err != nil {
			t.Fatalf("prepare base registry: %v", err)
		}

		fakeRun := func(_ context.Context, _ string, _ io.Reader, name string, args ...string) ([]byte, error) {
			if name == "git" && len(args) > 0 && args[0] == "status" {
				return []byte(""), nil
			}
			if name == "git" && len(args) > 0 && args[0] == "rev-parse" {
				return []byte("other-feature-branch\n"), nil
			}
			if name == "git" && len(args) >= 4 && args[0] == "checkout" && args[1] == "-b" && args[3] == "dev" {
				// Simulate git checking out baseBranch (`dev`), replacing registry.ts on disk.
				if wErr := os.WriteFile(regPath, []byte(baseRegistry), 0o644); wErr != nil {
					return nil, wErr
				}
				return []byte("Switched to a new branch\n"), nil
			}
			if name == "gh" {
				return []byte("https://github.com/org/repo/pull/456\n"), nil
			}
			return []byte("ok\n"), nil
		}

		var stdout, stderr bytes.Buffer
		exitCode := Execute(context.Background(), []string{
			"--api-url", srv.URL, "--domain", "demo",
			"tools", "graduate", "csv-sum",
			"--repo-root", repoRoot, "--open-pr", "--base", "dev",
		}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client(), RunCommand: fakeRun})
		if exitCode != ExitSuccess {
			t.Fatalf("--open-pr cross-branch failed: code=%d stderr=%q", exitCode, stderr.String())
		}
		finalReg, err := os.ReadFile(regPath)
		if err != nil {
			t.Fatalf("read final registry.ts: %v", err)
		}
		if !strings.Contains(string(finalReg), "existing_base_tool") || !strings.Contains(string(finalReg), `"csv-sum"`) {
			t.Fatalf("expected registry.ts to preserve base branch tool AND add csv-sum, got:\n%s", string(finalReg))
		}
	})
}

func TestToolsMarkGraduatedAutoHashKeepFlagAndConflict(t *testing.T) {
	t.Parallel()

	toolCode := `export function run(args) { return { doubled: Number(args.n) * 2 }; }`
	expectedHash := api.ComputeCodeHash(toolCode)

	var lastReq api.MarkToolGraduatedRequest
	conflictMode := false

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/domains/demo/harness":
			_ = json.NewEncoder(w).Encode(api.HarnessResponse{
				Domain:        "demo",
				TotalVersions: 3,
				Current: api.CurrentHarnessInfo{
					Version: 3,
					Harness: api.HarnessTree{
						System: "Use doubler when doubling numbers.",
						Skills: map[string]api.HarnessSkill{},
						Hooks:  []api.HarnessHook{},
						CustomTools: map[string]api.HarnessCustomTool{
							"doubler": {
								Description: "Double a number",
								ArgsSchema:  `{"n":"number"}`,
								Code:        toolCode,
							},
						},
					},
				},
			})
		case r.Method == http.MethodPost && r.URL.Path == "/domains/demo/tools/doubler/mark-graduated":
			if conflictMode {
				w.WriteHeader(http.StatusConflict)
				_ = json.NewEncoder(w).Encode(api.APIErrorResponse{
					Error: api.APIErrorBody{
						Code:    api.ErrCodeConflict,
						Message: "active run in progress",
					},
				})
				return
			}
			lastReq = api.MarkToolGraduatedRequest{}
			if err := json.NewDecoder(r.Body).Decode(&lastReq); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			_ = json.NewEncoder(w).Encode(api.MarkToolGraduatedResponse{
				Domain:          "demo",
				ToolName:        "doubler",
				PreviousVersion: 3,
				NewVersion:      4,
				GraduatedAt:     "2026-12-05T02:00:00Z",
			})
		default:
			http.Error(w, "not found", http.StatusNotFound)
		}
	}))
	defer srv.Close()

	// 1. Auto-resolve codeHash from active harness (default removes custom tool)
	var stdout, stderr bytes.Buffer
	exitCode := Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo",
		"tools", "mark-graduated", "doubler",
		"--pr-url", "https://github.com/org/repo/pull/55",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if exitCode != ExitSuccess {
		t.Fatalf("mark-graduated auto-hash failed: code=%d stderr=%q", exitCode, stderr.String())
	}
	if lastReq.ExpectedCodeHash != expectedHash || lastReq.RemoveFromCustomTools == nil || !*lastReq.RemoveFromCustomTools || lastReq.PRURL != "https://github.com/org/repo/pull/55" {
		t.Fatalf("unexpected mark-graduated request: %+v", lastReq)
	}
	if !strings.Contains(stdout.String(), "v3 -> v4") || !strings.Contains(stdout.String(), "removed from customTools") {
		t.Fatalf("unexpected mark-graduated output:\n%s", stdout.String())
	}

	// 2. Explicit --code-hash + --keep-custom-tool + --json
	stdout.Reset()
	stderr.Reset()
	exitCode = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "--json",
		"tools", "mark-graduated", "doubler",
		"--code-hash", expectedHash, "--keep-custom-tool",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if exitCode != ExitSuccess {
		t.Fatalf("mark-graduated --keep-custom-tool failed: code=%d stderr=%q", exitCode, stderr.String())
	}
	if lastReq.RemoveFromCustomTools == nil || *lastReq.RemoveFromCustomTools {
		t.Fatalf("expected removeFromCustomTools=false with --keep-custom-tool, got %+v", lastReq)
	}
	var resp api.MarkToolGraduatedResponse
	if err := json.Unmarshal(stdout.Bytes(), &resp); err != nil {
		t.Fatalf("invalid mark-graduated JSON: %v", err)
	}
	if resp.NewVersion != 4 {
		t.Fatalf("unexpected response: %+v", resp)
	}

	// 3. 409 CONFLICT surfaces cleanly with exit 1
	conflictMode = true
	stdout.Reset()
	stderr.Reset()
	exitCode = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo",
		"tools", "mark-graduated", "doubler", "--code-hash", expectedHash,
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if exitCode != ExitRuntimeError {
		t.Fatalf("expected exit 1 on 409 CONFLICT, got %d", exitCode)
	}
	if !strings.Contains(stderr.String(), "CONFLICT") || !strings.Contains(stderr.String(), "active run in progress") {
		t.Fatalf("expected CONFLICT error on stderr, got %q", stderr.String())
	}
}

func TestToolsCommandValidationUsageErrors(t *testing.T) {
	t.Parallel()

	invalidCases := [][]string{
		{"tools", "unknown"},
		{"tools", "candidates", "--min-successes", "0"},
		{"tools", "candidates", "--min-successes", "101"},
		{"tools", "candidates", "--max-failure-rate", "-0.1"},
		{"tools", "candidates", "--max-failure-rate", "1.1"},
		{"tools", "graduate"},
		{"tools", "graduate", "registry"},
		{"tools", "graduate", "types"},
		{"tools", "graduate", "index"},
		{"tools", "graduate", "run_custom_tool"},
		{"tools", "graduate", "../escape"},
		{"tools", "graduate", "csv-sum", "--dry-run", "--open-pr"},
		{"tools", "graduate", "csv-sum", "--base", "-malicious"},
		{"tools", "graduate", "csv-sum", "--base", "bad..branch"},
		{"tools", "mark-graduated"},
		{"tools", "mark-graduated", "types"},
		{"tools", "mark-graduated", "csv-sum", "--code-hash", "not-hex"},
		{"tools", "mark-graduated", "csv-sum", "--pr-url", "ftp://bad"},
	}

	for _, args := range invalidCases {
		var stdout, stderr bytes.Buffer
		code := Execute(context.Background(), args, Dependencies{Stdout: &stdout, Stderr: &stderr})
		if code != ExitUsageError {
			t.Fatalf("args %v: expected exit 2, got %d (stderr=%q)", args, code, stderr.String())
		}
		if stdout.Len() != 0 {
			t.Fatalf("args %v: expected empty stdout, got %q", args, stdout.String())
		}
	}

	// `tools` with no args prints help and exits 0.
	var stdout, stderr bytes.Buffer
	code := Execute(context.Background(), []string{"tools"}, Dependencies{Stdout: &stdout, Stderr: &stderr})
	if code != ExitSuccess || !strings.Contains(stdout.String(), "Usage:") {
		t.Fatalf("tools help failed: code=%d stdout=%q stderr=%q", code, stdout.String(), stderr.String())
	}
}

func TestToolsGraduateBiomeComplianceWithRealBiome(t *testing.T) {
	// Smoke-test codegen edge cases: 0-param, 1-param, 2-param async, destructured params,
	// special characters in JSON samples, and all-truncated sample fallback.
	cases := []api.ToolCandidate{
		{
			Name:        "zero-param",
			Description: "Returns a fixed marker object.",
			ArgsSchema:  "{}",
			Code:        "export function run() {\n  return { ok: true };\n}",
			CodeHash:    api.ComputeCodeHash("export function run() {\n  return { ok: true };\n}"),
			Samples: []api.ToolInvocationSample{
				{ArgsJSON: "{broken", OutputJSON: "{}", RunID: testRunID},
			},
		},
		{
			Name:        "2fa_parser",
			Description: "Parses a long description exceeding one hundred columns to verify Biome-compliant property wrapping in generated TS files.",
			ArgsSchema:  `{"token":"string","strict":"boolean"}`,
			Code:        "export async function run(args = {}, ctx = {}) {\n  return { token: String(args.token ?? \"\"), count: Object.keys(ctx.inputs).length };\n}",
			CodeHash:    api.ComputeCodeHash("export async function run(args = {}, ctx = {}) {\n  return { token: String(args.token ?? \"\"), count: Object.keys(ctx.inputs).length };\n}"),
			Samples: []api.ToolInvocationSample{
				{
					ArgsJSON:   `{"token":"123456","strict":true}`,
					OutputJSON: `{"token":"123456","count":2}`,
					RunID:      testRunID,
					Inputs: map[string]string{
						"alpha.csv":      "id,value\n1,10\n",
						"long_batch.csv": "id,sku,unit_price_cents,qty,discount_bp\nORD-101,SKU-ALPHA,1299,3,500\nORD-102,SKU-BETA,4550,2,1250\n",
					},
				},
			},
		},
		{
			Name:        "normalize-invoice-line-items-v2",
			Description: "Normalizes ${currency} totals cleanly.",
			ArgsSchema:  `{"amount":"number","template":"${currency}"}`,
			Code:        "export function run(args) {\n  return { amount: Number(args.amount ?? 0) };\n}",
			CodeHash:    api.ComputeCodeHash("export function run(args) {\n  return { amount: Number(args.amount ?? 0) };\n}"),
			Samples: []api.ToolInvocationSample{
				{ArgsJSON: `{"amount":42,"tpl":"${currency}"}`, OutputJSON: `{"amount":42}`, RunID: testRunID},
			},
		},
		{
			Name:        "a-b-c-d-e-f-g-h-i-j-k-l-m-n-o-p-q-r-s-t-u-v-w-xy",
			Description: "Max 48-char hyphenated tool name stress test.",
			ArgsSchema:  `{}`,
			Code:        "export function run(args) {\n  return { ok: Boolean(args) };\n}",
			CodeHash:    api.ComputeCodeHash("export function run(args) {\n  return { ok: Boolean(args) };\n}"),
			Samples: []api.ToolInvocationSample{
				{ArgsJSON: `{}`, OutputJSON: `{"ok":true}`, RunID: testRunID},
			},
		},
	}

	reg := initialRegistryTemplate
	for _, c := range cases {
		toolSrc, err := RenderStaticToolFile(c)
		if err != nil {
			t.Fatalf("RenderStaticToolFile(%s): %v", c.Name, err)
		}
		if strings.Contains(toolSrc, ": any") || strings.Contains(toolSrc, "as any") {
			t.Errorf("generated %s contains forbidden any:\n%s", c.Name, toolSrc)
		}
		if strings.Contains(toolSrc, "${") {
			t.Errorf("generated %s contains unescaped ${ (triggers noTemplateCurlyInString):\n%s", c.Name, toolSrc)
		}
		if c.Name == "2fa_parser" && !strings.Contains(toolSrc, "ctx: CustomToolContext = { inputs: {} }") {
			t.Errorf("expected ctx = {} default parameter to normalize to { inputs: {} }:\n%s", toolSrc)
		}
		if c.Name == "a-b-c-d-e-f-g-h-i-j-k-l-m-n-o-p-q-r-s-t-u-v-w-xy" && !strings.Contains(toolSrc, ": StaticCustomTool =\n  {\n") {
			t.Errorf("expected 48-char tool export const header to wrap for Biome:\n%s", toolSrc)
		}
		testSrc, inc, skip, err := RenderStaticToolTestFile(c)
		if err != nil {
			t.Fatalf("RenderStaticToolTestFile(%s): %v", c.Name, err)
		}
		if c.Name == "2fa_parser" && (!strings.Contains(testSrc, "const inputs: Readonly<Record<string, string>> = {") || !strings.Contains(testSrc, "await tool.run(args, { inputs });")) {
			t.Errorf("expected 2fa_parser test to bind recorded inputs:\n%s", testSrc)
		}
		if c.Name == "zero-param" && (inc != 0 || skip != 1 || !strings.Contains(testSrc, "is registered in STATIC_CUSTOM_TOOLS")) {
			t.Errorf("zero-param test expectations failed: inc=%d skip=%d\n%s", inc, skip, testSrc)
		}
		if strings.Contains(testSrc, ",,") {
			t.Errorf("generated test for %s contains double comma:\n%s", c.Name, testSrc)
		}
		if strings.Contains(testSrc, "${") {
			t.Errorf("generated test for %s contains unescaped ${:\n%s", c.Name, testSrc)
		}
		if !strings.Contains(testSrc, " as tool } from ") {
			t.Errorf("generated test for %s should alias import as `tool`:\n%s", c.Name, testSrc)
		}
		reg, err = UpdateRegistryContent(reg, c.Name)
		if err != nil {
			t.Fatalf("UpdateRegistryContent(%s): %v", c.Name, err)
		}
	}
	// Verify idempotency even with wrapped 48-char registry entries
	reg2, err := UpdateRegistryContent(reg, "a-b-c-d-e-f-g-h-i-j-k-l-m-n-o-p-q-r-s-t-u-v-w-xy")
	if err != nil {
		t.Fatalf("idempotent UpdateRegistryContent(48-char): %v", err)
	}
	if reg2 != reg {
		t.Errorf("registry update not idempotent for 48-char tool:\n--- before ---\n%s\n--- after ---\n%s", reg, reg2)
	}
	if !strings.Contains(reg, `"2fa_parser": staticTool_2fa__parser,`) || !strings.Contains(reg, `"zero-param": staticTool_zero_d_param,`) {
		t.Errorf("unexpected registry output:\n%s", reg)
	}
}
