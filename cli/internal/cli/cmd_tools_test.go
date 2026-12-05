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
	"os/exec"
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
		ArgsSchema:  `{"type":"object","properties":{"values":{"type":"array","items":{"type":"number"}}},"required":["values"]}`,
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

func TestValidateGeneratedToolCodeRejectsUnsafePatternsAndDirectives(t *testing.T) {
	t.Parallel()

	unsafeSnippets := []struct {
		name string
		code string
	}{
		{"ts-ignore", "// @ts-ignore\nexport function run() { return 1; }"},
		{"ts-expect-error", "// @ts-expect-error\nexport function run() { return 1; }"},
		{"ts-nocheck", "// @ts-nocheck\nexport function run() { return 1; }"},
		{"biome-ignore", "// biome-ignore lint/suspicious/noExplicitAny: x\nexport function run() { return 1; }"},
		{"globalThis", `export function run() { return globalThis["fetch"]; }`},
		{"process", `export function run() { return process["env"]; }`},
		{"spread process", `export function run() { return { ...process }; }`},
		{"eval", `export function run() { return eval("1+1"); }`},
		{"Function", `export function run() { return Function("return 1")(); }`},
		{"require", `export function run() { return require("fs"); }`},
		{"fetch", `export function run() { return fetch("https://example.com"); }`},
		{"WebSocket", `export function run() { return new WebSocket("wss://example.com"); }`},
		{"Reflect", `export function run() { return Reflect.get({}, "a"); }`},
		{"Proxy", `export function run() { return new Proxy({}, {}); }`},
		{"Buffer", `export function run() { return Buffer.from("hi"); }`},
		{"window", `export function run() { return window; }`},
		{"self", `export function run() { return self; }`},
		{"global", `export function run() { return global; }`},
		{"setTimeout", `export function run() { return setTimeout(() => {}, 0); }`},
		{"setInterval", `export function run() { return setInterval(() => {}, 0); }`},
		{"arguments", `export function run() { return arguments[0]; }`},
		{"with", `export function run(args) { with (args) { return 1; } }`},
		{"debugger", `export function run() { debugger; return 1; }`},
		{"class", `class Evil {} export function run() { return new Evil(); }`},
		{"import.meta", `export function run() { return import.meta.url; }`},
		{"dynamic import", `export async function run() { return await import("fs"); }`},
		{"static import", "import fs from \"fs\";\nexport function run() { return fs; }"},
		{"comment-prefixed import", `/* hi */ import fs from "node:fs"; export function run() { return fs; }`},
		{"re-export star", `export * from "node:fs"; export function run() { return 1; }`},
		{"re-export named", `export { execSync } from "node:child_process"; export function run() { return 1; }`},
		{"re-export multiline", "export {\n  x,\n} from \"node:fs\";\nexport function run() { return 1; }"},
		{"unicode escape eval", `export function run() { return ev\u0061l("1+1"); }`},
		{"unicode escape braced", `export function run() { return ev\u{61}l("1+1"); }`},
		{"unicode escape globalThis", `export function run() { return gl\u006fbalThis; }`},
		{"unicode escape process", `export function run() { return pro\u0063ess; }`},
		{"computed call", `export function run() { return []["filter"]["con"+"structor"]("return pr"+"ocess")(); }`},
		{"computed optional call", `export function run() { return []["filter"]["con"+"structor"]?.("return 1")(); }`},
		{"computed tagged template", "export function run() { return [][\"filter\"][\"con\"+\"structor\"]`return 1`(); }"},
		{"sequence computed call", `export function run() { return (0, []["filter"]["con"+"structor"])("return 1")(); }`},
		{"paren computed call with inner parens", `export function run() { return ([]["filter"][("con"+"structor")])("return 1")(); }`},
		{"return paren computed call", `export function run() { return([]["filter"]["con"+"structor"])("return 1")(); }`},
		{"Object.defineProperty", `export function run() { return Object.defineProperty({}, "a", { value: 1 }); }`},
		{"Object.defineProperties", `export function run() { return Object.defineProperties({}, {}); }`},
		{"Object.setPrototypeOf", `export function run() { return Object.setPrototypeOf({}, null); }`},
		{"Object.getPrototypeOf", `export function run() { return Object.getPrototypeOf({}); }`},
		{"Object.getOwnPropertyDescriptor", `export function run() { return Object.getOwnPropertyDescriptor({}, "a"); }`},
		{"Object.getOwnPropertyDescriptors", `export function run() { return Object.getOwnPropertyDescriptors({}); }`},
		{"Object optional getPrototypeOf", `export function run() { return Object?.getPrototypeOf({}); }`},
		{"constructor", `export function run() { return [].filter.constructor("return 1")(); }`},
		{"__proto__", `export function run(args) { return args.__proto__; }`},
		{"prototype", `export function run() { return Object.prototype; }`},
		{"__defineGetter__", `export function run(args) { return args.__defineGetter__; }`},
		{"__lookupGetter__", `export function run(args) { return args.__lookupGetter__; }`},
		{"string literal constructor", `export function run() { const k = "constructor"; return k; }`},
		{"escaped string literal constructor", `export function run() { const k = "\u0063onstructor"; return k; }`},
		{"hex escaped string literal constructor", `export function run() { const k = "\x63onstructor"; return k; }`},
		{"identity escaped string literal constructor", `export function run() { const k = "\constructor"; return k; }`},
		{"template literal constructor", "export function run() { const k = `constructor`; return k; }"},
		{"string literal __proto__", `export function run() { const k = "__proto__"; return k; }`},
		{"template expression eval", "export function run() { return `${eval(\"1+1\")}`; }"},
		{"nested template expression process", "export function run() { return `a ${`b ${process.env}`}`; }"},
		{"regex spoof after object literal", `export function run() { return {} / eval("1") / 2; }`},
	}

	for _, tc := range unsafeSnippets {
		t.Run(tc.name, func(t *testing.T) {
			cand := sampleCandidate("safe_name", tc.code)
			if _, err := RenderStaticToolFile(cand); err == nil {
				t.Fatalf("expected RenderStaticToolFile to reject %s snippet, got nil", tc.name)
			}
		})
	}

	// Ensure realistic tools with comments/strings mentioning eval/fetch/process, regexes,
	// property access on args, and safe templates do NOT false-positive.
	validSnippets := []struct {
		name string
		code string
	}{
		{
			name: "substrings processed and required",
			code: `export function run(args) {
  const processed = Array.isArray(args.values) ? args.values.length : 0;
  const required = processed > 0;
  return { processed, required };
}`,
		},
		{
			name: "realistic compute_order_ledger with comments, strings, regex, division",
			code: `// Deterministic order ledger calculator (never uses eval() or fetch()!)
// process each CSV line deterministically
const TAX_RATES = { standard: 0.1, reduced: 0.08, exempt: 0 };

function parseCsvLine(line) {
  return line.replace(/["']/g, "").split(",").map((cell) => cell.trim());
}

export function run(args, ctx) {
  const inputs = ctx.inputs;
  const raw = inputs["orders.csv"] ?? "";
  const lines = raw.split(/\r?\n/).filter((l) => l.trim().length > 0);
  const total = Math.round((lines.length * (1 + TAX_RATES.standard)) * 100) / 100;
  return {
    note: "Pure calculation without eval() or process.env",
    summary: ` + "`processed ${lines.length} lines without process.env`" + `,
    total,
  };
}`,
		},
		{
			name: "property access on data objects and curried call",
			code: `export function run(args) {
  const make = (x) => (y) => x + y;
  const arr = [1, 2];
  return {
    p: args.process,
    c: args.class,
    w: args.window,
    curried: make(arr[0])(arr[1]),
  };
}`,
		},
	}
	for _, tc := range validSnippets {
		t.Run("valid_"+tc.name, func(t *testing.T) {
			if _, err := RenderStaticToolFile(sampleCandidate("clean_tool", tc.code)); err != nil {
				t.Fatalf("clean code %q should not trigger false positive: %v", tc.name, err)
			}
		})
	}
}

func TestToolUsesCtxInputsDetection(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name string
		code string
		want bool
	}{
		{
			name: "unused ctx parameter in standard run(args, ctx)",
			code: `export function run(args, ctx) {
  const values = Array.isArray(args.values) ? args.values : [];
  return { sum: values.reduce((a, b) => a + b, 0) };
}`,
			want: false,
		},
		{
			name: "unused ctx with comment and string mentioning ctx.inputs",
			code: `export function run(args, ctx) {
  // This pure tool does not read ctx.inputs
  return { msg: "no ctx.inputs needed", x: args.x };
}`,
			want: false,
		},
		{
			name: "unused ctx with args.ctx property access",
			code: `export function run(args, ctx) {
  return { tag: args.ctx };
}`,
			want: false,
		},
		{
			name: "single param run(args)",
			code: `export function run(args) {
  return { ok: Boolean(args) };
}`,
			want: false,
		},
		{
			name: "used ctx.inputs",
			code: `export function run(args, ctx) {
  return { count: Object.keys(ctx.inputs).length };
}`,
			want: true,
		},
		{
			name: "used renamed 2nd param passed to helper",
			code: `function count(c) { return Object.keys(c.inputs).length; }
export function run(args, context) {
  return { count: count(context) };
}`,
			want: true,
		},
		{
			name: "destructured { inputs }",
			code: `export function run(args, { inputs }) {
  return { count: Object.keys(inputs).length };
}`,
			want: true,
		},
		{
			name: "destructured { inputs: files } with default",
			code: `export function run(args, { inputs: files } = { inputs: {} }) {
  return { count: Object.keys(files).length };
}`,
			want: true,
		},
		{
			name: "destructured rest { ...rest } used in body",
			code: `export function run(args, { ...rest }) {
  return { keys: Object.keys(rest) };
}`,
			want: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := ToolUsesCtxInputs(tc.code); got != tc.want {
				t.Fatalf("ToolUsesCtxInputs(%s) = %v, want %v", tc.name, got, tc.want)
			}
		})
	}

	// End-to-end check: pure `export function run(args, ctx)` emits synthetic test in default mode
	// AND retains samples without `inputs` in `--include-samples` mode.
	pureWithUnusedCtx := `export function run(args, ctx) {
  const values = Array.isArray(args.values) ? args.values : [];
  return { sum: values.reduce((a, b) => a + b, 0) };
}`
	cand := sampleCandidate("pure_sum", pureWithUnusedCtx)
	cand.Samples = []api.ToolInvocationSample{
		{ArgsJSON: `{"values":[2,3]}`, OutputJSON: `{"sum":5}`, RunID: testRunID},
	}
	defTest, defStats, err := RenderStaticToolTestFile(cand, TestGenOptions{IncludeSamples: false})
	if err != nil {
		t.Fatalf("RenderStaticToolTestFile default: %v", err)
	}
	if defStats.UsesCtxInputs || !defStats.SyntheticTest || !strings.Contains(defTest, "executes with synthetic arguments") {
		t.Fatalf("unused ctx should emit synthetic test in default mode: stats=%+v\n%s", defStats, defTest)
	}
	sampleTest, sampleStats, err := RenderStaticToolTestFile(cand, TestGenOptions{IncludeSamples: true})
	if err != nil {
		t.Fatalf("RenderStaticToolTestFile include-samples: %v", err)
	}
	if sampleStats.UsesCtxInputs || sampleStats.IncludedSamples != 1 || sampleStats.SkippedSamples != 0 {
		t.Fatalf("unused ctx should keep samples lacking ctx.inputs: stats=%+v\n%s", sampleStats, sampleTest)
	}
}

func TestParseToolArgsShadowingCollisionAndForbiddenKeys(t *testing.T) {
	t.Parallel()

	cand := api.ToolCandidate{
		Name:        "tricky_schema",
		Description: "Exercises tricky argsSchema keys.",
		ArgsSchema: `{
			"type": "object",
			"properties": {
				"foo-bar": {"type": "string"},
				"prop0": {"type": "number"},
				"toRecord": {"type": "object"},
				"Array": {"type": "array", "items": {"type": "string"}},
				"constructor": {"type": "string"},
				"__proto__": {"type": "object"},
				"prototype": {"type": "string"},
				"__defineGetter__": {"type": "string"}
			},
			"required": ["foo-bar", "prop0"]
		}`,
		Code: `export function run(args) {
  return { fb: args["foo-bar"], p0: args.prop0, rec: args.toRecord };
}`,
	}
	cand.CodeHash = api.ComputeCodeHash(cand.Code)

	src, err := RenderStaticToolFile(cand)
	if err != nil {
		t.Fatalf("RenderStaticToolFile: %v", err)
	}
	for _, forbidden := range []string{
		"raw.constructor",
		"raw.__proto__",
		"raw.prototype",
		"raw.__defineGetter__",
		"const toRecord =",
		"const Array =",
		"out[k] = v",
	} {
		if strings.Contains(src, forbidden) {
			t.Errorf("generated file must NOT contain %q:\n%s", forbidden, src)
		}
	}
	if !strings.Contains(src, "return Object.fromEntries(Object.entries(value));") {
		t.Errorf("toRecord should use Object.fromEntries(Object.entries(value)):\n%s", src)
	}
	if strings.Count(src, "const prop0 =") != 1 {
		t.Errorf("expected exactly one `const prop0 =`, got:\n%s", src)
	}
	if !strings.Contains(src, `"foo-bar": prop`) || !strings.Contains(src, "toRecord: prop") || !strings.Contains(src, "Array: prop") {
		t.Errorf("expected deduplicated prop bindings in return object:\n%s", src)
	}
}

func TestRenderStaticToolFileCodeHashVerification(t *testing.T) {
	t.Parallel()

	code := `export function run() { return { ok: true }; }`
	computed := api.ComputeCodeHash(code)

	// 1. Mismatched valid 64-hex hash must fail.
	mismatched := sampleCandidate("hash_check", code)
	mismatched.CodeHash = strings.Repeat("a", 64)
	if _, err := RenderStaticToolFile(mismatched); err == nil || !strings.Contains(err.Error(), "codeHash mismatch") {
		t.Fatalf("expected codeHash mismatch error for wrong 64-hex hash, got %v", err)
	}

	// 2. Malformed non-empty hash must also fail.
	malformed := sampleCandidate("hash_check", code)
	malformed.CodeHash = "not-a-valid-hash"
	if _, err := RenderStaticToolFile(malformed); err == nil || !strings.Contains(err.Error(), "codeHash mismatch") {
		t.Fatalf("expected codeHash mismatch error for malformed hash, got %v", err)
	}

	// 3. Empty hash computes and embeds SHA-256 of cand.Code.
	empty := sampleCandidate("hash_check", code)
	empty.CodeHash = ""
	src, err := RenderStaticToolFile(empty)
	if err != nil {
		t.Fatalf("expected empty codeHash to compute cleanly, got %v", err)
	}
	gotHash, err := ExtractSourceCodeHash(src)
	if err != nil || gotHash != computed {
		t.Fatalf("ExtractSourceCodeHash = (%q, %v), want (%q, nil)", gotHash, err, computed)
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

func TestToolsGraduateDryRunDefaultOptInSamplesAndIdempotentRegistry(t *testing.T) {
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
	// Add a sample with PII/secrets to verify default omission AND opt-in redaction
	syntheticSecretPrefix := "sk" + "-1234567890"
	candCsv.Samples = append(candCsv.Samples, api.ToolInvocationSample{
		ArgsJSON:   `{"values":[9],"email":"alice@example.com","token":"` + syntheticSecretPrefix + `abcdefghij12345"}`,
		OutputJSON: `{"sum":9,"count":1}`,
		RunID:      testRunID,
		CreatedAt:  "2026-12-05T01:02:00Z",
	})
	candZebra := sampleCandidate("zebra_calc", codeZ)
	candZebra.Samples = []api.ToolInvocationSample{
		{
			ArgsJSON:   `{"longFieldOne":"` + strings.Repeat("a", 60) + `","longFieldTwo":"` + strings.Repeat("b", 60) + `"}`,
			OutputJSON: `{"keys":["data.csv"],"hasArgs":true}`,
			RunID:      testRunID,
			CreatedAt:  "2026-12-05T01:02:00Z",
			Inputs:     map[string]string{"data.csv": "a,b\n1,2\n"},
		},
		{
			// Missing inputs on a ctx.inputs-dependent tool -> skipped even under --include-samples
			ArgsJSON:   `{"x":1}`,
			OutputJSON: `{"keys":[],"hasArgs":true}`,
			RunID:      testRunID,
			CreatedAt:  "2026-12-05T01:03:00Z",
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

	// 1. Default --dry-run (without --include-samples): omits live samples/PII and emits synthetic smoke test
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
	dryOut := stdout.String()
	if !strings.Contains(dryOut, SourceCodeHashPrefix+candCsv.CodeHash) {
		t.Fatalf("dry-run missing Source-Code-Hash header:\n%s", dryOut)
	}
	if !strings.Contains(dryOut, "executes with synthetic arguments") {
		t.Fatalf("default dry-run should emit synthetic smoke test:\n%s", dryOut)
	}
	if strings.Contains(dryOut, "alice@example.com") || strings.Contains(dryOut, syntheticSecretPrefix) || strings.Contains(dryOut, "backtick") {
		t.Fatalf("default dry-run must NOT leak live sample data or PII:\n%s", dryOut)
	}

	// 2. Opt-in --include-samples --dry-run: includes clean sample, skips truncated & secret/PII samples
	stdout.Reset()
	stderr.Reset()
	exitCode = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "tools", "graduate", "csv-sum",
		"--repo-root", repoRoot, "--dry-run", "--include-samples",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if exitCode != ExitSuccess {
		t.Fatalf("tools graduate --dry-run --include-samples failed: code=%d stderr=%q", exitCode, stderr.String())
	}
	optInOut := stdout.String()
	for _, want := range []string{
		"matches recorded invocation sample #1",
		"JSON.stringify(rawActual === undefined ? null : rawActual)",
		"Skipped 1 truncated or non-JSON",
		"Skipped 1 invocation sample(s) containing potential secrets or PII",
	} {
		if !strings.Contains(optInOut, want) {
			t.Fatalf("--include-samples preview missing %q:\n%s", want, optInOut)
		}
	}
	if strings.Contains(optInOut, "alice@example.com") || strings.Contains(optInOut, syntheticSecretPrefix) {
		t.Fatalf("--include-samples must redact/skip secret & PII sample:\n%s", optInOut)
	}

	// 3. Graduate zebra_calc (--include-samples), alpha (default), csv-sum (--include-samples)
	gradCmds := [][]string{
		{"--api-url", srv.URL, "--domain", "demo", "tools", "graduate", "zebra_calc", "--repo-root", repoRoot, "--include-samples"},
		{"--api-url", srv.URL, "--domain", "demo", "tools", "graduate", "alpha", "--repo-root", repoRoot},
		{"--api-url", srv.URL, "--domain", "demo", "tools", "graduate", "csv-sum", "--repo-root", repoRoot, "--include-samples"},
	}
	for _, args := range gradCmds {
		stdout.Reset()
		stderr.Reset()
		exitCode = Execute(context.Background(), args, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
		if exitCode != ExitSuccess {
			t.Fatalf("tools graduate %v failed: code=%d stderr=%q", args, exitCode, stderr.String())
		}
	}

	// Verify generated files contain zero `any`, zero `as `, zero `@ts-nocheck`, and valid Source-Code-Hash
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
		if strings.HasPrefix(rel, "src/tools/") && rel != "src/tools/registry.ts" {
			if _, err := ExtractSourceCodeHash(text); err != nil {
				t.Errorf("%s missing valid Source-Code-Hash: %v", rel, err)
			}
			if strings.Contains(text, " as Readonly<") {
				t.Errorf("%s should not use `as` type assertions:\n%s", rel, text)
			}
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

	// 4. Idempotency: re-running `tools graduate alpha` yields byte-for-byte identical registry.ts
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

	// 5. Verify zebra_calc (ctx.inputs-using tool) skipped sample missing inputs and chunked long JSON
	zebraTest, _ := os.ReadFile(filepath.Join(repoRoot, "tests", "tools", "zebra_calc.test.ts"))
	if !strings.Contains(string(zebraTest), `.join("")`) || !strings.Contains(string(zebraTest), "missing recorded ctx.inputs") {
		t.Fatalf("unexpected zebra_calc.test.ts:\n%s", string(zebraTest))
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

	t.Run("default --open-pr runs 100% static checks ONLY (never runs vitest or npm locally)", func(t *testing.T) {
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
		if res.PRURL != "https://github.com/org/repo/pull/123" || res.Branch != "feat/graduate-tool-csv-sum" || res.BaseBranch != "dev" || res.GeneratedTestsRan {
			t.Fatalf("unexpected graduate result: %+v", res)
		}

		// Verify exact 100% static command sequence (biome + tsc ONLY; ZERO vitest, ZERO npm).
		wantCmds := []string{
			"git status --porcelain",
			"git rev-parse --abbrev-ref HEAD",
			"git checkout -b feat/graduate-tool-csv-sum",
			"npx biome check .",
			"npx tsc --noEmit",
			"npx tsc -p tests/tsconfig.json --noEmit",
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
			if strings.Contains(got, "vitest") || calls[i].name == "npm" {
				t.Errorf("default --open-pr must NEVER invoke vitest or npm, saw call[%d] = %q", i, got)
			}
		}
		ghCall := calls[len(calls)-1]
		for _, wantBody := range []string{"csv-sum", cand.CodeHash, "83.3%", "2 runs", "mark-graduated", "静的検査（Biome・TypeScript 型チェック）のみ実行済", "人間レビューおよび CI へ委譲"} {
			if !strings.Contains(ghCall.stdin, wantBody) {
				t.Errorf("PR body missing %q:\n%s", wantBody, ghCall.stdin)
			}
		}
	})

	t.Run("--open-pr --run-generated-tests runs full npm run check", func(t *testing.T) {
		t.Parallel()
		repoRoot := t.TempDir()
		writeTempRegistry(t, repoRoot, initialRegistryTemplate)

		var sawNpmCheck bool
		fakeRun := func(_ context.Context, _ string, _ io.Reader, name string, args ...string) ([]byte, error) {
			if name == "git" && len(args) > 0 && args[0] == "status" {
				return []byte(""), nil
			}
			if name == "git" && len(args) > 0 && args[0] == "rev-parse" {
				return []byte("dev\n"), nil
			}
			if name == "npm" && len(args) == 2 && args[0] == "run" && args[1] == "check" {
				sawNpmCheck = true
			}
			if name == "gh" {
				return []byte("https://github.com/org/repo/pull/789\n"), nil
			}
			return []byte("ok\n"), nil
		}

		var stdout, stderr bytes.Buffer
		exitCode := Execute(context.Background(), []string{
			"--api-url", srv.URL, "--domain", "demo", "--json",
			"tools", "graduate", "csv-sum",
			"--repo-root", repoRoot, "--open-pr", "--run-generated-tests",
		}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client(), RunCommand: fakeRun})
		if exitCode != ExitSuccess {
			t.Fatalf("--open-pr --run-generated-tests failed: code=%d stderr=%q", exitCode, stderr.String())
		}
		if !sawNpmCheck {
			t.Fatalf("expected `npm run check` when --run-generated-tests is set")
		}
		var res ToolGraduateResult
		if err := json.Unmarshal(stdout.Bytes(), &res); err != nil {
			t.Fatalf("invalid JSON: %v", err)
		}
		if !res.GeneratedTestsRan {
			t.Fatalf("expected GeneratedTestsRan=true")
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

	t.Run("verification failure stops BEFORE commit, push, and gh pr create", func(t *testing.T) {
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
			if name == "npx" && len(args) > 0 && args[0] == "tsc" {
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
			t.Fatalf("expected exit 1 when tsc fails, got %d", exitCode)
		}
		if sawCommitOrGH {
			t.Fatalf("must NOT run commit/push/gh pr create when verification fails")
		}
		if !strings.Contains(stderr.String(), "npx tsc --noEmit") {
			t.Fatalf("expected tsc failure detail on stderr, got %q", stderr.String())
		}
	})

	t.Run("open-pr reads registry.ts AFTER git checkout -b from base branch", func(t *testing.T) {
		t.Parallel()
		repoRoot := t.TempDir()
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

func TestToolsMarkGraduatedLocalManifestHashKeepFlagAndConflict(t *testing.T) {
	t.Parallel()

	toolCode := `export function run(args) { return { doubled: Number(args.n) * 2 }; }`
	expectedHash := api.ComputeCodeHash(toolCode)

	var lastReq api.MarkToolGraduatedRequest
	var harnessFetched bool
	conflictMode := false

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/domains/demo/harness":
			harnessFetched = true
			http.Error(w, "mark-graduated must NOT auto-fetch remote harness for codeHash", http.StatusInternalServerError)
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

	// Create local graduated static tool file containing // Source-Code-Hash header
	repoRoot := t.TempDir()
	renderedTool, err := RenderStaticToolFile(sampleCandidate("doubler", toolCode))
	if err != nil {
		t.Fatalf("RenderStaticToolFile: %v", err)
	}
	if err := writeGeneratedFile(filepath.Join(repoRoot, "src", "tools", "doubler.ts"), renderedTool); err != nil {
		t.Fatalf("write local doubler.ts: %v", err)
	}

	// 1. Omitted --code-hash reads local // Source-Code-Hash (ZERO remote /harness fetch!)
	var stdout, stderr bytes.Buffer
	exitCode := Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo",
		"tools", "mark-graduated", "doubler",
		"--repo-root", repoRoot,
		"--pr-url", "https://github.com/org/repo/pull/55",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if exitCode != ExitSuccess {
		t.Fatalf("mark-graduated local hash failed: code=%d stderr=%q", exitCode, stderr.String())
	}
	if harnessFetched {
		t.Fatalf("mark-graduated must NOT fetch remote /harness to resolve codeHash")
	}
	if lastReq.ExpectedCodeHash != expectedHash || lastReq.RemoveFromCustomTools == nil || !*lastReq.RemoveFromCustomTools || lastReq.PRURL != "https://github.com/org/repo/pull/55" {
		t.Fatalf("unexpected mark-graduated request: %+v", lastReq)
	}
	if !strings.Contains(stdout.String(), "v3 -> v4") || !strings.Contains(stdout.String(), "removed from customTools") {
		t.Fatalf("unexpected mark-graduated output:\n%s", stdout.String())
	}

	// 2. Missing local file when --code-hash omitted fails cleanly with actionable hint
	emptyRoot := t.TempDir()
	stdout.Reset()
	stderr.Reset()
	exitCode = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo",
		"tools", "mark-graduated", "doubler", "--repo-root", emptyRoot,
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if exitCode != ExitRuntimeError {
		t.Fatalf("expected exit 1 when local tool file missing and --code-hash omitted, got %d", exitCode)
	}
	if !strings.Contains(stderr.String(), "--code-hash") {
		t.Fatalf("expected actionable --code-hash hint on stderr, got %q", stderr.String())
	}

	// 3. Explicit --code-hash + --keep-custom-tool + --json (works without local file)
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

	// 4. 409 CONFLICT surfaces cleanly with exit 1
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
		{"tools", "mark-graduated", "csv-sum", "--repo-root", ""},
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

func TestToolsGraduateBiomeComplianceCodegenCases(t *testing.T) {
	t.Parallel()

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
			ArgsSchema:  `{"type":"object","properties":{"token":{"type":"string"},"strict":{"type":"boolean"}},"required":["token"]}`,
			Code:        "export async function run(args = {}, ctx = {}) {\n  return { token: args.token, count: Object.keys(ctx.inputs).length };\n}",
			CodeHash:    api.ComputeCodeHash("export async function run(args = {}, ctx = {}) {\n  return { token: args.token, count: Object.keys(ctx.inputs).length };\n}"),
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
		if c.Name == "2fa_parser" {
			if !strings.Contains(toolSrc, "interface ToolArgs") || !strings.Contains(toolSrc, "parseToolArgs") {
				t.Errorf("expected typed ToolArgs interface & parser for JSON Schema argsSchema:\n%s", toolSrc)
			}
			if !strings.Contains(toolSrc, "ctx: CustomToolContext = { inputs: {} }") {
				t.Errorf("expected ctx = {} default parameter to normalize to { inputs: {} }:\n%s", toolSrc)
			}
		}
		if c.Name == "a-b-c-d-e-f-g-h-i-j-k-l-m-n-o-p-q-r-s-t-u-v-w-xy" && !strings.Contains(toolSrc, ": StaticCustomTool =\n  {\n") {
			t.Errorf("expected 48-char tool export const header to wrap for Biome:\n%s", toolSrc)
		}

		// Test opt-in samples
		testSrc, stats, err := RenderStaticToolTestFile(c, TestGenOptions{IncludeSamples: true})
		if err != nil {
			t.Fatalf("RenderStaticToolTestFile(%s): %v", c.Name, err)
		}
		if c.Name == "2fa_parser" && (!strings.Contains(testSrc, "const inputs: Readonly<Record<string, string>> = {") || !strings.Contains(testSrc, "await tool.run(args, { inputs });")) {
			t.Errorf("expected 2fa_parser test to bind recorded inputs:\n%s", testSrc)
		}
		if c.Name == "zero-param" && (stats.IncludedSamples != 0 || stats.SkippedSamples != 1 || !strings.Contains(testSrc, "is registered in STATIC_CUSTOM_TOOLS")) {
			t.Errorf("zero-param test expectations failed: stats=%+v\n%s", stats, testSrc)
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

		// Test default mode (IncludeSamples=false) for ctx.inputs-dependent 2fa_parser
		if c.Name == "2fa_parser" {
			defaultTest, defStats, err := RenderStaticToolTestFile(c, TestGenOptions{IncludeSamples: false})
			if err != nil {
				t.Fatalf("default RenderStaticToolTestFile(2fa_parser): %v", err)
			}
			if !defStats.UsesCtxInputs || defStats.SyntheticTest || strings.Contains(defaultTest, "ORD-101") {
				t.Errorf("default test for ctx.inputs tool must omit live inputs and skip synthetic run: stats=%+v\n%s", defStats, defaultTest)
			}
		}

		reg, err = UpdateRegistryContent(reg, c.Name)
		if err != nil {
			t.Fatalf("UpdateRegistryContent(%s): %v", c.Name, err)
		}
	}

	reg2, err := UpdateRegistryContent(reg, "a-b-c-d-e-f-g-h-i-j-k-l-m-n-o-p-q-r-s-t-u-v-w-xy")
	if err != nil {
		t.Fatalf("idempotent UpdateRegistryContent(48-char): %v", err)
	}
	if reg2 != reg {
		t.Errorf("registry update not idempotent for 48-char tool:\n--- before ---\n%s\n--- after ---\n%s", reg, reg2)
	}
}

func TestToolsGraduateRealToolchainIntegration(t *testing.T) {
	// Resolve repository root from cli/internal/cli -> repo root.
	repoRoot, err := filepath.Abs(filepath.Join("..", "..", ".."))
	if err != nil {
		t.Fatalf("resolve repo root: %v", err)
	}
	biomeBin := filepath.Join(repoRoot, "node_modules", ".bin", "biome")
	tscBin := filepath.Join(repoRoot, "node_modules", ".bin", "tsc")
	vitestBin := filepath.Join(repoRoot, "node_modules", ".bin", "vitest")
	for _, bin := range []string{biomeBin, tscBin, vitestBin} {
		if _, statErr := os.Stat(bin); statErr != nil {
			t.Skipf("skipping real toolchain integration test (missing %s): %v", bin, statErr)
		}
	}

	// Copy minimal repo workspace into isolated temp dir and symlink node_modules (never touches main repo).
	workDir := t.TempDir()
	copyFile := func(rel string) {
		t.Helper()
		src := filepath.Join(repoRoot, filepath.FromSlash(rel))
		dst := filepath.Join(workDir, filepath.FromSlash(rel))
		raw, rErr := os.ReadFile(src)
		if rErr != nil {
			t.Fatalf("read %s: %v", rel, rErr)
		}
		if mkErr := os.MkdirAll(filepath.Dir(dst), 0o755); mkErr != nil {
			t.Fatalf("mkdir %s: %v", rel, mkErr)
		}
		if wErr := os.WriteFile(dst, raw, 0o644); wErr != nil {
			t.Fatalf("write %s: %v", rel, wErr)
		}
	}
	for _, rel := range []string{
		".gitignore",
		"package.json",
		"tsconfig.json",
		"biome.json",
		"vitest.config.ts",
		"wrangler.test.jsonc",
		"worker-configuration.d.ts",
		"tests/tsconfig.json",
		"tests/harness.test.ts",
	} {
		copyFile(rel)
	}
	if err := filepath.WalkDir(filepath.Join(repoRoot, "src"), func(path string, d os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() {
			return nil
		}
		rel, relErr := filepath.Rel(repoRoot, path)
		if relErr != nil {
			return relErr
		}
		copyFile(filepath.ToSlash(rel))
		return nil
	}); err != nil {
		t.Fatalf("copy src/: %v", err)
	}
	if err := os.Symlink(filepath.Join(repoRoot, "node_modules"), filepath.Join(workDir, "node_modules")); err != nil {
		t.Fatalf("symlink node_modules: %v", err)
	}

	// Tool 1: unformatted single-quoted JS + JSON Schema properties + undefined/NaN output normalization case
	unformattedCode := "export function run(args) {\n    const label = args.label || 'default-label'\n    const total = args.values.reduce((a, b) => a + b, 0)\n    return { label: label, total: total, omitted: undefined, ratio: Number.NaN }\n}"
	// Tool 2: ctx.inputs tool tested under default (--include-samples=false)
	ctxCode := "export function run(args, ctx) {\n  const file = typeof args.file === 'string' ? args.file : ''\n  return { exists: Object.hasOwn(ctx.inputs, file) }\n}"
	// Tool 3: pure tool with unused ctx param, comments/strings mentioning process/eval, regex literal,
	// and tricky argsSchema keys (`foo-bar`, `prop0`, `toRecord`, `constructor`, `__proto__`)
	trickyPureCode := "// process each CSV line deterministically (never uses eval() or fetch()!)\nexport function run(args, ctx) {\n  const lines = args[\"foo-bar\"].split(/\\r?\\n/).filter((l) => l.trim().length > 0);\n  return {\n    note: \"Pure calculation without eval() or process.env\",\n    lineCount: lines.length,\n    prop0: args.prop0,\n    hasMeta: args.toRecord !== undefined,\n  };\n}"

	cands := []api.ToolCandidate{
		{
			Name:        "ledger-calc",
			Description: "Computes total with ${currency} label and JSON-normalizable fields.",
			ArgsSchema:  `{"type":"object","properties":{"values":{"type":"array","items":{"type":"number"}},"label":{"type":"string"}},"required":["values"]}`,
			Code:        unformattedCode,
			CodeHash:    api.ComputeCodeHash(unformattedCode),
			Stats:       api.ToolCandidateStats{TotalCalls: 4, SuccessCalls: 4, AvgDurationMs: 6.5, HelpedRuns: 2},
			Samples: []api.ToolInvocationSample{
				{
					ArgsJSON:   `{"values":[10,20,5],"label":"batch-1"}`,
					OutputJSON: `{"label":"batch-1","total":35,"ratio":null}`,
					RunID:      testRunID,
				},
				{
					// Contains secret -> must be redacted/skipped cleanly
					ArgsJSON:   `{"values":[1],"label":"` + ("sk" + "-secretkey12345678901234567890") + `"}`,
					OutputJSON: `{"label":"x","total":1,"ratio":null}`,
					RunID:      testRunID,
				},
			},
		},
		{
			Name:        "input_check",
			Description: "Checks whether an input file exists in ctx.inputs.",
			ArgsSchema:  `{"type":"object","properties":{"file":{"type":"string"}},"required":["file"]}`,
			Code:        ctxCode,
			CodeHash:    api.ComputeCodeHash(ctxCode),
			Stats:       api.ToolCandidateStats{TotalCalls: 3, SuccessCalls: 3, AvgDurationMs: 2.0, HelpedRuns: 1},
			Samples: []api.ToolInvocationSample{
				{
					ArgsJSON:   `{"file":"secret.txt"}`,
					OutputJSON: `{"exists":true}`,
					RunID:      testRunID,
					Inputs:     map[string]string{"secret.txt": "private-customer-email@example.com"},
				},
			},
		},
		{
			Name:        "tricky_pure",
			Description: "Pure tool with tricky schema keys and unused ctx parameter.",
			ArgsSchema:  `{"type":"object","properties":{"foo-bar":{"type":"string"},"prop0":{"type":"number"},"toRecord":{"type":"object"},"constructor":{"type":"string"},"__proto__":{"type":"object"}},"required":["foo-bar","prop0"]}`,
			Code:        trickyPureCode,
			CodeHash:    api.ComputeCodeHash(trickyPureCode),
			Stats:       api.ToolCandidateStats{TotalCalls: 5, SuccessCalls: 5, AvgDurationMs: 3.1, HelpedRuns: 1},
			Samples: []api.ToolInvocationSample{
				{
					ArgsJSON:   `{"foo-bar":"a\nb","prop0":7,"toRecord":{"ok":true}}`,
					OutputJSON: `{"note":"Pure calculation without eval() or process.env","lineCount":2,"prop0":7,"hasMeta":true}`,
					RunID:      testRunID,
				},
			},
		},
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(api.ToolCandidatesResponse{
			Domain:     "demo",
			Candidates: cands,
		})
	}))
	defer srv.Close()

	// Graduate tool 1 with --include-samples (tests real Biome formatting, ToolArgs, undefined/NaN normalization, and secret redaction)
	var stdout, stderr bytes.Buffer
	code := Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo",
		"tools", "graduate", "ledger-calc",
		"--repo-root", workDir, "--include-samples",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitSuccess {
		t.Fatalf("graduate ledger-calc failed: code=%d stderr=%q", code, stderr.String())
	}

	// Graduate tool 2 with default flags (tests ctx.inputs omission of PII/inputs)
	stdout.Reset()
	stderr.Reset()
	code = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo",
		"tools", "graduate", "input_check",
		"--repo-root", workDir,
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitSuccess {
		t.Fatalf("graduate input_check failed: code=%d stderr=%q", code, stderr.String())
	}

	// Graduate tool 3 with --include-samples (tests tricky schema keys, unused ctx param, comments/strings/regex, AST audit)
	stdout.Reset()
	stderr.Reset()
	code = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo",
		"tools", "graduate", "tricky_pure",
		"--repo-root", workDir, "--include-samples",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitSuccess {
		t.Fatalf("graduate tricky_pure failed: code=%d stderr=%q", code, stderr.String())
	}
	trickyTestBytes, err := os.ReadFile(filepath.Join(workDir, "tests", "tools", "tricky_pure.test.ts"))
	if err != nil {
		t.Fatalf("read tricky_pure.test.ts: %v", err)
	}
	if !strings.Contains(string(trickyTestBytes), "matches recorded invocation sample #1") {
		t.Fatalf("tricky_pure with unused ctx must keep sample lacking inputs:\n%s", string(trickyTestBytes))
	}

	// Run REAL Biome check, REAL tsc --noEmit (src + tests), and REAL vitest on generated tools!
	runStep := func(label string, bin string, args ...string) {
		t.Helper()
		cmd := exec.CommandContext(context.Background(), bin, args...)
		cmd.Dir = workDir
		out, runErr := cmd.CombinedOutput()
		if runErr != nil {
			t.Fatalf("%s failed: %v\n%s", label, runErr, string(out))
		}
	}

	runStep("biome check", filepath.Join(workDir, "node_modules", ".bin", "biome"), "check", "--error-on-warnings", "src/tools", "tests/tools")
	runStep("tsc src", filepath.Join(workDir, "node_modules", ".bin", "tsc"), "--noEmit")
	runStep("tsc tests", filepath.Join(workDir, "node_modules", ".bin", "tsc"), "-p", "tests/tsconfig.json", "--noEmit")
	runStep("vitest harness audit + generated tools", filepath.Join(workDir, "node_modules", ".bin", "vitest"), "run", "--project", "unit", "tests/harness.test.ts", "tests/tools/")
}
