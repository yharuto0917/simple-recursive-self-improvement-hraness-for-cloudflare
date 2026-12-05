package api

import (
	"encoding/json"
	"math"
	"strings"
	"testing"
)

func TestValidateDomain(t *testing.T) {
	valid := []string{
		"a",
		"0",
		"default",
		"cli-e2e_1",
		"a" + strings.Repeat("b", 63), // 64 chars max
	}
	for _, d := range valid {
		if err := ValidateDomain(d); err != nil {
			t.Errorf("ValidateDomain(%q) unexpected error: %v", d, err)
		}
	}

	invalid := []string{
		"",
		"Default",
		"-leading-dash",
		"_leading_under",
		"has space",
		"has/slash",
		"has.dot",
		"a" + strings.Repeat("b", 64), // 65 chars
		"valid\n",
	}
	for _, d := range invalid {
		if err := ValidateDomain(d); err == nil {
			t.Errorf("ValidateDomain(%q) expected error, got nil", d)
		}
	}
}

func TestValidateRunID(t *testing.T) {
	valid := []string{
		"run_01234567-89ab-cdef-0123-456789abcdef",
		"run_ffffffff-ffff-ffff-ffff-ffffffffffff",
	}
	for _, id := range valid {
		if err := ValidateRunID(id); err != nil {
			t.Errorf("ValidateRunID(%q) unexpected error: %v", id, err)
		}
	}

	invalid := []string{
		"",
		"01234567-89ab-cdef-0123-456789abcdef",
		"run_01234567-89AB-cdef-0123-456789abcdef",
		"run_01234567-89ab-cdef-0123-456789abcde",
		"run_01234567-89ab-cdef-0123-456789abcdef0",
		"run_01234567-89ab-cdef-0123-456789abcdef\n",
		"run_not-a-uuid",
	}
	for _, id := range invalid {
		if err := ValidateRunID(id); err == nil {
			t.Errorf("ValidateRunID(%q) expected error, got nil", id)
		}
	}
}

func TestUTF16Len(t *testing.T) {
	cases := []struct {
		in   string
		want int
	}{
		{"", 0},
		{"hello", 5},
		{"日本語", 3},
		{"😀", 2},
		{"aあ😀", 4},
	}
	for _, tc := range cases {
		if got := UTF16Len(tc.in); got != tc.want {
			t.Errorf("UTF16Len(%q) = %d, want %d", tc.in, got, tc.want)
		}
	}
}

func TestValidateAPIURL(t *testing.T) {
	valid := []struct {
		in   string
		want string
	}{
		{"http://127.0.0.1:8787", "http://127.0.0.1:8787"},
		{"http://127.0.0.1:8787/", "http://127.0.0.1:8787"},
		{"http://127.0.0.1:1", "http://127.0.0.1:1"},
		{"http://127.0.0.1:65535", "http://127.0.0.1:65535"},
		{"  https://api.example.com/v1///  ", "https://api.example.com/v1"},
		{"HTTPS://Example.COM:8443/", "https://Example.COM:8443"},
		{"http://[::1]/", "http://[::1]"},
		{"http://[::1]:8787/", "http://[::1]:8787"},
	}
	for _, tc := range valid {
		got, err := ValidateAPIURL(tc.in)
		if err != nil {
			t.Errorf("ValidateAPIURL(%q) unexpected error: %v", tc.in, err)
			continue
		}
		if got != tc.want {
			t.Errorf("ValidateAPIURL(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}

	invalid := []string{
		"",
		"   ",
		"127.0.0.1:8787",
		"ftp://example.com",
		"http:///no-host",
		"http://:8787",
		"http://127.0.0.1:",
		"http://[::1]:",
		"http://127.0.0.1:0",
		"http://127.0.0.1:65536",
		"http://127.0.0.1:99999999999999999999",
		"http://127.0.0.1:-1",
		"http://127.0.0.1:badport",
		"http://user:pass@127.0.0.1:8787",
		"http://user@127.0.0.1:8787",
		"http://@127.0.0.1:8787",
		"http://127.0.0.1:8787?",
		"http://127.0.0.1:8787?foo=bar",
		"http://127.0.0.1:8787#",
		"http://127.0.0.1:8787#frag",
	}
	for _, raw := range invalid {
		if got, err := ValidateAPIURL(raw); err == nil {
			t.Errorf("ValidateAPIURL(%q) = %q, expected error", raw, got)
		}
	}
}

func TestValidateModelNameAndMaxToolTurns(t *testing.T) {
	validModels := []string{
		"a",
		"gemini-4-hydrogen",
		"gemini-2.5-flash_preview-01",
		"m" + strings.Repeat("a", 127), // 128 chars
	}
	for _, m := range validModels {
		if err := ValidateModelName(m); err != nil {
			t.Errorf("ValidateModelName(%q) unexpected error: %v", m, err)
		}
	}

	invalidModels := []string{
		"",
		" gemini-4-hydrogen",
		"gemini-4-hydrogen ",
		"Gemini-4-Hydrogen",
		"-gemini",
		".gemini",
		"_gemini",
		"gemini/4",
		"m" + strings.Repeat("a", 128), // 129 chars
	}
	for _, m := range invalidModels {
		if err := ValidateModelName(m); err == nil {
			t.Errorf("ValidateModelName(%q) expected error, got nil", m)
		}
	}

	for _, turns := range []int{1, 12, 30} {
		if err := ValidateMaxToolTurns(turns); err != nil {
			t.Errorf("ValidateMaxToolTurns(%d) unexpected error: %v", turns, err)
		}
	}
	for _, turns := range []int{-1, 0, 31, 100} {
		if err := ValidateMaxToolTurns(turns); err == nil {
			t.Errorf("ValidateMaxToolTurns(%d) expected error, got nil", turns)
		}
	}
}

func TestValidateVirtualFilename(t *testing.T) {
	valid := []string{
		"data.txt",
		"nested/dir/file_1-2.json",
		".env",
		strings.Repeat("a", MaxFilenameChars),
	}
	for _, name := range valid {
		if err := ValidateVirtualFilename(name); err != nil {
			t.Errorf("ValidateVirtualFilename(%q) unexpected error: %v", name, err)
		}
	}

	invalid := []string{
		"",
		strings.Repeat("a", MaxFilenameChars+1),
		"/leading.txt",
		"trailing/",
		"double//slash.txt",
		`back\slash.txt`,
		".",
		"..",
		"a/../b.txt",
		"a/./b.txt",
		"space name.txt",
		"ctrl\x00.txt",
		"ctrl\n.txt",
		"ctrl\x7f.txt",
		"日本語.txt",
	}
	for _, name := range invalid {
		if err := ValidateVirtualFilename(name); err == nil {
			t.Errorf("ValidateVirtualFilename(%q) expected error, got nil", name)
		}
	}
}

func TestValidateTaskIDPromptAndFiles(t *testing.T) {
	if err := ValidateTaskID("task-1"); err != nil {
		t.Errorf("ValidateTaskID valid failed: %v", err)
	}
	if err := ValidateTaskID("  " + strings.Repeat("x", MaxTaskIDChars) + "  "); err != nil {
		t.Errorf("ValidateTaskID max trimmed failed: %v", err)
	}
	for _, bad := range []string{"", "   ", "task\nid", "task\tid", "task\x7fid", strings.Repeat("x", MaxTaskIDChars+1)} {
		if err := ValidateTaskID(bad); err == nil {
			t.Errorf("ValidateTaskID(%q) expected error, got nil", bad)
		}
	}

	if err := ValidatePrompt("line1\nline2"); err != nil {
		t.Errorf("ValidatePrompt multiline failed: %v", err)
	}
	if err := ValidatePrompt(strings.Repeat("p", MaxPromptChars)); err != nil {
		t.Errorf("ValidatePrompt max failed: %v", err)
	}
	for _, bad := range []string{"", " \n\t ", strings.Repeat("p", MaxPromptChars+1)} {
		if err := ValidatePrompt(bad); err == nil {
			t.Errorf("ValidatePrompt(len=%d) expected error, got nil", len(bad))
		}
	}

	// File count boundary: 50 ok, 51 rejected
	fifty := make(map[string]string, MaxFilesCount)
	for i := 0; i < MaxFilesCount; i++ {
		fifty["f_"+string(rune('a'+i/26))+string(rune('a'+i%26))+".txt"] = "x"
	}
	if err := ValidateFiles(fifty); err != nil {
		t.Errorf("ValidateFiles(50 files) unexpected error: %v", err)
	}
	fifty["extra.txt"] = "x"
	if err := ValidateFiles(fifty); err == nil {
		t.Errorf("ValidateFiles(51 files) expected error, got nil")
	}

	// Single file byte boundary: 128 KiB ok, 128 KiB + 1 rejected
	exactSingle := strings.Repeat("a", MaxSingleFileBytes)
	if err := ValidateFiles(map[string]string{"a.txt": exactSingle}); err != nil {
		t.Errorf("ValidateFiles(128 KiB) unexpected error: %v", err)
	}
	if err := ValidateFiles(map[string]string{"a.txt": exactSingle + "b"}); err == nil {
		t.Errorf("ValidateFiles(128 KiB + 1) expected error, got nil")
	}
	// Multi-byte UTF-8 counts UTF-8 bytes, not runes
	if err := ValidateFiles(map[string]string{"utf8.txt": strings.Repeat("あ", MaxSingleFileBytes/3+1)}); err == nil {
		t.Errorf("ValidateFiles(UTF-8 > 128 KiB bytes) expected error, got nil")
	}

	// Total files byte boundary: 3 * 128 KiB = 384 KiB ok, +1 byte rejected
	exactTotal := map[string]string{
		"a.txt": exactSingle,
		"b.txt": exactSingle,
		"c.txt": exactSingle,
	}
	if err := ValidateFiles(exactTotal); err != nil {
		t.Errorf("ValidateFiles(384 KiB total) unexpected error: %v", err)
	}
	exactTotal["d.txt"] = "1"
	if err := ValidateFiles(exactTotal); err == nil {
		t.Errorf("ValidateFiles(384 KiB + 1 total) expected error, got nil")
	}

	// Invalid filename inside map
	if err := ValidateFiles(map[string]string{"../escape.txt": "bad"}); err == nil {
		t.Errorf("ValidateFiles(traversal filename) expected error, got nil")
	}

	// Invalid UTF-8 rejected in taskId, prompt, files, and EnqueueTaskRequest
	badUTF8 := string([]byte{0xff, 0xfe, 'a'})
	if err := ValidateTaskID(badUTF8); err == nil {
		t.Errorf("ValidateTaskID(invalid UTF-8) expected error, got nil")
	}
	if err := ValidatePrompt(badUTF8); err == nil {
		t.Errorf("ValidatePrompt(invalid UTF-8) expected error, got nil")
	}
	if err := ValidateFiles(map[string]string{"bin.dat": badUTF8}); err == nil {
		t.Errorf("ValidateFiles(invalid UTF-8) expected error, got nil")
	}
	if err := ValidateEnqueueTaskRequest(EnqueueTaskRequest{
		TaskID: "task-1",
		Prompt: "ok",
		Files:  map[string]string{"bin.dat": badUTF8},
	}); err == nil {
		t.Errorf("ValidateEnqueueTaskRequest(invalid UTF-8 file) expected error, got nil")
	}

	// Marshaled task body > MaxTaskBodyBytes (512 KiB) via JSON escape expansion:
	// 3 files x 100 KiB of '"' = 300 KiB raw (< 384 KiB), expands to ~600 KiB JSON (> 512 KiB).
	escapedChunk := strings.Repeat(`"`, 100*1024)
	escapedFiles := map[string]string{
		"a.txt": escapedChunk,
		"b.txt": escapedChunk,
		"c.txt": escapedChunk,
	}
	if err := ValidateFiles(escapedFiles); err != nil {
		t.Fatalf("ValidateFiles(escapedFiles) expected pass before JSON expansion, got: %v", err)
	}
	err := ValidateEnqueueTaskRequest(EnqueueTaskRequest{
		TaskID: "task-escape",
		Prompt: "Analyze",
		Files:  escapedFiles,
	})
	if err == nil || !strings.Contains(err.Error(), "524288") {
		t.Errorf("ValidateEnqueueTaskRequest(>512 KiB JSON) = %v, want MaxTaskBodyBytes error", err)
	}
}

func TestValidateLimit(t *testing.T) {
	if err := ValidateLimit(1, MinRunsLimit, MaxRunsLimit, "limit"); err != nil {
		t.Errorf("ValidateLimit(1) unexpected error: %v", err)
	}
	if err := ValidateLimit(100, MinRunsLimit, MaxRunsLimit, "limit"); err != nil {
		t.Errorf("ValidateLimit(100) unexpected error: %v", err)
	}
	if err := ValidateLimit(0, MinRunsLimit, MaxRunsLimit, "limit"); err == nil {
		t.Errorf("ValidateLimit(0) expected error")
	}
	if err := ValidateLimit(101, MinRunsLimit, MaxRunsLimit, "limit"); err == nil {
		t.Errorf("ValidateLimit(101) expected error")
	}
}

func TestConfigPatchRequestMarshalAndValidate(t *testing.T) {
	// 1. All unset -> {} and fails ValidateConfigPatchRequest
	empty := ConfigPatchRequest{
		SolverModel:   Unset[string](),
		ImproverModel: Unset[string](),
		MaxToolTurns:  Unset[int](),
	}
	if empty.HasChanges() {
		t.Fatalf("empty ConfigPatchRequest.HasChanges() = true, want false")
	}
	if err := ValidateConfigPatchRequest(empty); err == nil {
		t.Fatalf("ValidateConfigPatchRequest(empty) expected error, got nil")
	}
	b, err := json.Marshal(empty)
	if err != nil {
		t.Fatalf("marshal empty: %v", err)
	}
	if string(b) != `{}` {
		t.Errorf("empty patch JSON = %s, want {}", string(b))
	}

	// 2. Single value set (other keys omitted)
	onlySolver := ConfigPatchRequest{
		SolverModel: Some("gemini-4-hydrogen"),
	}
	if err := ValidateConfigPatchRequest(onlySolver); err != nil {
		t.Fatalf("ValidateConfigPatchRequest(onlySolver) unexpected error: %v", err)
	}
	b, err = json.Marshal(onlySolver)
	if err != nil {
		t.Fatalf("marshal onlySolver: %v", err)
	}
	if string(b) != `{"solverModel":"gemini-4-hydrogen"}` {
		t.Errorf("onlySolver JSON = %s, want {\"solverModel\":\"gemini-4-hydrogen\"}", string(b))
	}

	// 3. Mixed: value + explicit null + omitted
	mixed := ConfigPatchRequest{
		SolverModel:   Some("gemini-4-hydrogen"),
		ImproverModel: Null[string](),
		MaxToolTurns:  Unset[int](),
	}
	if err := ValidateConfigPatchRequest(mixed); err != nil {
		t.Fatalf("ValidateConfigPatchRequest(mixed) unexpected error: %v", err)
	}
	b, err = json.Marshal(mixed)
	if err != nil {
		t.Fatalf("marshal mixed: %v", err)
	}
	if string(b) != `{"solverModel":"gemini-4-hydrogen","improverModel":null}` {
		t.Errorf("mixed JSON = %s", string(b))
	}
	var rawMap map[string]json.RawMessage
	if err := json.Unmarshal(b, &rawMap); err != nil {
		t.Fatalf("unmarshal mixed rawMap: %v", err)
	}
	if _, ok := rawMap["maxToolTurns"]; ok {
		t.Errorf("maxToolTurns should be omitted from JSON")
	}
	if string(rawMap["improverModel"]) != "null" {
		t.Errorf("improverModel = %s, want null", string(rawMap["improverModel"]))
	}

	// 4. Full reset (all explicit nulls)
	resetAll := ConfigPatchRequest{
		SolverModel:   Null[string](),
		ImproverModel: Null[string](),
		MaxToolTurns:  Null[int](),
	}
	if err := ValidateConfigPatchRequest(resetAll); err != nil {
		t.Fatalf("ValidateConfigPatchRequest(resetAll) unexpected error: %v", err)
	}
	b, err = json.Marshal(resetAll)
	if err != nil {
		t.Fatalf("marshal resetAll: %v", err)
	}
	if string(b) != `{"solverModel":null,"improverModel":null,"maxToolTurns":null}` {
		t.Errorf("resetAll JSON = %s", string(b))
	}

	// 5. Invalid values and >16 KiB body rejected
	if err := ValidateConfigPatchRequest(ConfigPatchRequest{MaxToolTurns: Some(31)}); err == nil {
		t.Errorf("expected error for maxToolTurns=31")
	}
	if err := ValidateConfigPatchRequest(ConfigPatchRequest{ImproverModel: Some("INVALID MODEL")}); err == nil {
		t.Errorf("expected error for invalid improverModel")
	}
	oversizedPatch := ConfigPatchRequest{
		SolverModel: Some(strings.Repeat("a", MaxConfigBodyBytes)),
	}
	if err := ValidateConfigPatchRequest(oversizedPatch); err == nil || !strings.Contains(err.Error(), "16384") {
		t.Errorf("ValidateConfigPatchRequest(>16 KiB) = %v, want MaxConfigBodyBytes error", err)
	}
}

func TestTokenUsageHasUsage(t *testing.T) {
	var nilSummary *TokenUsageSummary
	if nilSummary.HasUsage() {
		t.Errorf("nil TokenUsageSummary.HasUsage() = true, want false")
	}
	if (&TokenUsageSummary{}).HasUsage() {
		t.Errorf("zero TokenUsageSummary.HasUsage() = true, want false")
	}
	if !(&TokenUsageSummary{LLMCalls: 1}).HasUsage() {
		t.Errorf("TokenUsageSummary{LLMCalls:1}.HasUsage() = false, want true")
	}
	if !(&TokenUsageSummary{TotalTokens: 42}).HasUsage() {
		t.Errorf("TokenUsageSummary{TotalTokens:42}.HasUsage() = false, want true")
	}

	var nilRun *RunTokenUsage
	if nilRun.HasUsage() {
		t.Errorf("nil RunTokenUsage.HasUsage() = true, want false")
	}
	// Workers returns all-zero RunTokenUsage with non-nil all-zero Solver and Improver for queued runs.
	allZero := &RunTokenUsage{
		Solver:   &TokenUsageSummary{},
		Improver: &TokenUsageSummary{},
	}
	if allZero.HasUsage() {
		t.Errorf("all-zero RunTokenUsage.HasUsage() = true, want false")
	}
	if !(&RunTokenUsage{TokenUsageSummary: TokenUsageSummary{LLMCalls: 1}}).HasUsage() {
		t.Errorf("top-level LLMCalls RunTokenUsage.HasUsage() = false, want true")
	}
	if !(&RunTokenUsage{TokenUsageSummary: TokenUsageSummary{TotalTokens: 10}}).HasUsage() {
		t.Errorf("top-level TotalTokens RunTokenUsage.HasUsage() = false, want true")
	}
	if !(&RunTokenUsage{Solver: &TokenUsageSummary{LLMCalls: 1}}).HasUsage() {
		t.Errorf("solver-only RunTokenUsage.HasUsage() = false, want true")
	}
	if !(&RunTokenUsage{Improver: &TokenUsageSummary{TotalTokens: 5}}).HasUsage() {
		t.Errorf("improver-only RunTokenUsage.HasUsage() = false, want true")
	}
}

func TestRunTokenUsageDecode(t *testing.T) {
	raw := `{
		"promptTokens": 10000,
		"cachedContentTokens": 7000,
		"uncachedPromptTokens": 3000,
		"outputTokens": 1200,
		"thoughtTokens": 500,
		"totalTokens": 11700,
		"cacheHitRate": 0.7,
		"llmCalls": 8,
		"cacheHitCalls": 6,
		"solver": {
			"promptTokens": 6000,
			"cachedContentTokens": 4500,
			"uncachedPromptTokens": 1500,
			"outputTokens": 700,
			"thoughtTokens": 300,
			"totalTokens": 7000,
			"cacheHitRate": 0.75,
			"llmCalls": 5,
			"cacheHitCalls": 4
		},
		"improver": {
			"promptTokens": 4000,
			"cachedContentTokens": 2500,
			"uncachedPromptTokens": 1500,
			"outputTokens": 500,
			"thoughtTokens": 200,
			"totalTokens": 4700,
			"cacheHitRate": 0.625,
			"llmCalls": 3,
			"cacheHitCalls": 2
		}
	}`

	var usage RunTokenUsage
	if err := json.Unmarshal([]byte(raw), &usage); err != nil {
		t.Fatalf("unmarshal RunTokenUsage: %v", err)
	}
	if usage.PromptTokens != 10000 || usage.CachedContentTokens != 7000 || usage.UncachedPromptTokens != 3000 {
		t.Errorf("unexpected top-level prompt tokens: %+v", usage.TokenUsageSummary)
	}
	if usage.OutputTokens != 1200 || usage.ThoughtTokens != 500 || usage.TotalTokens != 11700 {
		t.Errorf("unexpected top-level output/total tokens: %+v", usage.TokenUsageSummary)
	}
	if usage.CacheHitRate != 0.7 || usage.LLMCalls != 8 || usage.CacheHitCalls != 6 {
		t.Errorf("unexpected top-level cache stats: %+v", usage.TokenUsageSummary)
	}
	if usage.Solver == nil || usage.Solver.CacheHitRate != 0.75 || usage.Solver.LLMCalls != 5 {
		t.Errorf("unexpected solver breakdown: %+v", usage.Solver)
	}
	if usage.Improver == nil || usage.Improver.CacheHitRate != 0.625 || usage.Improver.CacheHitCalls != 2 {
		t.Errorf("unexpected improver breakdown: %+v", usage.Improver)
	}
}

func TestStepDecoders(t *testing.T) {
	t.Run("DecodeRollout", func(t *testing.T) {
		raw := json.RawMessage(`{
			"status": "submitted",
			"submitted": true,
			"finalSummary": "Done cleanly",
			"artifacts": {"report.json": "{\"ok\":true}"},
			"artifactMetadata": {"report.json": {"chars": 11, "sha256": "abc123"}},
			"trajectory": "[ACTION] write_artifact({})\n[OBSERVATION] write_artifact: {\"ok\":true}",
			"metrics": {
				"turns": 3,
				"toolCalls": 4,
				"toolErrors": 1,
				"hookBlocks": 0,
				"loadedSkills": ["json-check"],
				"compactionCount": 2,
				"tokenUsage": {
					"promptTokens": 2000,
					"cachedContentTokens": 1200,
					"uncachedPromptTokens": 800,
					"outputTokens": 300,
					"thoughtTokens": 50,
					"totalTokens": 2350,
					"cacheHitRate": 0.6,
					"llmCalls": 3,
					"cacheHitCalls": 2
				}
			}
		}`)

		res, err := DecodeRollout(raw)
		if err != nil {
			t.Fatalf("DecodeRollout failed: %v", err)
		}
		if res.Status != RolloutStatusSubmitted || !res.Submitted {
			t.Errorf("unexpected status/submitted: %q / %v", res.Status, res.Submitted)
		}
		if res.FinalSummary == nil || *res.FinalSummary != "Done cleanly" {
			t.Errorf("unexpected finalSummary: %v", res.FinalSummary)
		}
		if res.Metrics.CompactionCount != 2 || res.Metrics.ToolErrors != 1 {
			t.Errorf("unexpected metrics: %+v", res.Metrics)
		}
		if res.Metrics.TokenUsage.CacheHitRate != 0.6 || res.Metrics.TokenUsage.CachedContentTokens != 1200 {
			t.Errorf("unexpected rollout tokenUsage: %+v", res.Metrics.TokenUsage)
		}
		if meta, ok := res.ArtifactMetadata["report.json"]; !ok || meta.Chars != 11 || meta.SHA256 != "abc123" {
			t.Errorf("unexpected artifactMetadata: %+v", res.ArtifactMetadata)
		}
	})

	t.Run("DecodePropose", func(t *testing.T) {
		raw := json.RawMessage(`{
			"role": "INV",
			"hypothesis": "Add beforeFinish hook to validate report.json keys",
			"harness": {
				"system": "You are methodical.",
				"skills": {
					"json-check": {"description": "Check JSON", "body": "Verify required keys."}
				},
				"hooks": [
					{
						"id": "require-report-keys",
						"event": "beforeFinish",
						"requireArtifactNames": ["report.json"],
						"requireJsonKeys": {"artifact": "report.json", "keys": ["summary", "items"]},
						"blockReason": "report.json must include summary and items"
					},
					{
						"id": "hint-bad-json",
						"event": "afterTool",
						"toolName": "write_artifact",
						"matchErrorRegex": "JSON",
						"appendHint": "Validate JSON syntax."
					}
				]
			},
			"diff": {
				"hasChanges": true,
				"changes": [
					{"changeId": "hook:require-report-keys", "kind": "added", "summary": "Added beforeFinish hook", "detail": "+hook"}
				],
				"editsMd": "## hook:require-report-keys (added)\n+hook"
			},
			"attempts": 1,
			"fallbackUsed": false,
			"validationIssues": [],
			"tokenUsage": {
				"promptTokens": 1500,
				"cachedContentTokens": 1000,
				"uncachedPromptTokens": 500,
				"outputTokens": 200,
				"thoughtTokens": 40,
				"totalTokens": 1740,
				"cacheHitRate": 0.6667,
				"llmCalls": 1,
				"cacheHitCalls": 1
			}
		}`)

		res, err := DecodePropose(raw)
		if err != nil {
			t.Fatalf("DecodePropose failed: %v", err)
		}
		if res.Role != "INV" || !res.Diff.HasChanges || len(res.Diff.Changes) != 1 {
			t.Errorf("unexpected propose payload: %+v", res)
		}
		if len(res.Harness.Hooks) != 2 {
			t.Fatalf("expected 2 hooks, got %d", len(res.Harness.Hooks))
		}
		if res.Harness.Hooks[0].RequireJSONKeys == nil || res.Harness.Hooks[0].RequireJSONKeys.Artifact != "report.json" {
			t.Errorf("unexpected beforeFinish hook: %+v", res.Harness.Hooks[0])
		}
		if res.Harness.Hooks[1].Event != HookEventAfterTool || res.Harness.Hooks[1].MatchErrorRegex != "JSON" {
			t.Errorf("unexpected afterTool hook: %+v", res.Harness.Hooks[1])
		}
	})

	t.Run("DecodeCompose", func(t *testing.T) {
		raw := json.RawMessage(`{
			"decision": "SYNTHESIZE",
			"reasoning": "INV hook and DOM skill both improved probe quality",
			"candidateHarness": {"system": "Updated", "skills": {}, "hooks": []},
			"diff": {"hasChanges": true, "changes": [], "editsMd": "## system (modified)\n+Updated"},
			"skippedLlm": false,
			"attempts": 1,
			"fallbackUsed": false,
			"validationIssues": [{"code": "SYSTEM_TOO_LONG", "path": "system", "message": "too long"}],
			"tokenUsage": {
				"promptTokens": 3000,
				"cachedContentTokens": 2100,
				"uncachedPromptTokens": 900,
				"outputTokens": 250,
				"thoughtTokens": 60,
				"totalTokens": 3310,
				"cacheHitRate": 0.7,
				"llmCalls": 1,
				"cacheHitCalls": 1
			}
		}`)

		res, err := DecodeCompose(raw)
		if err != nil {
			t.Fatalf("DecodeCompose failed: %v", err)
		}
		if res.Decision != ComposeDecisionSynthesize || res.SkippedLLM || res.Attempts != 1 {
			t.Errorf("unexpected compose payload: %+v", res)
		}
		if len(res.ValidationIssues) != 1 || res.ValidationIssues[0].Code != "SYSTEM_TOO_LONG" {
			t.Errorf("unexpected validationIssues: %+v", res.ValidationIssues)
		}
	})

	t.Run("DecodeReflect", func(t *testing.T) {
		raw := json.RawMessage(`{
			"reflection": {
				"adoptCandidate": true,
				"adoptReasoning": "Zero tool errors in final rollout",
				"attributions": [
					{"changeId": "hook:require-report-keys", "verdict": "helped", "observation": "Prevented premature finish"}
				],
				"libraryAction": "COMMIT",
				"libraryEntry": {
					"cue": "JSON deliverable tasks",
					"lesson": "Add requireJsonKeys beforeFinish hook",
					"evidence": "Eliminated missing key on final rollout",
					"confidence": "high"
				}
			},
			"decision": "adopt",
			"adopted": true,
			"effectiveLibraryAction": "COMMIT",
			"effectiveLibraryEntry": {
				"cue": "JSON deliverable tasks",
				"lesson": "Add requireJsonKeys beforeFinish hook",
				"evidence": "Eliminated missing key on final rollout",
				"confidence": "high"
			},
			"guardReasons": [],
			"attempts": 1,
			"fallbackUsed": false,
			"tokenUsage": {
				"promptTokens": 2500,
				"cachedContentTokens": 1800,
				"uncachedPromptTokens": 700,
				"outputTokens": 180,
				"thoughtTokens": 30,
				"totalTokens": 2710,
				"cacheHitRate": 0.72,
				"llmCalls": 1,
				"cacheHitCalls": 1
			}
		}`)

		res, err := DecodeReflect(raw)
		if err != nil {
			t.Fatalf("DecodeReflect failed: %v", err)
		}
		if !res.Adopted || res.Decision != RunDecisionAdopt || res.EffectiveLibraryAction != LibraryActionCommit {
			t.Errorf("unexpected reflect payload: %+v", res)
		}
		if res.Reflection == nil || len(res.Reflection.Attributions) != 1 || res.Reflection.Attributions[0].Verdict != AttributionVerdictHelped {
			t.Errorf("unexpected reflection: %+v", res.Reflection)
		}
		if res.EffectiveLibraryEntry == nil || res.EffectiveLibraryEntry.Confidence != LibraryConfidenceHigh {
			t.Errorf("unexpected effectiveLibraryEntry: %+v", res.EffectiveLibraryEntry)
		}
	})

	t.Run("DecodeReflect fallback null", func(t *testing.T) {
		raw := json.RawMessage(`{
			"reflection": null,
			"decision": "rollback",
			"adopted": false,
			"effectiveLibraryAction": "NO_ENTRY",
			"effectiveLibraryEntry": null,
			"guardReasons": ["Reflect output failed validation across 2 attempts"],
			"attempts": 2,
			"fallbackUsed": true,
			"tokenUsage": {"promptTokens":100,"cachedContentTokens":0,"uncachedPromptTokens":100,"outputTokens":20,"thoughtTokens":0,"totalTokens":120,"cacheHitRate":0,"llmCalls":2,"cacheHitCalls":0}
		}`)
		res, err := DecodeReflect(raw)
		if err != nil {
			t.Fatalf("DecodeReflect fallback failed: %v", err)
		}
		if res.Reflection != nil || res.EffectiveLibraryEntry != nil || !res.FallbackUsed || len(res.GuardReasons) != 1 {
			t.Errorf("unexpected fallback reflect payload: %+v", res)
		}
	})

	t.Run("EmptyNullAndMalformedRejected", func(t *testing.T) {
		for _, bad := range []json.RawMessage{nil, json.RawMessage(``), json.RawMessage(`null`), json.RawMessage(`[]`), json.RawMessage(`{bad`)} {
			if _, err := DecodeRollout(bad); err == nil {
				t.Errorf("DecodeRollout(%s) expected error", string(bad))
			}
			if _, err := DecodePropose(bad); err == nil {
				t.Errorf("DecodePropose(%s) expected error", string(bad))
			}
			if _, err := DecodeCompose(bad); err == nil {
				t.Errorf("DecodeCompose(%s) expected error", string(bad))
			}
			if _, err := DecodeReflect(bad); err == nil {
				t.Errorf("DecodeReflect(%s) expected error", string(bad))
			}
		}
	})
}

func TestFindStepAndAPIErrorString(t *testing.T) {
	steps := []RunStepRecord{
		{StepName: StepBaseRollout, Payload: json.RawMessage(`{}`)},
		{StepName: StepCompose, Payload: json.RawMessage(`{}`)},
	}
	if rec, ok := FindStep(steps, StepCompose); !ok || rec.StepName != StepCompose {
		t.Errorf("FindStep(compose) failed: ok=%v rec=%+v", ok, rec)
	}
	if _, ok := FindStep(steps, StepReflect); ok {
		t.Errorf("FindStep(reflect) expected false")
	}

	e1 := &APIError{StatusCode: 404, Code: ErrCodeRunNotFound, Message: "not found"}
	if got := e1.Error(); !strings.Contains(got, "404") || !strings.Contains(got, ErrCodeRunNotFound) {
		t.Errorf("APIError.Error() = %q", got)
	}
	e2 := &APIError{StatusCode: 502, Message: "Bad Gateway"}
	if got := e2.Error(); got != "API error 502: Bad Gateway" {
		t.Errorf("APIError.Error() without code = %q", got)
	}
}

func TestValidateToolGraduationFieldsAndCodeHash(t *testing.T) {
	validNames := []string{
		"a",
		"0",
		"csv-sum",
		"parse_json_v2",
		"a" + strings.Repeat("b", 47), // 48 chars max
	}
	for _, name := range validNames {
		if err := ValidateToolName(name); err != nil {
			t.Errorf("ValidateToolName(%q) unexpected error: %v", name, err)
		}
	}

	invalidNames := []string{
		"",
		"UpperCase",
		"-leading-dash",
		"_leading_under",
		"has.dot",
		"has/slash",
		"../escape",
		"a" + strings.Repeat("b", 48), // 49 chars
		// 6 built-in executor tools
		"list_inputs",
		"read_input",
		"load_skill",
		"write_artifact",
		"submit_deliverable",
		"run_custom_tool",
		// 3 reserved static tool module filenames
		"index",
		"registry",
		"types",
	}
	for _, name := range invalidNames {
		if err := ValidateToolName(name); err == nil {
			t.Errorf("ValidateToolName(%q) expected error, got nil", name)
		}
	}

	for _, n := range []int{1, 3, 100} {
		if err := ValidateMinSuccesses(n); err != nil {
			t.Errorf("ValidateMinSuccesses(%d) unexpected error: %v", n, err)
		}
	}
	for _, n := range []int{-1, 0, 101} {
		if err := ValidateMinSuccesses(n); err == nil {
			t.Errorf("ValidateMinSuccesses(%d) expected error, got nil", n)
		}
	}

	for _, r := range []float64{0, 0.2, 1} {
		if err := ValidateMaxFailureRate(r); err != nil {
			t.Errorf("ValidateMaxFailureRate(%v) unexpected error: %v", r, err)
		}
	}
	for _, r := range []float64{-0.01, 1.01, math.NaN(), math.Inf(1), math.Inf(-1)} {
		if err := ValidateMaxFailureRate(r); err == nil {
			t.Errorf("ValidateMaxFailureRate(%v) expected error, got nil", r)
		}
	}

	// Known SHA-256 hex digest of "export function run() { return 1; }"
	code := "export function run() { return 1; }"
	hash := ComputeCodeHash(code)
	if len(hash) != 64 {
		t.Fatalf("ComputeCodeHash len = %d, want 64", len(hash))
	}
	if err := ValidateCodeHash(hash); err != nil {
		t.Errorf("ValidateCodeHash(%q) unexpected error: %v", hash, err)
	}
	for _, bad := range []string{"", "abc", strings.Repeat("A", 64), strings.Repeat("g", 64), strings.Repeat("0", 63), strings.Repeat("0", 65)} {
		if err := ValidateCodeHash(bad); err == nil {
			t.Errorf("ValidateCodeHash(%q) expected error, got nil", bad)
		}
	}

	if err := ValidatePRURL("https://github.com/org/repo/pull/42"); err != nil {
		t.Errorf("ValidatePRURL valid failed: %v", err)
	}
	exactMaxPRURL := "https://github.com/" + strings.Repeat("a", MaxPRURLChars-len("https://github.com/"))
	if err := ValidatePRURL(exactMaxPRURL); err != nil {
		t.Errorf("ValidatePRURL(%d chars) unexpected error: %v", MaxPRURLChars, err)
	}
	if err := ValidatePRURL(exactMaxPRURL + "b"); err == nil {
		t.Errorf("ValidatePRURL(%d chars) expected error, got nil", MaxPRURLChars+1)
	}
	for _, bad := range []string{"", " https://github.com/a/b/pull/1", "ftp://github.com/a/b/pull/1", "https://user:pass@github.com/a/b/pull/1", "https://github.com/a\n/b"} {
		if err := ValidatePRURL(bad); err == nil {
			t.Errorf("ValidatePRURL(%q) expected error, got nil", bad)
		}
	}

	removeFalse := false
	validReq := MarkToolGraduatedRequest{
		ExpectedCodeHash:      hash,
		PRURL:                 "https://github.com/org/repo/pull/13",
		RemoveFromCustomTools: &removeFalse,
	}
	if err := ValidateMarkToolGraduatedRequest(validReq); err != nil {
		t.Errorf("ValidateMarkToolGraduatedRequest valid failed: %v", err)
	}
	if err := ValidateMarkToolGraduatedRequest(MarkToolGraduatedRequest{ExpectedCodeHash: "bad"}); err == nil {
		t.Errorf("ValidateMarkToolGraduatedRequest bad hash expected error")
	}
}

func TestHarnessTreeCustomToolsBackwardCompatAndDecode(t *testing.T) {
	// Legacy HarnessTree without customTools decodes cleanly to nil map
	var legacy HarnessTree
	if err := json.Unmarshal([]byte(`{"system":"seed","skills":{},"hooks":[]}`), &legacy); err != nil {
		t.Fatalf("unmarshal legacy HarnessTree: %v", err)
	}
	if len(legacy.CustomTools) != 0 {
		t.Errorf("expected empty CustomTools for legacy HarnessTree, got %+v", legacy.CustomTools)
	}

	// HarnessTree with customTools + graduated flag
	var modern HarnessTree
	raw := `{
		"system": "Use csv_sum when summing CSV.",
		"skills": {},
		"hooks": [],
		"customTools": {
			"csv_sum": {
				"description": "Sum CSV numeric column",
				"argsSchema": "{\"values\":\"number[]\"}",
				"code": "export function run(args) { return { sum: 0 }; }",
				"graduated": true
			}
		}
	}`
	if err := json.Unmarshal([]byte(raw), &modern); err != nil {
		t.Fatalf("unmarshal modern HarnessTree: %v", err)
	}
	tool, ok := modern.CustomTools["csv_sum"]
	if !ok || !tool.Graduated || tool.Description != "Sum CSV numeric column" {
		t.Errorf("unexpected decoded customTool: ok=%v tool=%+v", ok, tool)
	}
}
