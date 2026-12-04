package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/render"
)

func TestRunsAndRunsGetCommands(t *testing.T) {
	t.Parallel()

	baseStepPayload, _ := json.Marshal(api.RolloutResult{
		Status:       api.RolloutStatusSubmitted,
		Submitted:    true,
		FinalSummary: strPtr("Base rollout done"),
		Artifacts:    map[string]string{"out.txt": "hello"},
		Trajectory:   "[ASSISTANT] Planning\n[ACTION] read_file\n[OBSERVATION ERROR] missing [HINT] check path",
		Metrics: api.RolloutMetrics{
			Turns:           3,
			ToolCalls:       2,
			ToolErrors:      1,
			HookBlocks:      0,
			CompactionCount: 1,
			TokenUsage:      api.TokenUsageSummary{CacheHitRate: 0.55, PromptTokens: 400, CachedContentTokens: 220},
		},
	})
	proposePayload, _ := json.Marshal(api.ProposeStepPayload{
		Role:       "INV",
		Hypothesis: "Add verification checklist",
		Attempts:   1,
		Diff: api.HarnessDiff{
			HasChanges: true,
			Changes:    []api.HarnessEdit{{ChangeID: "c1", Kind: api.HarnessChangeAdded, Summary: "Add checklist"}},
			EditsMd:    "## system\n+Always verify outputs.",
		},
		TokenUsage: api.TokenUsageSummary{CacheHitRate: 0.60},
	})
	composePayload, _ := json.Marshal(api.ComposeStepPayload{
		Decision:  api.ComposeDecisionSynthesize,
		Reasoning: "Merged INV and DOM edits",
		Attempts:  1,
		Diff: api.HarnessDiff{
			HasChanges: true,
			EditsMd:    "## system\n+Combined rule.",
		},
		TokenUsage: api.TokenUsageSummary{CacheHitRate: 0.50},
	})
	reflectPayload, _ := json.Marshal(api.ReflectStepPayload{
		Decision:               api.RunDecisionAdopt,
		Adopted:                true,
		EffectiveLibraryAction: api.LibraryActionCommit,
		Attempts:               1,
		Reflection: &api.ReflectOutput{
			AdoptCandidate: true,
			AdoptReasoning: "Reduced tool errors to 0",
			Attributions: []api.ReflectAttribution{
				{ChangeID: "c1", Verdict: api.AttributionVerdictHelped, Observation: "Prevented missing check"},
			},
			LibraryAction: api.LibraryActionCommit,
			LibraryEntry: &api.LibraryEntryInput{
				Cue:        "When reading files",
				Lesson:     "List directory first",
				Evidence:   "0 errors on final rollout",
				Confidence: api.LibraryConfidenceHigh,
			},
		},
		TokenUsage: api.TokenUsageSummary{CacheHitRate: 0.80},
	})

	runDetail := api.RunDetailResponse{
		Domain: "demo",
		RunSummary: api.RunSummary{
			RunID:               testRunID,
			TaskID:              "audit-1",
			Status:              api.RunStatusCompleted,
			CurrentStep:         strPtr(api.PhaseReflect),
			BaseHarnessVersion:  intPtr(1),
			FinalHarnessVersion: intPtr(2),
			ComposeDecision:     strPtr(api.ComposeDecisionSynthesize),
			Decision:            strPtr(api.RunDecisionAdopt),
			Adopted:             true,
			LibraryAction:       strPtr(api.LibraryActionCommit),
			EffectiveConfig: api.RunConfig{
				SolverModel:   "gemini-2.5-flash",
				ImproverModel: "gemini-2.5-pro",
				MaxToolTurns:  15,
			},
			TokenUsage: &api.RunTokenUsage{
				TokenUsageSummary: api.TokenUsageSummary{
					PromptTokens:         2000,
					CachedContentTokens:  1400,
					UncachedPromptTokens: 600,
					OutputTokens:         300,
					ThoughtTokens:        100,
					TotalTokens:          2400,
					CacheHitRate:         0.70,
					LLMCalls:             6,
					CacheHitCalls:        5,
				},
				Solver: &api.TokenUsageSummary{
					PromptTokens:        1200,
					CachedContentTokens: 900,
					CacheHitRate:        0.75,
					TotalTokens:         1400,
					LLMCalls:            4,
					CacheHitCalls:       3,
				},
				Improver: &api.TokenUsageSummary{
					PromptTokens:        800,
					CachedContentTokens: 500,
					CacheHitRate:        0.625,
					TotalTokens:         1000,
					LLMCalls:            2,
					CacheHitCalls:       2,
				},
			},
			Timestamps: api.RunTimestamps{
				CreatedAt:   "2026-12-04T10:00:00Z",
				StartedAt:   strPtr("2026-12-04T10:00:02Z"),
				CompletedAt: strPtr("2026-12-04T10:01:00Z"),
			},
		},
		Deliverable: &api.RolloutResult{
			Status:       api.RolloutStatusSubmitted,
			Submitted:    true,
			FinalSummary: strPtr("All checks passed"),
			Artifacts:    map[string]string{"report.md": "# Report"},
			ArtifactMetadata: map[string]api.RolloutArtifactMetadata{
				"report.md": {Chars: 8, SHA256: "abc"},
			},
			Metrics: api.RolloutMetrics{Turns: 2, ToolCalls: 2, LoadedSkills: []string{"verify"}},
		},
		Reflection: &api.ReflectOutput{
			AdoptCandidate: true,
			AdoptReasoning: "Reduced tool errors to 0",
			LibraryAction:  api.LibraryActionCommit,
		},
		Steps: []api.RunStepRecord{
			{StepName: api.StepBaseRollout, Payload: baseStepPayload, CreatedAt: "2026-12-04T10:00:05Z"},
			{StepName: api.StepProposeINV, Payload: proposePayload, CreatedAt: "2026-12-04T10:00:15Z"},
			{StepName: api.StepCompose, Payload: composePayload, CreatedAt: "2026-12-04T10:00:35Z"},
			{StepName: api.StepReflect, Payload: reflectPayload, CreatedAt: "2026-12-04T10:00:55Z"},
		},
	}

	var gotIncludeSteps string
	var gotRunsLimit string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/domains/demo/runs":
			gotRunsLimit = r.URL.Query().Get("limit")
			_ = json.NewEncoder(w).Encode(api.RunListResponse{
				Domain: "demo",
				Count:  1,
				Runs:   []api.RunSummary{runDetail.RunSummary},
			})
		case "/domains/demo/runs/" + testRunID:
			gotIncludeSteps = r.URL.Query().Get("includeSteps")
			resp := runDetail
			if gotIncludeSteps != "true" {
				resp.Steps = nil
			}
			_ = json.NewEncoder(w).Encode(resp)
		default:
			http.Error(w, `{"error":{"code":"RUN_NOT_FOUND","message":"run not found"}}`, http.StatusNotFound)
		}
	}))
	defer srv.Close()

	// runs text table
	var stdout, stderr bytes.Buffer
	code := Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "runs", "--limit", "15",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitSuccess {
		t.Fatalf("runs text failed: code=%d stderr=%q", code, stderr.String())
	}
	if gotRunsLimit != "15" {
		t.Fatalf("limit query = %q, want 15", gotRunsLimit)
	}
	out := stdout.String()
	for _, wantCol := range []string{"RUN ID", "TASK", "STATUS", "STEP", "DECISION", "VER", "MODELS", "CACHE%", "CREATED", testRunID, "v1->v2", "70%"} {
		if !strings.Contains(out, wantCol) {
			t.Fatalf("runs table missing %q in:\n%s", wantCol, out)
		}
	}

	// runs --json
	stdout.Reset()
	code = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "--json", "runs",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitSuccess {
		t.Fatalf("runs json failed: code=%d", code)
	}
	var listDecoded api.RunListResponse
	if err := json.Unmarshal(stdout.Bytes(), &listDecoded); err != nil {
		t.Fatalf("invalid runs JSON: %v", err)
	}
	if listDecoded.Count != 1 {
		t.Fatalf("unexpected count: %d", listDecoded.Count)
	}

	// runs get --steps text
	stdout.Reset()
	code = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "runs", "get", testRunID, "--steps",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitSuccess {
		t.Fatalf("runs get --steps failed: code=%d stderr=%q", code, stderr.String())
	}
	if gotIncludeSteps != "true" {
		t.Fatalf("expected includeSteps=true, got %q", gotIncludeSteps)
	}
	detailOut := stdout.String()
	for _, want := range []string{
		"Solver:",
		"Improver:",
		"70.0%",
		"All checks passed",
		"report.md",
		"[base-rollout]",
		"[propose-inv]",
		"[compose]",
		"[reflect]",
		"Add verification checklist",
		"Merged INV and DOM edits",
		"Prevented missing check",
		"[OBSERVATION ERROR]",
		"+Always verify outputs.",
	} {
		if !strings.Contains(detailOut, want) {
			t.Fatalf("runs get --steps missing %q in:\n%s", want, detailOut)
		}
	}

	// runs get --json
	stdout.Reset()
	code = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "--json", "runs", "get", testRunID, "--steps",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitSuccess {
		t.Fatalf("runs get json failed: code=%d", code)
	}
	var detailDecoded api.RunDetailResponse
	if err := json.Unmarshal(stdout.Bytes(), &detailDecoded); err != nil {
		t.Fatalf("invalid detail JSON: %v", err)
	}
	if len(detailDecoded.Steps) != 4 {
		t.Fatalf("expected 4 steps, got %d", len(detailDecoded.Steps))
	}
}

func TestHarnessAndLibraryCommands(t *testing.T) {
	t.Parallel()

	harnessResp := api.HarnessResponse{
		Domain:        "demo",
		TotalVersions: 2,
		Current: api.CurrentHarnessInfo{
			Version:       2,
			ParentVersion: intPtr(1),
			SourceRunID:   strPtr(testRunID),
			CreatedAt:     "2026-12-04T10:01:00Z",
			EditsMd:       "## system\n-old line\n+new line",
			Edits:         []api.HarnessEdit{{ChangeID: "sys-1", Kind: api.HarnessChangeModified, Summary: "Refine system"}},
			Harness: api.HarnessTree{
				System: "Always verify JSON schema.",
				Skills: map[string]api.HarnessSkill{
					"json-check": {Description: "Validate JSON keys", Body: "Check all required keys."},
				},
				Hooks: []api.HarnessHook{
					{ID: "h1", Event: api.HookEventBeforeFinish, RequireArtifactNames: []string{"result.json"}, BlockReason: "result.json required"},
				},
			},
		},
		Versions: []api.HarnessVersionSummary{
			{
				Version:       2,
				ParentVersion: intPtr(1),
				SourceRunID:   strPtr(testRunID),
				IsActive:      true,
				EditsMd:       "## system\n-old line\n+new line",
				Edits:         []api.HarnessEdit{{ChangeID: "sys-1", Kind: api.HarnessChangeModified, Summary: "Refine system"}},
				CreatedAt:     "2026-12-04T10:01:00Z",
				Harness: &api.HarnessTree{
					System: "Always verify JSON schema.",
					Skills: map[string]api.HarnessSkill{"json-check": {Description: "Validate JSON keys", Body: "Check all required keys."}},
					Hooks:  []api.HarnessHook{{ID: "h1", Event: api.HookEventBeforeFinish}},
				},
			},
			{
				Version:   1,
				IsActive:  false,
				EditsMd:   "No changes.",
				CreatedAt: "2026-12-04T09:00:00Z",
				Harness:   &api.HarnessTree{System: "Seed system."},
			},
		},
	}

	libraryResp := api.LibraryResponse{
		Domain: "demo",
		Count:  2,
		Entries: []api.LibraryEntry{
			{
				EntryID:              "lib_1",
				SourceRunID:          testRunID,
				HarnessVersionBefore: 1,
				HarnessVersionAfter:  intPtr(2),
				Cue:                  "Missing JSON key",
				Lesson:               "Validate required keys before submit",
				Evidence:             "Final rollout passed hook",
				Confidence:           api.LibraryConfidenceHigh,
				CreatedAt:            "2026-12-04T10:01:00Z",
			},
			{
				EntryID:              "lib_2",
				SourceRunID:          testRunID,
				HarnessVersionBefore: 2,
				HarnessVersionAfter:  nil, // rollback anti-pattern
				Cue:                  "Overly broad regex hook",
				Lesson:               "Avoid matching generic errors",
				Evidence:             "Rolled back after hook block loop",
				Confidence:           api.LibraryConfidenceMedium,
				CreatedAt:            "2026-12-04T10:05:00Z",
			},
		},
	}

	var gotIncludeHarness string
	var gotLibraryLimit string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/domains/demo/harness":
			gotIncludeHarness = r.URL.Query().Get("includeHarness")
			_ = json.NewEncoder(w).Encode(harnessResp)
		case "/domains/demo/library":
			gotLibraryLimit = r.URL.Query().Get("limit")
			_ = json.NewEncoder(w).Encode(libraryResp)
		default:
			http.Error(w, "not found", http.StatusNotFound)
		}
	}))
	defer srv.Close()

	// harness with --include-harness and --diff 1
	var stdout, stderr bytes.Buffer
	code := Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "harness", "--include-harness", "--diff", "1",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitSuccess {
		t.Fatalf("harness failed: code=%d stderr=%q", code, stderr.String())
	}
	if gotIncludeHarness != "true" {
		t.Fatalf("expected includeHarness=true, got %q", gotIncludeHarness)
	}
	out := stdout.String()
	for _, want := range []string{"Always verify JSON schema.", "json-check", "h1 (beforeFinish)", "Diff (v1)", "No changes."} {
		if !strings.Contains(out, want) {
			t.Fatalf("harness output missing %q in:\n%s", want, out)
		}
	}

	// harness default latest diff shows v2 editsMd
	stdout.Reset()
	code = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "harness",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitSuccess {
		t.Fatalf("harness default failed: code=%d", code)
	}
	if !strings.Contains(stdout.String(), "Diff (v2)") || !strings.Contains(stdout.String(), "+new line") {
		t.Fatalf("expected v2 diff in output:\n%s", stdout.String())
	}

	// harness --diff for missing version exits 2
	stdout.Reset()
	stderr.Reset()
	code = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "harness", "--diff", "99",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitUsageError {
		t.Fatalf("expected exit 2 for missing --diff version, got %d (stderr=%q)", code, stderr.String())
	}

	// harness --json
	stdout.Reset()
	code = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "--json", "harness",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitSuccess {
		t.Fatalf("harness json failed: code=%d", code)
	}
	var hDecoded api.HarnessResponse
	if err := json.Unmarshal(stdout.Bytes(), &hDecoded); err != nil {
		t.Fatalf("invalid harness JSON: %v", err)
	}
	if hDecoded.Current.Version != 2 {
		t.Fatalf("unexpected current version: %d", hDecoded.Current.Version)
	}

	// library text (including rollback anti-pattern v2->x)
	stdout.Reset()
	code = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "library", "--limit", "25",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitSuccess {
		t.Fatalf("library failed: code=%d stderr=%q", code, stderr.String())
	}
	if gotLibraryLimit != "25" {
		t.Fatalf("library limit = %q, want 25", gotLibraryLimit)
	}
	libOut := stdout.String()
	for _, want := range []string{"HIGH", "MED", "v1->v2", "v2->x", "Missing JSON key", "Avoid matching generic errors", "Rolled back after hook block loop"} {
		if !strings.Contains(libOut, want) {
			t.Fatalf("library output missing %q in:\n%s", want, libOut)
		}
	}

	// library --json
	stdout.Reset()
	code = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "--json", "library",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitSuccess {
		t.Fatalf("library json failed: code=%d", code)
	}
	var libDecoded api.LibraryResponse
	if err := json.Unmarshal(stdout.Bytes(), &libDecoded); err != nil {
		t.Fatalf("invalid library JSON: %v", err)
	}
	if libDecoded.Count != 2 {
		t.Fatalf("unexpected library count: %d", libDecoded.Count)
	}
}

func TestConfigGetSetResetAndErrorExitCodes(t *testing.T) {
	t.Parallel()

	var lastPatchBody map[string]json.RawMessage
	updatedAt := "2026-12-04T10:10:00Z"

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/domains/demo/config":
			_ = json.NewEncoder(w).Encode(api.DomainConfigResponse{
				Domain: "demo",
				Overrides: api.RunConfigOverrides{
					SolverModel: strPtr("gemini-4-hydrogen"),
				},
				Defaults: api.RunConfig{
					SolverModel:   "gemini-2.5-flash",
					ImproverModel: "gemini-2.5-pro",
					MaxToolTurns:  15,
				},
				Effective: api.RunConfig{
					SolverModel:   "gemini-4-hydrogen",
					ImproverModel: "gemini-2.5-pro",
					MaxToolTurns:  15,
				},
				UpdatedAt: &updatedAt,
			})
		case r.Method == http.MethodPatch && r.URL.Path == "/domains/demo/config":
			lastPatchBody = nil
			if err := json.NewDecoder(r.Body).Decode(&lastPatchBody); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			_ = json.NewEncoder(w).Encode(api.DomainConfigResponse{
				Domain: "demo",
				Defaults: api.RunConfig{
					SolverModel:   "gemini-2.5-flash",
					ImproverModel: "gemini-2.5-pro",
					MaxToolTurns:  15,
				},
				Effective: api.RunConfig{
					SolverModel:   "gemini-2.5-flash",
					ImproverModel: "gemini-2.5-pro",
					MaxToolTurns:  10,
				},
				UpdatedAt: &updatedAt,
			})
		default:
			w.WriteHeader(http.StatusInternalServerError)
			_ = json.NewEncoder(w).Encode(api.APIErrorResponse{
				Error: api.APIErrorBody{Code: api.ErrCodeInternalError, Message: "boom"},
			})
		}
	}))
	defer srv.Close()

	// config get text
	var stdout, stderr bytes.Buffer
	code := Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "config", "get",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitSuccess {
		t.Fatalf("config get failed: code=%d stderr=%q", code, stderr.String())
	}
	for _, want := range []string{"KEY", "OVERRIDE", "DEFAULT", "EFFECTIVE", "solverModel", "gemini-4-hydrogen", "gemini-2.5-flash", "2026-12-04 10:10:00Z"} {
		if !strings.Contains(stdout.String(), want) {
			t.Fatalf("config get missing %q in:\n%s", want, stdout.String())
		}
	}

	// config set sends only changed fields
	stdout.Reset()
	code = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "--json", "config", "set", "--max-tool-turns", "10",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitSuccess {
		t.Fatalf("config set failed: code=%d stderr=%q", code, stderr.String())
	}
	if len(lastPatchBody) != 1 || string(lastPatchBody["maxToolTurns"]) != "10" {
		t.Fatalf("config set patch body = %v, want only maxToolTurns:10", lastPatchBody)
	}

	// config reset (all omitted) sends all 3 explicit nulls
	stdout.Reset()
	code = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "config", "reset",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitSuccess {
		t.Fatalf("config reset all failed: code=%d stderr=%q", code, stderr.String())
	}
	if len(lastPatchBody) != 3 ||
		string(lastPatchBody["solverModel"]) != "null" ||
		string(lastPatchBody["improverModel"]) != "null" ||
		string(lastPatchBody["maxToolTurns"]) != "null" {
		t.Fatalf("config reset all body = %v, want 3 explicit nulls", lastPatchBody)
	}

	// config reset partial sends only specified explicit null(s)
	stdout.Reset()
	code = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "demo", "config", "reset", "--improver-model",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitSuccess {
		t.Fatalf("config reset partial failed: code=%d stderr=%q", code, stderr.String())
	}
	if len(lastPatchBody) != 1 || string(lastPatchBody["improverModel"]) != "null" {
		t.Fatalf("config reset partial body = %v, want only improverModel:null", lastPatchBody)
	}

	// Validation & flag errors -> exit code 2
	invalidCases := [][]string{
		{"config", "set"},
		{"config", "set", "--solver-model", ""},
		{"config", "set", "--max-tool-turns", "0"},
		{"config", "set", "--max-tool-turns", "31"},
		{"config", "reset", "--solver-model=false"},
		{"config", "bogus"},
		{"runs", "--limit", "0"},
		{"runs", "--limit", "101"},
		{"runs", "--unknown-flag"},
		{"runs", "get"},
		{"runs", "get", "bad-run-id"},
		{"harness", "--limit", "101"},
		{"harness", "--diff", "0"},
		{"library", "--limit", "201"},
		{"unknown-subcommand"},
	}
	for _, args := range invalidCases {
		stdout.Reset()
		stderr.Reset()
		c := Execute(context.Background(), args, Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			HTTPClient: srv.Client(),
		})
		if c != ExitUsageError {
			t.Fatalf("args %v: expected exit 2, got %d (stderr=%q)", args, c, stderr.String())
		}
		if stdout.Len() != 0 {
			t.Fatalf("args %v: expected empty stdout on exit 2, got %q", args, stdout.String())
		}
	}

	// API 500 error -> exit code 1
	stdout.Reset()
	stderr.Reset()
	code = Execute(context.Background(), []string{
		"--api-url", srv.URL, "--domain", "broken-domain", "config", "get",
	}, Dependencies{Stdout: &stdout, Stderr: &stderr, HTTPClient: srv.Client()})
	if code != ExitRuntimeError {
		t.Fatalf("expected exit 1 on API 500 error, got %d (stderr=%q)", code, stderr.String())
	}
	if !strings.Contains(stderr.String(), "INTERNAL_ERROR") || !strings.Contains(stderr.String(), "boom") {
		t.Fatalf("expected API error details on stderr, got %q", stderr.String())
	}
	if stdout.Len() != 0 {
		t.Fatalf("expected empty stdout on API error, got %q", stdout.String())
	}

	// Root and config with no args print help and exit 0.
	for _, helpArgs := range [][]string{{}, {"config"}} {
		stdout.Reset()
		stderr.Reset()
		c := Execute(context.Background(), helpArgs, Dependencies{Stdout: &stdout, Stderr: &stderr})
		if c != ExitSuccess {
			t.Fatalf("args %v: expected exit 0 for help, got %d (stderr=%q)", helpArgs, c, stderr.String())
		}
		if !strings.Contains(stdout.String(), "Usage:") {
			t.Fatalf("args %v: expected Usage on stdout, got %q", helpArgs, stdout.String())
		}
	}
}

func TestFormatKeepBaseAndEmptyStates(t *testing.T) {
	t.Parallel()

	var buf bytes.Buffer
	theme := render.DefaultTheme()

	keepBaseDetail := api.RunDetailResponse{
		Domain: "demo",
		RunSummary: api.RunSummary{
			RunID:           testRunID,
			TaskID:          "keep-1",
			Status:          api.RunStatusCompleted,
			CurrentStep:     strPtr(api.PhaseCompose),
			ComposeDecision: strPtr(api.ComposeDecisionKeepBase),
			Decision:        strPtr(api.RunDecisionKeepBase),
			Timestamps:      api.RunTimestamps{CreatedAt: "2026-12-04T10:00:00Z"},
		},
	}
	if err := FormatRunDetail(&buf, keepBaseDetail, true, theme); err != nil {
		t.Fatalf("FormatRunDetail KEEP_BASE: %v", err)
	}
	out := buf.String()
	if !strings.Contains(out, "[– final-rollout]") || !strings.Contains(out, "[– reflect]") {
		t.Fatalf("expected skipped final-rollout and reflect for KEEP_BASE:\n%s", out)
	}
	if !strings.Contains(out, "No step payloads recorded yet.") {
		t.Fatalf("expected empty steps message:\n%s", out)
	}

	buf.Reset()
	if err := FormatRunList(&buf, api.RunListResponse{Domain: "demo"}, theme); err != nil {
		t.Fatalf("FormatRunList empty: %v", err)
	}
	if !strings.Contains(buf.String(), "No runs found.") {
		t.Fatalf("expected empty runs message: %q", buf.String())
	}

	buf.Reset()
	if err := FormatLibrary(&buf, api.LibraryResponse{Domain: "demo"}, theme); err != nil {
		t.Fatalf("FormatLibrary empty: %v", err)
	}
	if !strings.Contains(buf.String(), "No library entries found.") {
		t.Fatalf("expected empty library message: %q", buf.String())
	}
}

func TestFormatGuardRejectedLibraryLesson(t *testing.T) {
	t.Parallel()
	theme := render.DefaultTheme()

	rawRejectedReflection := &api.ReflectOutput{
		AdoptCandidate: false,
		AdoptReasoning: "Candidate regressed tool errors",
		LibraryAction:  api.LibraryActionCommit,
		LibraryEntry: &api.LibraryEntryInput{
			Cue:        "REJECTED_CUE_SECRET",
			Lesson:     "REJECTED_LESSON_SECRET",
			Evidence:   "Should never be printed as committed",
			Confidence: api.LibraryConfidenceHigh,
		},
	}

	t.Run("with reflect step uses EffectiveLibraryAction and hides rejected lesson", func(t *testing.T) {
		t.Parallel()
		reflectStepBytes, err := json.Marshal(api.ReflectStepPayload{
			Reflection:             rawRejectedReflection,
			Decision:               api.RunDecisionRollback,
			Adopted:                false,
			EffectiveLibraryAction: api.LibraryActionNoEntry,
			EffectiveLibraryEntry:  nil,
			GuardReasons:           []string{"rolled back candidate cannot commit unverified lesson"},
			Attempts:               1,
		})
		if err != nil {
			t.Fatalf("marshal reflect step: %v", err)
		}

		detail := api.RunDetailResponse{
			Domain: "demo",
			RunSummary: api.RunSummary{
				RunID:         testRunID,
				TaskID:        "guard-steps",
				Status:        api.RunStatusCompleted,
				Decision:      strPtr(api.RunDecisionRollback),
				LibraryAction: strPtr(api.LibraryActionNoEntry),
				Timestamps:    api.RunTimestamps{CreatedAt: "2026-12-04T10:00:00Z"},
			},
			Reflection: rawRejectedReflection,
			Steps: []api.RunStepRecord{
				{StepName: api.StepReflect, Payload: reflectStepBytes, CreatedAt: "2026-12-04T10:01:00Z"},
			},
		}

		var buf bytes.Buffer
		if err := FormatRunDetail(&buf, detail, true, theme); err != nil {
			t.Fatalf("FormatRunDetail: %v", err)
		}
		out := buf.String()
		if !strings.Contains(out, "NO_ENTRY (guarded)") {
			t.Fatalf("expected NO_ENTRY (guarded) in output:\n%s", out)
		}
		if !strings.Contains(out, "rolled back candidate cannot commit unverified lesson") {
			t.Fatalf("expected guard reason in output:\n%s", out)
		}
		if strings.Contains(out, "REJECTED_CUE_SECRET") || strings.Contains(out, "REJECTED_LESSON_SECRET") {
			t.Fatalf("guard-rejected lesson must NOT be printed:\n%s", out)
		}
	})

	t.Run("without reflect step uses detail.LibraryAction and hides rejected lesson", func(t *testing.T) {
		t.Parallel()
		for _, libAction := range []*string{strPtr(api.LibraryActionNoEntry), nil} {
			detail := api.RunDetailResponse{
				Domain: "demo",
				RunSummary: api.RunSummary{
					RunID:         testRunID,
					TaskID:        "guard-nosteps",
					Status:        api.RunStatusCompleted,
					Decision:      strPtr(api.RunDecisionRollback),
					LibraryAction: libAction,
					Timestamps:    api.RunTimestamps{CreatedAt: "2026-12-04T10:00:00Z"},
				},
				Reflection: rawRejectedReflection,
			}

			var buf bytes.Buffer
			if err := FormatRunDetail(&buf, detail, false, theme); err != nil {
				t.Fatalf("FormatRunDetail: %v", err)
			}
			out := buf.String()
			if !strings.Contains(out, "NO_ENTRY (guarded)") {
				t.Fatalf("expected NO_ENTRY (guarded) for libraryAction=%v:\n%s", libAction, out)
			}
			if strings.Contains(out, "REJECTED_CUE_SECRET") || strings.Contains(out, "REJECTED_LESSON_SECRET") {
				t.Fatalf("guard-rejected lesson must NOT be printed for libraryAction=%v:\n%s", libAction, out)
			}
		}
	})
}

func TestFormatSixStepStatesAndZeroDiffKeepBase(t *testing.T) {
	t.Parallel()
	theme := render.DefaultTheme()

	t.Run("zero-diff SYNTHESIZE with decision=keep_base skips final and reflect", func(t *testing.T) {
		t.Parallel()
		detail := api.RunDetailResponse{
			Domain: "demo",
			RunSummary: api.RunSummary{
				RunID:           testRunID,
				TaskID:          "zero-diff",
				Status:          api.RunStatusCompleted,
				CurrentStep:     strPtr(api.PhaseCompose),
				ComposeDecision: strPtr(api.ComposeDecisionSynthesize),
				Decision:        strPtr(api.RunDecisionKeepBase),
				Timestamps:      api.RunTimestamps{CreatedAt: "2026-12-04T10:00:00Z"},
			},
		}
		var buf bytes.Buffer
		if err := FormatRunDetail(&buf, detail, false, theme); err != nil {
			t.Fatalf("FormatRunDetail: %v", err)
		}
		out := buf.String()
		for _, want := range []string{"[✓ compose:SYNTHESIZE]", "[– final-rollout]", "[– reflect]"} {
			if !strings.Contains(out, want) {
				t.Fatalf("missing %q in:\n%s", want, out)
			}
		}
	})

	t.Run("currentStep nil phase alignment for queued, running, and failed", func(t *testing.T) {
		t.Parallel()

		// queued -> all 6 pending
		var buf bytes.Buffer
		queued := api.RunDetailResponse{
			Domain: "demo",
			RunSummary: api.RunSummary{
				RunID:      testRunID,
				TaskID:     "q-1",
				Status:     api.RunStatusQueued,
				Timestamps: api.RunTimestamps{CreatedAt: "2026-12-04T10:00:00Z"},
			},
		}
		if err := FormatRunDetail(&buf, queued, false, theme); err != nil {
			t.Fatalf("queued: %v", err)
		}
		for _, p := range workflowPhases {
			if !strings.Contains(buf.String(), "[· "+p+"]") {
				t.Fatalf("queued missing pending %s:\n%s", p, buf.String())
			}
		}

		// running with currentStep == nil and no steps -> step 0 (base-rollout) active
		buf.Reset()
		runningNil := api.RunDetailResponse{
			Domain: "demo",
			RunSummary: api.RunSummary{
				RunID:      testRunID,
				TaskID:     "r-nil",
				Status:     api.RunStatusRunning,
				Timestamps: api.RunTimestamps{CreatedAt: "2026-12-04T10:00:00Z"},
			},
		}
		if err := FormatRunDetail(&buf, runningNil, false, theme); err != nil {
			t.Fatalf("running nil: %v", err)
		}
		if !strings.Contains(buf.String(), "[● base-rollout]") || !strings.Contains(buf.String(), "[· propose]") {
			t.Fatalf("running currentStep==nil expected active base-rollout:\n%s", buf.String())
		}

		// failed with currentStep == nil and no steps -> all 6 pending (pre-step failure)
		buf.Reset()
		failedNilNoSteps := api.RunDetailResponse{
			Domain: "demo",
			RunSummary: api.RunSummary{
				RunID:      testRunID,
				TaskID:     "f-nil-0",
				Status:     api.RunStatusFailed,
				Error:      strPtr("dispatch failed"),
				Timestamps: api.RunTimestamps{CreatedAt: "2026-12-04T10:00:00Z"},
			},
		}
		if err := FormatRunDetail(&buf, failedNilNoSteps, false, theme); err != nil {
			t.Fatalf("failed nil no steps: %v", err)
		}
		for _, p := range workflowPhases {
			if !strings.Contains(buf.String(), "[· "+p+"]") {
				t.Fatalf("failed pre-step missing pending %s:\n%s", p, buf.String())
			}
		}

		// failed with currentStep == nil and base-rollout recorded -> base done, propose failed
		buf.Reset()
		failedNilWithSteps := api.RunDetailResponse{
			Domain: "demo",
			RunSummary: api.RunSummary{
				RunID:      testRunID,
				TaskID:     "f-nil-1",
				Status:     api.RunStatusFailed,
				Error:      strPtr("propose crashed"),
				Timestamps: api.RunTimestamps{CreatedAt: "2026-12-04T10:00:00Z"},
			},
			Steps: []api.RunStepRecord{
				{StepName: api.StepBaseRollout, Payload: json.RawMessage(`{}`), CreatedAt: "2026-12-04T10:00:05Z"},
			},
		}
		if err := FormatRunDetail(&buf, failedNilWithSteps, false, theme); err != nil {
			t.Fatalf("failed nil with steps: %v", err)
		}
		out := buf.String()
		if !strings.Contains(out, "[✓ base-rollout]") || !strings.Contains(out, "[✗ propose]") || !strings.Contains(out, "[· probe]") {
			t.Fatalf("failed with recorded base-rollout expected done base + failed propose:\n%s", out)
		}
	})
}

func TestFormatAllZeroTokenUsageUTF16AndDisplayWidth(t *testing.T) {
	t.Parallel()
	theme := render.DefaultTheme()

	t.Run("non-nil all-zero RunTokenUsage displays unmeasured instead of 0%", func(t *testing.T) {
		t.Parallel()
		allZeroUsage := &api.RunTokenUsage{
			Solver:   &api.TokenUsageSummary{},
			Improver: &api.TokenUsageSummary{},
		}
		queuedRun := api.RunSummary{
			RunID:      testRunID,
			TaskID:     "queued-zero",
			Status:     api.RunStatusQueued,
			TokenUsage: allZeroUsage,
			EffectiveConfig: api.RunConfig{
				SolverModel:   "gemini-2.5-flash",
				ImproverModel: "gemini-2.5-pro",
				MaxToolTurns:  15,
			},
			Timestamps: api.RunTimestamps{CreatedAt: "2026-12-04T10:00:00Z"},
		}

		var listBuf bytes.Buffer
		if err := FormatRunList(&listBuf, api.RunListResponse{
			Domain: "demo",
			Count:  1,
			Runs:   []api.RunSummary{queuedRun},
		}, theme); err != nil {
			t.Fatalf("FormatRunList: %v", err)
		}
		if strings.Contains(listBuf.String(), "0%") {
			t.Fatalf("all-zero RunTokenUsage should show '-' instead of 0%%:\n%s", listBuf.String())
		}

		var detailBuf bytes.Buffer
		if err := FormatRunDetail(&detailBuf, api.RunDetailResponse{
			Domain:     "demo",
			RunSummary: queuedRun,
		}, false, theme); err != nil {
			t.Fatalf("FormatRunDetail: %v", err)
		}
		if strings.Contains(detailBuf.String(), "Token Usage & Prompt Cache") || strings.Contains(detailBuf.String(), "0.0%") {
			t.Fatalf("all-zero RunTokenUsage should not render 0.0%% usage block:\n%s", detailBuf.String())
		}

		// Partial usage: Solver populated, Improver all-zero -> Solver shown, Improver omitted.
		partialRun := queuedRun
		partialRun.Status = api.RunStatusRunning
		partialRun.TokenUsage = &api.RunTokenUsage{
			TokenUsageSummary: api.TokenUsageSummary{PromptTokens: 500, TotalTokens: 600, LLMCalls: 1},
			Solver:            &api.TokenUsageSummary{PromptTokens: 500, TotalTokens: 600, LLMCalls: 1},
			Improver:          &api.TokenUsageSummary{},
		}
		detailBuf.Reset()
		if err := FormatRunDetail(&detailBuf, api.RunDetailResponse{
			Domain:     "demo",
			RunSummary: partialRun,
		}, false, theme); err != nil {
			t.Fatalf("FormatRunDetail partial: %v", err)
		}
		if !strings.Contains(detailBuf.String(), "Solver:") || strings.Contains(detailBuf.String(), "Improver:") {
			t.Fatalf("expected Solver shown and zero Improver omitted:\n%s", detailBuf.String())
		}
	})

	t.Run("UTF-16 char budgets in Harness/Deliverable and CJK display-width truncation in RunList", func(t *testing.T) {
		t.Parallel()
		// "ab😀" has 3 runes but 4 UTF-16 code units.
		// Skill desc "desc😀" (6 UTF-16) + body "body😀" (6 UTF-16) = 12 UTF-16 code units.
		hResp := api.HarnessResponse{
			Domain:        "demo",
			TotalVersions: 1,
			Current: api.CurrentHarnessInfo{
				Version:   1,
				CreatedAt: "2026-12-04T10:00:00Z",
				EditsMd:   "No changes.",
				Harness: api.HarnessTree{
					System: "ab😀",
					Skills: map[string]api.HarnessSkill{
						"emoji-skill": {Description: "desc😀", Body: "body😀"},
					},
				},
			},
		}
		var hBuf bytes.Buffer
		if err := FormatHarness(&hBuf, hResp, 0, false, false, theme); err != nil {
			t.Fatalf("FormatHarness: %v", err)
		}
		hOut := hBuf.String()
		for _, want := range []string{"(4 / 8,000 chars)", "(1 skills, 12 / 24,000 chars)", "- emoji-skill (12 chars): desc😀"} {
			if !strings.Contains(hOut, want) {
				t.Fatalf("FormatHarness missing UTF-16 count %q in:\n%s", want, hOut)
			}
		}

		// Deliverable fallback length without ArtifactMetadata uses UTF-16 length.
		var dBuf bytes.Buffer
		if err := FormatRunDetail(&dBuf, api.RunDetailResponse{
			Domain: "demo",
			RunSummary: api.RunSummary{
				RunID:      testRunID,
				TaskID:     "utf16-art",
				Status:     api.RunStatusCompleted,
				Timestamps: api.RunTimestamps{CreatedAt: "2026-12-04T10:00:00Z"},
			},
			Deliverable: &api.RolloutResult{
				Status:    api.RolloutStatusSubmitted,
				Submitted: true,
				Artifacts: map[string]string{"emoji.txt": "ok😀"},
			},
		}, false, theme); err != nil {
			t.Fatalf("FormatRunDetail deliverable UTF-16: %v", err)
		}
		if !strings.Contains(dBuf.String(), "emoji.txt (4 chars)") {
			t.Fatalf("expected UTF-16 artifact count 4 in:\n%s", dBuf.String())
		}

		// CJK full-width task ID in RunList is truncated to <= 24 display columns.
		cjkTaskID := "日本語の非常に長いタスク識別子テスト確認用文字列"
		var rBuf bytes.Buffer
		if err := FormatRunList(&rBuf, api.RunListResponse{
			Domain: "demo",
			Count:  1,
			Runs: []api.RunSummary{{
				RunID:      testRunID,
				TaskID:     cjkTaskID,
				Status:     api.RunStatusCompleted,
				Timestamps: api.RunTimestamps{CreatedAt: "2026-12-04T10:00:00Z"},
			}},
		}, theme); err != nil {
			t.Fatalf("FormatRunList CJK: %v", err)
		}
		expectedTrunc := render.TruncateWidth(cjkTaskID, 24)
		if render.DisplayWidth(expectedTrunc) > 24 {
			t.Fatalf("TruncateWidth exceeded 24 cols: %d", render.DisplayWidth(expectedTrunc))
		}
		if !strings.Contains(rBuf.String(), expectedTrunc) {
			t.Fatalf("expected display-width truncated CJK task %q in:\n%s", expectedTrunc, rBuf.String())
		}
	})
}
