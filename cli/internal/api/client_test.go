package api

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

const testRunID = "run_11111111-2222-3333-4444-555555555555"

func TestNewClientValidationAndOptions(t *testing.T) {
	c, err := NewClient("http://127.0.0.1:8787///")
	if err != nil {
		t.Fatalf("NewClient valid URL failed: %v", err)
	}
	if c.BaseURL() != "http://127.0.0.1:8787" {
		t.Errorf("BaseURL() = %q, want http://127.0.0.1:8787", c.BaseURL())
	}

	if _, err := NewClient("ftp://invalid"); err == nil {
		t.Errorf("NewClient invalid scheme expected error")
	}
	if _, err := NewClient("http://127.0.0.1:8787", WithTimeout(0)); err == nil {
		t.Errorf("NewClient WithTimeout(0) expected error")
	}
	if _, err := NewClient("http://127.0.0.1:8787", WithTimeout(-time.Second)); err == nil {
		t.Errorf("NewClient WithTimeout(-1s) expected error")
	}

	// Ensure WithHTTPClient + WithTimeout does not mutate caller's client
	orig := &http.Client{Timeout: 10 * time.Second}
	c2, err := NewClient("http://127.0.0.1:8787", WithHTTPClient(orig), WithTimeout(2*time.Second))
	if err != nil {
		t.Fatalf("NewClient with custom client failed: %v", err)
	}
	if orig.Timeout != 10*time.Second {
		t.Errorf("caller http.Client.Timeout mutated to %s", orig.Timeout)
	}
	if c2.httpClient.Timeout != 2*time.Second {
		t.Errorf("client timeout = %s, want 2s", c2.httpClient.Timeout)
	}
}

func TestClientAllSevenEndpoints(t *testing.T) {
	solver := "gemini-4-hydrogen"
	turns := 10

	t.Run("EnqueueTask", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodPost || r.URL.Path != "/domains/demo-1/tasks" {
				t.Errorf("unexpected request: %s %s", r.Method, r.URL.String())
			}
			if ct := r.Header.Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
				t.Errorf("unexpected Content-Type: %q", ct)
			}
			var got EnqueueTaskRequest
			if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
				t.Fatalf("decode body: %v", err)
			}
			if got.TaskID != "task-1" || got.Prompt != "Analyze input" || got.Files["in.txt"] != "hello" {
				t.Errorf("unexpected request body: %+v", got)
			}
			if got.Config == nil || got.Config.SolverModel == nil || *got.Config.SolverModel != solver || got.Config.MaxToolTurns == nil || *got.Config.MaxToolTurns != turns {
				t.Errorf("unexpected request config: %+v", got.Config)
			}

			w.Header().Set("Content-Type", "application/json; charset=utf-8")
			w.WriteHeader(http.StatusAccepted)
			_, _ = w.Write([]byte(`{
				"runId": "` + testRunID + `",
				"domain": "demo-1",
				"taskId": "task-1",
				"status": "running",
				"queuePosition": 0,
				"effectiveConfig": {
					"solverModel": "gemini-4-hydrogen",
					"improverModel": "gemini-4-hydrogen",
					"maxToolTurns": 10
				},
				"createdAt": "2026-01-01T00:00:00.000Z"
			}`))
		}))
		defer srv.Close()

		c, err := NewClient(srv.URL)
		if err != nil {
			t.Fatalf("NewClient: %v", err)
		}
		res, err := c.EnqueueTask(context.Background(), "demo-1", EnqueueTaskRequest{
			TaskID: "task-1",
			Prompt: "Analyze input",
			Files:  map[string]string{"in.txt": "hello"},
			Config: &TaskConfigOverride{SolverModel: &solver, MaxToolTurns: &turns},
		})
		if err != nil {
			t.Fatalf("EnqueueTask failed: %v", err)
		}
		if res.RunID != testRunID || res.Status != RunStatusRunning || res.EffectiveConfig.MaxToolTurns != 10 {
			t.Errorf("unexpected EnqueueTaskResponse: %+v", res)
		}
	})

	t.Run("ListRuns", func(t *testing.T) {
		var seenRawQuery []string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodGet || r.URL.Path != "/domains/demo-1/runs" {
				t.Errorf("unexpected request: %s %s", r.Method, r.URL.String())
			}
			seenRawQuery = append(seenRawQuery, r.URL.RawQuery)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"domain": "demo-1",
				"count": 1,
				"runs": [{
					"runId": "` + testRunID + `",
					"taskId": "task-1",
					"status": "completed",
					"currentStep": "reflect",
					"baseHarnessVersion": 1,
					"finalHarnessVersion": 2,
					"composeDecision": "SYNTHESIZE",
					"decision": "adopt",
					"adopted": true,
					"libraryAction": "COMMIT",
					"effectiveConfig": {"solverModel":"gemini-4-hydrogen","improverModel":"gemini-4-hydrogen","maxToolTurns":12},
					"tokenUsage": {
						"promptTokens": 1000, "cachedContentTokens": 600, "uncachedPromptTokens": 400,
						"outputTokens": 200, "thoughtTokens": 50, "totalTokens": 1250,
						"cacheHitRate": 0.6, "llmCalls": 4, "cacheHitCalls": 3,
						"solver": {"promptTokens":600,"cachedContentTokens":400,"uncachedPromptTokens":200,"outputTokens":100,"thoughtTokens":20,"totalTokens":720,"cacheHitRate":0.6667,"llmCalls":2,"cacheHitCalls":2},
						"improver": {"promptTokens":400,"cachedContentTokens":200,"uncachedPromptTokens":200,"outputTokens":100,"thoughtTokens":30,"totalTokens":530,"cacheHitRate":0.5,"llmCalls":2,"cacheHitCalls":1}
					},
					"error": null,
					"timestamps": {"createdAt":"2026-01-01T00:00:00Z","startedAt":"2026-01-01T00:00:01Z","completedAt":"2026-01-01T00:01:00Z"}
				}]
			}`))
		}))
		defer srv.Close()

		c, _ := NewClient(srv.URL)
		if _, err := c.ListRuns(context.Background(), "demo-1", ListRunsOptions{}); err != nil {
			t.Fatalf("ListRuns default failed: %v", err)
		}
		res, err := c.ListRuns(context.Background(), "demo-1", ListRunsOptions{Limit: 25})
		if err != nil {
			t.Fatalf("ListRuns with limit failed: %v", err)
		}
		if len(seenRawQuery) != 2 || seenRawQuery[0] != "" || seenRawQuery[1] != "limit=25" {
			t.Errorf("unexpected queries: %v", seenRawQuery)
		}
		if res.Count != 1 || len(res.Runs) != 1 || !res.Runs[0].Adopted || res.Runs[0].TokenUsage == nil || res.Runs[0].TokenUsage.CacheHitRate != 0.6 {
			t.Errorf("unexpected ListRuns response: %+v", res)
		}
	})

	t.Run("GetRun", func(t *testing.T) {
		var seenRawQuery []string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodGet || r.URL.Path != "/domains/demo-1/runs/"+testRunID {
				t.Errorf("unexpected request: %s %s", r.Method, r.URL.String())
			}
			seenRawQuery = append(seenRawQuery, r.URL.RawQuery)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"runId": "` + testRunID + `",
				"domain": "demo-1",
				"taskId": "task-1",
				"status": "completed",
				"currentStep": "reflect",
				"baseHarnessVersion": 1,
				"finalHarnessVersion": 2,
				"composeDecision": "ADOPT_INV",
				"decision": "adopt",
				"adopted": true,
				"libraryAction": "NO_ENTRY",
				"effectiveConfig": {"solverModel":"gemini-4-hydrogen","improverModel":"gemini-4-hydrogen","maxToolTurns":12},
				"error": null,
				"timestamps": {"createdAt":"2026-01-01T00:00:00Z","startedAt":null,"completedAt":null},
				"deliverable": {
					"status": "submitted",
					"submitted": true,
					"finalSummary": "Summary",
					"artifacts": {"out.md": "# Result"},
					"trajectory": "[ASSISTANT] Hi",
					"metrics": {"turns":2,"toolCalls":2,"toolErrors":0,"hookBlocks":0,"loadedSkills":[],"compactionCount":0,"tokenUsage":{"promptTokens":100,"cachedContentTokens":50,"uncachedPromptTokens":50,"outputTokens":20,"thoughtTokens":0,"totalTokens":120,"cacheHitRate":0.5,"llmCalls":1,"cacheHitCalls":1}}
				},
				"reflection": {
					"adoptCandidate": true,
					"adoptReasoning": "Better",
					"attributions": [{"changeId":"system","verdict":"helped","observation":"clearer"}],
					"libraryAction": "NO_ENTRY",
					"libraryEntry": null
				},
				"steps": [
					{"stepName":"base-rollout","payload":{"status":"submitted","submitted":true,"finalSummary":"Base","artifacts":{},"trajectory":"","metrics":{"turns":1,"toolCalls":1,"toolErrors":0,"hookBlocks":0,"loadedSkills":[],"compactionCount":1,"tokenUsage":{"promptTokens":50,"cachedContentTokens":0,"uncachedPromptTokens":50,"outputTokens":10,"thoughtTokens":0,"totalTokens":60,"cacheHitRate":0,"llmCalls":1,"cacheHitCalls":0}}},"createdAt":"2026-01-01T00:00:02Z"}
				]
			}`))
		}))
		defer srv.Close()

		c, _ := NewClient(srv.URL)
		if _, err := c.GetRun(context.Background(), "demo-1", testRunID, GetRunOptions{}); err != nil {
			t.Fatalf("GetRun default failed: %v", err)
		}
		detail, err := c.GetRun(context.Background(), "demo-1", testRunID, GetRunOptions{IncludeSteps: true})
		if err != nil {
			t.Fatalf("GetRun includeSteps failed: %v", err)
		}
		if len(seenRawQuery) != 2 || seenRawQuery[0] != "" || seenRawQuery[1] != "includeSteps=true" {
			t.Errorf("unexpected queries: %v", seenRawQuery)
		}
		if detail.Domain != "demo-1" || detail.Deliverable == nil || detail.Reflection == nil || len(detail.Steps) != 1 {
			t.Fatalf("unexpected GetRun response: %+v", detail)
		}
		rollout, err := DecodeRollout(detail.Steps[0].Payload)
		if err != nil || rollout.Metrics.CompactionCount != 1 {
			t.Errorf("DecodeRollout from GetRun step failed: err=%v rollout=%+v", err, rollout)
		}
	})

	t.Run("GetHarness", func(t *testing.T) {
		var seenRawQuery string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodGet || r.URL.Path != "/domains/demo-1/harness" {
				t.Errorf("unexpected request: %s %s", r.Method, r.URL.String())
			}
			seenRawQuery = r.URL.RawQuery
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"domain": "demo-1",
				"current": {
					"version": 2,
					"parentVersion": 1,
					"sourceRunId": "` + testRunID + `",
					"harness": {"system": "v2 prompt", "skills": {}, "hooks": []},
					"editsMd": "## system (modified)\n+v2 prompt",
					"edits": [{"changeId":"system","kind":"modified","summary":"Updated","detail":"+v2"}],
					"createdAt": "2026-01-01T00:05:00Z"
				},
				"totalVersions": 2,
				"versions": [
					{
						"version": 2,
						"parentVersion": 1,
						"sourceRunId": "` + testRunID + `",
						"isActive": true,
						"editsMd": "## system (modified)\n+v2 prompt",
						"edits": [{"changeId":"system","kind":"modified","summary":"Updated","detail":"+v2"}],
						"createdAt": "2026-01-01T00:05:00Z",
						"harness": {"system": "v2 prompt", "skills": {}, "hooks": []}
					},
					{
						"version": 1,
						"parentVersion": null,
						"sourceRunId": null,
						"isActive": false,
						"editsMd": "No changes.",
						"edits": [],
						"createdAt": "2026-01-01T00:00:00Z",
						"harness": {"system": "seed prompt", "skills": {}, "hooks": []}
					}
				]
			}`))
		}))
		defer srv.Close()

		c, _ := NewClient(srv.URL)
		res, err := c.GetHarness(context.Background(), "demo-1", GetHarnessOptions{Limit: 10, IncludeHarness: true})
		if err != nil {
			t.Fatalf("GetHarness failed: %v", err)
		}
		if seenRawQuery != "includeHarness=true&limit=10" {
			t.Errorf("GetHarness query = %q, want includeHarness=true&limit=10", seenRawQuery)
		}
		if res.TotalVersions != 2 || res.Current.Version != 2 || len(res.Versions) != 2 {
			t.Fatalf("unexpected HarnessResponse: %+v", res)
		}
		if res.Versions[1].ParentVersion != nil || res.Versions[1].SourceRunID != nil {
			t.Errorf("seed version should have nil parentVersion/sourceRunId")
		}
		if res.Versions[1].Harness == nil || res.Versions[1].Harness.System != "seed prompt" {
			t.Errorf("expected included harness tree for v1: %+v", res.Versions[1].Harness)
		}
	})

	t.Run("ListLibrary", func(t *testing.T) {
		var seenRawQuery string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodGet || r.URL.Path != "/domains/demo-1/library" {
				t.Errorf("unexpected request: %s %s", r.Method, r.URL.String())
			}
			seenRawQuery = r.URL.RawQuery
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"domain": "demo-1",
				"count": 2,
				"entries": [
					{
						"entryId": "lib_1",
						"sourceRunId": "` + testRunID + `",
						"harnessVersionBefore": 1,
						"harnessVersionAfter": 2,
						"cue": "JSON tasks",
						"lesson": "Use requireJsonKeys",
						"evidence": "Fixed missing keys",
						"confidence": "high",
						"createdAt": "2026-01-01T00:05:00Z"
					},
					{
						"entryId": "lib_2",
						"sourceRunId": "` + testRunID + `",
						"harnessVersionBefore": 2,
						"harnessVersionAfter": null,
						"cue": "Over-strict hooks",
						"lesson": "Avoid requiring read_input unconditionally",
						"evidence": "Caused rollback",
						"confidence": "medium",
						"createdAt": "2026-01-01T00:10:00Z"
					}
				]
			}`))
		}))
		defer srv.Close()

		c, _ := NewClient(srv.URL)
		res, err := c.ListLibrary(context.Background(), "demo-1", ListLibraryOptions{Limit: 100})
		if err != nil {
			t.Fatalf("ListLibrary failed: %v", err)
		}
		if seenRawQuery != "limit=100" {
			t.Errorf("ListLibrary query = %q, want limit=100", seenRawQuery)
		}
		if res.Count != 2 || res.Entries[0].HarnessVersionAfter == nil || *res.Entries[0].HarnessVersionAfter != 2 {
			t.Errorf("unexpected entry[0]: %+v", res.Entries[0])
		}
		if res.Entries[1].HarnessVersionAfter != nil {
			t.Errorf("rolled-back entry[1] should have nil HarnessVersionAfter")
		}
	})

	t.Run("GetConfigAndPatchConfig", func(t *testing.T) {
		var patchBody string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/domains/demo-1/config" {
				t.Errorf("unexpected path: %s", r.URL.Path)
			}
			w.Header().Set("Content-Type", "application/json")
			switch r.Method {
			case http.MethodGet:
				_, _ = w.Write([]byte(`{
					"domain": "demo-1",
					"overrides": {"solverModel": null, "improverModel": null, "maxToolTurns": null},
					"defaults": {"solverModel": "gemini-4-hydrogen", "improverModel": "gemini-4-hydrogen", "maxToolTurns": 12},
					"effective": {"solverModel": "gemini-4-hydrogen", "improverModel": "gemini-4-hydrogen", "maxToolTurns": 12},
					"updatedAt": null
				}`))
			case http.MethodPatch:
				raw, _ := io.ReadAll(r.Body)
				patchBody = string(raw)
				_, _ = w.Write([]byte(`{
					"domain": "demo-1",
					"overrides": {"solverModel": "gemini-4-hydrogen", "improverModel": null, "maxToolTurns": null},
					"defaults": {"solverModel": "gemini-4-hydrogen", "improverModel": "gemini-4-hydrogen", "maxToolTurns": 12},
					"effective": {"solverModel": "gemini-4-hydrogen", "improverModel": "gemini-4-hydrogen", "maxToolTurns": 12},
					"updatedAt": "2026-01-01T00:20:00Z"
				}`))
			default:
				t.Errorf("unexpected method: %s", r.Method)
			}
		}))
		defer srv.Close()

		c, _ := NewClient(srv.URL)
		gotCfg, err := c.GetConfig(context.Background(), "demo-1")
		if err != nil {
			t.Fatalf("GetConfig failed: %v", err)
		}
		if gotCfg.UpdatedAt != nil || gotCfg.Overrides.SolverModel != nil || gotCfg.Defaults.MaxToolTurns != 12 {
			t.Errorf("unexpected GetConfig response: %+v", gotCfg)
		}

		patched, err := c.PatchConfig(context.Background(), "demo-1", ConfigPatchRequest{
			SolverModel:   Some("gemini-4-hydrogen"),
			ImproverModel: Null[string](),
			MaxToolTurns:  Unset[int](),
		})
		if err != nil {
			t.Fatalf("PatchConfig failed: %v", err)
		}
		if patchBody != `{"solverModel":"gemini-4-hydrogen","improverModel":null}` {
			t.Errorf("PATCH body = %s", patchBody)
		}
		if patched.UpdatedAt == nil || patched.Overrides.SolverModel == nil || *patched.Overrides.SolverModel != "gemini-4-hydrogen" {
			t.Errorf("unexpected PatchConfig response: %+v", patched)
		}
	})

	t.Run("ListToolCandidates", func(t *testing.T) {
		var seenQueries []string
		codeHash := ComputeCodeHash("export function run(args) { return { ok: true }; }")
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodGet || r.URL.Path != "/domains/demo-1/tools/candidates" {
				t.Errorf("unexpected request: %s %s", r.Method, r.URL.String())
			}
			seenQueries = append(seenQueries, r.URL.RawQuery)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"domain": "demo-1",
				"candidates": [{
					"name": "csv-sum",
					"description": "Sum numeric CSV values",
					"argsSchema": "{\"values\":\"number[]\"}",
					"code": "export function run(args) { return { ok: true }; }",
					"codeHash": "` + codeHash + `",
					"stats": {
						"totalCalls": 5,
						"successCalls": 5,
						"failureCalls": 0,
						"avgDurationMs": 12.5,
						"helpedRuns": 2
					},
					"samples": [{
						"argsJson": "{\"values\":[1,2,3]}",
						"outputJson": "{\"sum\":6}",
						"runId": "` + testRunID + `",
						"createdAt": "2026-01-01T00:05:00Z"
					}]
				}]
			}`))
		}))
		defer srv.Close()

		c, _ := NewClient(srv.URL)
		if _, err := c.ListToolCandidates(context.Background(), "demo-1", ListToolCandidatesOptions{}); err != nil {
			t.Fatalf("ListToolCandidates default failed: %v", err)
		}
		zeroRate := 0.0
		res, err := c.ListToolCandidates(context.Background(), "demo-1", ListToolCandidatesOptions{
			MinSuccesses:   5,
			MaxFailureRate: &zeroRate,
		})
		if err != nil {
			t.Fatalf("ListToolCandidates explicit zero maxFailureRate failed: %v", err)
		}
		if len(seenQueries) != 2 || seenQueries[0] != "" || seenQueries[1] != "maxFailureRate=0&minSuccesses=5" {
			t.Errorf("unexpected queries: %v", seenQueries)
		}
		if res.Domain != "demo-1" || len(res.Candidates) != 1 || res.Candidates[0].Name != "csv-sum" || res.Candidates[0].Stats.AvgDurationMs != 12.5 || len(res.Candidates[0].Samples) != 1 {
			t.Errorf("unexpected ListToolCandidates response: %+v", res)
		}
	})

	t.Run("MarkToolGraduated", func(t *testing.T) {
		var gotBody string
		codeHash := ComputeCodeHash("export function run() { return 1; }")
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodPost || r.URL.Path != "/domains/demo-1/tools/csv-sum/mark-graduated" {
				t.Errorf("unexpected request: %s %s", r.Method, r.URL.String())
			}
			raw, _ := io.ReadAll(r.Body)
			gotBody = string(raw)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"domain": "demo-1",
				"toolName": "csv-sum",
				"previousVersion": 3,
				"newVersion": 4,
				"graduatedAt": "2026-01-01T00:30:00Z"
			}`))
		}))
		defer srv.Close()

		c, _ := NewClient(srv.URL)
		removeFalse := false
		res, err := c.MarkToolGraduated(context.Background(), "demo-1", "csv-sum", MarkToolGraduatedRequest{
			ExpectedCodeHash:      codeHash,
			PRURL:                 "https://github.com/org/repo/pull/99",
			RemoveFromCustomTools: &removeFalse,
		})
		if err != nil {
			t.Fatalf("MarkToolGraduated failed: %v", err)
		}
		if !strings.Contains(gotBody, `"expectedCodeHash":"`+codeHash+`"`) || !strings.Contains(gotBody, `"removeFromCustomTools":false`) || !strings.Contains(gotBody, `"prUrl":"https://github.com/org/repo/pull/99"`) {
			t.Errorf("unexpected mark-graduated request body: %s", gotBody)
		}
		if res.PreviousVersion != 3 || res.NewVersion != 4 || res.ToolName != "csv-sum" {
			t.Errorf("unexpected MarkToolGraduatedResponse: %+v", res)
		}
	})
}

func TestClientStructuredAndNonJSONAPIErrors(t *testing.T) {
	cases := []struct {
		name       string
		status     int
		body       string
		wantCode   string
		wantSubstr string
	}{
		{"400", http.StatusBadRequest, `{"error":{"code":"INVALID_REQUEST","message":"bad param"}}`, ErrCodeInvalidRequest, "bad param"},
		{"404", http.StatusNotFound, `{"error":{"code":"RUN_NOT_FOUND","message":"run missing"}}`, ErrCodeRunNotFound, "run missing"},
		{"404_tool", http.StatusNotFound, `{"error":{"code":"TOOL_NOT_FOUND","message":"tool missing"}}`, ErrCodeToolNotFound, "tool missing"},
		{"405", http.StatusMethodNotAllowed, `{"error":{"code":"METHOD_NOT_ALLOWED","message":"method blocked"}}`, ErrCodeMethodNotAllowed, "method blocked"},
		{"409_conflict", http.StatusConflict, `{"error":{"code":"CONFLICT","message":"codeHash mismatch"}}`, ErrCodeConflict, "codeHash mismatch"},
		{"413", http.StatusRequestEntityTooLarge, `{"error":{"code":"PAYLOAD_TOO_LARGE","message":"too big"}}`, ErrCodePayloadTooLarge, "too big"},
		{"500", http.StatusInternalServerError, `{"error":{"code":"INTERNAL_ERROR","message":"boom"}}`, ErrCodeInternalError, "boom"},
		{"502_non_json", http.StatusBadGateway, `<html>Bad Gateway</html>`, "", "Bad Gateway"},
		{"503_empty", http.StatusServiceUnavailable, ``, "", "Service Unavailable"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(tc.body))
			}))
			defer srv.Close()

			c, _ := NewClient(srv.URL)
			_, err := c.GetConfig(context.Background(), "demo-1")
			if err == nil {
				t.Fatalf("expected error for status %d, got nil", tc.status)
			}
			var apiErr *APIError
			if !errors.As(err, &apiErr) {
				t.Fatalf("expected *APIError, got %T: %v", err, err)
			}
			if apiErr.StatusCode != tc.status {
				t.Errorf("StatusCode = %d, want %d", apiErr.StatusCode, tc.status)
			}
			if apiErr.Code != tc.wantCode {
				t.Errorf("Code = %q, want %q", apiErr.Code, tc.wantCode)
			}
			if !strings.Contains(apiErr.Message, tc.wantSubstr) {
				t.Errorf("Message = %q, want substring %q", apiErr.Message, tc.wantSubstr)
			}
		})
	}
}

func TestClientParseAPIErrorUTF8SafeTruncation(t *testing.T) {
	cases := []struct {
		name string
		body []byte
	}{
		{
			name: "japanese_multibyte_over_512_bytes",
			body: []byte(strings.Repeat("日本語エラー応答", 80)),
		},
		{
			name: "emoji_4byte_shifted_mid_rune",
			body: []byte("x" + strings.Repeat("🔥", 200)),
		},
		{
			name: "invalid_utf8_bytes_over_512",
			body: append([]byte(strings.Repeat("あ", 180)), 0xff, 0xfe, 0x80),
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(http.StatusBadGateway)
				_, _ = w.Write(tc.body)
			}))
			defer srv.Close()

			c, _ := NewClient(srv.URL)
			_, err := c.GetConfig(context.Background(), "demo-1")
			var apiErr *APIError
			if !errors.As(err, &apiErr) {
				t.Fatalf("expected *APIError, got %T: %v", err, err)
			}
			if !utf8.ValidString(apiErr.Message) {
				t.Errorf("apiErr.Message is not valid UTF-8: %q", apiErr.Message)
			}
			if !strings.HasSuffix(apiErr.Message, "...") {
				t.Errorf("expected truncated suffix '...', got %q", apiErr.Message)
			}
			if len(apiErr.Message) > maxErrorPreviewBytes+3 {
				t.Errorf("truncated length = %d, want <= %d", len(apiErr.Message), maxErrorPreviewBytes+3)
			}
		})
	}
}

func TestClientTimeoutAndCancellation(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-time.After(300 * time.Millisecond):
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{}`))
		case <-r.Context().Done():
		}
	}))
	defer srv.Close()

	// Client timeout
	c, err := NewClient(srv.URL, WithTimeout(40*time.Millisecond))
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	if _, err := c.GetConfig(context.Background(), "demo-1"); err == nil {
		t.Errorf("expected timeout error, got nil")
	}

	// Context cancellation
	cLong, _ := NewClient(srv.URL, WithTimeout(5*time.Second))
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := cLong.GetConfig(ctx, "demo-1"); !errors.Is(err, context.Canceled) {
		t.Errorf("expected context.Canceled, got %v", err)
	}
}

func TestClientPreflightRejectionMakesZeroRequests(t *testing.T) {
	hits := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits++
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	c, _ := NewClient(srv.URL)
	ctx := context.Background()

	// Invalid domain across all 7 methods
	if _, err := c.EnqueueTask(ctx, "BAD_DOMAIN", EnqueueTaskRequest{TaskID: "t1", Prompt: "hi"}); err == nil {
		t.Errorf("EnqueueTask invalid domain should fail")
	}
	if _, err := c.ListRuns(ctx, "BAD_DOMAIN", ListRunsOptions{}); err == nil {
		t.Errorf("ListRuns invalid domain should fail")
	}
	if _, err := c.GetRun(ctx, "BAD_DOMAIN", testRunID, GetRunOptions{}); err == nil {
		t.Errorf("GetRun invalid domain should fail")
	}
	if _, err := c.GetHarness(ctx, "BAD_DOMAIN", GetHarnessOptions{}); err == nil {
		t.Errorf("GetHarness invalid domain should fail")
	}
	if _, err := c.ListLibrary(ctx, "BAD_DOMAIN", ListLibraryOptions{}); err == nil {
		t.Errorf("ListLibrary invalid domain should fail")
	}
	if _, err := c.GetConfig(ctx, "BAD_DOMAIN"); err == nil {
		t.Errorf("GetConfig invalid domain should fail")
	}
	if _, err := c.PatchConfig(ctx, "BAD_DOMAIN", ConfigPatchRequest{SolverModel: Null[string]()}); err == nil {
		t.Errorf("PatchConfig invalid domain should fail")
	}

	// Invalid runID
	if _, err := c.GetRun(ctx, "demo", "bad-run-id", GetRunOptions{}); err == nil {
		t.Errorf("GetRun invalid runId should fail")
	}

	// Invalid limits
	if _, err := c.ListRuns(ctx, "demo", ListRunsOptions{Limit: 101}); err == nil {
		t.Errorf("ListRuns limit=101 should fail")
	}
	if _, err := c.ListRuns(ctx, "demo", ListRunsOptions{Limit: -1}); err == nil {
		t.Errorf("ListRuns limit=-1 should fail")
	}
	if _, err := c.GetHarness(ctx, "demo", GetHarnessOptions{Limit: 101}); err == nil {
		t.Errorf("GetHarness limit=101 should fail")
	}
	if _, err := c.ListLibrary(ctx, "demo", ListLibraryOptions{Limit: 201}); err == nil {
		t.Errorf("ListLibrary limit=201 should fail")
	}

	// Invalid request payloads
	badTurns := 31
	if _, err := c.EnqueueTask(ctx, "demo", EnqueueTaskRequest{
		TaskID: "t1",
		Prompt: "ok",
		Config: &TaskConfigOverride{MaxToolTurns: &badTurns},
	}); err == nil {
		t.Errorf("EnqueueTask maxToolTurns=31 should fail")
	}
	if _, err := c.EnqueueTask(ctx, "demo", EnqueueTaskRequest{
		TaskID: "t1",
		Prompt: "ok",
		Files:  map[string]string{"../bad.txt": "x"},
	}); err == nil {
		t.Errorf("EnqueueTask traversal file should fail")
	}
	if _, err := c.PatchConfig(ctx, "demo", ConfigPatchRequest{}); err == nil {
		t.Errorf("PatchConfig empty patch should fail")
	}

	// Tools endpoints preflight rejections
	validHash := ComputeCodeHash("export function run() { return 1; }")
	badRateHigh := 1.5
	badRateNaN := math.NaN()
	if _, err := c.ListToolCandidates(ctx, "BAD_DOMAIN", ListToolCandidatesOptions{}); err == nil {
		t.Errorf("ListToolCandidates invalid domain should fail")
	}
	if _, err := c.ListToolCandidates(ctx, "demo", ListToolCandidatesOptions{MinSuccesses: 101}); err == nil {
		t.Errorf("ListToolCandidates minSuccesses=101 should fail")
	}
	if _, err := c.ListToolCandidates(ctx, "demo", ListToolCandidatesOptions{MaxFailureRate: &badRateHigh}); err == nil {
		t.Errorf("ListToolCandidates maxFailureRate=1.5 should fail")
	}
	if _, err := c.ListToolCandidates(ctx, "demo", ListToolCandidatesOptions{MaxFailureRate: &badRateNaN}); err == nil {
		t.Errorf("ListToolCandidates maxFailureRate=NaN should fail")
	}
	if _, err := c.MarkToolGraduated(ctx, "BAD_DOMAIN", "csv-sum", MarkToolGraduatedRequest{ExpectedCodeHash: validHash}); err == nil {
		t.Errorf("MarkToolGraduated invalid domain should fail")
	}
	if _, err := c.MarkToolGraduated(ctx, "demo", "registry", MarkToolGraduatedRequest{ExpectedCodeHash: validHash}); err == nil {
		t.Errorf("MarkToolGraduated reserved toolName should fail")
	}
	if _, err := c.MarkToolGraduated(ctx, "demo", "csv-sum", MarkToolGraduatedRequest{ExpectedCodeHash: "not-a-hash"}); err == nil {
		t.Errorf("MarkToolGraduated invalid codeHash should fail")
	}

	if hits != 0 {
		t.Errorf("expected 0 HTTP requests on pre-flight failures, got %d", hits)
	}
}
