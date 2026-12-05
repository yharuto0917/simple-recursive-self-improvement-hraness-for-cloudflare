package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
)

const testRunID = "run_12345678-1234-4234-8234-1234567890ab"

func strPtr(s string) *string { return &s }
func intPtr(n int) *int       { return &n }

func TestRunEnqueueWithModelOverridesAndAutoTaskID(t *testing.T) {
	t.Parallel()

	var capturedBody api.EnqueueTaskRequest
	var capturedRaw map[string]json.RawMessage

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/domains/ops/tasks" {
			http.Error(w, "unexpected route", http.StatusNotFound)
			return
		}
		var raw bytes.Buffer
		_, _ = raw.ReadFrom(r.Body)
		capturedRaw = nil
		capturedBody = api.EnqueueTaskRequest{}
		if err := json.Unmarshal(raw.Bytes(), &capturedRaw); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if err := json.Unmarshal(raw.Bytes(), &capturedBody); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusAccepted)
		_ = json.NewEncoder(w).Encode(api.EnqueueTaskResponse{
			RunID:         testRunID,
			Domain:        "ops",
			TaskID:        capturedBody.TaskID,
			Status:        api.RunStatusQueued,
			QueuePosition: 1,
			EffectiveConfig: api.RunConfig{
				SolverModel:   "gemini-4-hydrogen",
				ImproverModel: "gemini-2.5-pro",
				MaxToolTurns:  12,
			},
			CreatedAt: "2026-12-04T10:00:00Z",
		})
	}))
	defer srv.Close()

	fixedNow := time.Date(2026, 12, 4, 15, 4, 5, 0, time.UTC)

	t.Run("with partial overrides and stdin prompt", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		deps := Dependencies{
			Stdin:      strings.NewReader("Analyze logs from stdin"),
			Stdout:     &stdout,
			Stderr:     &stderr,
			HTTPClient: srv.Client(),
			Now:        func() time.Time { return fixedNow },
		}

		code := Execute(context.Background(), []string{
			"--api-url", srv.URL,
			"--domain", "ops",
			"run",
			"--prompt-file", "-",
			"--solver-model", "gemini-4-hydrogen",
			"--max-tool-turns", "12",
		}, deps)

		if code != ExitSuccess {
			t.Fatalf("expected exit 0, got %d (stderr=%q)", code, stderr.String())
		}
		if capturedBody.TaskID != "task-20261204-150405" {
			t.Fatalf("auto taskId = %q, want task-20261204-150405", capturedBody.TaskID)
		}
		if capturedBody.Prompt != "Analyze logs from stdin" {
			t.Fatalf("prompt = %q", capturedBody.Prompt)
		}
		if capturedBody.Config == nil {
			t.Fatalf("expected config override object")
		}
		if capturedBody.Config.SolverModel == nil || *capturedBody.Config.SolverModel != "gemini-4-hydrogen" {
			t.Fatalf("unexpected solverModel: %+v", capturedBody.Config)
		}
		if capturedBody.Config.ImproverModel != nil {
			t.Fatalf("improverModel should be omitted when unset, got %q", *capturedBody.Config.ImproverModel)
		}
		if capturedBody.Config.MaxToolTurns == nil || *capturedBody.Config.MaxToolTurns != 12 {
			t.Fatalf("unexpected maxToolTurns: %+v", capturedBody.Config)
		}
		if !strings.Contains(stdout.String(), testRunID) {
			t.Fatalf("stdout missing runId: %q", stdout.String())
		}
		if stderr.Len() != 0 {
			t.Fatalf("expected empty stderr on success, got %q", stderr.String())
		}
	})

	t.Run("without overrides omits config field and outputs json", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		deps := Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			HTTPClient: srv.Client(),
			Now:        func() time.Time { return fixedNow },
		}

		code := Execute(context.Background(), []string{
			"--api-url", srv.URL,
			"--domain", "ops",
			"--json",
			"run",
			"--task-id", "custom-1",
			"--prompt", "Hello",
		}, deps)

		if code != ExitSuccess {
			t.Fatalf("expected exit 0, got %d (stderr=%q)", code, stderr.String())
		}
		if _, hasConfig := capturedRaw["config"]; hasConfig {
			t.Fatalf("config key should be omitted when no override flags set, got %s", string(capturedRaw["config"]))
		}

		var decoded api.EnqueueTaskResponse
		if err := json.Unmarshal(stdout.Bytes(), &decoded); err != nil {
			t.Fatalf("invalid json output: %v (raw=%q)", err, stdout.String())
		}
		if decoded.RunID != testRunID || decoded.TaskID != "custom-1" {
			t.Fatalf("unexpected decoded response: %+v", decoded)
		}
	})
}

func TestRunWaitCompletedAndFailed(t *testing.T) {
	t.Parallel()

	t.Run("completed run exits 0 and separates progress to stderr", func(t *testing.T) {
		t.Parallel()
		var pollCount atomic.Int32

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			switch {
			case r.Method == http.MethodPost && r.URL.Path == "/domains/ci/tasks":
				w.WriteHeader(http.StatusAccepted)
				_ = json.NewEncoder(w).Encode(api.EnqueueTaskResponse{
					RunID:         testRunID,
					Domain:        "ci",
					TaskID:        "ci-task-1",
					Status:        api.RunStatusQueued,
					QueuePosition: 1,
					EffectiveConfig: api.RunConfig{
						SolverModel:   "gemini-2.5-flash",
						ImproverModel: "gemini-2.5-pro",
						MaxToolTurns:  15,
					},
					CreatedAt: "2026-12-04T10:00:00Z",
				})
			case r.Method == http.MethodGet && r.URL.Path == "/domains/ci/runs/"+testRunID:
				n := pollCount.Add(1)
				detail := api.RunDetailResponse{
					Domain: "ci",
					RunSummary: api.RunSummary{
						RunID:               testRunID,
						TaskID:              "ci-task-1",
						BaseHarnessVersion:  intPtr(1),
						FinalHarnessVersion: intPtr(2),
						EffectiveConfig: api.RunConfig{
							SolverModel:   "gemini-2.5-flash",
							ImproverModel: "gemini-2.5-pro",
							MaxToolTurns:  15,
						},
						Timestamps: api.RunTimestamps{CreatedAt: "2026-12-04T10:00:00Z"},
					},
				}
				if n == 1 {
					detail.Status = api.RunStatusRunning
					detail.CurrentStep = strPtr(api.PhasePropose)
				} else {
					detail.Status = api.RunStatusCompleted
					detail.CurrentStep = strPtr(api.PhaseReflect)
					detail.Decision = strPtr(api.RunDecisionAdopt)
					detail.Adopted = true
					detail.TokenUsage = &api.RunTokenUsage{
						TokenUsageSummary: api.TokenUsageSummary{
							PromptTokens:        1000,
							CachedContentTokens: 700,
							CacheHitRate:        0.70,
							TotalTokens:         1200,
							LLMCalls:            4,
							CacheHitCalls:       3,
						},
					}
				}
				_ = json.NewEncoder(w).Encode(detail)
			default:
				http.Error(w, "not found", http.StatusNotFound)
			}
		}))
		defer srv.Close()

		sleepCalls := 0
		var stdout, stderr bytes.Buffer
		deps := Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			HTTPClient: srv.Client(),
			Sleep: func(_ context.Context, d time.Duration) error {
				sleepCalls++
				if d != DefaultPollInterval {
					t.Errorf("sleep interval = %s, want %s", d, DefaultPollInterval)
				}
				return nil
			},
		}

		code := Execute(context.Background(), []string{
			"--api-url", srv.URL,
			"--domain", "ci",
			"run",
			"--task-id", "ci-task-1",
			"--prompt", "Wait for me",
			"--wait",
		}, deps)

		if code != ExitSuccess {
			t.Fatalf("expected exit 0, got %d (stderr=%q)", code, stderr.String())
		}
		if sleepCalls != 1 {
			t.Fatalf("expected 1 sleep between polls, got %d", sleepCalls)
		}
		if !strings.Contains(stderr.String(), "status=running step=propose") {
			t.Fatalf("expected progress on stderr, got %q", stderr.String())
		}
		if !strings.Contains(stdout.String(), testRunID) || !strings.Contains(stdout.String(), "70.0%") {
			t.Fatalf("expected final summary on stdout, got %q", stdout.String())
		}
	})

	t.Run("failed run in --wait --json writes JSON to stdout and exits 1", func(t *testing.T) {
		t.Parallel()

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			if r.Method == http.MethodPost {
				w.WriteHeader(http.StatusAccepted)
				_ = json.NewEncoder(w).Encode(api.EnqueueTaskResponse{
					RunID:  testRunID,
					Domain: "ci",
					TaskID: "ci-fail",
					Status: api.RunStatusQueued,
				})
				return
			}
			_ = json.NewEncoder(w).Encode(api.RunDetailResponse{
				Domain: "ci",
				RunSummary: api.RunSummary{
					RunID:       testRunID,
					TaskID:      "ci-fail",
					Status:      api.RunStatusFailed,
					CurrentStep: strPtr(api.PhaseProbe),
					Error:       strPtr("LLM quota exceeded"),
					Timestamps:  api.RunTimestamps{CreatedAt: "2026-12-04T10:00:00Z"},
				},
			})
		}))
		defer srv.Close()

		var stdout, stderr bytes.Buffer
		code := Execute(context.Background(), []string{
			"--api-url", srv.URL,
			"--domain", "ci",
			"--json",
			"run",
			"--task-id", "ci-fail",
			"--prompt", "Fail me",
			"--wait",
		}, Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			HTTPClient: srv.Client(),
			Sleep:      func(context.Context, time.Duration) error { return nil },
		})

		if code != ExitRuntimeError {
			t.Fatalf("expected exit 1 on failed --wait run, got %d", code)
		}
		var decoded api.RunDetailResponse
		if err := json.Unmarshal(stdout.Bytes(), &decoded); err != nil {
			t.Fatalf("expected valid JSON on stdout even when failed: %v (raw=%q)", err, stdout.String())
		}
		if decoded.Status != api.RunStatusFailed || decoded.Error == nil || *decoded.Error != "LLM quota exceeded" {
			t.Fatalf("unexpected decoded failure detail: %+v", decoded)
		}
		if !strings.Contains(stderr.String(), "LLM quota exceeded") {
			t.Fatalf("expected failure message on stderr, got %q", stderr.String())
		}
	})
}

func TestRunWatchAndMutualExclusion(t *testing.T) {
	t.Parallel()

	t.Run("run --watch invokes TUILauncher with enqueued runId", func(t *testing.T) {
		t.Parallel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusAccepted)
			_ = json.NewEncoder(w).Encode(api.EnqueueTaskResponse{
				RunID:  testRunID,
				Domain: "watch-dom",
				TaskID: "watch-task",
				Status: api.RunStatusQueued,
			})
		}))
		defer srv.Close()

		var gotOpts TUILaunchOptions
		var gotBaseURL string
		launched := false

		var stdout, stderr bytes.Buffer
		code := Execute(context.Background(), []string{
			"--api-url", srv.URL,
			"--domain", "watch-dom",
			"--timeout", "15s",
			"run",
			"--task-id", "watch-task",
			"--prompt", "Watch live",
			"--watch",
		}, Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			HTTPClient: srv.Client(),
			IsTerminal: func() bool { return true },
			LaunchTUI: func(_ context.Context, client *api.Client, opts TUILaunchOptions) error {
				launched = true
				gotBaseURL = client.BaseURL()
				gotOpts = opts
				return nil
			},
		})

		if code != ExitSuccess {
			t.Fatalf("expected exit 0, got %d (stderr=%q)", code, stderr.String())
		}
		if !launched {
			t.Fatalf("expected TUILauncher to be invoked")
		}
		if gotBaseURL != srv.URL {
			t.Fatalf("client BaseURL = %q, want %q", gotBaseURL, srv.URL)
		}
		if gotOpts.Domain != "watch-dom" || gotOpts.InitialRunID != testRunID || gotOpts.PollInterval != DefaultPollInterval || gotOpts.RequestTimeout != 15*time.Second {
			t.Fatalf("unexpected TUILaunchOptions: %+v", gotOpts)
		}
	})

	t.Run("run --watch on non-TTY fails before enqueuing", func(t *testing.T) {
		t.Parallel()
		calledServer := false
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			calledServer = true
			w.WriteHeader(http.StatusAccepted)
		}))
		defer srv.Close()

		var stdout, stderr bytes.Buffer
		code := Execute(context.Background(), []string{
			"--api-url", srv.URL,
			"run",
			"--prompt", "No TTY",
			"--watch",
		}, Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			HTTPClient: srv.Client(),
			IsTerminal: func() bool { return false },
		})

		if code != ExitRuntimeError {
			t.Fatalf("expected exit 1 for non-TTY --watch, got %d", code)
		}
		if calledServer {
			t.Fatalf("must not enqueue task when non-TTY check fails")
		}
		if !strings.Contains(strings.ToLower(stderr.String()), "tty") {
			t.Fatalf("expected clear TTY error on stderr, got %q", stderr.String())
		}
	})

	t.Run("mutual exclusion errors exit 2", func(t *testing.T) {
		t.Parallel()

		cases := [][]string{
			{"--json", "run", "--prompt", "hi", "--watch"},
			{"run", "--prompt", "hi", "--watch", "--wait"},
			{"run", "--prompt", "hi", "--max-tool-turns", "0"},
			{"run", "--prompt", "hi", "--max-tool-turns", "31"},
			{"run", "--prompt", "hi", "--solver-model", "INVALID MODEL"},
			{"run", "--prompt", "hi", "--files-dir", ""},
			{"run", "--prompt", "hi", "--poll-interval", "0s"},
			{"run", "--prompt", "hi", "--poll-interval", "-1s"},
		}

		for _, args := range cases {
			var stdout, stderr bytes.Buffer
			code := Execute(context.Background(), args, Dependencies{
				Stdout:     &stdout,
				Stderr:     &stderr,
				IsTerminal: func() bool { return true },
			})
			if code != ExitUsageError {
				t.Fatalf("args %v: expected exit 2, got %d (stderr=%q)", args, code, stderr.String())
			}
		}
	})
}

func TestTUICommand(t *testing.T) {
	t.Parallel()

	t.Run("launches TUI with validated run-id and poll-interval", func(t *testing.T) {
		t.Parallel()
		var gotOpts TUILaunchOptions
		var stdout, stderr bytes.Buffer

		code := Execute(context.Background(), []string{
			"--api-url", "http://127.0.0.1:9999/",
			"--domain", "alpha",
			"--timeout", "20s",
			"tui",
			"--run-id", testRunID,
			"--poll-interval", "5s",
		}, Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			IsTerminal: func() bool { return true },
			LaunchTUI: func(_ context.Context, client *api.Client, opts TUILaunchOptions) error {
				if client.BaseURL() != "http://127.0.0.1:9999" {
					return errors.New("unexpected baseURL: " + client.BaseURL())
				}
				gotOpts = opts
				return nil
			},
		})

		if code != ExitSuccess {
			t.Fatalf("expected exit 0, got %d (stderr=%q)", code, stderr.String())
		}
		if gotOpts.Domain != "alpha" || gotOpts.InitialRunID != testRunID || gotOpts.PollInterval != 5*time.Second || gotOpts.RequestTimeout != 20*time.Second {
			t.Fatalf("unexpected opts: %+v", gotOpts)
		}
	})

	t.Run("non-TTY returns clear error", func(t *testing.T) {
		t.Parallel()
		var stdout, stderr bytes.Buffer
		code := Execute(context.Background(), []string{"tui"}, Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			IsTerminal: func() bool { return false },
		})
		if code != ExitRuntimeError {
			t.Fatalf("expected exit 1 on non-TTY tui, got %d", code)
		}
		if !strings.Contains(strings.ToLower(stderr.String()), "tty") {
			t.Fatalf("expected TTY error message, got %q", stderr.String())
		}
	})

	t.Run("devnull stdin/stdout treated as non-TTY by default IsTerminal", func(t *testing.T) {
		t.Parallel()
		devNullIn, err := os.Open(os.DevNull)
		if err != nil {
			t.Fatalf("open %s: %v", os.DevNull, err)
		}
		defer devNullIn.Close()

		devNullOut, err := os.OpenFile(os.DevNull, os.O_WRONLY, 0)
		if err != nil {
			t.Fatalf("open %s for write: %v", os.DevNull, err)
		}
		defer devNullOut.Close()

		if isCharDevice(devNullIn) {
			t.Fatalf("expected isCharDevice(%s) == false", os.DevNull)
		}
		if isCharDevice(devNullOut) {
			t.Fatalf("expected isCharDevice(%s write) == false", os.DevNull)
		}

		launched := false
		var stderr bytes.Buffer
		code := Execute(context.Background(), []string{"tui"}, Dependencies{
			Stdin:  devNullIn,
			Stdout: devNullOut,
			Stderr: &stderr,
			LaunchTUI: func(_ context.Context, _ *api.Client, _ TUILaunchOptions) error {
				launched = true
				return nil
			},
		})
		if code != ExitRuntimeError {
			t.Fatalf("expected exit 1 for %s redirect, got %d (stderr=%q)", os.DevNull, code, stderr.String())
		}
		if launched {
			t.Fatalf("LaunchTUI must not be called when redirected to %s", os.DevNull)
		}
		if !strings.Contains(strings.ToLower(stderr.String()), "tty") {
			t.Fatalf("expected TTY error message, got %q", stderr.String())
		}
	})

	t.Run("devzero treated as non-TTY when present", func(t *testing.T) {
		t.Parallel()
		devZero, err := os.Open("/dev/zero")
		if err != nil {
			t.Skipf("/dev/zero unavailable on host: %v", err)
		}
		defer devZero.Close()

		if isCharDevice(devZero) {
			t.Fatalf("expected isCharDevice(/dev/zero) == false")
		}
	})

	t.Run("rejects --json, invalid --run-id, and non-positive --poll-interval with exit 2", func(t *testing.T) {
		t.Parallel()

		cases := [][]string{
			{"--json", "tui"},
			{"tui", "--run-id", "not-a-run-id"},
			{"tui", "--run-id", ""},
			{"tui", "--poll-interval", "0s"},
			{"tui", "--poll-interval", "-1s"},
		}
		for _, args := range cases {
			var stdout, stderr bytes.Buffer
			code := Execute(context.Background(), args, Dependencies{
				Stdout:     &stdout,
				Stderr:     &stderr,
				IsTerminal: func() bool { return true },
			})
			if code != ExitUsageError {
				t.Fatalf("args %v: expected exit 2, got %d (stderr=%q)", args, code, stderr.String())
			}
		}
	})
}

func TestRunPollIntervalAndBodySizePreflight(t *testing.T) {
	t.Parallel()

	t.Run("run --wait --poll-interval passes custom interval to Sleep", func(t *testing.T) {
		t.Parallel()
		var polls atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			if r.Method == http.MethodPost {
				w.WriteHeader(http.StatusAccepted)
				_ = json.NewEncoder(w).Encode(api.EnqueueTaskResponse{
					RunID:  testRunID,
					Domain: "ci",
					TaskID: "poll-1",
					Status: api.RunStatusQueued,
				})
				return
			}
			status := api.RunStatusRunning
			if polls.Add(1) >= 2 {
				status = api.RunStatusCompleted
			}
			_ = json.NewEncoder(w).Encode(api.RunDetailResponse{
				Domain: "ci",
				RunSummary: api.RunSummary{
					RunID:      testRunID,
					TaskID:     "poll-1",
					Status:     status,
					Timestamps: api.RunTimestamps{CreatedAt: "2026-12-04T10:00:00Z"},
				},
			})
		}))
		defer srv.Close()

		var gotSleeps []time.Duration
		var stdout, stderr bytes.Buffer
		code := Execute(context.Background(), []string{
			"--api-url", srv.URL,
			"--domain", "ci",
			"run",
			"--task-id", "poll-1",
			"--prompt", "Custom poll interval",
			"--wait",
			"--poll-interval", "750ms",
		}, Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			HTTPClient: srv.Client(),
			Sleep: func(_ context.Context, d time.Duration) error {
				gotSleeps = append(gotSleeps, d)
				return nil
			},
		})
		if code != ExitSuccess {
			t.Fatalf("expected exit 0, got %d (stderr=%q)", code, stderr.String())
		}
		if len(gotSleeps) != 1 || gotSleeps[0] != 750*time.Millisecond {
			t.Fatalf("sleep intervals = %v, want [750ms]", gotSleeps)
		}
	})

	t.Run("run --watch --poll-interval passes custom interval to TUILauncher", func(t *testing.T) {
		t.Parallel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusAccepted)
			_ = json.NewEncoder(w).Encode(api.EnqueueTaskResponse{
				RunID:  testRunID,
				Domain: "watch-dom",
				TaskID: "watch-poll",
				Status: api.RunStatusQueued,
			})
		}))
		defer srv.Close()

		var gotOpts TUILaunchOptions
		var stdout, stderr bytes.Buffer
		code := Execute(context.Background(), []string{
			"--api-url", srv.URL,
			"--domain", "watch-dom",
			"run",
			"--prompt", "Watch with interval",
			"--watch",
			"--poll-interval", "5s",
		}, Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			HTTPClient: srv.Client(),
			IsTerminal: func() bool { return true },
			LaunchTUI: func(_ context.Context, _ *api.Client, opts TUILaunchOptions) error {
				gotOpts = opts
				return nil
			},
		})
		if code != ExitSuccess {
			t.Fatalf("expected exit 0, got %d (stderr=%q)", code, stderr.String())
		}
		if gotOpts.PollInterval != 5*time.Second {
			t.Fatalf("PollInterval = %s, want 5s", gotOpts.PollInterval)
		}
	})

	t.Run("marshaled request body exceeding 512 KiB via JSON escape expansion exits 2 before HTTP request", func(t *testing.T) {
		t.Parallel()
		hitServer := false
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			hitServer = true
			w.WriteHeader(http.StatusAccepted)
		}))
		defer srv.Close()

		dir := t.TempDir()
		// 100 KiB of ASCII control character '\x01' (valid UTF-8, <= 128 KiB single, <= 384 KiB total)
		// expands 6x to "\u0001" (~600 KiB) when marshaled to JSON (> 512 KiB MaxTaskBodyBytes).
		escapedPath := filepath.Join(dir, "ctrl.txt")
		if err := os.WriteFile(escapedPath, bytes.Repeat([]byte{0x01}, 100*1024), 0o600); err != nil {
			t.Fatalf("write file: %v", err)
		}

		var stdout, stderr bytes.Buffer
		code := Execute(context.Background(), []string{
			"--api-url", srv.URL,
			"run",
			"--prompt", "Check body size cap",
			"--file", "ctrl.txt=" + escapedPath,
		}, Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			HTTPClient: srv.Client(),
		})
		if code != ExitUsageError {
			t.Fatalf("expected exit 2 on >512KiB marshaled body, got %d (stderr=%q)", code, stderr.String())
		}
		if hitServer {
			t.Fatalf("must not hit server when marshaled request exceeds MaxTaskBodyBytes")
		}
	})
}

func TestRunWaitTransientErrorResilience(t *testing.T) {
	t.Parallel()

	t.Run("transient 503 and 429 recover and reset retry budget on intermediate success", func(t *testing.T) {
		t.Parallel()
		var pollAttempt atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			if r.Method == http.MethodPost {
				w.WriteHeader(http.StatusAccepted)
				_ = json.NewEncoder(w).Encode(api.EnqueueTaskResponse{
					RunID:  testRunID,
					Domain: "ci",
					TaskID: "retry-ok",
					Status: api.RunStatusQueued,
				})
				return
			}
			switch pollAttempt.Add(1) {
			case 1:
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = w.Write([]byte(`{"error":{"code":"INTERNAL_ERROR","message":"temporary 503"}}`))
			case 2:
				w.WriteHeader(http.StatusTooManyRequests)
				_, _ = w.Write([]byte(`{"error":{"code":"INTERNAL_ERROR","message":"rate limited"}}`))
			case 3:
				// Intermediate success resets consecutive error counter to 0.
				_ = json.NewEncoder(w).Encode(api.RunDetailResponse{
					Domain: "ci",
					RunSummary: api.RunSummary{
						RunID:       testRunID,
						TaskID:      "retry-ok",
						Status:      api.RunStatusRunning,
						CurrentStep: strPtr(api.PhaseCompose),
						Timestamps:  api.RunTimestamps{CreatedAt: "2026-12-04T10:00:00Z"},
					},
				})
			case 4:
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = w.Write([]byte(`{"error":{"code":"INTERNAL_ERROR","message":"transient again"}}`))
			default:
				_ = json.NewEncoder(w).Encode(api.RunDetailResponse{
					Domain: "ci",
					RunSummary: api.RunSummary{
						RunID:      testRunID,
						TaskID:     "retry-ok",
						Status:     api.RunStatusCompleted,
						Timestamps: api.RunTimestamps{CreatedAt: "2026-12-04T10:00:00Z"},
					},
				})
			}
		}))
		defer srv.Close()

		var sleeps []time.Duration
		var stdout, stderr bytes.Buffer
		code := Execute(context.Background(), []string{
			"--api-url", srv.URL,
			"--domain", "ci",
			"run",
			"--task-id", "retry-ok",
			"--prompt", "Retry transient errors",
			"--wait",
		}, Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			HTTPClient: srv.Client(),
			Sleep: func(_ context.Context, d time.Duration) error {
				sleeps = append(sleeps, d)
				return nil
			},
		})
		if code != ExitSuccess {
			t.Fatalf("expected exit 0 after transient recovery, got %d (stderr=%q)", code, stderr.String())
		}
		wantSleeps := []time.Duration{2 * time.Second, 4 * time.Second, 2 * time.Second, 2 * time.Second}
		if len(sleeps) != len(wantSleeps) {
			t.Fatalf("sleeps = %v, want %v", sleeps, wantSleeps)
		}
		for i, want := range wantSleeps {
			if sleeps[i] != want {
				t.Fatalf("sleeps[%d] = %s, want %s (all=%v)", i, sleeps[i], want, sleeps)
			}
		}
		if !strings.Contains(stderr.String(), "Warning: transient error polling") {
			t.Fatalf("expected retry warning on stderr, got %q", stderr.String())
		}
	})

	t.Run("permanent 404 fails immediately on first poll without retry", func(t *testing.T) {
		t.Parallel()
		var pollCount atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			if r.Method == http.MethodPost {
				w.WriteHeader(http.StatusAccepted)
				_ = json.NewEncoder(w).Encode(api.EnqueueTaskResponse{
					RunID:  testRunID,
					Domain: "ci",
					TaskID: "missing",
					Status: api.RunStatusQueued,
				})
				return
			}
			pollCount.Add(1)
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`{"error":{"code":"RUN_NOT_FOUND","message":"run not found"}}`))
		}))
		defer srv.Close()

		sleepCount := 0
		var stdout, stderr bytes.Buffer
		code := Execute(context.Background(), []string{
			"--api-url", srv.URL,
			"--domain", "ci",
			"run",
			"--prompt", "Missing run",
			"--wait",
		}, Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			HTTPClient: srv.Client(),
			Sleep: func(_ context.Context, _ time.Duration) error {
				sleepCount++
				return nil
			},
		})
		if code != ExitRuntimeError {
			t.Fatalf("expected exit 1 on 404, got %d", code)
		}
		if pollCount.Load() != 1 || sleepCount != 0 {
			t.Fatalf("expected 1 poll and 0 sleeps on 404, got polls=%d sleeps=%d", pollCount.Load(), sleepCount)
		}
	})

	t.Run("more than 5 consecutive 503 errors exits 1", func(t *testing.T) {
		t.Parallel()
		var pollCount atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			if r.Method == http.MethodPost {
				w.WriteHeader(http.StatusAccepted)
				_ = json.NewEncoder(w).Encode(api.EnqueueTaskResponse{
					RunID:  testRunID,
					Domain: "ci",
					TaskID: "always-503",
					Status: api.RunStatusQueued,
				})
				return
			}
			pollCount.Add(1)
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"error":{"code":"INTERNAL_ERROR","message":"service down"}}`))
		}))
		defer srv.Close()

		var sleeps []time.Duration
		var stdout, stderr bytes.Buffer
		code := Execute(context.Background(), []string{
			"--api-url", srv.URL,
			"--domain", "ci",
			"run",
			"--prompt", "Always 503",
			"--wait",
		}, Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			HTTPClient: srv.Client(),
			Sleep: func(_ context.Context, d time.Duration) error {
				sleeps = append(sleeps, d)
				return nil
			},
		})
		if code != ExitRuntimeError {
			t.Fatalf("expected exit 1 after exhausting retries, got %d", code)
		}
		if pollCount.Load() != 6 || len(sleeps) != 5 {
			t.Fatalf("expected 6 polls and 5 sleeps, got polls=%d sleeps=%v", pollCount.Load(), sleeps)
		}
		wantSleeps := []time.Duration{2 * time.Second, 4 * time.Second, 8 * time.Second, 16 * time.Second, 30 * time.Second}
		for i, want := range wantSleeps {
			if sleeps[i] != want {
				t.Fatalf("sleeps[%d] = %s, want %s (all=%v)", i, sleeps[i], want, sleeps)
			}
		}
	})

	t.Run("canceled context fails immediately without retrying", func(t *testing.T) {
		t.Parallel()
		ctx, cancel := context.WithCancel(context.Background())
		var pollCount atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			if r.Method == http.MethodPost {
				w.WriteHeader(http.StatusAccepted)
				_ = json.NewEncoder(w).Encode(api.EnqueueTaskResponse{
					RunID:  testRunID,
					Domain: "ci",
					TaskID: "cancel-me",
					Status: api.RunStatusQueued,
				})
				// Cancel context immediately after enqueue so the first poll sees canceled ctx.
				cancel()
				return
			}
			pollCount.Add(1)
			w.WriteHeader(http.StatusServiceUnavailable)
		}))
		defer srv.Close()

		sleepCount := 0
		var stdout, stderr bytes.Buffer
		code := Execute(ctx, []string{
			"--api-url", srv.URL,
			"--domain", "ci",
			"run",
			"--prompt", "Cancel ctx",
			"--wait",
		}, Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			HTTPClient: srv.Client(),
			Sleep: func(_ context.Context, _ time.Duration) error {
				sleepCount++
				return nil
			},
		})
		if code != ExitRuntimeError {
			t.Fatalf("expected exit 1 on canceled ctx, got %d", code)
		}
		if sleepCount != 0 || pollCount.Load() != 0 {
			t.Fatalf("expected immediate exit on canceled ctx without retry/sleep, got polls=%d sleeps=%d", pollCount.Load(), sleepCount)
		}
	})
}
