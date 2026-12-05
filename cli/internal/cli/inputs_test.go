package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
)

func TestGlobalFlagEnvDefaultPrecedence(t *testing.T) {
	t.Parallel()

	t.Run("defaults when no env or flags set", func(t *testing.T) {
		t.Parallel()
		var gotDomain string
		var gotBaseURL string

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotDomain = r.URL.Path
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(api.RunListResponse{Domain: DefaultDomain, Count: 0, Runs: []api.RunSummary{}})
		}))
		defer srv.Close()

		// Verify default values directly via resolveGlobalConfig on a constructed command.
		flags := &globalFlagValues{apiURL: DefaultAPIURL, domain: DefaultDomain, timeout: DefaultTimeout}
		r := &runner{
			deps:  Dependencies{Getenv: func(string) string { return "" }}.withDefaults(),
			flags: flags,
		}
		cmd := NewRootCmd(r.deps)
		// Parse with no global flags.
		if err := cmd.ParseFlags([]string{}); err != nil {
			t.Fatalf("ParseFlags: %v", err)
		}
		cfg, err := r.resolveGlobalConfig(cmd)
		if err != nil {
			t.Fatalf("resolveGlobalConfig: %v", err)
		}
		if cfg.APIURL != DefaultAPIURL || cfg.Domain != DefaultDomain || cfg.Timeout != DefaultTimeout {
			t.Fatalf("unexpected defaults: %+v", cfg)
		}

		// Also verify env fallback and flag override end-to-end against httptest server.
		envMap := map[string]string{
			EnvAPIURL:  srv.URL + "/",
			EnvDomain:  "env-domain",
			EnvTimeout: "12s",
		}
		var stdout, stderr bytes.Buffer
		deps := Dependencies{
			Stdout:     &stdout,
			Stderr:     &stderr,
			HTTPClient: srv.Client(),
			Getenv:     func(k string) string { return envMap[k] },
		}

		code := Execute(context.Background(), []string{"runs"}, deps)
		if code != ExitSuccess {
			t.Fatalf("expected exit 0 using env vars, got %d (stderr=%q)", code, stderr.String())
		}
		if gotDomain != "/domains/env-domain/runs" {
			t.Fatalf("expected env domain path, got %q", gotDomain)
		}

		// Now verify flags beat env vars (both before and after subcommand).
		stdout.Reset()
		stderr.Reset()
		code = Execute(
			context.Background(),
			[]string{"--domain", "flag-before", "--timeout", "5s", "runs", "--api-url", srv.URL + "///"},
			deps,
		)
		if code != ExitSuccess {
			t.Fatalf("expected exit 0 with flag override, got %d (stderr=%q)", code, stderr.String())
		}
		if gotDomain != "/domains/flag-before/runs" {
			t.Fatalf("expected flag domain path, got %q", gotDomain)
		}

		// Verify flag overrides invalid env var cleanly.
		envMap[EnvAPIURL] = "ftp://invalid"
		envMap[EnvDomain] = "INVALID_UPPER"
		envMap[EnvTimeout] = "not-a-duration"
		stdout.Reset()
		stderr.Reset()
		code = Execute(
			context.Background(),
			[]string{"runs", "-u", srv.URL, "-d", "override-dom", "-t", "3s"},
			deps,
		)
		if code != ExitSuccess {
			t.Fatalf("expected flags to override invalid env vars, got %d (stderr=%q)", code, stderr.String())
		}
		if gotDomain != "/domains/override-dom/runs" {
			t.Fatalf("expected override-dom path, got %q", gotDomain)
		}
		_ = gotBaseURL
	})

	t.Run("invalid global env and flag values exit 2", func(t *testing.T) {
		t.Parallel()

		cases := []struct {
			name string
			env  map[string]string
			args []string
		}{
			{
				name: "invalid env api url",
				env:  map[string]string{EnvAPIURL: "ftp://example.com"},
				args: []string{"runs"},
			},
			{
				name: "invalid flag api url",
				args: []string{"--api-url", "not-a-url", "runs"},
			},
			{
				name: "explicit empty flag api url beats valid env",
				env:  map[string]string{EnvAPIURL: "http://127.0.0.1:8787"},
				args: []string{"--api-url", "", "runs"},
			},
			{
				name: "invalid env domain",
				env:  map[string]string{EnvDomain: "Bad_Domain"},
				args: []string{"runs"},
			},
			{
				name: "invalid flag domain",
				args: []string{"--domain", "../escape", "runs"},
			},
			{
				name: "invalid env timeout syntax",
				env:  map[string]string{EnvTimeout: "bogus"},
				args: []string{"runs"},
			},
			{
				name: "zero env timeout",
				env:  map[string]string{EnvTimeout: "0s"},
				args: []string{"runs"},
			},
			{
				name: "negative flag timeout",
				args: []string{"--timeout", "-2s", "runs"},
			},
			{
				name: "bad flag timeout syntax",
				args: []string{"--timeout", "xyz", "runs"},
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				var stdout, stderr bytes.Buffer
				code := Execute(context.Background(), tc.args, Dependencies{
					Stdout: &stdout,
					Stderr: &stderr,
					Getenv: func(k string) string { return tc.env[k] },
				})
				if code != ExitUsageError {
					t.Fatalf("expected exit 2, got %d (stderr=%q)", code, stderr.String())
				}
				if stdout.Len() != 0 {
					t.Fatalf("expected empty stdout on usage error, got %q", stdout.String())
				}
			})
		}
	})
}

func TestLoadPrompt(t *testing.T) {
	t.Parallel()

	tmpDir := t.TempDir()
	promptPath := filepath.Join(tmpDir, "prompt.txt")
	if err := os.WriteFile(promptPath, []byte("Solve this task from file.\n"), 0o600); err != nil {
		t.Fatalf("write prompt file: %v", err)
	}

	t.Run("inline prompt succeeds", func(t *testing.T) {
		t.Parallel()
		got, err := LoadPrompt("Hello world", true, "", false, nil)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if got != "Hello world" {
			t.Fatalf("got %q, want %q", got, "Hello world")
		}
	})

	t.Run("prompt file succeeds", func(t *testing.T) {
		t.Parallel()
		got, err := LoadPrompt("", false, promptPath, true, nil)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if got != "Solve this task from file.\n" {
			t.Fatalf("unexpected content: %q", got)
		}
	})

	t.Run("stdin prompt via dash succeeds", func(t *testing.T) {
		t.Parallel()
		got, err := LoadPrompt("", false, "-", true, strings.NewReader("Prompt from stdin"))
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if got != "Prompt from stdin" {
			t.Fatalf("got %q, want %q", got, "Prompt from stdin")
		}
	})

	t.Run("mutual exclusion and validation errors exit 2", func(t *testing.T) {
		t.Parallel()

		cases := []struct {
			name              string
			prompt            string
			promptChanged     bool
			promptFile        string
			promptFileChanged bool
			stdin             string
		}{
			{
				name: "neither provided",
			},
			{
				name:              "both provided",
				prompt:            "a",
				promptChanged:     true,
				promptFile:        promptPath,
				promptFileChanged: true,
			},
			{
				name:          "whitespace only inline prompt",
				prompt:        "   \n\t  ",
				promptChanged: true,
			},
			{
				name:              "empty stdin prompt",
				promptFile:        "-",
				promptFileChanged: true,
				stdin:             "   ",
			},
			{
				name:              "missing prompt file",
				promptFile:        filepath.Join(tmpDir, "missing.txt"),
				promptFileChanged: true,
			},
			{
				name:              "prompt file is directory",
				promptFile:        tmpDir,
				promptFileChanged: true,
			},
			{
				name:          "prompt exceeds max length",
				prompt:        strings.Repeat("a", api.MaxPromptChars+1),
				promptChanged: true,
			},
			{
				name:              "invalid UTF-8 stdin prompt",
				promptFile:        "-",
				promptFileChanged: true,
				stdin:             string([]byte{0xff, 0xfe, 0xfd}),
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				_, err := LoadPrompt(tc.prompt, tc.promptChanged, tc.promptFile, tc.promptFileChanged, strings.NewReader(tc.stdin))
				if err == nil {
					t.Fatalf("expected error")
				}
				if ExitCode(err) != ExitUsageError {
					t.Fatalf("expected exit 2, got %d (%v)", ExitCode(err), err)
				}
			})
		}

		t.Run("invalid UTF-8 prompt file exits 2", func(t *testing.T) {
			t.Parallel()
			badPrompt := filepath.Join(t.TempDir(), "bad.bin")
			if err := os.WriteFile(badPrompt, []byte{0x80, 0xff, 0xfe}, 0o600); err != nil {
				t.Fatalf("write bad prompt: %v", err)
			}
			_, err := LoadPrompt("", false, badPrompt, true, nil)
			if err == nil || ExitCode(err) != ExitUsageError {
				t.Fatalf("expected exit 2 for non-UTF-8 prompt file, got err=%v code=%d", err, ExitCode(err))
			}
		})
	})
}

func TestCollectInputFilesRecursiveHiddenSymlinkOverrideAndBounds(t *testing.T) {
	t.Parallel()

	t.Run("recursive walk skips hidden files/dirs and symlinks, and --file overrides", func(t *testing.T) {
		t.Parallel()

		root := t.TempDir()
		outside := t.TempDir()

		// Regular files (root + nested).
		mustWriteFile(t, filepath.Join(root, "readme.txt"), "root readme")
		mustWriteFile(t, filepath.Join(root, "sub", "data.json"), `{"from":"dir"}`)
		mustWriteFile(t, filepath.Join(root, "sub", "deep", "notes.md"), "deep notes")

		// Hidden file and hidden directory (must be skipped).
		mustWriteFile(t, filepath.Join(root, ".env"), "SECRET=1")
		mustWriteFile(t, filepath.Join(root, ".git", "config"), "git config")
		mustWriteFile(t, filepath.Join(root, "sub", ".hidden.txt"), "hidden nested")

		// Outside target and symlinks pointing inside & outside (all must be skipped).
		outsideFile := filepath.Join(outside, "secret.txt")
		mustWriteFile(t, outsideFile, "outside secret")
		outsideSubdir := filepath.Join(outside, "extdir")
		mustWriteFile(t, filepath.Join(outsideSubdir, "leak.txt"), "leaked")

		if err := os.Symlink(outsideFile, filepath.Join(root, "outside-link.txt")); err != nil {
			t.Fatalf("symlink outside file: %v", err)
		}
		if err := os.Symlink(filepath.Join(root, "readme.txt"), filepath.Join(root, "inside-link.txt")); err != nil {
			t.Fatalf("symlink inside file: %v", err)
		}
		if err := os.Symlink(outsideSubdir, filepath.Join(root, "outside-dir-link")); err != nil {
			t.Fatalf("symlink outside dir: %v", err)
		}
		if err := os.Symlink(filepath.Join(root, "sub"), filepath.Join(root, "inside-dir-link")); err != nil {
			t.Fatalf("symlink inside dir: %v", err)
		}

		// Override file + extra explicit file (including '=' in local filename).
		overrideFile := filepath.Join(outside, "override=v2.json")
		mustWriteFile(t, overrideFile, `{"from":"flag"}`)
		extraFile := filepath.Join(outside, "extra.txt")
		mustWriteFile(t, extraFile, "extra content")

		got, err := CollectInputFiles(
			[]string{
				"sub/data.json=" + overrideFile,
				"extra/added.txt=" + extraFile,
			},
			root,
		)
		if err != nil {
			t.Fatalf("CollectInputFiles: %v", err)
		}

		want := map[string]string{
			"readme.txt":        "root readme",
			"sub/data.json":     `{"from":"flag"}`,
			"sub/deep/notes.md": "deep notes",
			"extra/added.txt":   "extra content",
		}
		if len(got) != len(want) {
			t.Fatalf("file count mismatch: got keys=%v, want keys=%v", mapKeys(got), mapKeys(want))
		}
		for k, wantVal := range want {
			if got[k] != wantVal {
				t.Fatalf("file %q = %q, want %q", k, got[k], wantVal)
			}
		}
	})

	t.Run("enforces 50 file count limit and allows --file override at 50", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		for i := 0; i < api.MaxFilesCount; i++ {
			name := filepath.Join(dir, "f"+itoa(i)+".txt")
			mustWriteFile(t, name, "x")
		}
		overridePath := filepath.Join(t.TempDir(), "override.txt")
		mustWriteFile(t, overridePath, "overridden")

		// 50 files in dir + 1 overriding existing virtual path => still 50 (valid).
		got, err := CollectInputFiles([]string{"f000.txt=" + overridePath}, dir)
		if err != nil {
			t.Fatalf("expected 50 files with override to succeed, got: %v", err)
		}
		if len(got) != api.MaxFilesCount || got["f000.txt"] != "overridden" {
			t.Fatalf("unexpected override result: len=%d val=%q", len(got), got["f000.txt"])
		}

		// 50 files in dir + 1 brand-new file => 51 (exit 2).
		_, err = CollectInputFiles([]string{"extra.txt=" + overridePath}, dir)
		if err == nil || ExitCode(err) != ExitUsageError {
			t.Fatalf("expected exit 2 for 51 files, got err=%v code=%d", err, ExitCode(err))
		}

		// 51 files directly in dir => exit 2.
		mustWriteFile(t, filepath.Join(dir, "f050.txt"), "x")
		_, err = CollectInputFiles(nil, dir)
		if err == nil || ExitCode(err) != ExitUsageError {
			t.Fatalf("expected exit 2 for >50 files in dir, got err=%v code=%d", err, ExitCode(err))
		}
	})

	t.Run("enforces 128 KiB single file limit", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		bigPath := filepath.Join(dir, "big.txt")
		mustWriteFile(t, bigPath, strings.Repeat("a", api.MaxSingleFileBytes+1))

		_, err := CollectInputFiles([]string{"big.txt=" + bigPath}, "")
		if err == nil || ExitCode(err) != ExitUsageError {
			t.Fatalf("expected exit 2 for >128KiB file, got err=%v code=%d", err, ExitCode(err))
		}
	})

	t.Run("enforces 384 KiB total files limit", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		chunk := strings.Repeat("b", 100*1024) // 100 KiB each -> 4 * 100 KiB = 400 KiB > 384 KiB
		for i := 0; i < 4; i++ {
			mustWriteFile(t, filepath.Join(dir, "part"+itoa(i)+".txt"), chunk)
		}

		_, err := CollectInputFiles(nil, dir)
		if err == nil || ExitCode(err) != ExitUsageError {
			t.Fatalf("expected exit 2 for >384KiB total, got err=%v code=%d", err, ExitCode(err))
		}
	})

	t.Run("rejects malformed --file spec and invalid virtual filenames", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		okPath := filepath.Join(dir, "ok.txt")
		mustWriteFile(t, okPath, "ok")

		badSpecs := []string{
			"no-equals-sign",
			"=missing-name.txt",
			"missing-path=",
			"../escape.txt=" + okPath,
			"/abs.txt=" + okPath,
			"bad space.txt=" + okPath,
		}
		for _, spec := range badSpecs {
			_, err := CollectInputFiles([]string{spec}, "")
			if err == nil || ExitCode(err) != ExitUsageError {
				t.Fatalf("spec %q: expected exit 2, got err=%v code=%d", spec, err, ExitCode(err))
			}
		}

		badDir := t.TempDir()
		mustWriteFile(t, filepath.Join(badDir, "space in name.txt"), "bad")
		_, err := CollectInputFiles(nil, badDir)
		if err == nil || ExitCode(err) != ExitUsageError {
			t.Fatalf("expected exit 2 for invalid filename in --files-dir, got err=%v code=%d", err, ExitCode(err))
		}
	})

	t.Run("rejects duplicate --file virtual paths with exit 2", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		fileA := filepath.Join(dir, "a.txt")
		fileB := filepath.Join(dir, "b.txt")
		mustWriteFile(t, fileA, "first")
		mustWriteFile(t, fileB, "second")

		_, err := CollectInputFiles([]string{"dup.txt=" + fileA, "dup.txt=" + fileB}, "")
		if err == nil || ExitCode(err) != ExitUsageError {
			t.Fatalf("expected exit 2 for duplicate --file virtual path, got err=%v code=%d", err, ExitCode(err))
		}
		if !strings.Contains(err.Error(), "duplicate --file virtual path") {
			t.Fatalf("unexpected error message: %v", err)
		}
	})

	t.Run("rejects non-UTF-8 binary files in --file and --files-dir with exit 2", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		binPath := filepath.Join(dir, "binary.dat")
		if err := os.WriteFile(binPath, []byte{0xff, 0xfe, 0x00, 0x80}, 0o600); err != nil {
			t.Fatalf("write binary file: %v", err)
		}

		_, err := CollectInputFiles([]string{"binary.dat=" + binPath}, "")
		if err == nil || ExitCode(err) != ExitUsageError {
			t.Fatalf("expected exit 2 for non-UTF-8 --file, got err=%v code=%d", err, ExitCode(err))
		}

		_, err = CollectInputFiles(nil, dir)
		if err == nil || ExitCode(err) != ExitUsageError {
			t.Fatalf("expected exit 2 for non-UTF-8 --files-dir entry, got err=%v code=%d", err, ExitCode(err))
		}
	})
}

func TestGenerateTaskID(t *testing.T) {
	t.Parallel()
	fixed := time.Date(2026, 12, 4, 9, 8, 7, 0, time.UTC)
	if got := GenerateTaskID(fixed); got != "task-20261204-090807" {
		t.Fatalf("GenerateTaskID = %q, want task-20261204-090807", got)
	}
}

func mustWriteFile(t *testing.T, path string, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", path, err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func mapKeys(m map[string]string) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}

func itoa(n int) string {
	return json.Number(string(rune('0'+n/100)) + string(rune('0'+(n/10)%10)) + string(rune('0'+n%10))).String()
}
