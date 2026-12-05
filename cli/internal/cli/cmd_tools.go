package cli

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/cobra"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
)

const defaultGraduateBaseBranch = "dev"

// ToolGraduateFile describes a file generated or updated by `cf-rsi-harness tools graduate`.
type ToolGraduateFile struct {
	Path    string `json:"path"`
	Content string `json:"content,omitempty"`
}

// ToolGraduateResult is the structured output for `cf-rsi-harness tools graduate` (used in text & --json modes).
type ToolGraduateResult struct {
	Domain            string             `json:"domain"`
	ToolName          string             `json:"toolName"`
	CodeHash          string             `json:"codeHash"`
	DryRun            bool               `json:"dryRun"`
	IncludeSamples    bool               `json:"includeSamples"`
	GeneratedTestsRan bool               `json:"generatedTestsRan"`
	IncludedSamples   int                `json:"includedSamples"`
	SkippedSamples    int                `json:"skippedSamples"`
	RedactedSamples   int                `json:"redactedSamples"`
	Files             []ToolGraduateFile `json:"files"`
	BaseBranch        string             `json:"baseBranch,omitempty"`
	Branch            string             `json:"branch,omitempty"`
	PRURL             string             `json:"prUrl,omitempty"`
}

func newToolsCmd(r *runner) *cobra.Command {
	cmd := &cobra.Command{
		Use:   "tools",
		Short: "Inspect graduation candidates and graduate sandbox custom tools to static TypeScript",
		RunE: func(cmd *cobra.Command, args []string) error {
			if len(args) > 0 {
				return usageError(fmt.Errorf("unknown command %q for %q", args[0], cmd.CommandPath()))
			}
			return cmd.Help()
		},
	}

	cmd.AddCommand(
		newToolsCandidatesCmd(r),
		newToolsGraduateCmd(r),
		newToolsMarkGraduatedCmd(r),
	)
	return cmd
}

func newToolsCandidatesCmd(r *runner) *cobra.Command {
	var (
		minSuccesses   int
		maxFailureRate float64
	)

	cmd := &cobra.Command{
		Use:   "candidates",
		Short: "List custom tools eligible for graduation to static TypeScript",
		Args:  noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			cfg, err := r.resolveGlobalConfig(cmd)
			if err != nil {
				return err
			}

			opts, err := buildToolCandidateOptions(cmd, minSuccesses, maxFailureRate)
			if err != nil {
				return err
			}

			client, err := r.newClient(cfg)
			if err != nil {
				return err
			}
			resp, err := client.ListToolCandidates(cmd.Context(), cfg.Domain, opts)
			if err != nil {
				return runtimeError(err)
			}

			if cfg.JSON {
				return WriteJSON(cmd.OutOrStdout(), resp)
			}
			return FormatToolCandidates(cmd.OutOrStdout(), resp, r.theme())
		},
	}

	f := cmd.Flags()
	f.IntVar(&minSuccesses, "min-successes", api.DefaultMinSuccesses, "Minimum successful invocations required (1..100)")
	f.Float64Var(&maxFailureRate, "max-failure-rate", api.DefaultMaxFailureRate, "Maximum failure rate allowed (0.0..1.0)")
	return cmd
}

func newToolsGraduateCmd(r *runner) *cobra.Command {
	var (
		repoRoot          string
		dryRun            bool
		openPR            bool
		includeSamples    bool
		runGeneratedTests bool
		baseBranch        string
		minSuccesses      int
		maxFailureRate    float64
	)

	cmd := &cobra.Command{
		Use:   "graduate <toolName>",
		Short: "Generate strict TypeScript static tool, Vitest regression tests, and registry entry (optionally opening a PR)",
		Args:  exactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			cfg, err := r.resolveGlobalConfig(cmd)
			if err != nil {
				return err
			}

			toolName := args[0]
			if err := api.ValidateToolName(toolName); err != nil {
				return usageError(err)
			}
			if dryRun && openPR {
				return usageError(errors.New("cannot specify both --dry-run and --open-pr"))
			}
			if strings.TrimSpace(repoRoot) == "" {
				return usageError(errors.New("--repo-root must not be empty"))
			}
			if err := validateGitBranchName(baseBranch); err != nil {
				return usageError(fmt.Errorf("--base: %w", err))
			}

			opts, err := buildToolCandidateOptions(cmd, minSuccesses, maxFailureRate)
			if err != nil {
				return err
			}

			absRoot, err := filepath.Abs(repoRoot)
			if err != nil {
				return runtimeError(fmt.Errorf("resolve --repo-root %q: %w", repoRoot, err))
			}
			toolRelPath := filepath.ToSlash(filepath.Join("src", "tools", toolName+".ts"))
			testRelPath := filepath.ToSlash(filepath.Join("tests", "tools", toolName+".test.ts"))
			registryRelPath := filepath.ToSlash(filepath.Join("src", "tools", "registry.ts"))

			toolAbsPath, err := ensureInsideRoot(absRoot, toolRelPath)
			if err != nil {
				return usageError(err)
			}
			testAbsPath, err := ensureInsideRoot(absRoot, testRelPath)
			if err != nil {
				return usageError(err)
			}
			registryAbsPath, err := ensureInsideRoot(absRoot, registryRelPath)
			if err != nil {
				return usageError(err)
			}

			client, err := r.newClient(cfg)
			if err != nil {
				return err
			}
			candResp, err := client.ListToolCandidates(cmd.Context(), cfg.Domain, opts)
			if err != nil {
				return runtimeError(err)
			}

			cand, found := findToolCandidate(candResp.Candidates, toolName)
			if !found {
				return runtimeError(fmt.Errorf(
					"tool %q is not currently an eligible graduation candidate in domain %q (check `cf-rsi-harness tools candidates`)",
					toolName,
					cfg.Domain,
				))
			}

			toolContent, err := RenderStaticToolFile(cand)
			if err != nil {
				return runtimeError(fmt.Errorf("generate %s: %w", toolRelPath, err))
			}
			if cand.CodeHash == "" {
				cand.CodeHash = api.ComputeCodeHash(cand.Code)
			}
			testContent, testStats, err := RenderStaticToolTestFile(cand, TestGenOptions{
				IncludeSamples: includeSamples,
			})
			if err != nil {
				return runtimeError(fmt.Errorf("generate %s: %w", testRelPath, err))
			}

			branchName := "feat/graduate-tool-" + toolName
			if openPR {
				// Switch to the newly created branch from baseBranch BEFORE reading src/tools/registry.ts
				// so registry updates are always based on baseBranch's registry rather than the prior branch.
				if err := prepareGitBranchForGraduation(cmd.Context(), r.deps.RunCommand, absRoot, baseBranch, branchName); err != nil {
					return runtimeError(err)
				}
			}

			existingRegistryBytes, err := os.ReadFile(registryAbsPath)
			if err != nil {
				return runtimeError(fmt.Errorf("read %s: %w", registryRelPath, err))
			}
			updatedRegistry, err := UpdateRegistryContent(string(existingRegistryBytes), toolName)
			if err != nil {
				return runtimeError(fmt.Errorf("validate/update %s: %w", registryRelPath, err))
			}

			if dryRun {
				toolContent = formatWithLocalBiomeStdin(cmd.Context(), r.deps.RunCommand, absRoot, toolRelPath, toolContent)
				testContent = formatWithLocalBiomeStdin(cmd.Context(), r.deps.RunCommand, absRoot, testRelPath, testContent)
			}

			files := []ToolGraduateFile{
				{Path: toolRelPath, Content: toolContent},
				{Path: testRelPath, Content: testContent},
				{Path: registryRelPath, Content: updatedRegistry},
			}

			res := ToolGraduateResult{
				Domain:            cfg.Domain,
				ToolName:          toolName,
				CodeHash:          cand.CodeHash,
				DryRun:            dryRun,
				IncludeSamples:    includeSamples,
				GeneratedTestsRan: openPR && runGeneratedTests,
				IncludedSamples:   testStats.IncludedSamples,
				SkippedSamples:    testStats.SkippedSamples,
				RedactedSamples:   testStats.RedactedSamples,
				Files:             files,
			}
			if openPR {
				res.BaseBranch = baseBranch
				res.Branch = branchName
			}

			if dryRun {
				if cfg.JSON {
					return WriteJSON(cmd.OutOrStdout(), res)
				}
				return FormatToolGraduateResult(cmd.OutOrStdout(), res, r.theme())
			}

			if err := writeGeneratedFile(toolAbsPath, toolContent); err != nil {
				return runtimeError(fmt.Errorf("write %s: %w", toolRelPath, err))
			}
			if err := writeGeneratedFile(testAbsPath, testContent); err != nil {
				return runtimeError(fmt.Errorf("write %s: %w", testRelPath, err))
			}
			if err := writeGeneratedFile(registryAbsPath, updatedRegistry); err != nil {
				return runtimeError(fmt.Errorf("write %s: %w", registryRelPath, err))
			}

			// Format generated tool/test files using repo-local Biome (pure static formatting, zero JS execution).
			formatWithLocalBiomeWrite(cmd.Context(), r.deps.RunCommand, absRoot, toolRelPath, testRelPath)

			if openPR {
				prURL, err := verifyAndOpenGraduationPR(
					cmd.Context(),
					r.deps.RunCommand,
					absRoot,
					cfg.Domain,
					cand,
					baseBranch,
					branchName,
					files,
					testStats,
					includeSamples,
					runGeneratedTests,
				)
				if err != nil {
					return runtimeError(err)
				}
				res.PRURL = prURL
			}

			// Omit bulky file contents from non-dry-run JSON output while keeping paths.
			if !dryRun && cfg.JSON {
				compactFiles := make([]ToolGraduateFile, len(res.Files))
				for i, f := range res.Files {
					compactFiles[i] = ToolGraduateFile{Path: f.Path}
				}
				res.Files = compactFiles
			}

			if cfg.JSON {
				return WriteJSON(cmd.OutOrStdout(), res)
			}
			return FormatToolGraduateResult(cmd.OutOrStdout(), res, r.theme())
		},
	}

	f := cmd.Flags()
	f.StringVar(&repoRoot, "repo-root", ".", "Path to the Workers repository root")
	f.BoolVar(&dryRun, "dry-run", false, "Preview generated files without writing to disk")
	f.BoolVar(&openPR, "open-pr", false, "Create branch, run static verification checks (Biome + tsc), commit, push, and open a PR via `gh pr create` (never auto-merges)")
	f.BoolVar(&includeSamples, "include-samples", false, "Embed recorded DO invocation samples into generated Vitest tests (opt-in after reviewing for PII/secrets)")
	f.BoolVar(&runGeneratedTests, "run-generated-tests", false, "Also run Vitest tests locally during --open-pr via full `npm run check` (default runs static checks only and defers all Vitest execution to human review + CI)")
	f.StringVar(&baseBranch, "base", defaultGraduateBaseBranch, "Base branch for --open-pr")
	f.IntVar(&minSuccesses, "min-successes", api.DefaultMinSuccesses, "Minimum successful invocations threshold (1..100)")
	f.Float64Var(&maxFailureRate, "max-failure-rate", api.DefaultMaxFailureRate, "Maximum failure rate threshold (0.0..1.0)")
	return cmd
}

func newToolsMarkGraduatedCmd(r *runner) *cobra.Command {
	var (
		repoRoot       string
		codeHash       string
		prURL          string
		keepCustomTool bool
	)

	cmd := &cobra.Command{
		Use:   "mark-graduated <toolName>",
		Short: "Synchronize DO HarnessTree after a graduated tool PR is merged and deployed",
		Args:  exactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			cfg, err := r.resolveGlobalConfig(cmd)
			if err != nil {
				return err
			}

			toolName := args[0]
			if err := api.ValidateToolName(toolName); err != nil {
				return usageError(err)
			}

			hashProvided := cmd.Flags().Changed("code-hash")
			if hashProvided {
				if err := api.ValidateCodeHash(codeHash); err != nil {
					return usageError(fmt.Errorf("--code-hash: %w", err))
				}
			} else if strings.TrimSpace(repoRoot) == "" {
				return usageError(errors.New("--repo-root must not be empty when --code-hash is omitted"))
			}

			if cmd.Flags().Changed("pr-url") {
				if err := api.ValidatePRURL(prURL); err != nil {
					return usageError(fmt.Errorf("--pr-url: %w", err))
				}
			}

			resolvedHash := codeHash
			if !hashProvided {
				// Resolve expectedCodeHash from the locally graduated static tool file header
				// (`// Source-Code-Hash: <sha256>`) rather than fetching the remote active harness,
				// preventing accidental overwrite of a newer remote tool revision.
				absRoot, err := filepath.Abs(repoRoot)
				if err != nil {
					return runtimeError(fmt.Errorf("resolve --repo-root %q: %w", repoRoot, err))
				}
				toolRelPath := filepath.ToSlash(filepath.Join("src", "tools", toolName+".ts"))
				toolAbsPath, err := ensureInsideRoot(absRoot, toolRelPath)
				if err != nil {
					return usageError(err)
				}
				rawFile, err := os.ReadFile(toolAbsPath)
				if err != nil {
					return runtimeError(fmt.Errorf(
						"cannot read %s to resolve --code-hash (%v); pass --code-hash <sha256> explicitly or set --repo-root to the graduated repository",
						toolRelPath,
						err,
					))
				}
				extracted, err := ExtractSourceCodeHash(string(rawFile))
				if err != nil {
					return runtimeError(fmt.Errorf(
						"cannot resolve --code-hash from %s (%v); pass --code-hash <sha256> explicitly",
						toolRelPath,
						err,
					))
				}
				resolvedHash = extracted
			}

			client, err := r.newClient(cfg)
			if err != nil {
				return err
			}

			remove := !keepCustomTool
			req := api.MarkToolGraduatedRequest{
				ExpectedCodeHash:      resolvedHash,
				PRURL:                 prURL,
				RemoveFromCustomTools: &remove,
			}
			if err := api.ValidateMarkToolGraduatedRequest(req); err != nil {
				return usageError(err)
			}

			resp, err := client.MarkToolGraduated(cmd.Context(), cfg.Domain, toolName, req)
			if err != nil {
				return runtimeError(err)
			}

			if cfg.JSON {
				return WriteJSON(cmd.OutOrStdout(), resp)
			}
			return FormatMarkGraduated(cmd.OutOrStdout(), resp, keepCustomTool, r.theme())
		},
	}

	f := cmd.Flags()
	f.StringVar(&repoRoot, "repo-root", ".", "Path to the Workers repository root (used to read // Source-Code-Hash when --code-hash is omitted)")
	f.StringVar(&codeHash, "code-hash", "", "Expected SHA-256 hex digest of custom tool code (auto-read from // Source-Code-Hash in <repo-root>/src/tools/<toolName>.ts if omitted)")
	f.StringVar(&prURL, "pr-url", "", "Pull request URL for audit trail")
	f.BoolVar(&keepCustomTool, "keep-custom-tool", false, "Keep tool in DO customTools with graduated=true instead of removing it")
	return cmd
}

func buildToolCandidateOptions(cmd *cobra.Command, minSuccesses int, maxFailureRate float64) (api.ListToolCandidatesOptions, error) {
	var opts api.ListToolCandidatesOptions
	if cmd.Flags().Changed("min-successes") {
		if err := api.ValidateMinSuccesses(minSuccesses); err != nil {
			return api.ListToolCandidatesOptions{}, usageError(fmt.Errorf("--min-successes: %w", err))
		}
		opts.MinSuccesses = minSuccesses
	}
	if cmd.Flags().Changed("max-failure-rate") {
		if err := api.ValidateMaxFailureRate(maxFailureRate); err != nil {
			return api.ListToolCandidatesOptions{}, usageError(fmt.Errorf("--max-failure-rate: %w", err))
		}
		rate := maxFailureRate
		opts.MaxFailureRate = &rate
	}
	return opts, nil
}

func findToolCandidate(candidates []api.ToolCandidate, toolName string) (api.ToolCandidate, bool) {
	for _, c := range candidates {
		if c.Name == toolName {
			return c, true
		}
	}
	return api.ToolCandidate{}, false
}

func validateGitBranchName(branch string) error {
	if branch == "" {
		return errors.New("branch name must not be empty")
	}
	if strings.TrimSpace(branch) != branch {
		return fmt.Errorf("invalid branch name %q: must not contain leading or trailing whitespace", branch)
	}
	if strings.HasPrefix(branch, "-") {
		return fmt.Errorf("invalid branch name %q: must not start with '-'", branch)
	}
	if strings.HasPrefix(branch, "/") || strings.HasSuffix(branch, "/") || strings.HasSuffix(branch, ".") || strings.HasSuffix(branch, ".lock") {
		return fmt.Errorf("invalid branch name %q: disallowed prefix or suffix", branch)
	}
	if strings.Contains(branch, "..") || strings.Contains(branch, "@{") || strings.Contains(branch, "//") {
		return fmt.Errorf("invalid branch name %q: contains forbidden sequence", branch)
	}
	for i := 0; i < len(branch); i++ {
		c := branch[i]
		if c <= 0x20 || c == 0x7f {
			return fmt.Errorf("invalid branch name %q: must not contain whitespace or control characters", branch)
		}
		switch c {
		case '~', '^', ':', '*', '?', '[', '\\':
			return fmt.Errorf("invalid branch name %q: contains forbidden character %q", branch, c)
		}
	}
	return nil
}

func ensureInsideRoot(absRoot string, relPath string) (string, error) {
	target := filepath.Join(absRoot, filepath.FromSlash(relPath))
	rel, err := filepath.Rel(absRoot, target)
	if err != nil {
		return "", fmt.Errorf("resolve path %q: %w", relPath, err)
	}
	if rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return "", fmt.Errorf("path %q escapes repository root", relPath)
	}
	return target, nil
}

func writeGeneratedFile(absPath string, content string) error {
	if err := os.MkdirAll(filepath.Dir(absPath), 0o755); err != nil {
		return err
	}
	return os.WriteFile(absPath, []byte(content), 0o644)
}

func localBiomeBinary(repoRoot string) (string, bool) {
	p := filepath.Join(repoRoot, "node_modules", ".bin", "biome")
	info, err := os.Stat(p)
	if err != nil || info.IsDir() {
		return "", false
	}
	return p, true
}

func formatWithLocalBiomeWrite(ctx context.Context, runCmd CommandRunner, repoRoot string, relPaths ...string) {
	if runCmd == nil || len(relPaths) == 0 {
		return
	}
	biomeBin, ok := localBiomeBinary(repoRoot)
	if !ok {
		return
	}
	args := make([]string, 0, 3+len(relPaths))
	args = append(args, "format", "--write", "--")
	args = append(args, relPaths...)
	_, _ = runCmd(ctx, repoRoot, nil, biomeBin, args...)
}

func formatWithLocalBiomeStdin(ctx context.Context, runCmd CommandRunner, repoRoot string, relPath string, content string) string {
	if runCmd == nil {
		return content
	}
	biomeBin, ok := localBiomeBinary(repoRoot)
	if !ok {
		return content
	}
	out, err := runCmd(ctx, repoRoot, strings.NewReader(content), biomeBin, "format", "--stdin-file-path", relPath)
	if err != nil || len(out) == 0 {
		return content
	}
	return string(out)
}

func prepareGitBranchForGraduation(
	ctx context.Context,
	runCmd CommandRunner,
	repoRoot string,
	baseBranch string,
	branchName string,
) error {
	statusOut, err := runCmd(ctx, repoRoot, nil, "git", "status", "--porcelain")
	if err != nil {
		return fmt.Errorf("check git working tree cleanliness: %w (%s)", err, strings.TrimSpace(string(statusOut)))
	}
	if strings.TrimSpace(string(statusOut)) != "" {
		return errors.New("working tree is not clean; commit or stash changes before using --open-pr")
	}

	curBranchOut, err := runCmd(ctx, repoRoot, nil, "git", "rev-parse", "--abbrev-ref", "HEAD")
	if err != nil {
		return fmt.Errorf("detect current git branch: %w (%s)", err, strings.TrimSpace(string(curBranchOut)))
	}
	currentBranch := strings.TrimSpace(string(curBranchOut))

	var checkoutArgs []string
	if currentBranch == baseBranch {
		checkoutArgs = []string{"checkout", "-b", branchName}
	} else {
		checkoutArgs = []string{"checkout", "-b", branchName, baseBranch}
	}
	if out, err := runCmd(ctx, repoRoot, nil, "git", checkoutArgs...); err != nil {
		return fmt.Errorf("create branch %q from %q: %w (%s)", branchName, baseBranch, err, strings.TrimSpace(string(out)))
	}
	return nil
}

func verifyAndOpenGraduationPR(
	ctx context.Context,
	runCmd CommandRunner,
	repoRoot string,
	domain string,
	cand api.ToolCandidate,
	baseBranch string,
	branchName string,
	files []ToolGraduateFile,
	testStats TestGenStats,
	includeSamples bool,
	runGeneratedTests bool,
) (string, error) {
	if runGeneratedTests {
		if out, err := runCmd(ctx, repoRoot, nil, "npm", "run", "check"); err != nil {
			return "", fmt.Errorf("`npm run check` failed on generated tool %q (PR was NOT created): %w\n%s", cand.Name, err, strings.TrimSpace(string(out)))
		}
	} else {
		// Default safe gate: 100% static, zero-JS-execution verification only.
		// Both unit and workers Vitest suites statically import `src/tools/registry.ts` -> `./<toolName>`,
		// so running Vitest locally would execute top-level module code of the unreviewed tool before
		// AST audit tests run. Defer ALL Vitest execution to human review + CI unless --run-generated-tests is set.
		safeSteps := []struct {
			label string
			name  string
			args  []string
		}{
			{label: "npx biome check .", name: "npx", args: []string{"biome", "check", "."}},
			{label: "npx tsc --noEmit", name: "npx", args: []string{"tsc", "--noEmit"}},
			{label: "npx tsc -p tests/tsconfig.json --noEmit", name: "npx", args: []string{"tsc", "-p", "tests/tsconfig.json", "--noEmit"}},
		}
		for _, step := range safeSteps {
			if out, err := runCmd(ctx, repoRoot, nil, step.name, step.args...); err != nil {
				return "", fmt.Errorf("`%s` failed on generated tool %q (PR was NOT created): %w\n%s", step.label, cand.Name, err, strings.TrimSpace(string(out)))
			}
		}
	}

	addArgs := make([]string, 0, 2+len(files))
	addArgs = append(addArgs, "add", "--")
	for _, f := range files {
		addArgs = append(addArgs, f.Path)
	}
	if out, err := runCmd(ctx, repoRoot, nil, "git", addArgs...); err != nil {
		return "", fmt.Errorf("git add generated files: %w (%s)", err, strings.TrimSpace(string(out)))
	}

	commitMsg := fmt.Sprintf("feat/tools: %s を静的ネイティブツールへ昇格\n\nCo-Authored by Gemini 4 Neon", cand.Name)
	if out, err := runCmd(ctx, repoRoot, nil, "git", "commit", "-m", commitMsg); err != nil {
		return "", fmt.Errorf("git commit generated tool: %w (%s)", err, strings.TrimSpace(string(out)))
	}

	if out, err := runCmd(ctx, repoRoot, nil, "git", "push", "-u", "origin", branchName); err != nil {
		return "", fmt.Errorf("git push branch %q: %w (%s)", branchName, err, strings.TrimSpace(string(out)))
	}

	prTitle := fmt.Sprintf("feat/tools: %s を静的ネイティブツールへ昇格", cand.Name)
	prBody := buildGraduationPRBody(domain, cand, files, testStats, includeSamples, runGeneratedTests)
	out, err := runCmd(
		ctx,
		repoRoot,
		strings.NewReader(prBody),
		"gh",
		"pr",
		"create",
		"--base",
		baseBranch,
		"--head",
		branchName,
		"--title",
		prTitle,
		"--body-file",
		"-",
	)
	if err != nil {
		return "", fmt.Errorf("gh pr create: %w (%s)", err, strings.TrimSpace(string(out)))
	}
	return extractPRURL(string(out)), nil
}

// extractPRURL extracts the last valid http(s) PR URL line from `gh pr create` combined output
// so stderr warnings or notices never pollute the returned PR URL.
func extractPRURL(output string) string {
	lines := strings.Split(strings.ReplaceAll(output, "\r\n", "\n"), "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(lines[i])
		if line == "" {
			continue
		}
		if api.ValidatePRURL(line) == nil {
			return line
		}
		// Handle lines like "Created PR: https://github.com/org/repo/pull/123"
		fields := strings.Fields(line)
		for j := len(fields) - 1; j >= 0; j-- {
			if api.ValidatePRURL(fields[j]) == nil {
				return fields[j]
			}
		}
	}
	return strings.TrimSpace(output)
}

func buildGraduationPRBody(
	domain string,
	cand api.ToolCandidate,
	files []ToolGraduateFile,
	testStats TestGenStats,
	includeSamples bool,
	runGeneratedTests bool,
) string {
	successRate := "0.0%"
	if cand.Stats.TotalCalls > 0 {
		successRate = fmt.Sprintf("%.1f%%", float64(cand.Stats.SuccessCalls)*100/float64(cand.Stats.TotalCalls))
	}

	var b strings.Builder
	b.WriteString("## 概要\n\n")
	fmt.Fprintf(&b, "ドメイン `%s` の Durable Object (`customTools`) で実績が確認されたカスタムツール `%s` を、静的ネイティブツールへ昇格します。\n\n", domain, cand.Name)
	b.WriteString("## DO 実績・昇格根拠\n\n")
	fmt.Fprintf(&b, "- **ツール名**: `%s`\n", cand.Name)
	fmt.Fprintf(&b, "- **説明**: %s\n", strings.Join(strings.Fields(cand.Description), " "))
	fmt.Fprintf(&b, "- **Code Hash (SHA-256)**: `%s`\n", cand.CodeHash)
	fmt.Fprintf(&b, "- **実行実績**: 成功 %d / 合計 %d (成功率 %s, 失敗 %d)\n", cand.Stats.SuccessCalls, cand.Stats.TotalCalls, successRate, cand.Stats.FailureCalls)
	fmt.Fprintf(&b, "- **平均実行時間**: %.1f ms\n", cand.Stats.AvgDurationMs)
	fmt.Fprintf(&b, "- **Reflect 帰属 (`helped`)**: %d runs\n", cand.Stats.HelpedRuns)
	if includeSamples {
		fmt.Fprintf(&b, "- **回帰テストサンプル**: %d 件採用 (%d 件スキップ, うち機密/PII除外 %d 件)\n", testStats.IncludedSamples, testStats.SkippedSamples, testStats.RedactedSamples)
	} else {
		b.WriteString("- **回帰テストサンプル**: デフォルト非埋め込み（PII/機密漏洩防止のため `--include-samples` 未指定。合成・契約スモークテストを生成）\n")
	}
	if runGeneratedTests {
		b.WriteString("- **ローカル検証**: `--run-generated-tests` 指定により `npm run check`（Vitest テスト含む）を実行済\n\n")
	} else {
		b.WriteString("- **ローカル検証**: 静的検査（Biome・TypeScript 型チェック）のみ実行済（未レビューの生成モジュールを実行しないため、Vitest を含む全テスト実行は人間レビューおよび CI へ委譲）\n\n")
	}

	b.WriteString("## 生成・更新ファイル\n\n")
	for _, f := range files {
		fmt.Fprintf(&b, "- `%s`\n", f.Path)
	}
	b.WriteString("\n## マージ・デプロイ後の同期手順\n\n")
	b.WriteString("※ 本 PR は自動マージ・自動デプロイを行いません。人間レビュー・CI 通過・マージ・`wrangler deploy` 後に以下を実行して DO 側を同期してください：\n\n")
	fmt.Fprintf(&b, "```bash\ncf-rsi-harness --domain %s tools mark-graduated %s --code-hash %s\n```\n\n", domain, cand.Name, cand.CodeHash)
	b.WriteString("Co-Authored by Gemini 4 Neon\n")
	return b.String()
}
