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
	Domain          string             `json:"domain"`
	ToolName        string             `json:"toolName"`
	CodeHash        string             `json:"codeHash"`
	DryRun          bool               `json:"dryRun"`
	IncludedSamples int                `json:"includedSamples"`
	SkippedSamples  int                `json:"skippedSamples"`
	Files           []ToolGraduateFile `json:"files"`
	BaseBranch      string             `json:"baseBranch,omitempty"`
	Branch          string             `json:"branch,omitempty"`
	PRURL           string             `json:"prUrl,omitempty"`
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
		repoRoot       string
		dryRun         bool
		openPR         bool
		baseBranch     string
		minSuccesses   int
		maxFailureRate float64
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
			testContent, includedSamples, skippedSamples, err := RenderStaticToolTestFile(cand)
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

			files := []ToolGraduateFile{
				{Path: toolRelPath, Content: toolContent},
				{Path: testRelPath, Content: testContent},
				{Path: registryRelPath, Content: updatedRegistry},
			}

			res := ToolGraduateResult{
				Domain:          cfg.Domain,
				ToolName:        toolName,
				CodeHash:        cand.CodeHash,
				DryRun:          dryRun,
				IncludedSamples: includedSamples,
				SkippedSamples:  skippedSamples,
				Files:           files,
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
					includedSamples,
					skippedSamples,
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
	f.BoolVar(&openPR, "open-pr", false, "Create branch, run `npm run check`, commit, push, and open a PR via `gh pr create` (never auto-merges)")
	f.StringVar(&baseBranch, "base", defaultGraduateBaseBranch, "Base branch for --open-pr")
	f.IntVar(&minSuccesses, "min-successes", api.DefaultMinSuccesses, "Minimum successful invocations threshold (1..100)")
	f.Float64Var(&maxFailureRate, "max-failure-rate", api.DefaultMaxFailureRate, "Maximum failure rate threshold (0.0..1.0)")
	return cmd
}

func newToolsMarkGraduatedCmd(r *runner) *cobra.Command {
	var (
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
			}

			if cmd.Flags().Changed("pr-url") {
				if err := api.ValidatePRURL(prURL); err != nil {
					return usageError(fmt.Errorf("--pr-url: %w", err))
				}
			}

			client, err := r.newClient(cfg)
			if err != nil {
				return err
			}

			resolvedHash := codeHash
			if !hashProvided {
				// Auto-resolve codeHash from active HarnessTree (works even AFTER deploy when
				// GET /tools/candidates excludes tools already registered in STATIC_CUSTOM_TOOLS).
				harnessResp, err := client.GetHarness(cmd.Context(), cfg.Domain, api.GetHarnessOptions{
					Limit:          1,
					IncludeHarness: false,
				})
				if err != nil {
					return runtimeError(fmt.Errorf("fetch active harness to resolve codeHash: %w", err))
				}
				tool, ok := harnessResp.Current.Harness.CustomTools[toolName]
				if !ok {
					return runtimeError(fmt.Errorf(
						"custom tool %q not found in active harness v%d for domain %q",
						toolName,
						harnessResp.Current.Version,
						cfg.Domain,
					))
				}
				resolvedHash = api.ComputeCodeHash(tool.Code)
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
	f.StringVar(&codeHash, "code-hash", "", "Expected SHA-256 hex digest of custom tool code (auto-computed from active harness if omitted)")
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
	includedSamples int,
	skippedSamples int,
) (string, error) {
	if out, err := runCmd(ctx, repoRoot, nil, "npm", "run", "check"); err != nil {
		return "", fmt.Errorf("`npm run check` failed on generated tool %q (PR was NOT created): %w\n%s", cand.Name, err, strings.TrimSpace(string(out)))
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
	prBody := buildGraduationPRBody(domain, cand, files, includedSamples, skippedSamples)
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
	includedSamples int,
	skippedSamples int,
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
	fmt.Fprintf(&b, "- **回帰テストサンプル**: %d 件採用 (%d 件スキップ)\n\n", includedSamples, skippedSamples)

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
