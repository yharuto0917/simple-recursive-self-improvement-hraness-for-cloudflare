package cli

import (
	"errors"
	"fmt"
	"net/http"
	"time"

	"github.com/spf13/cobra"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
)

const (
	maxWaitConsecutiveTransientErrors = 5
	maxWaitRetryBackoff               = 30 * time.Second
)

func newRunCmd(r *runner) *cobra.Command {
	var (
		taskID        string
		promptFlag    string
		promptFile    string
		fileSpecs     []string
		filesDir      string
		solverModel   string
		improverModel string
		maxToolTurns  int
		watch         bool
		wait          bool
		pollInterval  time.Duration
	)

	cmd := &cobra.Command{
		Use:   "run",
		Short: "Enqueue a task run for the target domain",
		Args:  noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			cfg, err := r.resolveGlobalConfig(cmd)
			if err != nil {
				return err
			}

			if watch && wait {
				return usageError(errors.New("cannot specify both --watch and --wait"))
			}
			if watch && cfg.JSON {
				return usageError(errors.New("cannot specify both --watch and --json"))
			}

			effectivePollInterval := r.deps.PollInterval
			if cmd.Flags().Changed("poll-interval") {
				if pollInterval <= 0 {
					return usageError(fmt.Errorf("--poll-interval must be positive (got %s)", pollInterval))
				}
				effectivePollInterval = pollInterval
			}

			resolvedTaskID := taskID
			if cmd.Flags().Changed("task-id") {
				if err := api.ValidateTaskID(resolvedTaskID); err != nil {
					return usageError(err)
				}
			} else {
				resolvedTaskID = GenerateTaskID(r.deps.Now())
			}

			prompt, err := LoadPrompt(
				promptFlag,
				cmd.Flags().Changed("prompt"),
				promptFile,
				cmd.Flags().Changed("prompt-file"),
				cmd.InOrStdin(),
			)
			if err != nil {
				return err
			}

			if cmd.Flags().Changed("files-dir") && filesDir == "" {
				return usageError(errors.New("--files-dir must not be empty"))
			}

			files, err := CollectInputFiles(fileSpecs, filesDir)
			if err != nil {
				return err
			}

			taskCfg, err := buildTaskConfigOverride(
				cmd,
				solverModel,
				improverModel,
				maxToolTurns,
			)
			if err != nil {
				return err
			}

			req := api.EnqueueTaskRequest{
				TaskID: resolvedTaskID,
				Prompt: prompt,
				Files:  files,
				Config: taskCfg,
			}
			if err := api.ValidateEnqueueTaskRequest(req); err != nil {
				return usageError(err)
			}

			if watch {
				if !r.deps.IsTerminal() {
					return runtimeError(errors.New("--watch requires an interactive TTY terminal; use --wait or omit --watch"))
				}
				if r.deps.LaunchTUI == nil {
					return runtimeError(errors.New("interactive TUI launcher is not configured"))
				}
			}

			client, err := r.newClient(cfg)
			if err != nil {
				return err
			}

			resp, err := client.EnqueueTask(cmd.Context(), cfg.Domain, req)
			if err != nil {
				return runtimeError(err)
			}

			if watch {
				fmt.Fprintf(
					cmd.ErrOrStderr(),
					"Enqueued %s (task=%s, domain=%s); opening TUI...\n",
					resp.RunID,
					resp.TaskID,
					resp.Domain,
				)
				if err := r.deps.LaunchTUI(cmd.Context(), client, TUILaunchOptions{
					Domain:         cfg.Domain,
					InitialRunID:   resp.RunID,
					PollInterval:   effectivePollInterval,
					RequestTimeout: cfg.Timeout,
				}); err != nil {
					return runtimeError(err)
				}
				return nil
			}

			if wait {
				return waitForRunCompletion(cmd, r, client, cfg, resp, effectivePollInterval)
			}

			if cfg.JSON {
				return WriteJSON(cmd.OutOrStdout(), resp)
			}
			return FormatEnqueueResponse(cmd.OutOrStdout(), resp, r.theme())
		},
	}

	f := cmd.Flags()
	f.StringVar(&taskID, "task-id", "", "Task identifier (default: task-YYYYMMDD-HHMMSS)")
	f.StringVar(&promptFlag, "prompt", "", "Task prompt text (mutually exclusive with --prompt-file)")
	f.StringVar(&promptFile, "prompt-file", "", "Path to prompt file, or '-' to read from stdin")
	f.StringArrayVar(&fileSpecs, "file", nil, "Attach input file as <virtual-name>=<local-path> (repeatable)")
	f.StringVar(&filesDir, "files-dir", "", "Recursively attach input files from directory (skips hidden files and symlinks)")
	f.StringVar(&solverModel, "solver-model", "", "Override solver model for this run only")
	f.StringVar(&improverModel, "improver-model", "", "Override improver model for this run only")
	f.IntVar(&maxToolTurns, "max-tool-turns", 0, "Override max tool turns (1..30) for this run only")
	f.BoolVarP(&watch, "watch", "w", false, "Open the interactive TUI watching the enqueued run")
	f.BoolVar(&wait, "wait", false, "Poll until run completion (exit 0 on completed, 1 on failed)")
	f.DurationVar(&pollInterval, "poll-interval", r.deps.PollInterval, "Polling interval for --wait and --watch")

	return cmd
}

func buildTaskConfigOverride(
	cmd *cobra.Command,
	solverModel string,
	improverModel string,
	maxToolTurns int,
) (*api.TaskConfigOverride, error) {
	var override api.TaskConfigOverride
	hasAny := false

	if cmd.Flags().Changed("solver-model") {
		if err := api.ValidateModelName(solverModel); err != nil {
			return nil, usageError(fmt.Errorf("--solver-model: %w", err))
		}
		v := solverModel
		override.SolverModel = &v
		hasAny = true
	}

	if cmd.Flags().Changed("improver-model") {
		if err := api.ValidateModelName(improverModel); err != nil {
			return nil, usageError(fmt.Errorf("--improver-model: %w", err))
		}
		v := improverModel
		override.ImproverModel = &v
		hasAny = true
	}

	if cmd.Flags().Changed("max-tool-turns") {
		if err := api.ValidateMaxToolTurns(maxToolTurns); err != nil {
			return nil, usageError(fmt.Errorf("--max-tool-turns: %w", err))
		}
		v := maxToolTurns
		override.MaxToolTurns = &v
		hasAny = true
	}

	if !hasAny {
		return nil, nil
	}
	return &override, nil
}

func isPermanentWaitPollError(err error) bool {
	var apiErr *api.APIError
	if errors.As(err, &apiErr) {
		return apiErr.StatusCode >= 400 && apiErr.StatusCode < 500 && apiErr.StatusCode != http.StatusTooManyRequests
	}
	return false
}

func computeWaitRetryBackoff(base time.Duration, consecutiveErrors int) time.Duration {
	if base <= 0 {
		base = DefaultPollInterval
	}
	capDuration := maxWaitRetryBackoff
	if base > capDuration {
		capDuration = base
	}
	backoff := base
	for i := 1; i < consecutiveErrors; i++ {
		if backoff >= capDuration/2 {
			return capDuration
		}
		backoff *= 2
	}
	if backoff > capDuration {
		return capDuration
	}
	return backoff
}

func waitForRunCompletion(
	cmd *cobra.Command,
	r *runner,
	client *api.Client,
	cfg GlobalConfig,
	enqueued api.EnqueueTaskResponse,
	pollInterval time.Duration,
) error {
	if !cfg.JSON {
		fmt.Fprintf(
			cmd.ErrOrStderr(),
			"Enqueued %s (task=%s, status=%s, queue=%d); waiting for completion...\n",
			enqueued.RunID,
			enqueued.TaskID,
			enqueued.Status,
			enqueued.QueuePosition,
		)
	}

	lastStatus := ""
	lastStep := ""
	consecutiveErrors := 0

	for {
		detail, err := client.GetRun(cmd.Context(), cfg.Domain, enqueued.RunID, api.GetRunOptions{IncludeSteps: false})
		if err != nil {
			if cmd.Context().Err() != nil || isPermanentWaitPollError(err) {
				return runtimeError(err)
			}
			consecutiveErrors++
			if consecutiveErrors > maxWaitConsecutiveTransientErrors {
				return runtimeError(fmt.Errorf(
					"polling run %s failed after %d consecutive transient errors: %w",
					enqueued.RunID,
					consecutiveErrors,
					err,
				))
			}
			backoff := computeWaitRetryBackoff(pollInterval, consecutiveErrors)
			fmt.Fprintf(
				cmd.ErrOrStderr(),
				"Warning: transient error polling %s (retry %d/%d in %s): %v\n",
				enqueued.RunID,
				consecutiveErrors,
				maxWaitConsecutiveTransientErrors,
				backoff,
				err,
			)
			if sleepErr := r.deps.Sleep(cmd.Context(), backoff); sleepErr != nil {
				return runtimeError(sleepErr)
			}
			continue
		}
		consecutiveErrors = 0

		curStep := derefString(detail.CurrentStep, "-")
		if !cfg.JSON && (detail.Status != lastStatus || curStep != lastStep) {
			fmt.Fprintf(cmd.ErrOrStderr(), "  status=%s step=%s\n", detail.Status, curStep)
			lastStatus = detail.Status
			lastStep = curStep
		}

		switch detail.Status {
		case api.RunStatusCompleted:
			if cfg.JSON {
				return WriteJSON(cmd.OutOrStdout(), detail)
			}
			return FormatRunDetail(cmd.OutOrStdout(), detail, false, r.theme())

		case api.RunStatusFailed:
			if cfg.JSON {
				if writeErr := WriteJSON(cmd.OutOrStdout(), detail); writeErr != nil {
					return runtimeError(writeErr)
				}
			} else {
				if writeErr := FormatRunDetail(cmd.OutOrStdout(), detail, false, r.theme()); writeErr != nil {
					return runtimeError(writeErr)
				}
			}
			return runtimeError(fmt.Errorf("run %s failed: %s", detail.RunID, derefString(detail.Error, "unknown error")))
		}

		if err := r.deps.Sleep(cmd.Context(), pollInterval); err != nil {
			return runtimeError(err)
		}
	}
}
