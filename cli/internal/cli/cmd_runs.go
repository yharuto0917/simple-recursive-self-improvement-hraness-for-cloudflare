package cli

import (
	"github.com/spf13/cobra"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
)

func newRunsCmd(r *runner) *cobra.Command {
	var limit int

	cmd := &cobra.Command{
		Use:   "runs",
		Short: "List runs for the target domain",
		Args:  noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			cfg, err := r.resolveGlobalConfig(cmd)
			if err != nil {
				return err
			}
			if err := api.ValidateLimit(limit, api.MinRunsLimit, api.MaxRunsLimit, "limit"); err != nil {
				return usageError(err)
			}

			client, err := r.newClient(cfg)
			if err != nil {
				return err
			}
			resp, err := client.ListRuns(cmd.Context(), cfg.Domain, api.ListRunsOptions{Limit: limit})
			if err != nil {
				return runtimeError(err)
			}

			if cfg.JSON {
				return WriteJSON(cmd.OutOrStdout(), resp)
			}
			return FormatRunList(cmd.OutOrStdout(), resp, r.theme())
		},
	}

	cmd.Flags().IntVar(&limit, "limit", api.DefaultRunsLimit, "Maximum number of runs to return (1..100)")
	cmd.AddCommand(newRunsGetCmd(r))
	return cmd
}

func newRunsGetCmd(r *runner) *cobra.Command {
	var includeSteps bool

	cmd := &cobra.Command{
		Use:   "get <runId>",
		Short: "Show detailed status, metrics, and optional step payloads for a run",
		Args:  exactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			cfg, err := r.resolveGlobalConfig(cmd)
			if err != nil {
				return err
			}
			runID := args[0]
			if err := api.ValidateRunID(runID); err != nil {
				return usageError(err)
			}

			client, err := r.newClient(cfg)
			if err != nil {
				return err
			}
			resp, err := client.GetRun(cmd.Context(), cfg.Domain, runID, api.GetRunOptions{IncludeSteps: includeSteps})
			if err != nil {
				return runtimeError(err)
			}

			if cfg.JSON {
				return WriteJSON(cmd.OutOrStdout(), resp)
			}
			return FormatRunDetail(cmd.OutOrStdout(), resp, includeSteps, r.theme())
		},
	}

	cmd.Flags().BoolVar(&includeSteps, "steps", false, "Include and decode persisted workflow step payloads")
	return cmd
}
