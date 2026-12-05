package cli

import (
	"errors"
	"fmt"

	"github.com/spf13/cobra"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
)

func newConfigCmd(r *runner) *cobra.Command {
	cmd := &cobra.Command{
		Use:   "config",
		Short: "Inspect or update domain runtime model and turn overrides",
		RunE: func(cmd *cobra.Command, args []string) error {
			if len(args) > 0 {
				return usageError(fmt.Errorf("unknown command %q for %q", args[0], cmd.CommandPath()))
			}
			return cmd.Help()
		},
	}

	cmd.AddCommand(
		newConfigGetCmd(r),
		newConfigSetCmd(r),
		newConfigResetCmd(r),
	)
	return cmd
}

func newConfigGetCmd(r *runner) *cobra.Command {
	return &cobra.Command{
		Use:   "get",
		Short: "Show overrides, defaults, and effective runtime config for the domain",
		Args:  noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			cfg, err := r.resolveGlobalConfig(cmd)
			if err != nil {
				return err
			}

			client, err := r.newClient(cfg)
			if err != nil {
				return err
			}
			resp, err := client.GetConfig(cmd.Context(), cfg.Domain)
			if err != nil {
				return runtimeError(err)
			}

			if cfg.JSON {
				return WriteJSON(cmd.OutOrStdout(), resp)
			}
			return FormatDomainConfig(cmd.OutOrStdout(), resp, r.theme())
		},
	}
}

func newConfigSetCmd(r *runner) *cobra.Command {
	var (
		solverModel   string
		improverModel string
		maxToolTurns  int
	)

	cmd := &cobra.Command{
		Use:   "set",
		Short: "Set one or more domain-level config overrides",
		Args:  noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			cfg, err := r.resolveGlobalConfig(cmd)
			if err != nil {
				return err
			}

			var req api.ConfigPatchRequest
			if cmd.Flags().Changed("solver-model") {
				if err := api.ValidateModelName(solverModel); err != nil {
					return usageError(fmt.Errorf("--solver-model: %w", err))
				}
				req.SolverModel = api.Some(solverModel)
			}
			if cmd.Flags().Changed("improver-model") {
				if err := api.ValidateModelName(improverModel); err != nil {
					return usageError(fmt.Errorf("--improver-model: %w", err))
				}
				req.ImproverModel = api.Some(improverModel)
			}
			if cmd.Flags().Changed("max-tool-turns") {
				if err := api.ValidateMaxToolTurns(maxToolTurns); err != nil {
					return usageError(fmt.Errorf("--max-tool-turns: %w", err))
				}
				req.MaxToolTurns = api.Some(maxToolTurns)
			}

			if err := api.ValidateConfigPatchRequest(req); err != nil {
				return usageError(err)
			}

			client, err := r.newClient(cfg)
			if err != nil {
				return err
			}
			resp, err := client.PatchConfig(cmd.Context(), cfg.Domain, req)
			if err != nil {
				return runtimeError(err)
			}

			if cfg.JSON {
				return WriteJSON(cmd.OutOrStdout(), resp)
			}
			return FormatDomainConfig(cmd.OutOrStdout(), resp, r.theme())
		},
	}

	f := cmd.Flags()
	f.StringVar(&solverModel, "solver-model", "", "Set domain override for solver model")
	f.StringVar(&improverModel, "improver-model", "", "Set domain override for improver model")
	f.IntVar(&maxToolTurns, "max-tool-turns", 0, "Set domain override for max tool turns (1..30)")
	return cmd
}

func newConfigResetCmd(r *runner) *cobra.Command {
	var (
		resetSolver   bool
		resetImprover bool
		resetTurns    bool
	)

	cmd := &cobra.Command{
		Use:   "reset",
		Short: "Reset domain config overrides back to environment defaults",
		Args:  noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			cfg, err := r.resolveGlobalConfig(cmd)
			if err != nil {
				return err
			}

			anyChanged := cmd.Flags().Changed("solver-model") ||
				cmd.Flags().Changed("improver-model") ||
				cmd.Flags().Changed("max-tool-turns")

			var req api.ConfigPatchRequest
			if !anyChanged {
				req = api.ConfigPatchRequest{
					SolverModel:   api.Null[string](),
					ImproverModel: api.Null[string](),
					MaxToolTurns:  api.Null[int](),
				}
			} else {
				if resetSolver {
					req.SolverModel = api.Null[string]()
				}
				if resetImprover {
					req.ImproverModel = api.Null[string]()
				}
				if resetTurns {
					req.MaxToolTurns = api.Null[int]()
				}
				if !req.HasChanges() {
					return usageError(errors.New("no config fields selected to reset"))
				}
			}

			client, err := r.newClient(cfg)
			if err != nil {
				return err
			}
			resp, err := client.PatchConfig(cmd.Context(), cfg.Domain, req)
			if err != nil {
				return runtimeError(err)
			}

			if cfg.JSON {
				return WriteJSON(cmd.OutOrStdout(), resp)
			}
			return FormatDomainConfig(cmd.OutOrStdout(), resp, r.theme())
		},
	}

	f := cmd.Flags()
	f.BoolVar(&resetSolver, "solver-model", false, "Reset solver model override to default")
	f.BoolVar(&resetImprover, "improver-model", false, "Reset improver model override to default")
	f.BoolVar(&resetTurns, "max-tool-turns", false, "Reset max tool turns override to default")
	return cmd
}
