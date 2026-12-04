package cli

import (
	"fmt"

	"github.com/spf13/cobra"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
)

func newHarnessCmd(r *runner) *cobra.Command {
	var (
		limit          int
		includeHarness bool
		diffVersion    int
	)

	cmd := &cobra.Command{
		Use:   "harness",
		Short: "Inspect active harness, version history, and colored diffs",
		Args:  noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			cfg, err := r.resolveGlobalConfig(cmd)
			if err != nil {
				return err
			}
			if err := api.ValidateLimit(limit, api.MinHarnessLimit, api.MaxHarnessLimit, "limit"); err != nil {
				return usageError(err)
			}

			diffSelected := cmd.Flags().Changed("diff")
			if diffSelected && diffVersion < 1 {
				return usageError(fmt.Errorf("--diff version must be >= 1 (got %d)", diffVersion))
			}

			client, err := r.newClient(cfg)
			if err != nil {
				return err
			}
			resp, err := client.GetHarness(cmd.Context(), cfg.Domain, api.GetHarnessOptions{
				Limit:          limit,
				IncludeHarness: includeHarness,
			})
			if err != nil {
				return runtimeError(err)
			}

			if diffSelected {
				if _, ok := findHarnessDiffTarget(resp, diffVersion); !ok {
					return usageError(fmt.Errorf(
						"harness version v%d not found in domain %q (fetched %d of %d versions)",
						diffVersion,
						resp.Domain,
						len(resp.Versions),
						resp.TotalVersions,
					))
				}
			}

			if cfg.JSON {
				return WriteJSON(cmd.OutOrStdout(), resp)
			}
			return FormatHarness(cmd.OutOrStdout(), resp, diffVersion, diffSelected, includeHarness, r.theme())
		},
	}

	f := cmd.Flags()
	f.IntVar(&limit, "limit", api.DefaultHarnessLimit, "Maximum number of versions to fetch (1..100)")
	f.BoolVar(&includeHarness, "include-harness", false, "Include full harness tree for historical versions")
	f.IntVar(&diffVersion, "diff", 0, "Show colored diff for a specific harness version (validates version exists in --json mode)")
	return cmd
}

func newLibraryCmd(r *runner) *cobra.Command {
	var limit int

	cmd := &cobra.Command{
		Use:   "library",
		Short: "List accumulated reflection lessons for the target domain",
		Args:  noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			cfg, err := r.resolveGlobalConfig(cmd)
			if err != nil {
				return err
			}
			if err := api.ValidateLimit(limit, api.MinLibraryLimit, api.MaxLibraryLimit, "limit"); err != nil {
				return usageError(err)
			}

			client, err := r.newClient(cfg)
			if err != nil {
				return err
			}
			resp, err := client.ListLibrary(cmd.Context(), cfg.Domain, api.ListLibraryOptions{Limit: limit})
			if err != nil {
				return runtimeError(err)
			}

			if cfg.JSON {
				return WriteJSON(cmd.OutOrStdout(), resp)
			}
			return FormatLibrary(cmd.OutOrStdout(), resp, r.theme())
		},
	}

	cmd.Flags().IntVar(&limit, "limit", api.DefaultLibraryLimit, "Maximum number of library entries to return (1..200)")
	return cmd
}
