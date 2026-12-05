package cli

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/render"
)

const (
	// DefaultAPIURL is the default local Wrangler dev Workers endpoint.
	DefaultAPIURL = "http://127.0.0.1:8787"
	// DefaultDomain is the default Harness2 domain name.
	DefaultDomain = "default"
	// DefaultTimeout is the default per-request HTTP timeout.
	DefaultTimeout = api.DefaultTimeout
	// DefaultPollInterval is the default polling interval for --wait and TUI.
	DefaultPollInterval = 2 * time.Second

	// EnvAPIURL configures the default API base URL when --api-url is not set.
	EnvAPIURL = "HARNESS_API_URL"
	// EnvDomain configures the default domain when --domain is not set.
	EnvDomain = "HARNESS_DOMAIN"
	// EnvTimeout configures the default HTTP timeout when --timeout is not set.
	EnvTimeout = "HARNESS_TIMEOUT"

	// ExitSuccess indicates command completion without error.
	ExitSuccess = 0
	// ExitRuntimeError indicates an API, network, runtime, or failed --wait error.
	ExitRuntimeError = 1
	// ExitUsageError indicates a CLI argument, flag, or input validation error.
	ExitUsageError = 2
)

// ExitError wraps an error with an explicit CLI process exit code.
type ExitError struct {
	Code int
	Err  error
}

func (e *ExitError) Error() string {
	if e == nil || e.Err == nil {
		return ""
	}
	return e.Err.Error()
}

func (e *ExitError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

func usageError(err error) error {
	if err == nil {
		return nil
	}
	var existing *ExitError
	if errors.As(err, &existing) {
		return err
	}
	return &ExitError{Code: ExitUsageError, Err: err}
}

func runtimeError(err error) error {
	if err == nil {
		return nil
	}
	var existing *ExitError
	if errors.As(err, &existing) {
		return err
	}
	return &ExitError{Code: ExitRuntimeError, Err: err}
}

// ExitCode maps a command execution error to its CLI exit code (0, 1, or 2).
func ExitCode(err error) int {
	if err == nil {
		return ExitSuccess
	}
	var exitErr *ExitError
	if errors.As(err, &exitErr) {
		if exitErr.Code > 0 {
			return exitErr.Code
		}
		return ExitRuntimeError
	}
	var apiErr *api.APIError
	if errors.As(err, &apiErr) {
		return ExitRuntimeError
	}
	if isCobraUsageError(err) {
		return ExitUsageError
	}
	return ExitRuntimeError
}

func isCobraUsageError(err error) bool {
	msg := err.Error()
	prefixes := []string{
		"unknown command ",
		"unknown flag: ",
		"unknown shorthand flag: ",
		"flag needs an argument: ",
		"required flag(s) ",
		"invalid argument ",
		"accepts ",
	}
	for _, prefix := range prefixes {
		if strings.HasPrefix(msg, prefix) {
			return true
		}
	}
	return false
}

// TUILaunchOptions carries runtime parameters from the CLI to the injected TUI launcher.
type TUILaunchOptions struct {
	Domain         string
	InitialRunID   string
	PollInterval   time.Duration
	RequestTimeout time.Duration
}

// TUILauncher starts the interactive TUI dashboard without importing internal/tui from internal/cli.
type TUILauncher func(ctx context.Context, client *api.Client, opts TUILaunchOptions) error

// CommandRunner executes an external process (without invoking a shell) in dir and returns combined output.
type CommandRunner func(ctx context.Context, dir string, stdin io.Reader, name string, args ...string) ([]byte, error)

// Dependencies holds injectable external hooks for deterministic CLI execution and testing.
type Dependencies struct {
	Stdin        io.Reader
	Stdout       io.Writer
	Stderr       io.Writer
	HTTPClient   *http.Client
	Getenv       func(string) string
	Now          func() time.Time
	Sleep        func(context.Context, time.Duration) error
	IsTerminal   func() bool
	LaunchTUI    TUILauncher
	RunCommand   CommandRunner
	Theme        *render.Theme
	PollInterval time.Duration
}

func (d Dependencies) withDefaults() Dependencies {
	out := d
	if out.Stdin == nil {
		out.Stdin = os.Stdin
	}
	if out.Stdout == nil {
		out.Stdout = os.Stdout
	}
	if out.Stderr == nil {
		out.Stderr = os.Stderr
	}
	if out.Getenv == nil {
		out.Getenv = os.Getenv
	}
	if out.Now == nil {
		out.Now = time.Now
	}
	if out.Sleep == nil {
		out.Sleep = defaultSleep
	}
	if out.IsTerminal == nil {
		stdin := out.Stdin
		stdout := out.Stdout
		out.IsTerminal = func() bool {
			inFile, okIn := stdin.(*os.File)
			outFile, okOut := stdout.(*os.File)
			return okIn && okOut && isCharDevice(inFile) && isCharDevice(outFile)
		}
	}
	if out.PollInterval <= 0 {
		out.PollInterval = DefaultPollInterval
	}
	if out.RunCommand == nil {
		out.RunCommand = defaultCommandRunner
	}
	return out
}

func defaultCommandRunner(ctx context.Context, dir string, stdin io.Reader, name string, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, name, args...)
	if dir != "" {
		cmd.Dir = dir
	}
	if stdin != nil {
		cmd.Stdin = stdin
	}
	return cmd.CombinedOutput()
}

func defaultSleep(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

var nonTTYCharDevices = []string{
	os.DevNull,
	"/dev/zero",
	"/dev/full",
	"/dev/random",
	"/dev/urandom",
}

func isCharDevice(f *os.File) bool {
	if f == nil {
		return false
	}
	info, err := f.Stat()
	if err != nil {
		return false
	}
	if (info.Mode() & os.ModeCharDevice) == 0 {
		return false
	}
	for _, devPath := range nonTTYCharDevices {
		if devInfo, statErr := os.Stat(devPath); statErr == nil && os.SameFile(info, devInfo) {
			return false
		}
	}
	return true
}

// GlobalConfig contains resolved and validated persistent flag settings.
type GlobalConfig struct {
	APIURL  string
	Domain  string
	JSON    bool
	Timeout time.Duration
}

type globalFlagValues struct {
	apiURL  string
	domain  string
	jsonOut bool
	timeout time.Duration
}

type runner struct {
	deps  Dependencies
	flags *globalFlagValues
}

func (r *runner) theme() render.Theme {
	if r.deps.Theme != nil {
		return *r.deps.Theme
	}
	return render.DefaultTheme()
}

// ResolveGlobalConfig applies Flag > Env > Default precedence and validates all global options.
func (r *runner) resolveGlobalConfig(cmd *cobra.Command) (GlobalConfig, error) {
	rawURL := DefaultAPIURL
	if cmd.Flags().Changed("api-url") {
		rawURL = r.flags.apiURL
	} else if envVal := strings.TrimSpace(r.deps.Getenv(EnvAPIURL)); envVal != "" {
		rawURL = envVal
	}
	apiURL, err := api.ValidateAPIURL(rawURL)
	if err != nil {
		return GlobalConfig{}, usageError(err)
	}

	domain := DefaultDomain
	if cmd.Flags().Changed("domain") {
		domain = r.flags.domain
	} else if envVal := strings.TrimSpace(r.deps.Getenv(EnvDomain)); envVal != "" {
		domain = envVal
	}
	if err := api.ValidateDomain(domain); err != nil {
		return GlobalConfig{}, usageError(err)
	}

	timeout := DefaultTimeout
	if cmd.Flags().Changed("timeout") {
		timeout = r.flags.timeout
	} else if envVal := strings.TrimSpace(r.deps.Getenv(EnvTimeout)); envVal != "" {
		parsed, parseErr := time.ParseDuration(envVal)
		if parseErr != nil {
			return GlobalConfig{}, usageError(fmt.Errorf("invalid %s %q: %w", EnvTimeout, envVal, parseErr))
		}
		timeout = parsed
	}
	if timeout <= 0 {
		return GlobalConfig{}, usageError(fmt.Errorf("timeout must be a positive duration (got %s)", timeout))
	}

	return GlobalConfig{
		APIURL:  apiURL,
		Domain:  domain,
		JSON:    r.flags.jsonOut,
		Timeout: timeout,
	}, nil
}

func (r *runner) newClient(cfg GlobalConfig) (*api.Client, error) {
	opts := []api.ClientOption{api.WithTimeout(cfg.Timeout)}
	if r.deps.HTTPClient != nil {
		opts = append(opts, api.WithHTTPClient(r.deps.HTTPClient))
	}
	client, err := api.NewClient(cfg.APIURL, opts...)
	if err != nil {
		return nil, usageError(err)
	}
	return client, nil
}

func noArgs(cmd *cobra.Command, args []string) error {
	if err := cobra.NoArgs(cmd, args); err != nil {
		return usageError(err)
	}
	return nil
}

func exactArgs(n int) cobra.PositionalArgs {
	return func(cmd *cobra.Command, args []string) error {
		if err := cobra.ExactArgs(n)(cmd, args); err != nil {
			return usageError(err)
		}
		return nil
	}
}

// NewRootCmd constructs the cf-rsi-harness Cobra command tree with all 7 subcommands.
func NewRootCmd(deps Dependencies) *cobra.Command {
	resolved := deps.withDefaults()
	flags := &globalFlagValues{
		apiURL:  DefaultAPIURL,
		domain:  DefaultDomain,
		timeout: DefaultTimeout,
	}
	r := &runner{
		deps:  resolved,
		flags: flags,
	}

	rootCmd := &cobra.Command{
		Use:           "cf-rsi-harness",
		Short:         "CLI and TUI controller for the Harness2 Workers HTTP API",
		SilenceUsage:  true,
		SilenceErrors: true,
		RunE: func(cmd *cobra.Command, args []string) error {
			if len(args) > 0 {
				return usageError(fmt.Errorf("unknown command %q for %q", args[0], cmd.CommandPath()))
			}
			return cmd.Help()
		},
	}

	rootCmd.SetIn(resolved.Stdin)
	rootCmd.SetOut(resolved.Stdout)
	rootCmd.SetErr(resolved.Stderr)
	rootCmd.SetFlagErrorFunc(func(_ *cobra.Command, err error) error {
		return usageError(err)
	})

	pf := rootCmd.PersistentFlags()
	pf.StringVarP(&flags.apiURL, "api-url", "u", DefaultAPIURL, "Harness2 Workers API base URL (env: HARNESS_API_URL)")
	pf.StringVarP(&flags.domain, "domain", "d", DefaultDomain, "Target Harness2 domain (env: HARNESS_DOMAIN)")
	pf.BoolVarP(&flags.jsonOut, "json", "j", false, "Output formatted JSON to stdout")
	pf.DurationVarP(&flags.timeout, "timeout", "t", DefaultTimeout, "Per-request HTTP timeout (env: HARNESS_TIMEOUT)")

	rootCmd.AddCommand(
		newRunCmd(r),
		newRunsCmd(r),
		newHarnessCmd(r),
		newLibraryCmd(r),
		newConfigCmd(r),
		newToolsCmd(r),
		newTUICmd(r),
	)

	return rootCmd
}

func newTUICmd(r *runner) *cobra.Command {
	var (
		runID        string
		pollInterval time.Duration
	)

	cmd := &cobra.Command{
		Use:   "tui",
		Short: "Launch the interactive terminal dashboard",
		Args:  noArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			cfg, err := r.resolveGlobalConfig(cmd)
			if err != nil {
				return err
			}
			if cfg.JSON {
				return usageError(errors.New("--json cannot be used with tui"))
			}
			if cmd.Flags().Changed("run-id") || runID != "" {
				if err := api.ValidateRunID(runID); err != nil {
					return usageError(err)
				}
			}
			if pollInterval <= 0 {
				return usageError(fmt.Errorf("--poll-interval must be positive (got %s)", pollInterval))
			}
			if !r.deps.IsTerminal() {
				return runtimeError(errors.New("interactive TUI requires a TTY terminal; use non-interactive subcommands or --json instead"))
			}
			if r.deps.LaunchTUI == nil {
				return runtimeError(errors.New("interactive TUI launcher is not configured"))
			}

			client, err := r.newClient(cfg)
			if err != nil {
				return err
			}
			if err := r.deps.LaunchTUI(cmd.Context(), client, TUILaunchOptions{
				Domain:         cfg.Domain,
				InitialRunID:   runID,
				PollInterval:   pollInterval,
				RequestTimeout: cfg.Timeout,
			}); err != nil {
				return runtimeError(err)
			}
			return nil
		},
	}

	cmd.Flags().StringVar(&runID, "run-id", "", "Pre-select a specific runId on startup")
	cmd.Flags().DurationVar(&pollInterval, "poll-interval", r.deps.PollInterval, "Polling interval while active runs exist")
	return cmd
}

// Execute runs the CLI with args and dependencies, printing any error once to stderr,
// and returns the process exit code (0, 1, or 2).
func Execute(ctx context.Context, args []string, deps Dependencies) int {
	resolved := deps.withDefaults()
	cmd := NewRootCmd(resolved)
	cmd.SetArgs(args)

	err := cmd.ExecuteContext(ctx)
	if err == nil {
		return ExitSuccess
	}
	code := ExitCode(err)
	fmt.Fprintf(cmd.ErrOrStderr(), "Error: %s\n", err.Error())
	return code
}
