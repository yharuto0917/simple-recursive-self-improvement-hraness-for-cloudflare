package tui

import (
	"context"
	"time"

	tea "charm.land/bubbletea/v2"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
)

const (
	// DefaultPollInterval is the default polling cadence while active runs exist.
	DefaultPollInterval = 2 * time.Second

	// DefaultRequestTimeout is the fallback per-request API timeout.
	DefaultRequestTimeout = api.DefaultTimeout

	// DefaultToastDuration is how long transient footer toasts remain visible.
	DefaultToastDuration = 4 * time.Second
)

// Client defines the Workers API subset required by the TUI dashboard.
// *api.Client satisfies this interface directly.
type Client interface {
	ListRuns(ctx context.Context, domain string, opts api.ListRunsOptions) (api.RunListResponse, error)
	GetRun(ctx context.Context, domain string, runID string, opts api.GetRunOptions) (api.RunDetailResponse, error)
	GetHarness(ctx context.Context, domain string, opts api.GetHarnessOptions) (api.HarnessResponse, error)
	ListToolCandidates(ctx context.Context, domain string, opts api.ListToolCandidatesOptions) (api.ToolCandidatesResponse, error)
	ListLibrary(ctx context.Context, domain string, opts api.ListLibraryOptions) (api.LibraryResponse, error)
	GetConfig(ctx context.Context, domain string) (api.DomainConfigResponse, error)
	PatchConfig(ctx context.Context, domain string, req api.ConfigPatchRequest) (api.DomainConfigResponse, error)
}

var _ Client = (*api.Client)(nil)

// Options configures a TUI dashboard session.
type Options struct {
	Domain         string
	InitialRunID   string
	PollInterval   time.Duration
	RequestTimeout time.Duration
}

func normalizeOptions(opts Options) Options {
	if opts.Domain == "" {
		opts.Domain = "default"
	}
	if opts.PollInterval <= 0 {
		opts.PollInterval = DefaultPollInterval
	}
	if opts.RequestTimeout <= 0 {
		opts.RequestTimeout = DefaultRequestTimeout
	}
	return opts
}

// Tab identifies one of the 3 top-level dashboard tabs.
type Tab int

const (
	TabRuns Tab = iota
	TabHarness
	TabLibrary
)

// String returns the human-readable tab label.
func (t Tab) String() string {
	switch t {
	case TabRuns:
		return "Runs"
	case TabHarness:
		return "Harness"
	case TabLibrary:
		return "Library"
	default:
		return "Runs"
	}
}

// FocusPane tracks whether keyboard navigation targets the list or detail pane.
type FocusPane int

const (
	FocusList FocusPane = iota
	FocusDetail
)

// RunsSubTab identifies the 6 detail subtabs on the Runs tab.
type RunsSubTab int

const (
	RunsSubOverview RunsSubTab = iota
	RunsSubBase
	RunsSubINV
	RunsSubDOM
	RunsSubCompose
	RunsSubFinal
	runsSubCount
)

// String returns the display label of the Runs detail subtab.
func (s RunsSubTab) String() string {
	switch s {
	case RunsSubOverview:
		return "Overview"
	case RunsSubBase:
		return "Base"
	case RunsSubINV:
		return "INV"
	case RunsSubDOM:
		return "DOM"
	case RunsSubCompose:
		return "Compose"
	case RunsSubFinal:
		return "Final"
	default:
		return "Overview"
	}
}

// Next advances to the next Runs subtab (wrapping around).
func (s RunsSubTab) Next() RunsSubTab {
	return (s + 1) % runsSubCount
}

// Prev moves to the previous Runs subtab (wrapping around).
func (s RunsSubTab) Prev() RunsSubTab {
	return (s - 1 + runsSubCount) % runsSubCount
}

// AllRunsSubTabs returns the ordered slice of all Runs subtabs.
func AllRunsSubTabs() []RunsSubTab {
	return []RunsSubTab{
		RunsSubOverview,
		RunsSubBase,
		RunsSubINV,
		RunsSubDOM,
		RunsSubCompose,
		RunsSubFinal,
	}
}

// HarnessSubTab identifies the 5 detail subtabs on the Harness tab.
type HarnessSubTab int

const (
	HarnessSubDiff HarnessSubTab = iota
	HarnessSubSystem
	HarnessSubSkills
	HarnessSubHooks
	HarnessSubTools
	harnessSubCount
)

// String returns the display label of the Harness detail subtab.
func (s HarnessSubTab) String() string {
	switch s {
	case HarnessSubDiff:
		return "Diff"
	case HarnessSubSystem:
		return "System"
	case HarnessSubSkills:
		return "Skills"
	case HarnessSubHooks:
		return "Hooks"
	case HarnessSubTools:
		return "Tools"
	default:
		return "Diff"
	}
}

// Next advances to the next Harness subtab (wrapping around).
func (s HarnessSubTab) Next() HarnessSubTab {
	return (s + 1) % harnessSubCount
}

// Prev moves to the previous Harness subtab (wrapping around).
func (s HarnessSubTab) Prev() HarnessSubTab {
	return (s - 1 + harnessSubCount) % harnessSubCount
}

// AllHarnessSubTabs returns the ordered slice of all Harness subtabs.
func AllHarnessSubTabs() []HarnessSubTab {
	return []HarnessSubTab{
		HarnessSubDiff,
		HarnessSubSystem,
		HarnessSubSkills,
		HarnessSubHooks,
		HarnessSubTools,
	}
}

// Asynchronous tea.Msg payloads with reqSeq tracking to drop stale responses.

type runsLoadedMsg struct {
	seq      uint64
	resp     api.RunListResponse
	err      error
	loadedAt time.Time
}

type runDetailLoadedMsg struct {
	seq      uint64
	runID    string
	resp     api.RunDetailResponse
	err      error
	loadedAt time.Time
}

type harnessLoadedMsg struct {
	seq      uint64
	resp     api.HarnessResponse
	err      error
	loadedAt time.Time
}

type toolCandidatesLoadedMsg struct {
	seq      uint64
	resp     api.ToolCandidatesResponse
	err      error
	loadedAt time.Time
}

type libraryLoadedMsg struct {
	seq      uint64
	resp     api.LibraryResponse
	err      error
	loadedAt time.Time
}

type configLoadedMsg struct {
	seq      uint64
	resp     api.DomainConfigResponse
	err      error
	loadedAt time.Time
}

type configPatchedMsg struct {
	seq      uint64
	resp     api.DomainConfigResponse
	err      error
	loadedAt time.Time
}

type pollTickMsg struct {
	token uint64
	at    time.Time
}

type toastClearMsg struct {
	id uint64
}

func requestContext(base context.Context, timeout time.Duration) (context.Context, context.CancelFunc) {
	if base == nil {
		base = context.Background()
	}
	if timeout <= 0 {
		timeout = DefaultRequestTimeout
	}
	return context.WithTimeout(base, timeout)
}

func currentTime(nowFn func() time.Time) time.Time {
	if nowFn != nil {
		return nowFn()
	}
	return time.Now()
}

func fetchRunsCmd(
	base context.Context,
	timeout time.Duration,
	client Client,
	domain string,
	seq uint64,
	nowFn func() time.Time,
) tea.Cmd {
	return func() tea.Msg {
		ctx, cancel := requestContext(base, timeout)
		defer cancel()
		resp, err := client.ListRuns(ctx, domain, api.ListRunsOptions{Limit: api.DefaultRunsLimit})
		return runsLoadedMsg{seq: seq, resp: resp, err: err, loadedAt: currentTime(nowFn)}
	}
}

func fetchRunDetailCmd(
	base context.Context,
	timeout time.Duration,
	client Client,
	domain string,
	runID string,
	seq uint64,
	nowFn func() time.Time,
) tea.Cmd {
	return func() tea.Msg {
		ctx, cancel := requestContext(base, timeout)
		defer cancel()
		resp, err := client.GetRun(ctx, domain, runID, api.GetRunOptions{IncludeSteps: true})
		return runDetailLoadedMsg{seq: seq, runID: runID, resp: resp, err: err, loadedAt: currentTime(nowFn)}
	}
}

func fetchHarnessCmd(
	base context.Context,
	timeout time.Duration,
	client Client,
	domain string,
	seq uint64,
	nowFn func() time.Time,
) tea.Cmd {
	return func() tea.Msg {
		ctx, cancel := requestContext(base, timeout)
		defer cancel()
		resp, err := client.GetHarness(ctx, domain, api.GetHarnessOptions{
			Limit:          api.DefaultHarnessLimit,
			IncludeHarness: true,
		})
		return harnessLoadedMsg{seq: seq, resp: resp, err: err, loadedAt: currentTime(nowFn)}
	}
}

func fetchToolCandidatesCmd(
	base context.Context,
	timeout time.Duration,
	client Client,
	domain string,
	seq uint64,
	nowFn func() time.Time,
) tea.Cmd {
	return func() tea.Msg {
		ctx, cancel := requestContext(base, timeout)
		defer cancel()
		resp, err := client.ListToolCandidates(ctx, domain, api.ListToolCandidatesOptions{})
		return toolCandidatesLoadedMsg{seq: seq, resp: resp, err: err, loadedAt: currentTime(nowFn)}
	}
}

func fetchLibraryCmd(
	base context.Context,
	timeout time.Duration,
	client Client,
	domain string,
	seq uint64,
	nowFn func() time.Time,
) tea.Cmd {
	return func() tea.Msg {
		ctx, cancel := requestContext(base, timeout)
		defer cancel()
		resp, err := client.ListLibrary(ctx, domain, api.ListLibraryOptions{Limit: api.DefaultLibraryLimit})
		return libraryLoadedMsg{seq: seq, resp: resp, err: err, loadedAt: currentTime(nowFn)}
	}
}

func fetchConfigCmd(
	base context.Context,
	timeout time.Duration,
	client Client,
	domain string,
	seq uint64,
	nowFn func() time.Time,
) tea.Cmd {
	return func() tea.Msg {
		ctx, cancel := requestContext(base, timeout)
		defer cancel()
		resp, err := client.GetConfig(ctx, domain)
		return configLoadedMsg{seq: seq, resp: resp, err: err, loadedAt: currentTime(nowFn)}
	}
}

func patchConfigCmd(
	base context.Context,
	timeout time.Duration,
	client Client,
	domain string,
	req api.ConfigPatchRequest,
	seq uint64,
	nowFn func() time.Time,
) tea.Cmd {
	return func() tea.Msg {
		ctx, cancel := requestContext(base, timeout)
		defer cancel()
		resp, err := client.PatchConfig(ctx, domain, req)
		return configPatchedMsg{seq: seq, resp: resp, err: err, loadedAt: currentTime(nowFn)}
	}
}

func pollTickCmd(interval time.Duration, token uint64) tea.Cmd {
	if interval <= 0 {
		interval = DefaultPollInterval
	}
	return tea.Tick(interval, func(at time.Time) tea.Msg {
		return pollTickMsg{token: token, at: at}
	})
}

func clearToastCmd(id uint64, d time.Duration) tea.Cmd {
	if d <= 0 {
		d = DefaultToastDuration
	}
	return tea.Tick(d, func(time.Time) tea.Msg {
		return toastClearMsg{id: id}
	})
}
