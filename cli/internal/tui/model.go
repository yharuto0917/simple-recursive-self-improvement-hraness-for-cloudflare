package tui

import (
	"context"
	"errors"
	"fmt"
	"time"

	"charm.land/bubbles/v2/spinner"
	tea "charm.land/bubbletea/v2"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/render"
)

const (
	errKeyPatch   = "patch"
	errKeyRuns    = "runs"
	errKeyDetail  = "detail"
	errKeyHarness = "harness"
	errKeyTools   = "tools"
	errKeyLibrary = "library"
	errKeyConfig  = "config"
)

var errKeyOrder = [...]string{
	errKeyPatch,
	errKeyRuns,
	errKeyDetail,
	errKeyHarness,
	errKeyTools,
	errKeyLibrary,
	errKeyConfig,
}

// Model is the root Bubble Tea v2 model coordinating tabs, polling, and modals.
type Model struct {
	client  Client
	opts    Options
	baseCtx context.Context
	cancel  context.CancelFunc
	now     func() time.Time
	theme   render.Theme

	width  int
	height int
	layout Layout

	activeTab Tab
	focus     FocusPane
	showHelp  bool

	runsTab     RunsTab
	harnessTab  HarnessTab
	libraryTab  LibraryTab
	configModal ConfigModal

	config    api.DomainConfigResponse
	hasConfig bool

	spinner       spinner.Model
	spinnerActive bool

	isLive              bool
	wasActive           bool
	pollScheduled       bool
	pollToken           uint64
	pendingInitialRunID string
	inFlightDetailRunID string
	lastUpdated         time.Time

	runsSeq        uint64
	runDetailSeq   uint64
	harnessSeq     uint64
	toolsSeq       uint64
	librarySeq     uint64
	configSeq      uint64
	configPatchSeq uint64

	errs          map[string]string
	toastMsg      string
	toastIsError  bool
	toastID       uint64
	toastDuration time.Duration
}

var _ tea.Model = Model{}

// NewModel constructs the interactive dashboard model with dependency-injected Client and Options.
func NewModel(client Client, opts Options) Model {
	norm := normalizeOptions(opts)
	theme := render.DefaultTheme()
	layout := ComputeLayout(DefaultWidth, DefaultHeight)

	// Leave spinner unstyled so layout/tab renderers apply a single style without nested ANSI resets.
	sp := spinner.New(spinner.WithSpinner(spinner.MiniDot))

	runsTab := NewRunsTab(theme)
	runsTab.SetSize(layout.ListInnerWidth, layout.ListInnerHeight, layout.DetailInnerWidth, layout.DetailInnerHeight)
	runsTab.SetSpinnerView(sp.View())

	harnessTab := NewHarnessTab(theme)
	harnessTab.SetSize(layout.ListInnerWidth, layout.ListInnerHeight, layout.DetailInnerWidth, layout.DetailInnerHeight)

	libraryTab := NewLibraryTab(theme)
	libraryTab.SetSize(layout.ListInnerWidth, layout.ListInnerHeight, layout.DetailInnerWidth, layout.DetailInnerHeight)

	configModal := NewConfigModal(theme)
	configModal.SetSize(layout.Width, layout.Height)

	m := Model{
		client:              client,
		opts:                norm,
		baseCtx:             context.Background(),
		now:                 time.Now,
		theme:               theme,
		width:               DefaultWidth,
		height:              DefaultHeight,
		layout:              layout,
		activeTab:           TabRuns,
		focus:               FocusList,
		runsTab:             runsTab,
		harnessTab:          harnessTab,
		libraryTab:          libraryTab,
		configModal:         configModal,
		spinner:             sp,
		pendingInitialRunID: norm.InitialRunID,
		errs:                make(map[string]string),
		toastDuration:       DefaultToastDuration,
		// Pre-allocate initial request sequence numbers here because Init has a value receiver.
		// toolsSeq starts at 0 because tool candidates are fetched lazily when viewing Harness -> Tools.
		runsSeq:    1,
		harnessSeq: 1,
		librarySeq: 1,
		configSeq:  1,
	}

	if norm.InitialRunID != "" {
		m.runDetailSeq = 1
		m.inFlightDetailRunID = norm.InitialRunID
		m.runsTab.SetLoadingDetail(norm.InitialRunID, true)
		m.runsTab.PinInitialRun(norm.InitialRunID)
	}
	return m
}

// Run validates options and launches the full-screen Bubble Tea v2 dashboard.
func Run(ctx context.Context, client Client, opts Options) error {
	return runProgram(ctx, client, opts)
}

func runProgram(ctx context.Context, client Client, opts Options, extraOpts ...tea.ProgramOption) error {
	if client == nil {
		return errors.New("tui client must not be nil")
	}
	norm := normalizeOptions(opts)
	if err := api.ValidateDomain(norm.Domain); err != nil {
		return err
	}
	if norm.InitialRunID != "" {
		if err := api.ValidateRunID(norm.InitialRunID); err != nil {
			return err
		}
	}
	if ctx == nil {
		ctx = context.Background()
	}

	// Keep Bubble Tea bound to parent ctx while apiCtx cancels only in-flight API requests on quit.
	apiCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	m := NewModel(client, norm)
	m.baseCtx = apiCtx
	m.cancel = cancel

	programOpts := make([]tea.ProgramOption, 0, 1+len(extraOpts))
	programOpts = append(programOpts, tea.WithContext(ctx))
	programOpts = append(programOpts, extraOpts...)

	p := tea.NewProgram(m, programOpts...)
	_, err := p.Run()
	return err
}

// Init kicks off initial asynchronous API fetches and requests terminal background color.
func (m Model) Init() tea.Cmd {
	if m.client == nil {
		return tea.RequestBackgroundColor
	}
	cmds := []tea.Cmd{
		tea.RequestBackgroundColor,
		fetchRunsCmd(m.baseCtx, m.opts.RequestTimeout, m.client, m.opts.Domain, m.runsSeq, m.now),
		fetchHarnessCmd(m.baseCtx, m.opts.RequestTimeout, m.client, m.opts.Domain, m.harnessSeq, m.now),
		fetchLibraryCmd(m.baseCtx, m.opts.RequestTimeout, m.client, m.opts.Domain, m.librarySeq, m.now),
		fetchConfigCmd(m.baseCtx, m.opts.RequestTimeout, m.client, m.opts.Domain, m.configSeq, m.now),
	}
	if m.opts.InitialRunID != "" && m.runDetailSeq > 0 {
		cmds = append(
			cmds,
			fetchRunDetailCmd(m.baseCtx, m.opts.RequestTimeout, m.client, m.opts.Domain, m.opts.InitialRunID, m.runDetailSeq, m.now),
		)
	}
	return tea.Batch(cmds...)
}

// Update handles Bubble Tea messages, keybindings, polling, reqSeq guards, and modal workflows.
func (m Model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = msg.Width
		m.height = msg.Height
		m.layout = ComputeLayout(msg.Width, msg.Height)
		m.syncTabSizes()
		return m, nil

	case tea.BackgroundColorMsg:
		m.applyTheme(render.NewTheme(msg.IsDark()))
		return m, nil

	case spinner.TickMsg:
		if !m.spinnerActive || !m.isLive {
			return m, nil
		}
		var cmd tea.Cmd
		m.spinner, cmd = m.spinner.Update(msg)
		m.runsTab.SetSpinnerView(m.spinner.View())
		return m, cmd

	case toastClearMsg:
		if msg.id == m.toastID {
			m.toastMsg = ""
			m.toastIsError = false
		}
		return m, nil

	case pollTickMsg:
		return m.handlePollTick(msg)

	case runsLoadedMsg:
		return m.handleRunsLoaded(msg)

	case runDetailLoadedMsg:
		return m.handleRunDetailLoaded(msg)

	case harnessLoadedMsg:
		return m.handleHarnessLoaded(msg)

	case toolCandidatesLoadedMsg:
		return m.handleToolCandidatesLoaded(msg)

	case libraryLoadedMsg:
		return m.handleLibraryLoaded(msg)

	case configLoadedMsg:
		return m.handleConfigLoaded(msg)

	case configPatchedMsg:
		return m.handleConfigPatched(msg)

	case tea.KeyPressMsg:
		return m.handleKeyPress(msg)
	}

	if m.configModal.IsOpen() {
		_, _, cmd := m.configModal.Update(msg)
		return m, cmd
	}
	return m, nil
}

// View renders the Bubble Tea v2 alternate-screen view purely without mutating state.
func (m Model) View() tea.View {
	var content string
	switch {
	case m.configModal.IsOpen():
		content = m.configModal.View(m.layout.Width, m.layout.Height)
	case m.showHelp:
		content = RenderHelpOverlay(m.layout.Width, m.layout.Height, m.theme)
	default:
		header := RenderHeader(m.headerData(), m.layout.Width, m.theme)
		listRaw, detailRaw := m.renderActiveTabPanes()
		listPane := RenderPane(listRaw, m.layout.ListWidth, m.layout.ListHeight, m.focus == FocusList, m.theme)
		detailPane := RenderPane(detailRaw, m.layout.DetailWidth, m.layout.DetailHeight, m.focus == FocusDetail, m.theme)
		body := RenderMainPanes(m.layout, listPane, detailPane)
		footer := RenderFooter(FooterData{
			ActiveTab:    m.activeTab,
			Focus:        m.focus,
			ErrorMessage: m.activeError(),
			ToastMessage: m.toastMsg,
			ToastIsError: m.toastIsError,
		}, m.layout.Width, m.theme)
		content = header + "\n" + body + "\n" + footer
	}

	v := tea.NewView(content)
	v.AltScreen = true
	return v
}

func (m *Model) setError(key, msg string) {
	next := make(map[string]string, len(m.errs)+1)
	for k, v := range m.errs {
		next[k] = v
	}
	next[key] = msg
	m.errs = next
}

func (m *Model) clearError(key string) {
	if _, exists := m.errs[key]; !exists {
		return
	}
	next := make(map[string]string, len(m.errs))
	for k, v := range m.errs {
		if k != key {
			next[k] = v
		}
	}
	m.errs = next
}

func (m *Model) clearAllErrors() {
	if len(m.errs) == 0 {
		return
	}
	m.errs = make(map[string]string)
}

func (m Model) activeError() string {
	for _, k := range errKeyOrder {
		if msg := m.errs[k]; msg != "" {
			return msg
		}
	}
	return ""
}

func (m *Model) applyTheme(theme render.Theme) {
	m.theme = theme
	m.runsTab.SetTheme(theme)
	m.harnessTab.SetTheme(theme)
	m.libraryTab.SetTheme(theme)
	m.configModal.SetTheme(theme)
}

func (m *Model) syncTabSizes() {
	m.runsTab.SetSize(m.layout.ListInnerWidth, m.layout.ListInnerHeight, m.layout.DetailInnerWidth, m.layout.DetailInnerHeight)
	m.harnessTab.SetSize(m.layout.ListInnerWidth, m.layout.ListInnerHeight, m.layout.DetailInnerWidth, m.layout.DetailInnerHeight)
	m.libraryTab.SetSize(m.layout.ListInnerWidth, m.layout.ListInnerHeight, m.layout.DetailInnerWidth, m.layout.DetailInnerHeight)
	m.configModal.SetSize(m.layout.Width, m.layout.Height)
}

func (m Model) headerData() HeaderData {
	eff := m.config.Effective
	hasCfg := m.hasConfig
	if !hasCfg {
		if r, ok := m.runsTab.SelectedRun(); ok && r.EffectiveConfig.SolverModel != "" {
			eff = r.EffectiveConfig
			hasCfg = true
		}
	}
	return HeaderData{
		Domain:          m.opts.Domain,
		ActiveVersion:   m.harnessTab.ActiveVersion(),
		EffectiveConfig: eff,
		HasConfig:       hasCfg,
		IsLive:          m.isLive,
		SpinnerView:     m.spinner.View(),
		PollInterval:    m.opts.PollInterval,
		LastUpdated:     m.lastUpdated,
		ActiveTab:       m.activeTab,
		LibraryCount:    m.libraryTab.Count(),
	}
}

func (m Model) renderActiveTabPanes() (string, string) {
	switch m.activeTab {
	case TabHarness:
		return m.harnessTab.RenderList(m.layout.ListInnerWidth, m.layout.ListInnerHeight),
			m.harnessTab.RenderDetail()
	case TabLibrary:
		return m.libraryTab.RenderList(m.layout.ListInnerWidth, m.layout.ListInnerHeight),
			m.libraryTab.RenderDetail()
	default:
		return m.runsTab.RenderList(m.layout.ListInnerWidth, m.layout.ListInnerHeight),
			m.runsTab.RenderDetail()
	}
}

func (m *Model) requestRunDetail(runID string) tea.Cmd {
	if m.inFlightDetailRunID != "" && m.inFlightDetailRunID != runID {
		m.runsTab.SetLoadingDetail(m.inFlightDetailRunID, false)
	}
	m.runDetailSeq++
	m.inFlightDetailRunID = runID
	m.runsTab.SetLoadingDetail(runID, true)
	return fetchRunDetailCmd(m.baseCtx, m.opts.RequestTimeout, m.client, m.opts.Domain, runID, m.runDetailSeq, m.now)
}

func (m Model) isViewingHarnessTools() bool {
	return m.activeTab == TabHarness && m.harnessTab.SubTab() == HarnessSubTools
}

func (m *Model) requestToolCandidates() tea.Cmd {
	if m.client == nil {
		return nil
	}
	m.toolsSeq++
	return fetchToolCandidatesCmd(m.baseCtx, m.opts.RequestTimeout, m.client, m.opts.Domain, m.toolsSeq, m.now)
}

func (m Model) quitCmd() tea.Cmd {
	if m.cancel != nil {
		m.cancel()
	}
	return tea.Quit
}

func (m Model) handlePollTick(msg pollTickMsg) (tea.Model, tea.Cmd) {
	if msg.token != m.pollToken || !m.isLive || m.client == nil {
		return m, nil
	}
	m.pollScheduled = false

	m.runsSeq++
	cmds := []tea.Cmd{
		fetchRunsCmd(m.baseCtx, m.opts.RequestTimeout, m.client, m.opts.Domain, m.runsSeq, m.now),
	}
	if selID := m.runsTab.SelectedRunID(); selID != "" && m.runsTab.IsSelectedActive() {
		cmds = append(cmds, m.requestRunDetail(selID))
	}
	return m, tea.Batch(cmds...)
}

func (m Model) handleRunsLoaded(msg runsLoadedMsg) (tea.Model, tea.Cmd) {
	if msg.seq != m.runsSeq {
		return m, nil
	}
	if msg.err != nil {
		m.setError(errKeyRuns, msg.err.Error())
		if m.isLive && !m.pollScheduled {
			m.pollScheduled = true
			m.pollToken++
			return m, pollTickCmd(m.opts.PollInterval, m.pollToken)
		}
		return m, nil
	}

	m.clearError(errKeyRuns)
	m.lastUpdated = msg.loadedAt

	prevActive := m.wasActive
	nowActive := hasActiveRuns(msg.resp.Runs)
	m.isLive = nowActive
	m.wasActive = nowActive

	// Always clear pendingInitialRunID after the first runsLoadedMsg completes (found or outside top-N).
	pending := m.pendingInitialRunID
	m.pendingInitialRunID = ""

	selID, selChanged := m.runsTab.SetRunsAndPrepareLoading(msg.resp.Runs, pending, m.inFlightDetailRunID)

	var cmds []tea.Cmd
	transitionedToTerminal := prevActive && !nowActive

	if selID != "" && m.client != nil {
		alreadyInFlight := m.inFlightDetailRunID == selID
		needDetail := transitionedToTerminal || (!alreadyInFlight && (selChanged || !m.runsTab.HasDetail(selID)))
		if needDetail {
			cmds = append(cmds, m.requestRunDetail(selID))
		}
	}

	if transitionedToTerminal {
		// Transitioned from active -> terminal: trigger 1x harness + library refresh, then stop polling (IDLE).
		m.pollScheduled = false
		m.pollToken++
		m.spinnerActive = false
		if m.client != nil {
			m.harnessSeq++
			m.librarySeq++
			cmds = append(
				cmds,
				fetchHarnessCmd(m.baseCtx, m.opts.RequestTimeout, m.client, m.opts.Domain, m.harnessSeq, m.now),
				fetchLibraryCmd(m.baseCtx, m.opts.RequestTimeout, m.client, m.opts.Domain, m.librarySeq, m.now),
			)
			if m.isViewingHarnessTools() {
				cmds = append(cmds, m.requestToolCandidates())
			} else {
				m.harnessTab.MarkToolCandidatesStale()
			}
		}
	} else if nowActive {
		if !m.pollScheduled {
			m.pollScheduled = true
			m.pollToken++
			cmds = append(cmds, pollTickCmd(m.opts.PollInterval, m.pollToken))
		}
		if !m.spinnerActive {
			m.spinnerActive = true
			cmds = append(cmds, m.spinner.Tick)
		}
	} else {
		m.pollScheduled = false
		m.spinnerActive = false
	}

	if len(cmds) == 0 {
		return m, nil
	}
	return m, tea.Batch(cmds...)
}

func (m Model) handleRunDetailLoaded(msg runDetailLoadedMsg) (tea.Model, tea.Cmd) {
	if msg.seq != m.runDetailSeq {
		// Stale response dropped: clear loading indicator if this run is no longer in flight.
		if msg.runID != m.inFlightDetailRunID {
			m.runsTab.SetLoadingDetail(msg.runID, false)
		}
		return m, nil
	}
	if m.inFlightDetailRunID == msg.runID {
		m.inFlightDetailRunID = ""
	}
	if msg.err != nil {
		m.runsTab.SetLoadingDetail(msg.runID, false)
		m.setError(errKeyDetail, msg.err.Error())
		if m.runsTab.pinnedRunID == msg.runID {
			m.runsTab.ClearPinnedRun()
		}
		return m, nil
	}
	m.clearError(errKeyDetail)
	m.lastUpdated = msg.loadedAt
	// SetDetail clears loadingDetail and rebuilds the viewport once.
	m.runsTab.SetDetail(msg.runID, msg.resp)
	return m, nil
}

func (m Model) handleHarnessLoaded(msg harnessLoadedMsg) (tea.Model, tea.Cmd) {
	if msg.seq != m.harnessSeq {
		return m, nil
	}
	if msg.err != nil {
		m.setError(errKeyHarness, msg.err.Error())
		return m, nil
	}
	m.clearError(errKeyHarness)
	m.lastUpdated = msg.loadedAt
	m.harnessTab.SetData(msg.resp)
	return m, nil
}

func (m Model) handleToolCandidatesLoaded(msg toolCandidatesLoadedMsg) (tea.Model, tea.Cmd) {
	if msg.seq != m.toolsSeq {
		return m, nil
	}
	if msg.err != nil {
		m.setError(errKeyTools, msg.err.Error())
		return m, nil
	}
	m.clearError(errKeyTools)
	m.lastUpdated = msg.loadedAt
	m.harnessTab.SetToolCandidates(msg.resp)
	return m, nil
}

func (m Model) handleLibraryLoaded(msg libraryLoadedMsg) (tea.Model, tea.Cmd) {
	if msg.seq != m.librarySeq {
		return m, nil
	}
	if msg.err != nil {
		m.setError(errKeyLibrary, msg.err.Error())
		return m, nil
	}
	m.clearError(errKeyLibrary)
	m.lastUpdated = msg.loadedAt
	m.libraryTab.SetEntries(msg.resp.Entries)
	return m, nil
}

func (m Model) handleConfigLoaded(msg configLoadedMsg) (tea.Model, tea.Cmd) {
	if msg.seq != m.configSeq {
		return m, nil
	}
	if msg.err != nil {
		m.setError(errKeyConfig, msg.err.Error())
		return m, nil
	}
	m.clearError(errKeyConfig)
	m.lastUpdated = msg.loadedAt
	m.config = msg.resp
	m.hasConfig = true
	return m, nil
}

func (m Model) handleConfigPatched(msg configPatchedMsg) (tea.Model, tea.Cmd) {
	if msg.seq != m.configPatchSeq {
		return m, nil
	}
	if msg.err != nil {
		m.setError(errKeyPatch, msg.err.Error())
		if m.configModal.IsOpen() {
			return m, m.configModal.SetError(msg.err.Error())
		}
		return m, nil
	}

	m.clearError(errKeyPatch)
	m.lastUpdated = msg.loadedAt
	m.config = msg.resp
	m.hasConfig = true
	m.configModal.Close()

	m.toastID++
	m.toastIsError = false
	m.toastMsg = fmt.Sprintf(
		"Config updated: S:%s I:%s T:%d",
		msg.resp.Effective.SolverModel,
		msg.resp.Effective.ImproverModel,
		msg.resp.Effective.MaxToolTurns,
	)
	return m, clearToastCmd(m.toastID, m.toastDuration)
}

func (m Model) handleKeyPress(msg tea.KeyPressMsg) (tea.Model, tea.Cmd) {
	keyStr := msg.String()
	if keyStr == "ctrl+c" {
		return m, m.quitCmd()
	}

	if m.configModal.IsOpen() {
		action, req, cmd := m.configModal.Update(msg)
		switch action {
		case ConfigModalSubmit:
			if m.client == nil {
				return m, m.configModal.SetError("API client is not configured")
			}
			m.configPatchSeq++
			return m, patchConfigCmd(m.baseCtx, m.opts.RequestTimeout, m.client, m.opts.Domain, req, m.configPatchSeq, m.now)
		case ConfigModalCancel:
			// Invalidate stale in-flight PatchConfig responses when user cancels.
			m.configPatchSeq++
			return m, nil
		default:
			return m, cmd
		}
	}

	if m.showHelp {
		switch keyStr {
		case "?", "esc":
			m.showHelp = false
		case "q":
			return m, m.quitCmd()
		}
		return m, nil
	}

	switch keyStr {
	case "q":
		return m, m.quitCmd()

	case "?":
		m.showHelp = true
		return m, nil

	case "1":
		m.activeTab = TabRuns
		m.focus = FocusList
		return m, nil

	case "2":
		m.activeTab = TabHarness
		m.focus = FocusList
		if m.isViewingHarnessTools() && !m.harnessTab.CandidatesLoaded() {
			return m, m.requestToolCandidates()
		}
		return m, nil

	case "3":
		m.activeTab = TabLibrary
		m.focus = FocusList
		return m, nil

	case "tab":
		if m.focus == FocusList {
			m.focus = FocusDetail
		} else {
			m.focus = FocusList
		}
		return m, nil

	case "m":
		// Invalidate stale in-flight patch responses when re-opening modal.
		m.configPatchSeq++
		m.clearError(errKeyPatch)
		return m, m.configModal.Open(m.config, m.hasConfig)

	case "r":
		return m.triggerManualRefresh()

	case "[", "h":
		return m, m.switchSubTab(-1)

	case "]", "l":
		return m, m.switchSubTab(1)

	case "j", "down":
		return m.handleVerticalNav(1)

	case "k", "up":
		return m.handleVerticalNav(-1)

	case "pgup":
		m.scrollActiveViewportPage(-1)
		return m, nil

	case "pgdown", "space":
		m.scrollActiveViewportPage(1)
		return m, nil

	case "ctrl+u":
		m.scrollActiveViewportHalfPage(-1)
		return m, nil

	case "ctrl+d":
		m.scrollActiveViewportHalfPage(1)
		return m, nil

	case "enter":
		return m.handleEnter()
	}

	return m, nil
}

func (m Model) triggerManualRefresh() (tea.Model, tea.Cmd) {
	if m.client == nil {
		return m, nil
	}
	m.clearAllErrors()
	m.runsSeq++
	m.harnessSeq++
	m.librarySeq++
	m.configSeq++

	cmds := []tea.Cmd{
		fetchRunsCmd(m.baseCtx, m.opts.RequestTimeout, m.client, m.opts.Domain, m.runsSeq, m.now),
		fetchHarnessCmd(m.baseCtx, m.opts.RequestTimeout, m.client, m.opts.Domain, m.harnessSeq, m.now),
		fetchLibraryCmd(m.baseCtx, m.opts.RequestTimeout, m.client, m.opts.Domain, m.librarySeq, m.now),
		fetchConfigCmd(m.baseCtx, m.opts.RequestTimeout, m.client, m.opts.Domain, m.configSeq, m.now),
	}
	if m.isViewingHarnessTools() {
		cmds = append(cmds, m.requestToolCandidates())
	} else {
		m.harnessTab.MarkToolCandidatesStale()
	}
	if selID := m.runsTab.SelectedRunID(); selID != "" {
		cmds = append(cmds, m.requestRunDetail(selID))
	}
	m.toastID++
	m.toastIsError = false
	m.toastMsg = "Refreshing..."
	refreshToastDur := minDuration(m.toastDuration, 2*time.Second)
	cmds = append(cmds, clearToastCmd(m.toastID, refreshToastDur))
	return m, tea.Batch(cmds...)
}

func minDuration(a, b time.Duration) time.Duration {
	if a <= 0 {
		return b
	}
	if a < b {
		return a
	}
	return b
}

func (m *Model) switchSubTab(delta int) tea.Cmd {
	switch m.activeTab {
	case TabRuns:
		if delta < 0 {
			m.runsTab.PrevSubTab()
		} else {
			m.runsTab.NextSubTab()
		}
	case TabHarness:
		if delta < 0 {
			m.harnessTab.PrevSubTab()
		} else {
			m.harnessTab.NextSubTab()
		}
		if m.isViewingHarnessTools() && !m.harnessTab.CandidatesLoaded() {
			return m.requestToolCandidates()
		}
	}
	return nil
}

func (m Model) handleVerticalNav(delta int) (tea.Model, tea.Cmd) {
	if m.focus == FocusDetail {
		switch m.activeTab {
		case TabRuns:
			m.runsTab.ScrollLines(delta)
		case TabHarness:
			m.harnessTab.ScrollLines(delta)
		case TabLibrary:
			m.libraryTab.ScrollLines(delta)
		}
		return m, nil
	}

	switch m.activeTab {
	case TabRuns:
		m.pendingInitialRunID = ""
		selID, changed := m.runsTab.MoveSelection(delta)
		if changed && selID != "" && m.client != nil {
			return m, m.requestRunDetail(selID)
		}
	case TabHarness:
		m.harnessTab.MoveSelection(delta)
	case TabLibrary:
		m.libraryTab.MoveSelection(delta)
	}
	return m, nil
}

func (m *Model) scrollActiveViewportPage(dir int) {
	switch m.activeTab {
	case TabRuns:
		if dir < 0 {
			m.runsTab.PageUp()
		} else {
			m.runsTab.PageDown()
		}
	case TabHarness:
		if dir < 0 {
			m.harnessTab.PageUp()
		} else {
			m.harnessTab.PageDown()
		}
	case TabLibrary:
		if dir < 0 {
			m.libraryTab.PageUp()
		} else {
			m.libraryTab.PageDown()
		}
	}
}

func (m *Model) scrollActiveViewportHalfPage(dir int) {
	switch m.activeTab {
	case TabRuns:
		if dir < 0 {
			m.runsTab.HalfPageUp()
		} else {
			m.runsTab.HalfPageDown()
		}
	case TabHarness:
		if dir < 0 {
			m.harnessTab.HalfPageUp()
		} else {
			m.harnessTab.HalfPageDown()
		}
	case TabLibrary:
		if dir < 0 {
			m.libraryTab.HalfPageUp()
		} else {
			m.libraryTab.HalfPageDown()
		}
	}
}

func (m Model) handleEnter() (tea.Model, tea.Cmd) {
	m.focus = FocusDetail
	if m.activeTab == TabRuns && m.client != nil {
		if selID := m.runsTab.SelectedRunID(); selID != "" {
			return m, m.requestRunDetail(selID)
		}
	}
	return m, nil
}

func hasActiveRuns(runs []api.RunSummary) bool {
	for _, r := range runs {
		if r.Status == api.RunStatusRunning || r.Status == api.RunStatusQueued {
			return true
		}
	}
	return false
}
