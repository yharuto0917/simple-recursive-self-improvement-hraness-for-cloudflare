package tui

import (
	"context"
	"errors"
	"io"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
)

var ansiEscapeRe = regexp.MustCompile(`\x1b\[[0-9;?]*[A-Za-z]`)

func stripANSI(s string) string {
	return ansiEscapeRe.ReplaceAllString(s, "")
}

type mockClient struct {
	mu sync.Mutex

	listRunsFn           func(ctx context.Context, domain string, opts api.ListRunsOptions) (api.RunListResponse, error)
	getRunFn             func(ctx context.Context, domain string, runID string, opts api.GetRunOptions) (api.RunDetailResponse, error)
	getHarnessFn         func(ctx context.Context, domain string, opts api.GetHarnessOptions) (api.HarnessResponse, error)
	listToolCandidatesFn func(ctx context.Context, domain string, opts api.ListToolCandidatesOptions) (api.ToolCandidatesResponse, error)
	listLibraryFn        func(ctx context.Context, domain string, opts api.ListLibraryOptions) (api.LibraryResponse, error)
	getConfigFn          func(ctx context.Context, domain string) (api.DomainConfigResponse, error)
	patchConfigFn        func(ctx context.Context, domain string, req api.ConfigPatchRequest) (api.DomainConfigResponse, error)

	listRunsCalls           int
	getRunCalls             int
	getRunIDs               []string
	getRunIncludeSteps      []bool
	getHarnessCalls         int
	getHarnessOpts          []api.GetHarnessOptions
	listToolCandidatesCalls int
	listLibraryCalls        int
	getConfigCalls          int
	patchConfigCalls        int
	patchReqs               []api.ConfigPatchRequest
}

func (c *mockClient) ListRuns(ctx context.Context, domain string, opts api.ListRunsOptions) (api.RunListResponse, error) {
	c.mu.Lock()
	c.listRunsCalls++
	fn := c.listRunsFn
	c.mu.Unlock()
	if fn != nil {
		return fn(ctx, domain, opts)
	}
	return api.RunListResponse{Domain: domain}, nil
}

func (c *mockClient) GetRun(ctx context.Context, domain string, runID string, opts api.GetRunOptions) (api.RunDetailResponse, error) {
	c.mu.Lock()
	c.getRunCalls++
	c.getRunIDs = append(c.getRunIDs, runID)
	c.getRunIncludeSteps = append(c.getRunIncludeSteps, opts.IncludeSteps)
	fn := c.getRunFn
	c.mu.Unlock()
	if fn != nil {
		return fn(ctx, domain, runID, opts)
	}
	return api.RunDetailResponse{Domain: domain, RunSummary: api.RunSummary{RunID: runID}}, nil
}

func (c *mockClient) GetHarness(ctx context.Context, domain string, opts api.GetHarnessOptions) (api.HarnessResponse, error) {
	c.mu.Lock()
	c.getHarnessCalls++
	c.getHarnessOpts = append(c.getHarnessOpts, opts)
	fn := c.getHarnessFn
	c.mu.Unlock()
	if fn != nil {
		return fn(ctx, domain, opts)
	}
	return api.HarnessResponse{Domain: domain}, nil
}

func (c *mockClient) ListToolCandidates(ctx context.Context, domain string, opts api.ListToolCandidatesOptions) (api.ToolCandidatesResponse, error) {
	c.mu.Lock()
	c.listToolCandidatesCalls++
	fn := c.listToolCandidatesFn
	c.mu.Unlock()
	if fn != nil {
		return fn(ctx, domain, opts)
	}
	return api.ToolCandidatesResponse{Domain: domain}, nil
}

func (c *mockClient) ListLibrary(ctx context.Context, domain string, opts api.ListLibraryOptions) (api.LibraryResponse, error) {
	c.mu.Lock()
	c.listLibraryCalls++
	fn := c.listLibraryFn
	c.mu.Unlock()
	if fn != nil {
		return fn(ctx, domain, opts)
	}
	return api.LibraryResponse{Domain: domain}, nil
}

func (c *mockClient) GetConfig(ctx context.Context, domain string) (api.DomainConfigResponse, error) {
	c.mu.Lock()
	c.getConfigCalls++
	fn := c.getConfigFn
	c.mu.Unlock()
	if fn != nil {
		return fn(ctx, domain)
	}
	return api.DomainConfigResponse{
		Domain: domain,
		Defaults: api.RunConfig{
			SolverModel:   "gemini-2.5-flash",
			ImproverModel: "gemini-2.5-pro",
			MaxToolTurns:  12,
		},
		Effective: api.RunConfig{
			SolverModel:   "gemini-2.5-flash",
			ImproverModel: "gemini-2.5-pro",
			MaxToolTurns:  12,
		},
	}, nil
}

func (c *mockClient) PatchConfig(ctx context.Context, domain string, req api.ConfigPatchRequest) (api.DomainConfigResponse, error) {
	c.mu.Lock()
	c.patchConfigCalls++
	c.patchReqs = append(c.patchReqs, req)
	fn := c.patchConfigFn
	c.mu.Unlock()
	if fn != nil {
		return fn(ctx, domain, req)
	}
	return api.DomainConfigResponse{Domain: domain}, nil
}

func strPtr(s string) *string { return &s }
func intPtr(v int) *int       { return &v }

func keyChar(r rune) tea.KeyPressMsg {
	return tea.KeyPressMsg{Code: r, Text: string(r)}
}

func keySpecial(code rune) tea.KeyPressMsg {
	return tea.KeyPressMsg{Code: code}
}

func keyCtrl(r rune) tea.KeyPressMsg {
	return tea.KeyPressMsg{Code: r, Mod: tea.ModCtrl}
}

func updateModel(t *testing.T, m Model, msg tea.Msg) (Model, tea.Cmd) {
	t.Helper()
	next, cmd := m.Update(msg)
	typed, ok := next.(Model)
	if !ok {
		t.Fatalf("expected Model from Update, got %T", next)
	}
	return typed, cmd
}

// collectCmdMsgs executes a tea.Cmd (expanding tea.BatchMsg) and returns produced tea.Msgs.
func collectCmdMsgs(cmd tea.Cmd) []tea.Msg {
	if cmd == nil {
		return nil
	}
	msg := cmd()
	if msg == nil {
		return nil
	}
	if batch, ok := msg.(tea.BatchMsg); ok {
		var out []tea.Msg
		for _, sub := range batch {
			out = append(out, collectCmdMsgs(sub)...)
		}
		return out
	}
	return []tea.Msg{msg}
}

func fixedClock() func() time.Time {
	ts := time.Date(2026, 4, 12, 14, 30, 0, 0, time.UTC)
	return func() time.Time { return ts }
}

func TestModelWindowSizeResponsiveLayout(t *testing.T) {
	client := &mockClient{}
	m := NewModel(client, Options{Domain: "demo", PollInterval: 2 * time.Second})
	m.now = fixedClock()

	// Seed basic data
	m, _ = updateModel(t, m, configLoadedMsg{
		seq: 1,
		resp: api.DomainConfigResponse{
			Domain: "demo",
			Effective: api.RunConfig{
				SolverModel:   "gemini-2.5-flash",
				ImproverModel: "gemini-2.5-pro",
				MaxToolTurns:  12,
			},
		},
		loadedAt: fixedClock()(),
	})
	m, _ = updateModel(t, m, harnessLoadedMsg{
		seq: 1,
		resp: api.HarnessResponse{
			Domain: "demo",
			Current: api.CurrentHarnessInfo{
				Version: 3,
			},
			Versions: []api.HarnessVersionSummary{
				{Version: 3, IsActive: true, CreatedAt: "2026-04-12T14:00:00Z"},
			},
		},
		loadedAt: fixedClock()(),
	})
	m, _ = updateModel(t, m, libraryLoadedMsg{
		seq: 1,
		resp: api.LibraryResponse{
			Domain: "demo",
			Count:  2,
			Entries: []api.LibraryEntry{
				{EntryID: "lib_1", SourceRunID: "run_1", HarnessVersionBefore: 1, HarnessVersionAfter: intPtr(2), Confidence: "high", Cue: "cue 1"},
				{EntryID: "lib_2", SourceRunID: "run_2", HarnessVersionBefore: 2, HarnessVersionAfter: intPtr(3), Confidence: "medium", Cue: "cue 2"},
			},
		},
		loadedAt: fixedClock()(),
	})

	// Wide layout: 120x40 (>=100 -> 34%/66% side-by-side)
	m, _ = updateModel(t, m, tea.WindowSizeMsg{Width: 120, Height: 40})
	if !m.layout.IsWide {
		t.Fatalf("expected wide layout at 120x40")
	}
	if m.layout.ListWidth+m.layout.DetailWidth != 120 {
		t.Fatalf("expected list+detail width == 120, got %d + %d", m.layout.ListWidth, m.layout.DetailWidth)
	}
	vWide := m.View()
	if !vWide.AltScreen {
		t.Fatalf("expected View().AltScreen == true")
	}
	for _, want := range []string{"Harness²", "domain:demo", "v3", "S:gemini-2.5-flash", "I:gemini-2.5-pro", "T:12", "[1] Runs", "[2] Harness", "[3] Library (2)", "IDLE"} {
		if !strings.Contains(vWide.Content, want) {
			t.Errorf("wide view missing %q:\n%s", want, vWide.Content)
		}
	}

	// Narrow layout: 80x30 (<100 -> top/bottom stacked)
	m, _ = updateModel(t, m, tea.WindowSizeMsg{Width: 80, Height: 30})
	if m.layout.IsWide {
		t.Fatalf("expected stacked (narrow) layout at 80x30")
	}
	if m.layout.ListWidth != 80 || m.layout.DetailWidth != 80 {
		t.Fatalf("expected full width panes in narrow layout, got list=%d detail=%d", m.layout.ListWidth, m.layout.DetailWidth)
	}
	if m.layout.ListHeight+m.layout.DetailHeight != m.layout.BodyHeight {
		t.Fatalf("expected stacked heights to sum to BodyHeight (%d), got %d + %d", m.layout.BodyHeight, m.layout.ListHeight, m.layout.DetailHeight)
	}
	vNarrow := m.View()
	if !vNarrow.AltScreen {
		t.Fatalf("expected narrow View().AltScreen == true")
	}
	narrowPlain := stripANSI(vNarrow.Content)
	narrowLine1 := strings.SplitN(narrowPlain, "\n", 2)[0]
	for _, want := range []string{"Harness²", "domain:demo", "v3", "T:12", "IDLE"} {
		if !strings.Contains(narrowLine1, want) {
			t.Errorf("80-col header line 1 missing %q: %q", want, narrowLine1)
		}
	}

	// Verify 80-col header preserves T:<turns> with longer domain ("cli-e2e") in IDLE & LIVE modes,
	// and LIVE label retains LiveBadge styling without nested ANSI reset corruption.
	for _, isLive := range []bool{false, true} {
		h := RenderHeader(HeaderData{
			Domain:        "cli-e2e",
			ActiveVersion: 1,
			EffectiveConfig: api.RunConfig{
				SolverModel:   "gemini-4-hydrogen",
				ImproverModel: "gemini-4-hydrogen",
				MaxToolTurns:  10,
			},
			HasConfig:    true,
			IsLive:       isLive,
			SpinnerView:  "⠋",
			PollInterval: 2 * time.Second,
			LastUpdated:  fixedClock()(),
			ActiveTab:    TabRuns,
		}, 80, m.theme)
		hLine1 := strings.SplitN(stripANSI(h), "\n", 2)[0]
		if !strings.Contains(hLine1, "T:10") {
			t.Errorf("80-col cli-e2e header (isLive=%t) clipped T:10: %q", isLive, hLine1)
		}
		if isLive && !strings.Contains(h, m.theme.LiveBadge.Render("LIVE 2s")) {
			t.Errorf("expected LIVE 2s to retain LiveBadge styling separately from spinner: %q", h)
		}
	}

	// BackgroundColorMsg updates theme cleanly without panic
	m, _ = updateModel(t, m, tea.BackgroundColorMsg{})
	if m.View().Content == "" {
		t.Fatalf("expected non-empty view after BackgroundColorMsg")
	}
}

func TestModelFullFrameExactHeightAndIntactBottomBorders(t *testing.T) {
	summary, detail := buildFullRunDetailFixture(t)
	summary.EffectiveConfig = api.RunConfig{
		SolverModel:   "gemini-2.5-pro-preview-experimental-05-06",
		ImproverModel: "gemini-2.5-flash-preview-experimental-05-06",
		MaxToolTurns:  24,
	}
	detail.RunSummary = summary

	client := &mockClient{}
	m := NewModel(client, Options{Domain: "cli-e2e"})
	m.now = fixedClock()

	m, _ = updateModel(t, m, runsLoadedMsg{
		seq:      m.runsSeq,
		resp:     api.RunListResponse{Domain: "cli-e2e", Count: 1, Runs: []api.RunSummary{summary}},
		loadedAt: fixedClock()(),
	})
	m, _ = updateModel(t, m, runDetailLoadedMsg{
		seq:      m.runDetailSeq,
		runID:    summary.RunID,
		resp:     detail,
		loadedAt: fixedClock()(),
	})

	for _, tc := range []struct {
		name string
		w, h int
	}{
		{"wide 120x36", 120, 36},
		{"narrow 80x30", 80, 30},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mSized, _ := updateModel(t, m, tea.WindowSizeMsg{Width: tc.w, Height: tc.h})
			content := mSized.View().Content
			lines := strings.Split(content, "\n")
			if len(lines) != tc.h {
				t.Fatalf("expected exact line count %d, got %d:\n%s", tc.h, len(lines), stripANSI(content))
			}
			for i, line := range lines {
				if lw := lipgloss.Width(line); lw > tc.w {
					t.Errorf("line %d exceeds terminal width %d (got %d): %q", i, tc.w, lw, stripANSI(line))
				}
			}
			bottomBorderLine := stripANSI(lines[tc.h-2])
			if !strings.Contains(bottomBorderLine, "╰") || !strings.Contains(bottomBorderLine, "╯") {
				t.Errorf("expected intact pane bottom border on row %d (above footer), got: %q", tc.h-2, bottomBorderLine)
			}
		})
	}
}

func TestModelHelpOverlayNarrow40x14Clamped(t *testing.T) {
	client := &mockClient{}
	m := NewModel(client, Options{Domain: "demo"})
	m, _ = updateModel(t, m, tea.WindowSizeMsg{Width: 40, Height: 14})
	m, _ = updateModel(t, m, keyChar('?'))

	lines := strings.Split(m.View().Content, "\n")
	if len(lines) != 14 {
		t.Fatalf("expected 40x14 help overlay height == 14, got %d", len(lines))
	}
	for i, line := range lines {
		if lw := lipgloss.Width(line); lw > 40 {
			t.Errorf("40x14 help overlay line %d exceeds 40 cols (got %d): %q", i, lw, stripANSI(line))
		}
	}
}

func TestModelTabNavigationFocusHelpAndQuitCancelsContext(t *testing.T) {
	run1 := api.RunSummary{
		RunID:              "run_11111111-1111-1111-1111-111111111111",
		TaskID:             "task-alpha",
		Status:             api.RunStatusCompleted,
		BaseHarnessVersion: intPtr(1),
		Decision:           strPtr(api.RunDecisionAdopt),
		Timestamps:         api.RunTimestamps{CreatedAt: "2026-04-12T10:00:00Z"},
	}
	run2 := api.RunSummary{
		RunID:              "run_22222222-2222-2222-2222-222222222222",
		TaskID:             "task-beta",
		Status:             api.RunStatusCompleted,
		BaseHarnessVersion: intPtr(2),
		Decision:           strPtr(api.RunDecisionKeepBase),
		Timestamps:         api.RunTimestamps{CreatedAt: "2026-04-12T11:00:00Z"},
	}

	client := &mockClient{}
	m := NewModel(client, Options{Domain: "demo", PollInterval: 5 * time.Millisecond})
	m, _ = updateModel(t, m, tea.WindowSizeMsg{Width: 120, Height: 40})
	m, cmd := updateModel(t, m, runsLoadedMsg{
		seq:      1,
		resp:     api.RunListResponse{Domain: "demo", Count: 2, Runs: []api.RunSummary{run1, run2}},
		loadedAt: fixedClock()(),
	})
	// Initial selection loads detail for run1 with IncludeSteps=true
	for _, msg := range collectCmdMsgs(cmd) {
		m, _ = updateModel(t, m, msg)
	}
	if client.getRunCalls != 1 || client.getRunIDs[0] != run1.RunID || !client.getRunIncludeSteps[0] {
		t.Fatalf("expected 1 GetRun(run1, includeSteps=true), got calls=%d ids=%v opts=%v", client.getRunCalls, client.getRunIDs, client.getRunIncludeSteps)
	}

	// Move down with 'j': selection changes to run2 -> triggers GetRun(run2)
	m, cmd = updateModel(t, m, keyChar('j'))
	if m.runsTab.SelectedRunID() != run2.RunID {
		t.Fatalf("expected run2 selected after j, got %s", m.runsTab.SelectedRunID())
	}
	for _, msg := range collectCmdMsgs(cmd) {
		m, _ = updateModel(t, m, msg)
	}
	if client.getRunCalls != 2 || client.getRunIDs[1] != run2.RunID {
		t.Fatalf("expected GetRun(run2) on selection change, got %v", client.getRunIDs)
	}

	// Press 'j' again at bottom of list -> selection does NOT change -> NO extra GetRun
	m, cmd = updateModel(t, m, keyChar('j'))
	if cmd != nil {
		t.Fatalf("expected no cmd when moving past bottom of list")
	}

	// Enter reloads detail and focuses right pane
	m, cmd = updateModel(t, m, keySpecial(tea.KeyEnter))
	if m.focus != FocusDetail {
		t.Fatalf("expected FocusDetail after Enter")
	}
	for _, msg := range collectCmdMsgs(cmd) {
		m, _ = updateModel(t, m, msg)
	}
	if client.getRunCalls != 3 {
		t.Fatalf("expected Enter to reload GetRun (3 calls total), got %d", client.getRunCalls)
	}

	// Tab toggles back to FocusList
	m, _ = updateModel(t, m, keySpecial(tea.KeyTab))
	if m.focus != FocusList {
		t.Fatalf("expected FocusList after Tab")
	}

	// Switch tabs 2 (Harness), 3 (Library), 1 (Runs)
	m, _ = updateModel(t, m, keyChar('2'))
	if m.activeTab != TabHarness {
		t.Fatalf("expected TabHarness after '2'")
	}
	if !strings.Contains(m.View().Content, "Harness Versions") {
		t.Errorf("expected Harness view content after '2'")
	}

	m, _ = updateModel(t, m, keyChar('3'))
	if m.activeTab != TabLibrary {
		t.Fatalf("expected TabLibrary after '3'")
	}
	if !strings.Contains(m.View().Content, "Library (") {
		t.Errorf("expected Library view content after '3'")
	}

	m, _ = updateModel(t, m, keyChar('1'))
	if m.activeTab != TabRuns {
		t.Fatalf("expected TabRuns after '1'")
	}

	// Help overlay '?' toggle and Esc close
	m, _ = updateModel(t, m, keyChar('?'))
	if !m.showHelp {
		t.Fatalf("expected showHelp=true after '?'")
	}
	helpView := m.View().Content
	if !strings.Contains(helpView, "Keybindings") || !strings.Contains(helpView, "Ctrl+u / Ctrl+d") {
		t.Errorf("help overlay missing keybinding documentation:\n%s", helpView)
	}
	m, _ = updateModel(t, m, keySpecial(tea.KeyEsc))
	if m.showHelp {
		t.Fatalf("expected showHelp=false after Esc")
	}

	// Quit via 'q' cancels baseCtx and returns tea.Quit
	runCtx1, cancel1 := context.WithCancel(context.Background())
	m.baseCtx = runCtx1
	m.cancel = cancel1
	_, quitCmd := updateModel(t, m, keyChar('q'))
	if quitCmd == nil {
		t.Fatalf("expected quit cmd on 'q'")
	}
	if _, ok := quitCmd().(tea.QuitMsg); !ok {
		t.Fatalf("expected tea.QuitMsg on 'q'")
	}
	if !errors.Is(runCtx1.Err(), context.Canceled) {
		t.Fatalf("expected 'q' to cancel in-flight request context, got err=%v", runCtx1.Err())
	}

	// Quit via 'Ctrl+c' also cancels baseCtx
	runCtx2, cancel2 := context.WithCancel(context.Background())
	m.baseCtx = runCtx2
	m.cancel = cancel2
	_, ctrlCCmd := updateModel(t, m, keyCtrl('c'))
	if ctrlCCmd == nil {
		t.Fatalf("expected quit cmd on Ctrl+c")
	}
	if _, ok := ctrlCCmd().(tea.QuitMsg); !ok {
		t.Fatalf("expected tea.QuitMsg on Ctrl+c")
	}
	if !errors.Is(runCtx2.Err(), context.Canceled) {
		t.Fatalf("expected Ctrl+c to cancel in-flight request context, got err=%v", runCtx2.Err())
	}
}

func TestModelPollingReqSeqAndTerminalAutoRefresh(t *testing.T) {
	runID := "run_aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
	runningRun := api.RunSummary{
		RunID:       runID,
		TaskID:      "live-task",
		Status:      api.RunStatusRunning,
		CurrentStep: strPtr(api.PhaseProbe),
		Timestamps:  api.RunTimestamps{CreatedAt: "2026-04-12T12:00:00Z"},
	}
	completedRun := api.RunSummary{
		RunID:               runID,
		TaskID:              "live-task",
		Status:              api.RunStatusCompleted,
		CurrentStep:         strPtr(api.PhaseReflect),
		BaseHarnessVersion:  intPtr(1),
		FinalHarnessVersion: intPtr(2),
		ComposeDecision:     strPtr(api.ComposeDecisionSynthesize),
		Decision:            strPtr(api.RunDecisionAdopt),
		Adopted:             true,
		Timestamps:          api.RunTimestamps{CreatedAt: "2026-04-12T12:00:00Z"},
	}

	var mu sync.Mutex
	currentRuns := []api.RunSummary{runningRun}

	client := &mockClient{
		listRunsFn: func(_ context.Context, domain string, _ api.ListRunsOptions) (api.RunListResponse, error) {
			mu.Lock()
			defer mu.Unlock()
			cp := make([]api.RunSummary, len(currentRuns))
			copy(cp, currentRuns)
			return api.RunListResponse{Domain: domain, Count: len(cp), Runs: cp}, nil
		},
		getHarnessFn: func(_ context.Context, domain string, _ api.GetHarnessOptions) (api.HarnessResponse, error) {
			return api.HarnessResponse{
				Domain:  domain,
				Current: api.CurrentHarnessInfo{Version: 2},
				Versions: []api.HarnessVersionSummary{
					{Version: 2, IsActive: true},
					{Version: 1},
				},
			}, nil
		},
		listLibraryFn: func(_ context.Context, domain string, _ api.ListLibraryOptions) (api.LibraryResponse, error) {
			return api.LibraryResponse{
				Domain: domain,
				Count:  1,
				Entries: []api.LibraryEntry{
					{EntryID: "lib_new", SourceRunID: runID, HarnessVersionBefore: 1, HarnessVersionAfter: intPtr(2), Confidence: "high", Cue: "new lesson"},
				},
			}, nil
		},
	}

	m := NewModel(client, Options{Domain: "demo", PollInterval: 5 * time.Millisecond})
	m.now = fixedClock()

	// 1. Initial load sees running run -> enters LIVE mode and schedules poll tick
	m, cmd := updateModel(t, m, runsLoadedMsg{
		seq:      m.runsSeq,
		resp:     api.RunListResponse{Domain: "demo", Count: 1, Runs: []api.RunSummary{runningRun}},
		loadedAt: fixedClock()(),
	})
	if !m.isLive || !m.pollScheduled {
		t.Fatalf("expected isLive=true and pollScheduled=true for running run")
	}
	if !strings.Contains(m.View().Content, "LIVE") {
		t.Errorf("expected LIVE badge in header while running")
	}

	// Extract and run the scheduled commands (detail fetch + poll tick)
	var tickMsg pollTickMsg
	foundTick := false
	for _, msg := range collectCmdMsgs(cmd) {
		switch typed := msg.(type) {
		case pollTickMsg:
			tickMsg = typed
			foundTick = true
		case runDetailLoadedMsg:
			m, _ = updateModel(t, m, typed)
		}
	}
	if !foundTick {
		t.Fatalf("expected pollTickMsg to be scheduled while run is active")
	}

	// 2. Deliver the pollTickMsg -> increments runsSeq & triggers ListRuns + GetRun for active run
	prevRunsSeq := m.runsSeq
	prevDetailSeq := m.runDetailSeq
	m, pollCmd := updateModel(t, m, tickMsg)
	if m.runsSeq != prevRunsSeq+1 {
		t.Fatalf("expected runsSeq to increment on poll tick")
	}
	if m.runDetailSeq != prevDetailSeq+1 {
		t.Fatalf("expected runDetailSeq to increment on poll tick for active run")
	}

	// 3. Stale response guard (reqSeq): deliver an OLD runsLoadedMsg with seq == prevRunsSeq
	staleRun := api.RunSummary{RunID: "run_00000000-0000-0000-0000-000000000000", TaskID: "stale-ghost", Status: api.RunStatusFailed}
	m, _ = updateModel(t, m, runsLoadedMsg{
		seq:      prevRunsSeq,
		resp:     api.RunListResponse{Domain: "demo", Count: 1, Runs: []api.RunSummary{staleRun}},
		loadedAt: fixedClock()(),
	})
	if m.runsTab.SelectedRunID() != runID {
		t.Fatalf("stale runsLoadedMsg should have been discarded, but selection changed to %s", m.runsTab.SelectedRunID())
	}

	// Also verify stale runDetailLoadedMsg is discarded
	m, _ = updateModel(t, m, runDetailLoadedMsg{
		seq:   prevDetailSeq,
		runID: runID,
		resp: api.RunDetailResponse{
			RunSummary: runningRun,
			Deliverable: &api.RolloutResult{
				Status:       "stale",
				FinalSummary: strPtr("SHOULD_NOT_APPEAR"),
			},
		},
	})
	if strings.Contains(m.View().Content, "SHOULD_NOT_APPEAR") {
		t.Fatalf("stale runDetailLoadedMsg should have been discarded")
	}

	// 4. Transition active -> completed: switch server state to completed, execute pollCmd
	mu.Lock()
	currentRuns = []api.RunSummary{completedRun}
	mu.Unlock()

	harnessBefore := client.getHarnessCalls
	toolsBefore := client.listToolCandidatesCalls
	libraryBefore := client.listLibraryCalls

	var transitionCmds []tea.Cmd
	for _, msg := range collectCmdMsgs(pollCmd) {
		var nextCmd tea.Cmd
		m, nextCmd = updateModel(t, m, msg)
		if nextCmd != nil {
			transitionCmds = append(transitionCmds, nextCmd)
		}
	}

	// Verify LIVE -> IDLE transition and NO pollScheduled
	if m.isLive {
		t.Fatalf("expected isLive=false after all runs completed")
	}
	if m.pollScheduled {
		t.Fatalf("expected pollScheduled=false after transition to IDLE")
	}
	if !strings.Contains(m.View().Content, "IDLE") {
		t.Errorf("expected IDLE badge in header after completion")
	}

	// Run transition follow-up commands and verify 1x auto-refresh of harness & library (with IncludeHarness=true) and ZERO new poll ticks
	for _, c := range transitionCmds {
		for _, msg := range collectCmdMsgs(c) {
			if _, isTick := msg.(pollTickMsg); isTick {
				t.Fatalf("unexpected pollTickMsg scheduled after transition to IDLE")
			}
			m, _ = updateModel(t, m, msg)
		}
	}

	if client.getHarnessCalls != harnessBefore+1 {
		t.Fatalf("expected exactly 1 auto-refresh GetHarness call on completion, got delta=%d", client.getHarnessCalls-harnessBefore)
	}
	if len(client.getHarnessOpts) == 0 || !client.getHarnessOpts[len(client.getHarnessOpts)-1].IncludeHarness {
		t.Fatalf("expected GetHarness to pass IncludeHarness=true")
	}
	if client.listLibraryCalls != libraryBefore+1 {
		t.Fatalf("expected exactly 1 auto-refresh ListLibrary call on completion, got delta=%d", client.listLibraryCalls-libraryBefore)
	}
	if client.listToolCandidatesCalls != toolsBefore {
		t.Fatalf("expected 0 ListToolCandidates calls on terminal refresh while not viewing Harness -> Tools, got delta=%d", client.listToolCandidatesCalls-toolsBefore)
	}
	if m.harnessTab.ActiveVersion() != 2 || m.libraryTab.Count() != 1 {
		t.Fatalf("expected auto-refreshed harness v2 and library count 1, got v%d / %d", m.harnessTab.ActiveVersion(), m.libraryTab.Count())
	}

	// Stale pollTickMsg arriving after IDLE must do nothing
	callsBefore := client.listRunsCalls
	m, idleCmd := updateModel(t, m, tickMsg)
	if idleCmd != nil || client.listRunsCalls != callsBefore {
		t.Fatalf("expected stale pollTickMsg in IDLE state to be ignored")
	}
}

func TestModelPerResourceErrorsNoDuplicateFetchNoStuckLoadingAndOutOfTop20InitialRun(t *testing.T) {
	run1ID := "run_11111111-1111-1111-1111-111111111111"
	run2ID := "run_22222222-2222-2222-2222-222222222222"
	runOldID := "run_99999999-9999-9999-9999-999999999999"

	run1 := api.RunSummary{RunID: run1ID, TaskID: "first", Status: api.RunStatusCompleted, Timestamps: api.RunTimestamps{CreatedAt: "2026-04-12T10:00:00Z"}}
	run2 := api.RunSummary{RunID: run2ID, TaskID: "second", Status: api.RunStatusCompleted, Timestamps: api.RunTimestamps{CreatedAt: "2026-04-12T11:00:00Z"}}
	runOld := api.RunSummary{RunID: runOldID, TaskID: "older-run-25", Status: api.RunStatusCompleted, Timestamps: api.RunTimestamps{CreatedAt: "2026-04-10T10:00:00Z"}}

	// 1. Per-resource error isolation: harness success must NOT clear active runs error.
	client := &mockClient{}
	m := NewModel(client, Options{Domain: "demo"})
	m, _ = updateModel(t, m, tea.WindowSizeMsg{Width: 120, Height: 36})

	m, _ = updateModel(t, m, runsLoadedMsg{seq: m.runsSeq, err: errors.New("runs endpoint timeout")})
	m, _ = updateModel(t, m, harnessLoadedMsg{
		seq:  m.harnessSeq,
		resp: api.HarnessResponse{Domain: "demo", Current: api.CurrentHarnessInfo{Version: 1}},
	})
	if !strings.Contains(stripANSI(m.View().Content), "runs endpoint timeout") {
		t.Fatalf("harness success should NOT erase active runs error; footer got:\n%s", stripANSI(m.View().Content))
	}
	// When runs succeeds, runs error clears cleanly.
	m, _ = updateModel(t, m, runsLoadedMsg{
		seq:  m.runsSeq,
		resp: api.RunListResponse{Domain: "demo", Count: 2, Runs: []api.RunSummary{run1, run2}},
	})
	if m.activeError() != "" {
		t.Fatalf("expected activeError empty after runs recovered, got %q", m.activeError())
	}

	// 2. No duplicate initial GetRun when InitialRunID is already in flight from Init().
	clientDup := &mockClient{}
	mDup := NewModel(clientDup, Options{Domain: "demo", InitialRunID: run2ID})
	// Simulate Init() having fired GetRun(run2ID) (mDup.inFlightDetailRunID == run2ID) and runsLoadedMsg arriving BEFORE runDetailLoadedMsg.
	mDup, afterRunsCmd := updateModel(t, mDup, runsLoadedMsg{
		seq:      mDup.runsSeq,
		resp:     api.RunListResponse{Domain: "demo", Count: 2, Runs: []api.RunSummary{run1, run2}},
		loadedAt: fixedClock()(),
	})
	for _, msg := range collectCmdMsgs(afterRunsCmd) {
		mDup, _ = updateModel(t, mDup, msg)
	}
	if clientDup.getRunCalls != 0 {
		t.Fatalf("expected ZERO duplicate GetRun calls while initial detail is in flight, got %d", clientDup.getRunCalls)
	}

	// 3. No stuck loading indicator when stale runDetailLoadedMsg is dropped.
	mStale := NewModel(&mockClient{}, Options{Domain: "demo"})
	mStale, _ = updateModel(t, mStale, runsLoadedMsg{
		seq:  mStale.runsSeq,
		resp: api.RunListResponse{Domain: "demo", Count: 2, Runs: []api.RunSummary{run1, run2}},
	})
	staleSeq := mStale.runDetailSeq // run1 fetch in flight
	// Immediately move selection to run2 -> runDetailSeq increments, run2 in flight.
	mStale, _ = updateModel(t, mStale, keyChar('j'))
	// Now stale response for run1 arrives and is dropped; loadingDetail[run1] must be false!
	mStale, _ = updateModel(t, mStale, runDetailLoadedMsg{seq: staleSeq, runID: run1ID})
	if mStale.runsTab.IsLoadingDetail(run1ID) {
		t.Fatalf("expected loadingDetail[%s] cleared when stale response dropped", run1ID)
	}

	// 4. pendingInitialRunID outside top 20: clears pendingInitialRunID after first runsLoadedMsg,
	// keeps already-fetched initial run detail visible until user switches selection.
	clientOld := &mockClient{}
	mOld := NewModel(clientOld, Options{Domain: "demo", InitialRunID: runOldID})
	mOld, _ = updateModel(t, mOld, tea.WindowSizeMsg{Width: 120, Height: 36})
	// Deliver detail for runOld first
	mOld, _ = updateModel(t, mOld, runDetailLoadedMsg{
		seq:   mOld.runDetailSeq,
		runID: runOldID,
		resp: api.RunDetailResponse{
			RunSummary: runOld,
			Deliverable: &api.RolloutResult{
				Status:       api.RolloutStatusSubmitted,
				Submitted:    true,
				FinalSummary: strPtr("OLDER_RUN_DETAIL_VISIBLE"),
			},
		},
		loadedAt: fixedClock()(),
	})
	// Now runsLoadedMsg arrives with top 20 runs that do NOT contain runOldID
	mOld, _ = updateModel(t, mOld, runsLoadedMsg{
		seq:      mOld.runsSeq,
		resp:     api.RunListResponse{Domain: "demo", Count: 2, Runs: []api.RunSummary{run1, run2}},
		loadedAt: fixedClock()(),
	})
	if mOld.pendingInitialRunID != "" {
		t.Fatalf("expected pendingInitialRunID cleared after first runsLoadedMsg, got %q", mOld.pendingInitialRunID)
	}
	if !strings.Contains(stripANSI(mOld.View().Content), "OLDER_RUN_DETAIL_VISIBLE") {
		t.Fatalf("expected already-fetched out-of-top-20 initial run detail to stay visible until manual navigation")
	}
	// User manually moves selection -> switches cleanly to list run
	mOld, _ = updateModel(t, mOld, keyChar('j'))
	if mOld.runsTab.SelectedRunID() == runOldID {
		t.Fatalf("expected manual selection move to unpin initial run and select list item")
	}
}

func TestModelAPIErrorNonCrashingAndRetry(t *testing.T) {
	run1 := api.RunSummary{
		RunID:      "run_33333333-3333-3333-3333-333333333333",
		TaskID:     "preserved-task",
		Status:     api.RunStatusCompleted,
		Decision:   strPtr(api.RunDecisionAdopt),
		Timestamps: api.RunTimestamps{CreatedAt: "2026-04-12T12:00:00Z"},
	}

	client := &mockClient{
		listRunsFn: func(_ context.Context, domain string, _ api.ListRunsOptions) (api.RunListResponse, error) {
			return api.RunListResponse{Domain: domain, Count: 1, Runs: []api.RunSummary{run1}}, nil
		},
	}

	m := NewModel(client, Options{Domain: "demo"})
	m.toastDuration = time.Millisecond
	m, _ = updateModel(t, m, tea.WindowSizeMsg{Width: 120, Height: 36})

	// Seed existing data
	m, _ = updateModel(t, m, runsLoadedMsg{
		seq:      m.runsSeq,
		resp:     api.RunListResponse{Domain: "demo", Count: 1, Runs: []api.RunSummary{run1}},
		loadedAt: fixedClock()(),
	})

	// Trigger manual refresh 'r', then simulate API failure on ListRuns
	m, _ = updateModel(t, m, keyChar('r'))
	m, _ = updateModel(t, m, runsLoadedMsg{
		seq: m.runsSeq,
		err: &api.APIError{StatusCode: 500, Code: api.ErrCodeInternalError, Message: "DO storage unavailable"},
	})

	// Previous run must be preserved AND error banner must appear in footer
	view := m.View().Content
	if !strings.Contains(view, "preserved-task") {
		t.Errorf("expected previous run to remain visible after API error")
	}
	if !strings.Contains(view, "DO storage unavailable") {
		t.Errorf("expected error message in footer, got:\n%s", view)
	}

	// Simulate network error on harness load too (does not crash)
	m, _ = updateModel(t, m, harnessLoadedMsg{
		seq: m.harnessSeq,
		err: errors.New("connection refused"),
	})
	if m.errs[errKeyHarness] != "connection refused" {
		t.Errorf("expected harness error recorded in per-resource error map")
	}

	// Retry via 'r' clears error once response succeeds
	m, refreshCmd := updateModel(t, m, keyChar('r'))
	for _, msg := range collectCmdMsgs(refreshCmd) {
		if _, isToast := msg.(toastClearMsg); isToast {
			continue
		}
		m, _ = updateModel(t, m, msg)
	}
	if m.activeError() != "" {
		t.Fatalf("expected activeError to clear after successful retry, got %q", m.activeError())
	}
}

func TestRunOptionValidation(t *testing.T) {
	if err := Run(context.Background(), nil, Options{Domain: "demo"}); err == nil {
		t.Fatalf("expected error when client is nil")
	}
	client := &mockClient{}
	if err := Run(context.Background(), client, Options{Domain: "INVALID DOMAIN"}); err == nil {
		t.Fatalf("expected error for invalid domain")
	}
	if err := Run(context.Background(), client, Options{Domain: "demo", InitialRunID: "not-a-run-id"}); err == nil {
		t.Fatalf("expected error for invalid initial runId")
	}
}

func TestModelInitInitialRunIDAndViewportScrolling(t *testing.T) {
	run1ID := "run_11111111-1111-1111-1111-111111111111"
	run2ID := "run_22222222-2222-2222-2222-222222222222"
	run1 := api.RunSummary{RunID: run1ID, TaskID: "first", Status: api.RunStatusCompleted, Timestamps: api.RunTimestamps{CreatedAt: "2026-04-12T10:00:00Z"}}
	run2 := api.RunSummary{RunID: run2ID, TaskID: "target-run", Status: api.RunStatusCompleted, Timestamps: api.RunTimestamps{CreatedAt: "2026-04-12T11:00:00Z"}}

	client := &mockClient{
		listRunsFn: func(_ context.Context, domain string, _ api.ListRunsOptions) (api.RunListResponse, error) {
			return api.RunListResponse{Domain: domain, Count: 2, Runs: []api.RunSummary{run1, run2}}, nil
		},
	}

	m := NewModel(client, Options{Domain: "demo", InitialRunID: run2ID})
	m.now = fixedClock()
	m.toastDuration = time.Millisecond

	// Init triggers initial fetch for runs, harness (with IncludeHarness=true), library, config, and InitialRunID detail (exactly once).
	initCmd := m.Init()
	for _, msg := range collectCmdMsgs(initCmd) {
		m, _ = updateModel(t, m, msg)
	}
	if m.runsTab.SelectedRunID() != run2ID {
		t.Fatalf("expected InitialRunID %s selected after Init, got %s", run2ID, m.runsTab.SelectedRunID())
	}
	if client.listRunsCalls != 1 || client.getRunCalls != 1 || client.getHarnessCalls != 1 || client.listToolCandidatesCalls != 0 || client.listLibraryCalls != 1 || client.getConfigCalls != 1 {
		t.Fatalf("unexpected Init API calls (tools must be lazy): runs=%d detail=%d harness=%d tools=%d lib=%d cfg=%d",
			client.listRunsCalls, client.getRunCalls, client.getHarnessCalls, client.listToolCandidatesCalls, client.listLibraryCalls, client.getConfigCalls)
	}
	if len(client.getHarnessOpts) == 0 || !client.getHarnessOpts[0].IncludeHarness {
		t.Fatalf("expected initial GetHarness to set IncludeHarness=true")
	}

	// Subtab keys [, ], h, l and viewport scroll keys PgUp, PgDn, Ctrl+u, Ctrl+d, j/k in FocusDetail
	m, _ = updateModel(t, m, keyChar(']'))
	if m.runsTab.SubTab() != RunsSubBase {
		t.Fatalf("expected RunsSubBase after ']'")
	}
	m, _ = updateModel(t, m, keyChar('l'))
	if m.runsTab.SubTab() != RunsSubINV {
		t.Fatalf("expected RunsSubINV after 'l'")
	}
	m, _ = updateModel(t, m, keyChar('h'))
	if m.runsTab.SubTab() != RunsSubBase {
		t.Fatalf("expected RunsSubBase after 'h'")
	}
	m, _ = updateModel(t, m, keyChar('['))
	if m.runsTab.SubTab() != RunsSubOverview {
		t.Fatalf("expected RunsSubOverview after '['")
	}

	m, _ = updateModel(t, m, keySpecial(tea.KeyTab)) // FocusDetail
	m, _ = updateModel(t, m, keyChar('j'))
	m, _ = updateModel(t, m, keyChar('k'))
	m, _ = updateModel(t, m, keySpecial(tea.KeyPgDown))
	m, _ = updateModel(t, m, keySpecial(tea.KeyPgUp))
	m, _ = updateModel(t, m, keyCtrl('d'))
	m, _ = updateModel(t, m, keyCtrl('u'))
	if m.View().Content == "" {
		t.Fatalf("expected non-empty view after viewport scrolling")
	}
}

func TestRunProgramQuitCancelsAPIOnlyNotParentCtx(t *testing.T) {
	for _, tc := range []struct {
		name  string
		input string
	}{
		{name: "quit_q", input: "q"},
		{name: "quit_ctrl_c", input: "\x03"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			parentCtx, parentCancel := context.WithCancel(context.Background())
			defer parentCancel()

			started := make(chan struct{})
			canceled := make(chan error, 1)
			var once sync.Once

			client := &mockClient{
				listRunsFn: func(ctx context.Context, _ string, _ api.ListRunsOptions) (api.RunListResponse, error) {
					once.Do(func() { close(started) })
					<-ctx.Done()
					canceled <- ctx.Err()
					return api.RunListResponse{}, ctx.Err()
				},
			}

			pr, pw := io.Pipe()
			defer pr.Close()

			done := make(chan error, 1)
			go func() {
				done <- runProgram(
					parentCtx,
					client,
					Options{Domain: "demo"},
					tea.WithInput(pr),
					tea.WithOutput(io.Discard),
					tea.WithoutRenderer(),
					tea.WithWindowSize(120, 40),
				)
			}()

			select {
			case <-started:
			case <-time.After(3 * time.Second):
				t.Fatalf("timed out waiting for initial ListRuns call")
			}

			if _, err := io.WriteString(pw, tc.input); err != nil {
				t.Fatalf("write input: %v", err)
			}
			_ = pw.Close()

			select {
			case err := <-done:
				if err != nil {
					t.Fatalf("expected clean nil exit from p.Run() on %s, got: %v", tc.name, err)
				}
			case <-time.After(3 * time.Second):
				t.Fatalf("timed out waiting for program exit on %s", tc.name)
			}

			select {
			case apiErr := <-canceled:
				if !errors.Is(apiErr, context.Canceled) {
					t.Fatalf("expected in-flight API ctx error context.Canceled, got %v", apiErr)
				}
			case <-time.After(3 * time.Second):
				t.Fatalf("expected in-flight API ctx to be canceled on %s", tc.name)
			}

			if parentCtx.Err() != nil {
				t.Fatalf("expected parent ctx to remain uncanceled on %s, got %v", tc.name, parentCtx.Err())
			}
		})
	}
}

func TestRunProgramExternalParentCancelCancelsAPIAndProgram(t *testing.T) {
	parentCtx, parentCancel := context.WithCancel(context.Background())

	started := make(chan struct{})
	canceled := make(chan error, 1)
	var once sync.Once

	client := &mockClient{
		listRunsFn: func(ctx context.Context, _ string, _ api.ListRunsOptions) (api.RunListResponse, error) {
			once.Do(func() { close(started) })
			<-ctx.Done()
			canceled <- ctx.Err()
			return api.RunListResponse{}, ctx.Err()
		},
	}

	pr, pw := io.Pipe()
	defer pr.Close()
	defer pw.Close()

	done := make(chan error, 1)
	go func() {
		done <- runProgram(
			parentCtx,
			client,
			Options{Domain: "demo"},
			tea.WithInput(pr),
			tea.WithOutput(io.Discard),
			tea.WithoutRenderer(),
			tea.WithWindowSize(120, 40),
		)
	}()

	select {
	case <-started:
	case <-time.After(3 * time.Second):
		t.Fatalf("timed out waiting for initial ListRuns call")
	}

	parentCancel()

	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) && !errors.Is(err, tea.ErrProgramKilled) {
			t.Fatalf("expected program termination error on parent cancel, got: %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatalf("timed out waiting for program exit after parent cancel")
	}

	select {
	case apiErr := <-canceled:
		if !errors.Is(apiErr, context.Canceled) {
			t.Fatalf("expected in-flight API ctx error context.Canceled, got %v", apiErr)
		}
	case <-time.After(3 * time.Second):
		t.Fatalf("expected in-flight API ctx to be canceled on parent cancel")
	}
}

func TestModelToolsSubTabNavigationReqSeqAndErrorIsolation(t *testing.T) {
	toolCode := "export function run(args) {\n  return { ok: Boolean(args) };\n}"
	toolHash := api.ComputeCodeHash(toolCode)

	client := &mockClient{
		getHarnessFn: func(_ context.Context, domain string, _ api.GetHarnessOptions) (api.HarnessResponse, error) {
			tree := api.HarnessTree{
				System: "Use csv_sum tool.",
				Skills: map[string]api.HarnessSkill{},
				Hooks:  []api.HarnessHook{},
				CustomTools: map[string]api.HarnessCustomTool{
					"csv_sum": {
						Description: "Sum numeric CSV values",
						ArgsSchema:  `{"values":"number[]"}`,
						Code:        toolCode,
					},
				},
			}
			return api.HarnessResponse{
				Domain:        domain,
				TotalVersions: 1,
				Current:       api.CurrentHarnessInfo{Version: 1, Harness: tree},
				Versions:      []api.HarnessVersionSummary{{Version: 1, IsActive: true, Harness: &tree, CreatedAt: "2026-12-05T01:00:00Z"}},
			}, nil
		},
		listToolCandidatesFn: func(_ context.Context, domain string, _ api.ListToolCandidatesOptions) (api.ToolCandidatesResponse, error) {
			return api.ToolCandidatesResponse{
				Domain: domain,
				Candidates: []api.ToolCandidate{
					{
						Name:        "csv_sum",
						Description: "Sum numeric CSV values",
						ArgsSchema:  `{"values":"number[]"}`,
						Code:        toolCode,
						CodeHash:    toolHash,
						Stats: api.ToolCandidateStats{
							TotalCalls:    5,
							SuccessCalls:  5,
							FailureCalls:  0,
							AvgDurationMs: 11.4,
							HelpedRuns:    2,
						},
						Samples: []api.ToolInvocationSample{
							{ArgsJSON: `{"values":[1,2]}`, OutputJSON: `{"sum":3}`},
						},
					},
				},
			}, nil
		},
	}

	m := NewModel(client, Options{Domain: "demo"})
	m.now = fixedClock()
	m.toastDuration = time.Millisecond
	m, _ = updateModel(t, m, tea.WindowSizeMsg{Width: 120, Height: 36})

	for _, msg := range collectCmdMsgs(m.Init()) {
		m, _ = updateModel(t, m, msg)
	}
	// Init must NOT eagerly call ListToolCandidates.
	if client.listToolCandidatesCalls != 0 {
		t.Fatalf("expected 0 ListToolCandidates calls after Init, got %d", client.listToolCandidatesCalls)
	}

	// Switch to [2] Harness (starts on Diff subtab) -> still 0 ListToolCandidates calls.
	m, cmd := updateModel(t, m, keyChar('2'))
	for _, msg := range collectCmdMsgs(cmd) {
		m, _ = updateModel(t, m, msg)
	}
	if client.listToolCandidatesCalls != 0 {
		t.Fatalf("expected 0 ListToolCandidates calls on Harness Diff subtab, got %d", client.listToolCandidatesCalls)
	}

	// Cycle '[' once (wraps Diff -> Tools!) -> triggers lazy ListToolCandidates fetch.
	m, cmd = updateModel(t, m, keyChar('['))
	if m.harnessTab.SubTab() != HarnessSubTools {
		t.Fatalf("expected HarnessSubTools after '[' from Diff, got %v", m.harnessTab.SubTab())
	}
	for _, msg := range collectCmdMsgs(cmd) {
		m, _ = updateModel(t, m, msg)
	}
	if client.listToolCandidatesCalls != 1 {
		t.Fatalf("expected 1 lazy ListToolCandidates call upon entering Tools subtab, got %d", client.listToolCandidatesCalls)
	}

	// Switching away and back while already loaded does not trigger duplicate fetch.
	m, cmd = updateModel(t, m, keyChar(']'))
	if cmd != nil {
		t.Fatalf("expected no cmd leaving Tools subtab")
	}
	m, cmd = updateModel(t, m, keyChar('['))
	if cmd != nil || client.listToolCandidatesCalls != 1 {
		t.Fatalf("expected no duplicate ListToolCandidates call when returning to loaded Tools subtab")
	}

	view := stripANSI(m.View().Content)
	for _, want := range []string{"[Tools]", "Custom Tools (1 / 8)", "csv_sum", "[GRADUATION CANDIDATE]", "calls=5", "helped=2", "samples=1", "cf-rsi-harness tools graduate csv_sum"} {
		if !strings.Contains(view, want) {
			t.Errorf("Harness Tools view missing %q:\n%s", want, view)
		}
	}

	// Verify exact frame height & width constraints on Tools subtab
	lines := strings.Split(m.View().Content, "\n")
	if len(lines) != 36 {
		t.Fatalf("expected exact line count 36, got %d", len(lines))
	}
	for i, line := range lines {
		if lw := lipgloss.Width(line); lw > 120 {
			t.Errorf("Tools subtab line %d exceeds width 120 (got %d): %q", i, lw, stripANSI(line))
		}
	}

	// Manual refresh 'r' while viewing Tools triggers fetch & increments toolsSeq; stale seq is dropped.
	staleSeq := m.toolsSeq
	m, refreshCmd := updateModel(t, m, keyChar('r'))
	if m.toolsSeq != staleSeq+1 {
		t.Fatalf("expected 'r' while viewing Tools to increment toolsSeq")
	}
	m, _ = updateModel(t, m, toolCandidatesLoadedMsg{
		seq: staleSeq,
		err: errors.New("SHOULD_BE_DROPPED"),
	})
	if m.errs[errKeyTools] != "" {
		t.Fatalf("expected stale toolCandidatesLoadedMsg to be dropped, got err=%q", m.errs[errKeyTools])
	}
	m, _ = updateModel(t, m, toolCandidatesLoadedMsg{
		seq: m.toolsSeq,
		err: errors.New("candidates endpoint error"),
	})
	if m.errs[errKeyTools] != "candidates endpoint error" {
		t.Fatalf("expected errKeyTools recorded, got %+v", m.errs)
	}
	// Drain refreshCmd to confirm ListToolCandidates was included when on Tools.
	for _, msg := range collectCmdMsgs(refreshCmd) {
		if _, isToast := msg.(toastClearMsg); isToast {
			continue
		}
		m, _ = updateModel(t, m, msg)
	}
	if client.listToolCandidatesCalls != 2 {
		t.Fatalf("expected manual refresh on Tools to call ListToolCandidates (total 2), got %d", client.listToolCandidatesCalls)
	}

	// Switch to TabRuns ('1'), press 'r' (marks tools stale without fetching), then press '2' -> lazy refetch!
	m, _ = updateModel(t, m, keyChar('1'))
	m, runsRefreshCmd := updateModel(t, m, keyChar('r'))
	for _, msg := range collectCmdMsgs(runsRefreshCmd) {
		if _, isToast := msg.(toastClearMsg); isToast {
			continue
		}
		m, _ = updateModel(t, m, msg)
	}
	if client.listToolCandidatesCalls != 2 {
		t.Fatalf("expected 'r' on TabRuns NOT to fetch ListToolCandidates, got %d", client.listToolCandidatesCalls)
	}
	m, tab2Cmd := updateModel(t, m, keyChar('2'))
	for _, msg := range collectCmdMsgs(tab2Cmd) {
		m, _ = updateModel(t, m, msg)
	}
	if client.listToolCandidatesCalls != 3 {
		t.Fatalf("expected returning via '2' to stale Tools subtab to lazy-fetch ListToolCandidates (total 3), got %d", client.listToolCandidatesCalls)
	}
}
