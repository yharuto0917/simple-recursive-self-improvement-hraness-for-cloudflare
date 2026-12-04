package tui

import (
	"fmt"
	"strings"

	"charm.land/bubbles/v2/viewport"
	"charm.land/lipgloss/v2"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/render"
)

type stepPhaseState int

const (
	stepStatePending stepPhaseState = iota
	stepStateDone
	stepStateActive
	stepStateSkipped
	stepStateFailed
)

type workflowPhaseDef struct {
	phase string
	label string
}

var workflowPhases = [6]workflowPhaseDef{
	{phase: api.PhaseBaseRollout, label: "base"},
	{phase: api.PhasePropose, label: "propose"},
	{phase: api.PhaseProbe, label: "probe"},
	{phase: api.PhaseCompose, label: "compose"},
	{phase: api.PhaseFinalRollout, label: "final"},
	{phase: api.PhaseReflect, label: "reflect"},
}

// RunsTab owns state, selection, subtab switching, and viewport rendering for the [1] Runs tab.
type RunsTab struct {
	runs              []api.RunSummary
	loaded            bool
	selected          int
	listOffset        int
	details           map[string]api.RunDetailResponse
	loadingDetail     map[string]bool
	subTab            RunsSubTab
	viewport          viewport.Model
	detailInnerWidth  int
	detailInnerHeight int
	theme             render.Theme
	spinnerView       string
	topHeaderCache    string
}

// NewRunsTab initializes the Runs tab with a soft-wrapping viewport.
func NewRunsTab(theme render.Theme) RunsTab {
	vp := viewport.New(viewport.WithWidth(60), viewport.WithHeight(16))
	vp.SoftWrap = true
	return RunsTab{
		details:           make(map[string]api.RunDetailResponse),
		loadingDetail:     make(map[string]bool),
		subTab:            RunsSubOverview,
		viewport:          vp,
		detailInnerWidth:  60,
		detailInnerHeight: 20,
		theme:             theme,
		spinnerView:       "⠋",
	}
}

// SetTheme updates the theme and re-renders the detail viewport.
func (t *RunsTab) SetTheme(theme render.Theme) {
	t.theme = theme
	t.syncViewportContent(false)
}

// SetSpinnerView updates the current active spinner frame rendered in the 6-step bar.
func (t *RunsTab) SetSpinnerView(frame string) {
	trimmed := strings.TrimSpace(frame)
	if trimmed != "" {
		t.spinnerView = trimmed
	}
}

// SetSize updates inner dimensions for the detail pane and resizes the viewport.
func (t *RunsTab) SetSize(detailInnerW, detailInnerH int) {
	t.detailInnerWidth = maxInt(1, detailInnerW)
	t.detailInnerHeight = maxInt(1, detailInnerH)
	t.syncViewportContent(false)
}

// SetRuns replaces the runs list while preserving selection (or selecting preferredRunID if found).
// Returns the currently selected runID and whether the selected runID changed.
func (t *RunsTab) SetRuns(runs []api.RunSummary, preferredRunID string) (string, bool) {
	prevID := t.SelectedRunID()
	t.runs = make([]api.RunSummary, len(runs))
	copy(t.runs, runs)
	t.loaded = true

	if len(t.runs) == 0 {
		t.selected = 0
		t.listOffset = 0
		t.syncViewportContent(true)
		return "", prevID != ""
	}

	nextIdx := -1
	if preferredRunID != "" {
		for i, r := range t.runs {
			if r.RunID == preferredRunID {
				nextIdx = i
				break
			}
		}
	}
	if nextIdx < 0 && prevID != "" {
		for i, r := range t.runs {
			if r.RunID == prevID {
				nextIdx = i
				break
			}
		}
	}
	if nextIdx < 0 {
		nextIdx = minInt(t.selected, len(t.runs)-1)
		if nextIdx < 0 {
			nextIdx = 0
		}
	}

	t.selected = nextIdx
	curID := t.runs[t.selected].RunID
	changed := curID != prevID
	t.syncViewportContent(changed)
	return curID, changed
}

// SetDetail caches a loaded RunDetailResponse and refreshes the viewport if it matches selection.
func (t *RunsTab) SetDetail(runID string, detail api.RunDetailResponse) {
	t.details[runID] = detail
	delete(t.loadingDetail, runID)
	if t.SelectedRunID() == runID {
		t.syncViewportContent(false)
	}
}

// SetLoadingDetail marks whether a detail fetch for runID is currently in progress.
func (t *RunsTab) SetLoadingDetail(runID string, loading bool) {
	if loading {
		t.loadingDetail[runID] = true
	} else {
		delete(t.loadingDetail, runID)
	}
	if t.SelectedRunID() == runID {
		t.syncViewportContent(false)
	}
}

// HasDetail reports whether a RunDetailResponse is cached for runID.
func (t *RunsTab) HasDetail(runID string) bool {
	_, ok := t.details[runID]
	return ok
}

// SelectedRun returns the currently highlighted RunSummary, if present.
func (t *RunsTab) SelectedRun() (api.RunSummary, bool) {
	if len(t.runs) == 0 || t.selected < 0 || t.selected >= len(t.runs) {
		return api.RunSummary{}, false
	}
	return t.runs[t.selected], true
}

// SelectedRunID returns the RunID of the selected run, or empty string when none exist.
func (t *RunsTab) SelectedRunID() string {
	r, ok := t.SelectedRun()
	if !ok {
		return ""
	}
	return r.RunID
}

// IsSelectedActive reports whether the currently selected run is queued or running.
func (t *RunsTab) IsSelectedActive() bool {
	r, ok := t.SelectedRun()
	if !ok {
		return false
	}
	return r.Status == api.RunStatusRunning || r.Status == api.RunStatusQueued
}

// MoveSelection moves the runs list cursor by delta and reports (selectedRunID, changed).
func (t *RunsTab) MoveSelection(delta int) (string, bool) {
	if len(t.runs) == 0 {
		return "", false
	}
	prev := t.selected
	next := prev + delta
	if next < 0 {
		next = 0
	}
	if next >= len(t.runs) {
		next = len(t.runs) - 1
	}
	t.selected = next
	changed := next != prev
	if changed {
		t.syncViewportContent(true)
	}
	return t.runs[t.selected].RunID, changed
}

// SubTab returns the currently active Runs detail subtab.
func (t *RunsTab) SubTab() RunsSubTab {
	return t.subTab
}

// SetSubTab selects a specific Runs detail subtab and resets viewport scroll to top.
func (t *RunsTab) SetSubTab(sub RunsSubTab) {
	if t.subTab == sub {
		return
	}
	t.subTab = sub
	t.syncViewportContent(true)
}

// NextSubTab switches to the next Runs detail subtab.
func (t *RunsTab) NextSubTab() {
	t.subTab = t.subTab.Next()
	t.syncViewportContent(true)
}

// PrevSubTab switches to the previous Runs detail subtab.
func (t *RunsTab) PrevSubTab() {
	t.subTab = t.subTab.Prev()
	t.syncViewportContent(true)
}

// ScrollLines scrolls the detail viewport vertically by delta lines.
func (t *RunsTab) ScrollLines(delta int) {
	if delta > 0 {
		t.viewport.ScrollDown(delta)
	} else if delta < 0 {
		t.viewport.ScrollUp(-delta)
	}
}

// PageUp scrolls the detail viewport up one page.
func (t *RunsTab) PageUp() {
	t.viewport.PageUp()
}

// PageDown scrolls the detail viewport down one page.
func (t *RunsTab) PageDown() {
	t.viewport.PageDown()
}

// HalfPageUp scrolls the detail viewport up half a page.
func (t *RunsTab) HalfPageUp() {
	t.viewport.HalfPageUp()
}

// HalfPageDown scrolls the detail viewport down half a page.
func (t *RunsTab) HalfPageDown() {
	t.viewport.HalfPageDown()
}

// RenderList renders the left/top Runs list pane content.
func (t *RunsTab) RenderList(innerW, innerH int) string {
	var b strings.Builder
	b.WriteString(t.theme.SectionTitle.Render(fmt.Sprintf("Runs (%d)", len(t.runs))))
	b.WriteString("\n")

	if !t.loaded {
		b.WriteString(t.theme.Muted.Render("Loading runs..."))
		return b.String()
	}
	if len(t.runs) == 0 {
		b.WriteString(t.theme.Muted.Render("No runs found."))
		return b.String()
	}

	availRows := maxInt(2, innerH-1)
	const rowsPerItem = 2
	maxVisible := maxInt(1, availRows/rowsPerItem)

	if t.selected < t.listOffset {
		t.listOffset = t.selected
	}
	if t.selected >= t.listOffset+maxVisible {
		t.listOffset = t.selected - maxVisible + 1
	}
	if t.listOffset < 0 {
		t.listOffset = 0
	}

	end := minInt(len(t.runs), t.listOffset+maxVisible)
	for i := t.listOffset; i < end; i++ {
		r := t.runs[i]
		isSelected := i == t.selected
		line1, line2 := formatRunListItem(r, innerW, isSelected, t.theme)
		b.WriteString(line1)
		b.WriteString("\n")
		b.WriteString(line2)
		if i < end-1 {
			b.WriteString("\n")
		}
	}
	return b.String()
}

func formatRunListItem(r api.RunSummary, innerW int, selected bool, theme render.Theme) (string, string) {
	icon := render.StatusIcon(r.Status)
	verStr := formatVersionTransition(r.BaseHarnessVersion, r.FinalHarnessVersion)

	prefix := "  "
	if selected {
		prefix = "▸ "
	}

	taskBudget := maxInt(6, innerW-len(prefix)-2-lipgloss.Width(verStr)-2)
	taskLabel := render.Truncate(r.TaskID, taskBudget)

	cacheStr := "-"
	if r.TokenUsage != nil {
		cacheStr = render.FormatPercentCompact(r.TokenUsage.CacheHitRate)
	}

	decisionStr := "-"
	if r.Decision != nil && strings.TrimSpace(*r.Decision) != "" {
		decisionStr = formatCompactDecisionText(*r.Decision)
	} else if r.CurrentStep != nil && strings.TrimSpace(*r.CurrentStep) != "" {
		decisionStr = *r.CurrentStep
	}

	if selected {
		raw1 := fmt.Sprintf("%s%s %s", prefix, icon, taskLabel)
		gap := maxInt(1, innerW-lipgloss.Width(raw1)-lipgloss.Width(verStr))
		line1 := raw1 + strings.Repeat(" ", gap) + verStr
		raw2 := fmt.Sprintf("    %s  %s", decisionStr, cacheStr)
		line2 := render.Truncate(raw2, innerW)
		return theme.SelectedItem.Width(innerW).Render(line1), theme.SelectedItem.Width(innerW).Render(line2)
	}

	styledIcon := theme.StatusStyle(r.Status).Render(icon)
	left1 := fmt.Sprintf("%s%s %s", prefix, styledIcon, theme.NormalItem.Render(taskLabel))
	right1 := theme.Muted.Render(verStr)
	gap1 := maxInt(1, innerW-lipgloss.Width(left1)-lipgloss.Width(right1))
	line1 := left1 + strings.Repeat(" ", gap1) + right1

	var decisionPart string
	if r.Decision != nil && strings.TrimSpace(*r.Decision) != "" {
		decisionPart = render.RenderDecisionBadge(*r.Decision, theme)
	} else if r.CurrentStep != nil && strings.TrimSpace(*r.CurrentStep) != "" {
		decisionPart = theme.Info.Render(*r.CurrentStep)
	} else {
		decisionPart = theme.Muted.Render("-")
	}

	var cachePart string
	if r.TokenUsage != nil {
		cachePart = theme.CacheRateStyle(r.TokenUsage.CacheHitRate).Render(cacheStr)
	} else {
		cachePart = theme.Muted.Render("-")
	}

	timePart := theme.Muted.Render(render.FormatTimestampShort(r.Timestamps.CreatedAt))
	line2 := "    " + decisionPart + "  " + cachePart + "  " + timePart
	return line1, lipgloss.NewStyle().MaxWidth(innerW).Render(line2)
}

func formatCompactDecisionText(d string) string {
	switch strings.ToLower(strings.TrimSpace(d)) {
	case "adopt":
		return "ADOPT"
	case "keep", "keep_base":
		return "KEEP"
	case "rollback":
		return "ROLLBACK"
	default:
		return strings.ToUpper(strings.TrimSpace(d))
	}
}

// RenderDetail renders the right/bottom Runs detail pane (6-step bar + cache/models + subtabs + viewport).
func (t *RunsTab) RenderDetail() string {
	run, ok := t.SelectedRun()
	if !ok {
		if !t.loaded {
			return t.theme.Muted.Render("Loading run details...")
		}
		return t.theme.Muted.Render("Select a run to inspect live progress and steps.")
	}

	var detailPtr *api.RunDetailResponse
	if d, exists := t.details[run.RunID]; exists {
		detailPtr = &d
	}
	topHeader := t.buildTopHeader(run, detailPtr)
	topLines := lipgloss.Height(topHeader)
	vpHeight := maxInt(1, t.detailInnerHeight-topLines-1)
	if t.viewport.Height() != vpHeight || t.viewport.Width() != t.detailInnerWidth {
		t.viewport.SetWidth(t.detailInnerWidth)
		t.viewport.SetHeight(vpHeight)
	}
	divider := t.theme.Muted.Render(strings.Repeat("─", maxInt(1, t.detailInnerWidth)))
	return topHeader + "\n" + divider + "\n" + t.viewport.View()
}

func (t *RunsTab) buildTopHeader(run api.RunSummary, detail *api.RunDetailResponse) string {
	var steps []api.RunStepRecord
	if detail != nil {
		steps = detail.Steps
	}
	title := fmt.Sprintf(
		"%s  %s  %s  %s",
		render.RenderStatusBadge(run.Status, t.theme),
		t.theme.Title.Render(render.Truncate(run.TaskID, maxInt(12, t.detailInnerWidth-36))),
		t.theme.Muted.Render(formatVersionTransition(run.BaseHarnessVersion, run.FinalHarnessVersion)),
		renderOptionalDecision(run.Decision, t.theme),
	)
	progress := RenderStepProgressBar(run, steps, t.spinnerView, t.theme)
	wrappedProgress := lipgloss.NewStyle().Width(t.detailInnerWidth).Render(progress)
	cacheRow := RenderCacheAndModelsSummary(run, t.detailInnerWidth, t.theme)
	subTabRow := renderRunsSubTabBar(t.subTab, t.theme)
	return strings.Join([]string{title, wrappedProgress, cacheRow, subTabRow}, "\n")
}

func (t *RunsTab) syncViewportContent(resetTop bool) {
	run, ok := t.SelectedRun()
	if !ok {
		t.viewport.SetWidth(maxInt(1, t.detailInnerWidth))
		t.viewport.SetHeight(maxInt(1, t.detailInnerHeight))
		t.viewport.SetContent("")
		return
	}

	var detailPtr *api.RunDetailResponse
	if d, exists := t.details[run.RunID]; exists {
		detailPtr = &d
	}
	topHeader := t.buildTopHeader(run, detailPtr)
	t.topHeaderCache = topHeader
	vpHeight := maxInt(1, t.detailInnerHeight-lipgloss.Height(topHeader)-1)
	t.viewport.SetWidth(maxInt(1, t.detailInnerWidth))
	t.viewport.SetHeight(vpHeight)

	loading := t.loadingDetail[run.RunID]
	content := renderRunsSubTabContent(t.subTab, run, detailPtr, loading, t.detailInnerWidth, t.theme)
	t.viewport.SetContent(content)
	if resetTop {
		t.viewport.GotoTop()
	}
}

func renderRunsSubTabBar(active RunsSubTab, theme render.Theme) string {
	subs := AllRunsSubTabs()
	parts := make([]string, 0, len(subs)+1)
	for _, s := range subs {
		label := s.String()
		if s == active {
			parts = append(parts, theme.SubTabActive.Render("["+label+"]"))
		} else {
			parts = append(parts, theme.SubTabInactive.Render(label))
		}
	}
	parts = append(parts, theme.Muted.Render("([/])"))
	return strings.Join(parts, "  ")
}

// RenderStepProgressBar renders the 6-step recursive self-improvement progress bar:
// [✓ base] → [✓ propose] → [✓ probe] → [✓ compose:SYNTHESIZE] → [⠋ final] → [· reflect]
// When composeDecision == KEEP_BASE, final and reflect render as [– skip].
// On failed runs, the failing step renders in red as [✗ <step>].
func RenderStepProgressBar(
	run api.RunSummary,
	steps []api.RunStepRecord,
	spinnerFrame string,
	theme render.Theme,
) string {
	spin := strings.TrimSpace(spinnerFrame)
	if spin == "" {
		spin = "⠋"
	}

	states := computePhaseStates(run, steps)
	arrow := theme.Muted.Render(" → ")
	parts := make([]string, len(workflowPhases))
	for i, p := range workflowPhases {
		label := p.label
		if p.phase == api.PhaseCompose && run.ComposeDecision != nil && strings.TrimSpace(*run.ComposeDecision) != "" {
			label = fmt.Sprintf("%s:%s", p.label, strings.TrimSpace(*run.ComposeDecision))
		}

		switch states[i] {
		case stepStateDone:
			parts[i] = theme.StepDone.Render(fmt.Sprintf("[✓ %s]", label))
		case stepStateActive:
			parts[i] = theme.StepActive.Render(fmt.Sprintf("[%s %s]", spin, label))
		case stepStateSkipped:
			parts[i] = theme.StepSkipped.Render("[– skip]")
		case stepStateFailed:
			parts[i] = theme.StepFailed.Render(fmt.Sprintf("[✗ %s]", label))
		default:
			parts[i] = theme.StepPending.Render(fmt.Sprintf("[· %s]", label))
		}
	}
	return strings.Join(parts, arrow)
}

func computePhaseStates(run api.RunSummary, steps []api.RunStepRecord) [6]stepPhaseState {
	var states [6]stepPhaseState
	keepBase := isKeepBaseRun(run)

	switch run.Status {
	case api.RunStatusCompleted:
		for i := range states {
			if keepBase && i >= 4 {
				states[i] = stepStateSkipped
			} else {
				states[i] = stepStateDone
			}
		}
		return states

	case api.RunStatusRunning:
		curIdx := phaseIndexFromPointer(run.CurrentStep)
		if curIdx < 0 {
			curIdx = inferPhaseIndexFromSteps(steps)
			if curIdx < 0 {
				curIdx = 0
			}
		}
		for i := range states {
			switch {
			case i < curIdx:
				states[i] = stepStateDone
			case i == curIdx:
				states[i] = stepStateActive
			case keepBase && i >= 4:
				states[i] = stepStateSkipped
			default:
				states[i] = stepStatePending
			}
		}
		return states

	case api.RunStatusFailed:
		failIdx := phaseIndexFromPointer(run.CurrentStep)
		if failIdx < 0 {
			failIdx = inferPhaseIndexFromSteps(steps)
			if failIdx < 0 {
				failIdx = 0
			}
		}
		for i := range states {
			switch {
			case i < failIdx:
				states[i] = stepStateDone
			case i == failIdx:
				states[i] = stepStateFailed
			case keepBase && i >= 4:
				states[i] = stepStateSkipped
			default:
				states[i] = stepStatePending
			}
		}
		return states

	default:
		// queued or unknown: all pending
		return states
	}
}

func isKeepBaseRun(run api.RunSummary) bool {
	if run.ComposeDecision != nil && strings.TrimSpace(*run.ComposeDecision) == api.ComposeDecisionKeepBase {
		return true
	}
	return run.Status == api.RunStatusCompleted &&
		run.Decision != nil &&
		strings.TrimSpace(*run.Decision) == api.RunDecisionKeepBase &&
		run.ComposeDecision == nil
}

func phaseIndexFromPointer(step *string) int {
	if step == nil {
		return -1
	}
	switch strings.TrimSpace(*step) {
	case api.PhaseBaseRollout:
		return 0
	case api.PhasePropose, api.StepProposeINV, api.StepProposeDOM:
		return 1
	case api.PhaseProbe, api.StepProbeINV, api.StepProbeDOM:
		return 2
	case api.PhaseCompose:
		return 3
	case api.PhaseFinalRollout:
		return 4
	case api.PhaseReflect:
		return 5
	default:
		return -1
	}
}

func inferPhaseIndexFromSteps(steps []api.RunStepRecord) int {
	best := -1
	for _, s := range steps {
		name := s.StepName
		if idx := phaseIndexFromPointer(&name); idx > best {
			best = idx
		}
	}
	return best
}

// RenderCacheAndModelsSummary renders the effective models and prompt cache efficiency summary block.
func RenderCacheAndModelsSummary(run api.RunSummary, width int, theme render.Theme) string {
	_ = width
	var lines []string

	modelLine := fmt.Sprintf(
		"%s S:%s  I:%s  T:%d",
		theme.Label.Render("Models:"),
		theme.Value.Render(nonEmptyOrDash(run.EffectiveConfig.SolverModel)),
		theme.Value.Render(nonEmptyOrDash(run.EffectiveConfig.ImproverModel)),
		run.EffectiveConfig.MaxToolTurns,
	)
	lines = append(lines, modelLine)

	if run.TokenUsage == nil {
		lines = append(lines, theme.Label.Render("Cache Hit:")+" "+theme.Muted.Render("- (no token usage yet)"))
		return strings.Join(lines, "\n")
	}

	u := run.TokenUsage
	gauge := render.RenderCacheGauge(u.CacheHitRate, render.DefaultCacheBarWidth, theme)
	totalLine := fmt.Sprintf(
		"%s %s  Prompt:%s  Cached:%s  Output:%s  Thought:%s",
		theme.Label.Render("Cache Hit:"),
		gauge,
		render.FormatInt(u.PromptTokens),
		render.FormatInt(u.CachedContentTokens),
		render.FormatInt(u.OutputTokens),
		render.FormatInt(u.ThoughtTokens),
	)
	lines = append(lines, totalLine)

	if u.Solver != nil || u.Improver != nil {
		var parts []string
		if u.Solver != nil {
			parts = append(parts, formatRoleBreakdown("Solver", *u.Solver, theme))
		}
		if u.Improver != nil {
			parts = append(parts, formatRoleBreakdown("Improver", *u.Improver, theme))
		}
		lines = append(lines, strings.Join(parts, "  |  "))
	}

	return strings.Join(lines, "\n")
}

func formatRoleBreakdown(role string, u api.TokenUsageSummary, theme render.Theme) string {
	rate := theme.CacheRateStyle(u.CacheHitRate).Render(render.FormatPercent(u.CacheHitRate))
	return fmt.Sprintf(
		"%s %s (P:%s C:%s O:%s T:%s)",
		theme.Label.Render(role+":"),
		rate,
		render.FormatInt(u.PromptTokens),
		render.FormatInt(u.CachedContentTokens),
		render.FormatInt(u.OutputTokens),
		render.FormatInt(u.ThoughtTokens),
	)
}

func nonEmptyOrDash(s string) string {
	if strings.TrimSpace(s) == "" {
		return "-"
	}
	return s
}
