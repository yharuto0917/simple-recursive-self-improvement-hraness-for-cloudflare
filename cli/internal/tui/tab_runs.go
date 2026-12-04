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
	pinnedRunID       string
	details           map[string]api.RunDetailResponse
	loadingDetail     map[string]bool
	subTab            RunsSubTab
	viewport          viewport.Model
	listInnerWidth    int
	listInnerHeight   int
	detailInnerWidth  int
	detailInnerHeight int
	topHeader         string
	theme             render.Theme
	spinnerView       string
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
		listInnerWidth:    36,
		listInnerHeight:   20,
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

// SetSpinnerView updates the active spinner frame and refreshes only the top header.
func (t *RunsTab) SetSpinnerView(frame string) {
	trimmed := strings.TrimSpace(frame)
	if trimmed == "" || trimmed == t.spinnerView {
		return
	}
	t.spinnerView = trimmed
	t.syncTopHeaderOnly()
}

// SetSize persists inner list and detail dimensions, clamps list scroll offset, and resizes the viewport.
func (t *RunsTab) SetSize(listInnerW, listInnerH, detailInnerW, detailInnerH int) {
	t.listInnerWidth = maxInt(1, listInnerW)
	t.listInnerHeight = maxInt(1, listInnerH)
	t.detailInnerWidth = maxInt(1, detailInnerW)
	t.detailInnerHeight = maxInt(1, detailInnerH)
	t.clampListOffset()
	t.syncViewportContent(false)
}

// PinInitialRun keeps an initial run ID visible (even if outside the top 20 list)
// until the run appears in the list, fails to load, or the user manually moves selection.
func (t *RunsTab) PinInitialRun(runID string) {
	t.pinnedRunID = runID
	if runID != "" {
		t.syncViewportContent(true)
	}
}

// ClearPinnedRun clears the out-of-list pinned run and refreshes the detail pane.
func (t *RunsTab) ClearPinnedRun() {
	if t.pinnedRunID == "" {
		return
	}
	t.pinnedRunID = ""
	t.syncViewportContent(true)
}

// SetRuns replaces the runs list while preserving selection (or selecting preferredRunID if found).
// Returns the currently selected runID, whether the selected runID changed, and whether preferredRunID was matched.
func (t *RunsTab) SetRuns(runs []api.RunSummary, preferredRunID string) (string, bool) {
	return t.setRunsInternal(runs, preferredRunID, "", false)
}

// SetRunsAndPrepareLoading coalesces updating the runs list and marking a loading state into a single viewport rebuild.
func (t *RunsTab) SetRunsAndPrepareLoading(runs []api.RunSummary, preferredRunID string, inFlightRunID string) (string, bool) {
	return t.setRunsInternal(runs, preferredRunID, inFlightRunID, true)
}

func (t *RunsTab) setRunsInternal(runs []api.RunSummary, preferredRunID string, inFlightRunID string, coalesceLoading bool) (string, bool) {
	prevID := t.SelectedRunID()
	t.runs = make([]api.RunSummary, len(runs))
	copy(t.runs, runs)
	t.loaded = true

	if len(t.runs) == 0 {
		t.selected = 0
		t.listOffset = 0
		curID := t.SelectedRunID()
		t.syncViewportContent(curID != prevID)
		return curID, curID != prevID
	}

	nextIdx := -1
	if preferredRunID != "" {
		for i, r := range t.runs {
			if r.RunID == preferredRunID {
				nextIdx = i
				t.pinnedRunID = ""
				break
			}
		}
	}

	// If pinnedRunID is active and still outside the list, keep displaying its detail until manual navigation.
	if nextIdx < 0 && t.pinnedRunID != "" {
		for i, r := range t.runs {
			if r.RunID == t.pinnedRunID {
				nextIdx = i
				t.pinnedRunID = ""
				break
			}
		}
		if nextIdx < 0 {
			// Still pinned outside top-N; keep list cursor at 0 without discarding pinned detail.
			t.selected = 0
			t.clampListOffset()
			t.syncViewportContent(false)
			return t.pinnedRunID, t.pinnedRunID != prevID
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
	t.clampListOffset()
	curID := t.runs[t.selected].RunID
	changed := curID != prevID
	if coalesceLoading && curID != "" && !t.HasDetail(curID) && inFlightRunID == curID {
		t.loadingDetail[curID] = true
	}
	t.syncViewportContent(changed)
	return curID, changed
}

// SetDetail caches a loaded RunDetailResponse, clears its loading flag, and rebuilds the viewport once if selected.
func (t *RunsTab) SetDetail(runID string, detail api.RunDetailResponse) {
	t.details[runID] = detail
	delete(t.loadingDetail, runID)
	if t.SelectedRunID() == runID {
		t.syncViewportContent(false)
	}
}

// SetLoadingDetail marks whether a detail fetch for runID is currently in progress.
// Avoids redundant viewport rebuilds when cached detail already exists or state did not change.
func (t *RunsTab) SetLoadingDetail(runID string, loading bool) {
	prev := t.loadingDetail[runID]
	if loading {
		t.loadingDetail[runID] = true
	} else {
		delete(t.loadingDetail, runID)
	}
	if prev != loading && t.SelectedRunID() == runID && !t.HasDetail(runID) {
		t.syncViewportContent(false)
	}
}

// IsLoadingDetail reports whether runID currently has an active loading indicator.
func (t RunsTab) IsLoadingDetail(runID string) bool {
	return t.loadingDetail[runID]
}

// HasDetail reports whether a RunDetailResponse is cached for runID.
func (t RunsTab) HasDetail(runID string) bool {
	_, ok := t.details[runID]
	return ok
}

// SelectedRun returns the currently active RunSummary (including an out-of-list pinned initial run).
func (t RunsTab) SelectedRun() (api.RunSummary, bool) {
	if t.pinnedRunID != "" {
		if d, ok := t.details[t.pinnedRunID]; ok {
			return d.RunSummary, true
		}
		return api.RunSummary{RunID: t.pinnedRunID, TaskID: t.pinnedRunID}, true
	}
	if len(t.runs) == 0 || t.selected < 0 || t.selected >= len(t.runs) {
		return api.RunSummary{}, false
	}
	return t.runs[t.selected], true
}

// SelectedRunID returns the RunID of the selected run, or empty string when none exist.
func (t RunsTab) SelectedRunID() string {
	r, ok := t.SelectedRun()
	if !ok {
		return ""
	}
	return r.RunID
}

// IsSelectedActive reports whether the currently selected run is queued or running.
func (t RunsTab) IsSelectedActive() bool {
	r, ok := t.SelectedRun()
	if !ok {
		return false
	}
	return r.Status == api.RunStatusRunning || r.Status == api.RunStatusQueued
}

// MoveSelection moves the runs list cursor by delta and reports (selectedRunID, changed).
func (t *RunsTab) MoveSelection(delta int) (string, bool) {
	if len(t.runs) == 0 {
		return t.SelectedRunID(), false
	}
	if t.pinnedRunID != "" {
		t.pinnedRunID = ""
		next := 0
		if delta > 0 && len(t.runs) > 1 {
			next = minInt(delta, len(t.runs)-1)
		}
		t.selected = next
		t.clampListOffset()
		t.syncViewportContent(true)
		return t.runs[t.selected].RunID, true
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
	t.clampListOffset()
	changed := next != prev
	if changed {
		t.syncViewportContent(true)
	}
	return t.runs[t.selected].RunID, changed
}

// ListOffset returns the current scroll window start index (for testing/inspection).
func (t RunsTab) ListOffset() int {
	return t.listOffset
}

func (t *RunsTab) clampListOffset() {
	if len(t.runs) == 0 {
		t.listOffset = 0
		return
	}
	maxVisible := visibleListItemCount(t.listInnerHeight)
	if t.selected < t.listOffset {
		t.listOffset = t.selected
	}
	if t.selected >= t.listOffset+maxVisible {
		t.listOffset = t.selected - maxVisible + 1
	}
	maxOffset := maxInt(0, len(t.runs)-maxVisible)
	if t.listOffset > maxOffset {
		t.listOffset = maxOffset
	}
	if t.listOffset < 0 {
		t.listOffset = 0
	}
}

func visibleListItemCount(innerH int) int {
	availRows := maxInt(2, innerH-1)
	const rowsPerItem = 2
	return maxInt(1, availRows/rowsPerItem)
}

// SubTab returns the currently active Runs detail subtab.
func (t RunsTab) SubTab() RunsSubTab {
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

// RenderList renders the left/top Runs list pane content purely without mutating state.
func (t RunsTab) RenderList(innerW, innerH int) string {
	var b strings.Builder
	b.WriteString(t.theme.SectionTitle.Render(render.TruncateWidth(fmt.Sprintf("Runs (%d)", len(t.runs)), innerW)))
	b.WriteString("\n")

	if !t.loaded {
		b.WriteString(t.theme.Muted.Render(render.TruncateWidth("Loading runs...", innerW)))
		return b.String()
	}
	if len(t.runs) == 0 {
		b.WriteString(t.theme.Muted.Render(render.TruncateWidth("No runs found.", innerW)))
		return b.String()
	}

	maxVisible := visibleListItemCount(innerH)
	start := t.listOffset
	if start < 0 {
		start = 0
	}
	if start >= len(t.runs) {
		start = maxInt(0, len(t.runs)-1)
	}
	end := minInt(len(t.runs), start+maxVisible)
	for i := start; i < end; i++ {
		r := t.runs[i]
		isSelected := t.pinnedRunID == "" && i == t.selected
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

	prefixW := lipgloss.Width(prefix)
	iconW := lipgloss.Width(icon)
	verW := lipgloss.Width(verStr)
	taskBudget := maxInt(4, innerW-prefixW-iconW-1-verW-1)
	taskLabel := render.TruncateWidth(r.TaskID, taskBudget)

	hasUsage := r.TokenUsage.HasUsage()
	cacheStr := "-"
	if hasUsage {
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
		gap := maxInt(1, innerW-lipgloss.Width(raw1)-verW)
		line1 := render.TruncateWidth(raw1+strings.Repeat(" ", gap)+verStr, innerW)
		raw2 := fmt.Sprintf("    %s  %s", decisionStr, cacheStr)
		line2 := render.TruncateWidth(raw2, innerW)
		return theme.SelectedItem.Width(innerW).MaxWidth(innerW).Render(line1),
			theme.SelectedItem.Width(innerW).MaxWidth(innerW).Render(line2)
	}

	styledIcon := theme.StatusStyle(r.Status).Render(icon)
	left1 := fmt.Sprintf("%s%s %s", prefix, styledIcon, theme.NormalItem.Render(taskLabel))
	right1 := theme.Muted.Render(verStr)
	gap1 := maxInt(1, innerW-lipgloss.Width(left1)-lipgloss.Width(right1))
	line1 := lipgloss.NewStyle().MaxWidth(innerW).Render(left1 + strings.Repeat(" ", gap1) + right1)

	var decisionPart string
	if r.Decision != nil && strings.TrimSpace(*r.Decision) != "" {
		decisionPart = render.RenderDecisionBadge(*r.Decision, theme)
	} else if r.CurrentStep != nil && strings.TrimSpace(*r.CurrentStep) != "" {
		decisionPart = theme.Info.Render(*r.CurrentStep)
	} else {
		decisionPart = theme.Muted.Render("-")
	}

	var cachePart string
	if hasUsage {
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

// RenderDetail renders the right/bottom Runs detail pane purely without mutating state.
func (t RunsTab) RenderDetail() string {
	if _, ok := t.SelectedRun(); !ok {
		if !t.loaded {
			return t.theme.Muted.Render("Loading run details...")
		}
		return t.theme.Muted.Render("Select a run to inspect live progress and steps.")
	}

	divider := t.theme.Muted.Render(strings.Repeat("─", maxInt(1, t.detailInnerWidth)))
	return t.topHeader + "\n" + divider + "\n" + t.viewport.View()
}

func (t RunsTab) buildTopHeader(run api.RunSummary, detail *api.RunDetailResponse) string {
	var steps []api.RunStepRecord
	if detail != nil {
		steps = detail.Steps
	}

	statusBadge := render.RenderStatusBadge(run.Status, t.theme)
	verBadge := t.theme.Muted.Render(formatVersionTransition(run.BaseHarnessVersion, run.FinalHarnessVersion))
	decBadge := renderOptionalDecision(run.Decision, t.theme)
	fixedW := lipgloss.Width(statusBadge) + lipgloss.Width(verBadge) + lipgloss.Width(decBadge) + 6
	taskBudget := maxInt(8, t.detailInnerWidth-fixedW)
	title := lipgloss.NewStyle().MaxWidth(t.detailInnerWidth).Render(fmt.Sprintf(
		"%s  %s  %s  %s",
		statusBadge,
		t.theme.Title.Render(render.TruncateWidth(run.TaskID, taskBudget)),
		verBadge,
		decBadge,
	))

	progress := RenderStepProgressBar(run, steps, t.spinnerView, t.theme)
	wrappedProgress := lipgloss.NewStyle().Width(t.detailInnerWidth).Render(progress)
	cacheRow := RenderCacheAndModelsSummary(run, t.detailInnerWidth, t.theme)
	subTabRow := lipgloss.NewStyle().Width(t.detailInnerWidth).Render(renderRunsSubTabBar(t.subTab, t.theme))
	return strings.Join([]string{title, wrappedProgress, cacheRow, subTabRow}, "\n")
}

func (t *RunsTab) syncTopHeaderOnly() {
	run, ok := t.SelectedRun()
	if !ok {
		return
	}
	var detailPtr *api.RunDetailResponse
	if d, exists := t.details[run.RunID]; exists {
		detailPtr = &d
	}
	rawHeader := t.buildTopHeader(run, detailPtr)
	clampedHeader, vpHeight := fitDetailHeaderAndViewport(rawHeader, t.detailInnerHeight)
	t.topHeader = clampedHeader
	if t.viewport.Width() != t.detailInnerWidth || t.viewport.Height() != vpHeight {
		t.viewport.SetWidth(maxInt(1, t.detailInnerWidth))
		t.viewport.SetHeight(vpHeight)
	}
}

func (t *RunsTab) syncViewportContent(resetTop bool) {
	run, ok := t.SelectedRun()
	if !ok {
		t.topHeader = ""
		t.viewport.SetWidth(maxInt(1, t.detailInnerWidth))
		t.viewport.SetHeight(maxInt(1, t.detailInnerHeight))
		t.viewport.SetContent("")
		return
	}

	var detailPtr *api.RunDetailResponse
	if d, exists := t.details[run.RunID]; exists {
		detailPtr = &d
	}
	rawHeader := t.buildTopHeader(run, detailPtr)
	clampedHeader, vpHeight := fitDetailHeaderAndViewport(rawHeader, t.detailInnerHeight)
	t.topHeader = clampedHeader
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
// When composeDecision == KEEP_BASE or decision == keep_base, final and reflect render as [– skip].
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
			parts[i] = theme.StepActive.Render("[") +
				theme.StepActive.Render(spin) +
				theme.StepActive.Render(" "+label+"]")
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
			recIdx := inferPhaseIndexFromSteps(steps)
			if recIdx < 0 {
				curIdx = 0
			} else {
				curIdx = minInt(recIdx+1, len(states)-1)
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
			recIdx := inferPhaseIndexFromSteps(steps)
			if recIdx < 0 {
				// Pre-step dispatch/init failure before a phase was recorded: all 6 pending.
				return states
			}
			failIdx = minInt(recIdx+1, len(states)-1)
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
	return run.Decision != nil && strings.TrimSpace(*run.Decision) == api.RunDecisionKeepBase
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

// RenderCacheAndModelsSummary renders the effective models and prompt cache efficiency summary block,
// guaranteeing that every output line fits strictly within width display columns.
func RenderCacheAndModelsSummary(run api.RunSummary, width int, theme render.Theme) string {
	width = maxInt(1, width)
	var lines []string

	solver := nonEmptyOrDash(run.EffectiveConfig.SolverModel)
	improver := nonEmptyOrDash(run.EffectiveConfig.ImproverModel)
	turnsPart := fmt.Sprintf("T:%d", run.EffectiveConfig.MaxToolTurns)
	modelLine := fmt.Sprintf(
		"%s S:%s  I:%s  %s",
		theme.Label.Render("Models:"),
		theme.Value.Render(solver),
		theme.Value.Render(improver),
		turnsPart,
	)
	if lipgloss.Width(modelLine) > width {
		// Compact model names preserving T:<turns>.
		fixedOverhead := len("Models: S:  I:  ") + len(turnsPart)
		availModels := width - fixedOverhead
		if availModels >= 4 {
			maxModel := availModels / 2
			modelLine = fmt.Sprintf(
				"%s S:%s  I:%s  %s",
				theme.Label.Render("Models:"),
				theme.Value.Render(render.TruncateWidth(solver, maxModel)),
				theme.Value.Render(render.TruncateWidth(improver, maxModel)),
				turnsPart,
			)
		} else {
			modelLine = lipgloss.NewStyle().Width(width).Render(modelLine)
		}
	}
	lines = append(lines, lipgloss.NewStyle().MaxWidth(width).Render(modelLine))

	if !run.TokenUsage.HasUsage() {
		noUsage := theme.Label.Render("Cache Hit:") + " " + theme.Muted.Render("- (no token usage yet)")
		lines = append(lines, lipgloss.NewStyle().MaxWidth(width).Render(noUsage))
		return strings.Join(lines, "\n")
	}

	u := run.TokenUsage
	gauge := render.RenderCacheGauge(u.CacheHitRate, render.DefaultCacheBarWidth, theme)
	cachePrefix := fmt.Sprintf("%s %s", theme.Label.Render("Cache Hit:"), gauge)
	tokenStats := fmt.Sprintf(
		"Prompt:%s  Cached:%s  Output:%s  Thought:%s",
		render.FormatInt(u.PromptTokens),
		render.FormatInt(u.CachedContentTokens),
		render.FormatInt(u.OutputTokens),
		render.FormatInt(u.ThoughtTokens),
	)
	totalLine := cachePrefix + "  " + tokenStats
	if lipgloss.Width(totalLine) <= width {
		lines = append(lines, totalLine)
	} else {
		lines = append(lines, lipgloss.NewStyle().MaxWidth(width).Render(cachePrefix))
		lines = append(lines, lipgloss.NewStyle().Width(width).Render(tokenStats))
	}

	hasSolver := u.Solver.HasUsage()
	hasImprover := u.Improver.HasUsage()
	if hasSolver || hasImprover {
		var parts []string
		if hasSolver {
			parts = append(parts, formatRoleBreakdown("Solver", *u.Solver, theme))
		}
		if hasImprover {
			parts = append(parts, formatRoleBreakdown("Improver", *u.Improver, theme))
		}
		joined := strings.Join(parts, "  |  ")
		if lipgloss.Width(joined) <= width {
			lines = append(lines, joined)
		} else {
			for _, part := range parts {
				lines = append(lines, lipgloss.NewStyle().Width(width).Render(part))
			}
		}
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
