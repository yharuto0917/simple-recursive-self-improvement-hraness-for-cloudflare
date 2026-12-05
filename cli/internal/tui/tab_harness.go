package tui

import (
	"fmt"
	"sort"
	"strings"

	"charm.land/bubbles/v2/viewport"
	"charm.land/lipgloss/v2"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/render"
)

// HarnessTab owns state, version selection, 5 subtabs, and viewport rendering for [2] Harness.
type HarnessTab struct {
	resp              api.HarnessResponse
	loaded            bool
	candidates        map[string]api.ToolCandidate
	candidatesLoaded  bool
	selected          int
	listOffset        int
	subTab            HarnessSubTab
	viewport          viewport.Model
	listInnerWidth    int
	listInnerHeight   int
	detailInnerWidth  int
	detailInnerHeight int
	topHeader         string
	theme             render.Theme
}

// NewHarnessTab initializes the Harness tab with a soft-wrapping viewport.
func NewHarnessTab(theme render.Theme) HarnessTab {
	vp := viewport.New(viewport.WithWidth(60), viewport.WithHeight(16))
	vp.SoftWrap = true
	return HarnessTab{
		subTab:            HarnessSubDiff,
		viewport:          vp,
		listInnerWidth:    36,
		listInnerHeight:   20,
		detailInnerWidth:  60,
		detailInnerHeight: 20,
		theme:             theme,
	}
}

// SetTheme updates the theme and refreshes rendered viewport content.
func (t *HarnessTab) SetTheme(theme render.Theme) {
	t.theme = theme
	t.syncViewportContent(false)
}

// SetSize persists inner list and detail dimensions, clamps list scroll offset, and resizes the viewport.
func (t *HarnessTab) SetSize(listInnerW, listInnerH, detailInnerW, detailInnerH int) {
	t.listInnerWidth = maxInt(1, listInnerW)
	t.listInnerHeight = maxInt(1, listInnerH)
	t.detailInnerWidth = maxInt(1, detailInnerW)
	t.detailInnerHeight = maxInt(1, detailInnerH)
	t.clampListOffset()
	t.syncViewportContent(false)
}

// SetData updates the harness versions payload while preserving selected version number when possible.
func (t *HarnessTab) SetData(resp api.HarnessResponse) {
	prevVer := -1
	if v, ok := t.SelectedVersion(); ok {
		prevVer = v.Version
	}

	t.resp = resp
	t.loaded = true

	if len(t.resp.Versions) == 0 {
		t.selected = 0
		t.listOffset = 0
		t.syncViewportContent(true)
		return
	}

	nextIdx := -1
	if prevVer >= 0 {
		for i, v := range t.resp.Versions {
			if v.Version == prevVer {
				nextIdx = i
				break
			}
		}
	}
	if nextIdx < 0 {
		nextIdx = 0
		for i, v := range t.resp.Versions {
			if v.IsActive {
				nextIdx = i
				break
			}
		}
	}
	t.selected = nextIdx
	t.clampListOffset()
	changed := prevVer < 0 || t.resp.Versions[t.selected].Version != prevVer
	t.syncViewportContent(changed)
}

// SetToolCandidates updates the active graduation candidate metadata and refreshes the Tools subtab.
func (t *HarnessTab) SetToolCandidates(resp api.ToolCandidatesResponse) {
	next := make(map[string]api.ToolCandidate, len(resp.Candidates))
	for _, c := range resp.Candidates {
		next[c.Name] = c
	}
	t.candidates = next
	t.candidatesLoaded = true
	if t.subTab == HarnessSubTools {
		t.syncViewportContent(false)
	}
}

// CandidatesLoaded reports whether tool graduation candidates have been fetched for the current view.
func (t HarnessTab) CandidatesLoaded() bool {
	return t.candidatesLoaded
}

// MarkToolCandidatesStale clears the loaded flag so the next visit to the Tools subtab fetches fresh data.
func (t *HarnessTab) MarkToolCandidatesStale() {
	t.candidatesLoaded = false
}

// ActiveVersion returns the currently active harness version, or 0 if not yet loaded.
func (t HarnessTab) ActiveVersion() int {
	if !t.loaded {
		return 0
	}
	return t.resp.Current.Version
}

// SelectedVersion returns the highlighted HarnessVersionSummary, if present.
func (t HarnessTab) SelectedVersion() (api.HarnessVersionSummary, bool) {
	if !t.loaded || len(t.resp.Versions) == 0 || t.selected < 0 || t.selected >= len(t.resp.Versions) {
		return api.HarnessVersionSummary{}, false
	}
	return t.resp.Versions[t.selected], true
}

// ListOffset returns the current scroll window start index.
func (t HarnessTab) ListOffset() int {
	return t.listOffset
}

// MoveSelection moves the version cursor by delta.
func (t *HarnessTab) MoveSelection(delta int) {
	if len(t.resp.Versions) == 0 {
		return
	}
	prev := t.selected
	next := prev + delta
	if next < 0 {
		next = 0
	}
	if next >= len(t.resp.Versions) {
		next = len(t.resp.Versions) - 1
	}
	if next != prev {
		t.selected = next
		t.clampListOffset()
		t.syncViewportContent(true)
	}
}

func (t *HarnessTab) clampListOffset() {
	if len(t.resp.Versions) == 0 {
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
	maxOffset := maxInt(0, len(t.resp.Versions)-maxVisible)
	if t.listOffset > maxOffset {
		t.listOffset = maxOffset
	}
	if t.listOffset < 0 {
		t.listOffset = 0
	}
}

// SubTab returns the active Harness detail subtab.
func (t HarnessTab) SubTab() HarnessSubTab {
	return t.subTab
}

// SetSubTab activates a specific Harness detail subtab and resets scroll.
func (t *HarnessTab) SetSubTab(sub HarnessSubTab) {
	if t.subTab == sub {
		return
	}
	t.subTab = sub
	t.syncViewportContent(true)
}

// NextSubTab switches to the next Harness subtab.
func (t *HarnessTab) NextSubTab() {
	t.subTab = t.subTab.Next()
	t.syncViewportContent(true)
}

// PrevSubTab switches to the previous Harness subtab.
func (t *HarnessTab) PrevSubTab() {
	t.subTab = t.subTab.Prev()
	t.syncViewportContent(true)
}

// ScrollLines scrolls the detail viewport vertically by delta lines.
func (t *HarnessTab) ScrollLines(delta int) {
	if delta > 0 {
		t.viewport.ScrollDown(delta)
	} else if delta < 0 {
		t.viewport.ScrollUp(-delta)
	}
}

// PageUp scrolls the detail viewport up one page.
func (t *HarnessTab) PageUp() {
	t.viewport.PageUp()
}

// PageDown scrolls the detail viewport down one page.
func (t *HarnessTab) PageDown() {
	t.viewport.PageDown()
}

// HalfPageUp scrolls the detail viewport up half a page.
func (t *HarnessTab) HalfPageUp() {
	t.viewport.HalfPageUp()
}

// HalfPageDown scrolls the detail viewport down half a page.
func (t *HarnessTab) HalfPageDown() {
	t.viewport.HalfPageDown()
}

// RenderList renders the left/top version history list pane content purely without mutating state.
func (t HarnessTab) RenderList(innerW, innerH int) string {
	var b strings.Builder
	total := len(t.resp.Versions)
	if t.resp.TotalVersions > total {
		total = t.resp.TotalVersions
	}
	b.WriteString(t.theme.SectionTitle.Render(render.TruncateWidth(fmt.Sprintf("Harness Versions (%d)", total), innerW)))
	b.WriteString("\n")

	if !t.loaded {
		b.WriteString(t.theme.Muted.Render(render.TruncateWidth("Loading harness history...", innerW)))
		return b.String()
	}
	if len(t.resp.Versions) == 0 {
		b.WriteString(t.theme.Muted.Render(render.TruncateWidth("No harness versions found.", innerW)))
		return b.String()
	}

	maxVisible := visibleListItemCount(innerH)
	start := t.listOffset
	if start < 0 {
		start = 0
	}
	if start >= len(t.resp.Versions) {
		start = maxInt(0, len(t.resp.Versions)-1)
	}
	end := minInt(len(t.resp.Versions), start+maxVisible)
	for i := start; i < end; i++ {
		v := t.resp.Versions[i]
		line1, line2 := formatHarnessVersionItem(v, innerW, i == t.selected, t.theme)
		b.WriteString(line1)
		b.WriteString("\n")
		b.WriteString(line2)
		if i < end-1 {
			b.WriteString("\n")
		}
	}
	return b.String()
}

func formatHarnessVersionItem(v api.HarnessVersionSummary, innerW int, selected bool, theme render.Theme) (string, string) {
	prefix := "  "
	if selected {
		prefix = "▸ "
	}

	tag := ""
	switch {
	case v.IsActive:
		tag = "(active)"
	case v.Version == 1 && v.ParentVersion == nil:
		tag = "(seed)"
	}

	editsLabel := fmt.Sprintf("%d edits", len(v.Edits))
	if len(v.Edits) == 1 {
		editsLabel = "1 edit"
	}

	srcLabel := "seed"
	if v.SourceRunID != nil && strings.TrimSpace(*v.SourceRunID) != "" {
		srcLabel = render.TruncateWidth(*v.SourceRunID, 12)
	}
	tsLabel := render.FormatTimestampShort(v.CreatedAt)

	if selected {
		raw1 := fmt.Sprintf("%sv%d", prefix, v.Version)
		if tag != "" {
			raw1 += " " + tag
		}
		gap := maxInt(1, innerW-lipgloss.Width(raw1)-lipgloss.Width(editsLabel))
		line1 := render.TruncateWidth(raw1+strings.Repeat(" ", gap)+editsLabel, innerW)
		raw2 := fmt.Sprintf("  %s  %s", srcLabel, tsLabel)
		line2 := render.TruncateWidth(raw2, innerW)
		return theme.SelectedItem.Width(innerW).MaxWidth(innerW).Render(line1),
			theme.SelectedItem.Width(innerW).MaxWidth(innerW).Render(line2)
	}

	left1 := prefix + theme.Title.Render(fmt.Sprintf("v%d", v.Version))
	if tag != "" {
		if v.IsActive {
			left1 += " " + theme.Success.Render(tag)
		} else {
			left1 += " " + theme.Muted.Render(tag)
		}
	}
	right1 := theme.Muted.Render(editsLabel)
	gap1 := maxInt(1, innerW-lipgloss.Width(left1)-lipgloss.Width(right1))
	line1 := lipgloss.NewStyle().MaxWidth(innerW).Render(left1 + strings.Repeat(" ", gap1) + right1)

	line2 := theme.Muted.Render(render.TruncateWidth(fmt.Sprintf("  %s  %s", srcLabel, tsLabel), innerW))
	return line1, line2
}

// RenderDetail renders the right/bottom Harness detail pane purely without mutating state.
func (t HarnessTab) RenderDetail() string {
	if _, ok := t.SelectedVersion(); !ok {
		if !t.loaded {
			return t.theme.Muted.Render("Loading harness details...")
		}
		return t.theme.Muted.Render("Select a harness version to inspect diff, system prompt, skills, hooks, and tools.")
	}

	divider := t.theme.Muted.Render(strings.Repeat("─", maxInt(1, t.detailInnerWidth)))
	return t.topHeader + "\n" + divider + "\n" + t.viewport.View()
}

func (t HarnessTab) buildTopHeader(v api.HarnessVersionSummary) string {
	var badges []string
	badges = append(badges, t.theme.Title.Render(fmt.Sprintf("Harness v%d", v.Version)))
	if v.IsActive {
		badges = append(badges, t.theme.Success.Render("(active)"))
	} else if v.Version == 1 && v.ParentVersion == nil {
		badges = append(badges, t.theme.Muted.Render("(seed)"))
	}
	if v.ParentVersion != nil {
		badges = append(badges, t.theme.Muted.Render(fmt.Sprintf("parent:v%d", *v.ParentVersion)))
	}
	if v.SourceRunID != nil && strings.TrimSpace(*v.SourceRunID) != "" {
		badges = append(badges, t.theme.HeaderMeta.Render("run:"+*v.SourceRunID))
	}
	badges = append(badges, t.theme.Muted.Render(render.FormatTimestamp(v.CreatedAt)))

	line1 := lipgloss.NewStyle().MaxWidth(t.detailInnerWidth).Render(strings.Join(badges, "  "))
	line2 := lipgloss.NewStyle().Width(t.detailInnerWidth).Render(renderHarnessSubTabBar(t.subTab, t.theme))
	return line1 + "\n" + line2
}

func (t *HarnessTab) syncViewportContent(resetTop bool) {
	v, ok := t.SelectedVersion()
	if !ok {
		t.topHeader = ""
		t.viewport.SetWidth(maxInt(1, t.detailInnerWidth))
		t.viewport.SetHeight(maxInt(1, t.detailInnerHeight))
		t.viewport.SetContent("")
		return
	}
	rawHeader := t.buildTopHeader(v)
	clampedHeader, vpHeight := fitDetailHeaderAndViewport(rawHeader, t.detailInnerHeight)
	t.topHeader = clampedHeader
	t.viewport.SetWidth(maxInt(1, t.detailInnerWidth))
	t.viewport.SetHeight(vpHeight)

	tree := resolveHarnessTree(v, t.resp.Current)
	content := renderHarnessSubTabContent(t.subTab, v, tree, t.candidates, t.candidatesLoaded, t.theme)
	t.viewport.SetContent(content)
	if resetTop {
		t.viewport.GotoTop()
	}
}

func resolveHarnessTree(v api.HarnessVersionSummary, current api.CurrentHarnessInfo) *api.HarnessTree {
	if v.Harness != nil {
		return v.Harness
	}
	if v.Version == current.Version {
		copied := current.Harness
		return &copied
	}
	return nil
}

func renderHarnessSubTabBar(active HarnessSubTab, theme render.Theme) string {
	subs := AllHarnessSubTabs()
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

func renderHarnessSubTabContent(
	sub HarnessSubTab,
	v api.HarnessVersionSummary,
	tree *api.HarnessTree,
	candidates map[string]api.ToolCandidate,
	candidatesLoaded bool,
	theme render.Theme,
) string {
	switch sub {
	case HarnessSubDiff:
		return renderHarnessDiffContent(v, theme)
	case HarnessSubSystem:
		return renderHarnessSystemContent(tree, theme)
	case HarnessSubSkills:
		return renderHarnessSkillsContent(tree, theme)
	case HarnessSubHooks:
		return renderHarnessHooksContent(tree, theme)
	case HarnessSubTools:
		return renderHarnessToolsContent(v, tree, candidates, candidatesLoaded, theme)
	default:
		return renderHarnessDiffContent(v, theme)
	}
}

func renderHarnessDiffContent(v api.HarnessVersionSummary, theme render.Theme) string {
	var b strings.Builder
	b.WriteString(theme.SectionTitle.Render("Diff (editsMd)"))
	b.WriteString("\n")
	b.WriteString(render.RenderDiff(v.EditsMd, theme))
	b.WriteString("\n")
	if len(v.Edits) > 0 {
		b.WriteString("\n")
		writeHarnessEditsList(&b, v.Edits, theme)
	}
	return strings.TrimRight(b.String(), "\n")
}

func renderHarnessSystemContent(tree *api.HarnessTree, theme render.Theme) string {
	if tree == nil {
		return theme.Muted.Render("Harness snapshot unavailable for this version (fetch with includeHarness=true).")
	}

	chars := api.UTF16Len(tree.System)
	ratio := float64(chars) / float64(api.MaxSystemChars)
	gauge := renderLimitGauge(chars, api.MaxSystemChars, "chars", ratio, theme)

	var b strings.Builder
	b.WriteString(theme.SectionTitle.Render("System Prompt"))
	b.WriteString("  ")
	b.WriteString(gauge)
	b.WriteString("\n\n")
	if strings.TrimSpace(tree.System) == "" {
		b.WriteString(theme.Muted.Render("(empty system prompt)"))
	} else {
		b.WriteString(theme.Value.Render(tree.System))
	}
	return b.String()
}

func renderHarnessSkillsContent(tree *api.HarnessTree, theme render.Theme) string {
	if tree == nil {
		return theme.Muted.Render("Harness snapshot unavailable for this version (fetch with includeHarness=true).")
	}

	names := make([]string, 0, len(tree.Skills))
	totalChars := 0
	for name, sk := range tree.Skills {
		names = append(names, name)
		totalChars += api.UTF16Len(sk.Description) + api.UTF16Len(sk.Body)
	}
	sort.Strings(names)

	ratio := float64(totalChars) / float64(api.MaxSkillsTotalChars)
	gauge := renderLimitGauge(totalChars, api.MaxSkillsTotalChars, "chars", ratio, theme)

	var b strings.Builder
	b.WriteString(theme.SectionTitle.Render(fmt.Sprintf("Skills (%d)", len(names))))
	b.WriteString("  ")
	b.WriteString(gauge)
	b.WriteString("\n")

	if len(names) == 0 {
		b.WriteString("\n")
		b.WriteString(theme.Muted.Render("No skills defined in this harness version."))
		return b.String()
	}

	for _, name := range names {
		sk := tree.Skills[name]
		skChars := api.UTF16Len(sk.Description) + api.UTF16Len(sk.Body)
		b.WriteString("\n")
		b.WriteString(theme.Accent.Render("## " + name))
		b.WriteString("  ")
		b.WriteString(theme.Muted.Render(fmt.Sprintf("(%s chars)", render.FormatInt(skChars))))
		b.WriteString("\n")
		b.WriteString(theme.Label.Render("Description: "))
		b.WriteString(theme.Value.Render(sk.Description))
		b.WriteString("\n")
		b.WriteString(theme.Value.Render(sk.Body))
		b.WriteString("\n")
	}
	return strings.TrimRight(b.String(), "\n")
}

func renderHarnessHooksContent(tree *api.HarnessTree, theme render.Theme) string {
	if tree == nil {
		return theme.Muted.Render("Harness snapshot unavailable for this version (fetch with includeHarness=true).")
	}

	var b strings.Builder
	b.WriteString(theme.SectionTitle.Render(fmt.Sprintf("Declarative Hooks (%d)", len(tree.Hooks))))
	b.WriteString("\n")

	if len(tree.Hooks) == 0 {
		b.WriteString("\n")
		b.WriteString(theme.Muted.Render("No declarative hooks defined in this harness version."))
		return b.String()
	}

	for _, h := range tree.Hooks {
		b.WriteString("\n")
		b.WriteString(theme.Accent.Render(h.ID))
		b.WriteString("  ")
		b.WriteString(theme.Info.Render("[" + h.Event + "]"))
		b.WriteString("\n")

		switch h.Event {
		case api.HookEventBeforeFinish:
			if len(h.RequireToolCalled) > 0 {
				writeKV(&b, "Require Tools", strings.Join(h.RequireToolCalled, ", "), theme)
			}
			if len(h.RequireArtifactNames) > 0 {
				writeKV(&b, "Require Files", strings.Join(h.RequireArtifactNames, ", "), theme)
			}
			if h.RequireJSONKeys != nil {
				writeKV(
					&b,
					"Require JSON",
					fmt.Sprintf("%s: [%s]", h.RequireJSONKeys.Artifact, strings.Join(h.RequireJSONKeys.Keys, ", ")),
					theme,
				)
			}
			if strings.TrimSpace(h.BlockReason) != "" {
				writeKV(&b, "Block Reason", h.BlockReason, theme)
			}
		case api.HookEventAfterTool:
			if strings.TrimSpace(h.ToolName) != "" {
				writeKV(&b, "Tool Name", h.ToolName, theme)
			}
			if strings.TrimSpace(h.MatchErrorRegex) != "" {
				writeKV(&b, "Error Regex", h.MatchErrorRegex, theme)
			}
			if strings.TrimSpace(h.AppendHint) != "" {
				writeKV(&b, "Append Hint", h.AppendHint, theme)
			}
		default:
			if strings.TrimSpace(h.MatchErrorRegex) != "" {
				writeKV(&b, "Error Regex", h.MatchErrorRegex, theme)
			}
			if strings.TrimSpace(h.AppendHint) != "" {
				writeKV(&b, "Append Hint", h.AppendHint, theme)
			}
			if strings.TrimSpace(h.BlockReason) != "" {
				writeKV(&b, "Block Reason", h.BlockReason, theme)
			}
		}
	}
	return strings.TrimRight(b.String(), "\n")
}

func renderHarnessToolsContent(
	v api.HarnessVersionSummary,
	tree *api.HarnessTree,
	candidates map[string]api.ToolCandidate,
	candidatesLoaded bool,
	theme render.Theme,
) string {
	if tree == nil {
		return theme.Muted.Render("Harness snapshot unavailable for this version (fetch with includeHarness=true).")
	}

	names := make([]string, 0, len(tree.CustomTools))
	totalChars := 0
	for name, tool := range tree.CustomTools {
		names = append(names, name)
		totalChars += api.UTF16Len(tool.Description) + api.UTF16Len(tool.ArgsSchema) + api.UTF16Len(tool.Code)
	}
	sort.Strings(names)

	ratio := float64(totalChars) / float64(api.MaxCustomToolsTotalChars)
	gauge := renderLimitGauge(totalChars, api.MaxCustomToolsTotalChars, "chars", ratio, theme)

	var b strings.Builder
	b.WriteString(theme.SectionTitle.Render(fmt.Sprintf("Custom Tools (%d / %d)", len(names), api.MaxCustomTools)))
	b.WriteString("  ")
	b.WriteString(gauge)
	b.WriteString("\n")

	if len(names) == 0 {
		b.WriteString("\n")
		b.WriteString(theme.Muted.Render("No custom tools defined in this harness version."))
		return b.String()
	}

	for _, name := range names {
		tool := tree.CustomTools[name]
		toolChars := api.UTF16Len(tool.Description) + api.UTF16Len(tool.ArgsSchema) + api.UTF16Len(tool.Code)
		toolHash := api.ComputeCodeHash(tool.Code)

		cand, hasCand := matchToolCandidateForVersion(v, name, tool, toolHash, candidates)

		b.WriteString("\n")
		b.WriteString(theme.Accent.Render("## " + name))
		b.WriteString("  ")
		switch {
		case tool.Graduated:
			b.WriteString(theme.Info.Render("[GRADUATED]"))
		case hasCand:
			b.WriteString(theme.Success.Render("[GRADUATION CANDIDATE]"))
		default:
			b.WriteString(theme.Muted.Render("[SANDBOX]"))
		}
		b.WriteString("  ")
		b.WriteString(theme.Muted.Render(fmt.Sprintf("(%s chars)", render.FormatInt(toolChars))))
		b.WriteString("\n")

		writeKV(&b, "Description", tool.Description, theme)
		writeKV(&b, "Args Schema", tool.ArgsSchema, theme)
		shortHash := toolHash
		if len(shortHash) > 12 {
			shortHash = shortHash[:12]
		}
		writeKV(&b, "Code Hash", shortHash, theme)

		if hasCand {
			rate := "-"
			if cand.Stats.TotalCalls > 0 {
				rate = render.FormatPercent(float64(cand.Stats.SuccessCalls) / float64(cand.Stats.TotalCalls))
			}
			statsText := fmt.Sprintf(
				"calls=%d (ok=%d fail=%d rate=%s)  avg=%.1fms",
				cand.Stats.TotalCalls,
				cand.Stats.SuccessCalls,
				cand.Stats.FailureCalls,
				rate,
				cand.Stats.AvgDurationMs,
			)
			writeKV(&b, "Stats", statsText, theme)
			writeKV(&b, "Evidence", fmt.Sprintf("helped=%d  samples=%d", cand.Stats.HelpedRuns, len(cand.Samples)), theme)
			writeKV(&b, "Graduate", "cf-rsi-harness tools graduate "+name, theme)
		} else if !tool.Graduated && v.IsActive && !candidatesLoaded {
			writeKV(&b, "Stats", theme.Muted.Render("Loading graduation stats..."), theme)
		}

		b.WriteString(theme.Label.Render("Code:"))
		b.WriteString("\n")
		if strings.TrimSpace(tool.Code) == "" {
			b.WriteString(theme.Muted.Render("  (empty)"))
			b.WriteString("\n")
		} else {
			for _, line := range strings.Split(strings.TrimRight(strings.ReplaceAll(tool.Code, "\r\n", "\n"), "\n"), "\n") {
				b.WriteString("  ")
				b.WriteString(theme.Value.Render(line))
				b.WriteString("\n")
			}
		}
	}
	return strings.TrimRight(b.String(), "\n")
}

func matchToolCandidateForVersion(
	v api.HarnessVersionSummary,
	toolName string,
	tool api.HarnessCustomTool,
	toolHash string,
	candidates map[string]api.ToolCandidate,
) (api.ToolCandidate, bool) {
	if tool.Graduated || len(candidates) == 0 {
		return api.ToolCandidate{}, false
	}
	cand, ok := candidates[toolName]
	if !ok {
		return api.ToolCandidate{}, false
	}
	if cand.CodeHash != "" {
		if cand.CodeHash != toolHash {
			return api.ToolCandidate{}, false
		}
		return cand, true
	}
	if !v.IsActive {
		return api.ToolCandidate{}, false
	}
	return cand, true
}

func renderLimitGauge(used, limit int, unit string, ratio float64, theme render.Theme) string {
	bar := render.RenderBar(ratio, render.DefaultCacheBarWidth)
	label := fmt.Sprintf("%s / %s %s %s", render.FormatInt(used), render.FormatInt(limit), unit, bar)
	switch {
	case ratio >= 0.95:
		return theme.Error.Render(label)
	case ratio >= 0.80:
		return theme.Warning.Render(label)
	default:
		return theme.Muted.Render(label)
	}
}
