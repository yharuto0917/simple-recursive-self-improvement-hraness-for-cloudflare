package tui

import (
	"fmt"
	"strings"

	"charm.land/bubbles/v2/viewport"
	"charm.land/lipgloss/v2"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/render"
)

// LibraryTab owns state, lesson selection, and viewport rendering for the [3] Library tab.
type LibraryTab struct {
	entries           []api.LibraryEntry
	loaded            bool
	selected          int
	listOffset        int
	viewport          viewport.Model
	listInnerWidth    int
	listInnerHeight   int
	detailInnerWidth  int
	detailInnerHeight int
	topHeader         string
	theme             render.Theme
}

// NewLibraryTab initializes the Library tab with a soft-wrapping viewport.
func NewLibraryTab(theme render.Theme) LibraryTab {
	vp := viewport.New(viewport.WithWidth(60), viewport.WithHeight(16))
	vp.SoftWrap = true
	return LibraryTab{
		viewport:          vp,
		listInnerWidth:    36,
		listInnerHeight:   20,
		detailInnerWidth:  60,
		detailInnerHeight: 20,
		theme:             theme,
	}
}

// SetTheme updates the theme and refreshes rendered viewport content.
func (t *LibraryTab) SetTheme(theme render.Theme) {
	t.theme = theme
	t.syncViewportContent(false)
}

// SetSize persists inner list and detail dimensions, clamps list scroll offset, and resizes the viewport.
func (t *LibraryTab) SetSize(listInnerW, listInnerH, detailInnerW, detailInnerH int) {
	t.listInnerWidth = maxInt(1, listInnerW)
	t.listInnerHeight = maxInt(1, listInnerH)
	t.detailInnerWidth = maxInt(1, detailInnerW)
	t.detailInnerHeight = maxInt(1, detailInnerH)
	t.clampListOffset()
	t.syncViewportContent(false)
}

// SetEntries replaces library entries while preserving selected entryId when possible.
func (t *LibraryTab) SetEntries(entries []api.LibraryEntry) {
	prevID := ""
	if e, ok := t.SelectedEntry(); ok {
		prevID = e.EntryID
	}

	t.entries = make([]api.LibraryEntry, len(entries))
	copy(t.entries, entries)
	t.loaded = true

	if len(t.entries) == 0 {
		t.selected = 0
		t.listOffset = 0
		t.syncViewportContent(true)
		return
	}

	nextIdx := -1
	if prevID != "" {
		for i, e := range t.entries {
			if e.EntryID == prevID {
				nextIdx = i
				break
			}
		}
	}
	if nextIdx < 0 {
		nextIdx = minInt(t.selected, len(t.entries)-1)
		if nextIdx < 0 {
			nextIdx = 0
		}
	}
	t.selected = nextIdx
	t.clampListOffset()
	changed := prevID == "" || t.entries[t.selected].EntryID != prevID
	t.syncViewportContent(changed)
}

// Count returns the number of loaded library entries.
func (t LibraryTab) Count() int {
	return len(t.entries)
}

// SelectedEntry returns the currently highlighted LibraryEntry, if present.
func (t LibraryTab) SelectedEntry() (api.LibraryEntry, bool) {
	if !t.loaded || len(t.entries) == 0 || t.selected < 0 || t.selected >= len(t.entries) {
		return api.LibraryEntry{}, false
	}
	return t.entries[t.selected], true
}

// ListOffset returns the current scroll window start index.
func (t LibraryTab) ListOffset() int {
	return t.listOffset
}

// MoveSelection moves the library cursor by delta.
func (t *LibraryTab) MoveSelection(delta int) {
	if len(t.entries) == 0 {
		return
	}
	prev := t.selected
	next := prev + delta
	if next < 0 {
		next = 0
	}
	if next >= len(t.entries) {
		next = len(t.entries) - 1
	}
	if next != prev {
		t.selected = next
		t.clampListOffset()
		t.syncViewportContent(true)
	}
}

func (t *LibraryTab) clampListOffset() {
	if len(t.entries) == 0 {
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
	maxOffset := maxInt(0, len(t.entries)-maxVisible)
	if t.listOffset > maxOffset {
		t.listOffset = maxOffset
	}
	if t.listOffset < 0 {
		t.listOffset = 0
	}
}

// ScrollLines scrolls the detail viewport vertically by delta lines.
func (t *LibraryTab) ScrollLines(delta int) {
	if delta > 0 {
		t.viewport.ScrollDown(delta)
	} else if delta < 0 {
		t.viewport.ScrollUp(-delta)
	}
}

// PageUp scrolls the detail viewport up one page.
func (t *LibraryTab) PageUp() {
	t.viewport.PageUp()
}

// PageDown scrolls the detail viewport down one page.
func (t *LibraryTab) PageDown() {
	t.viewport.PageDown()
}

// HalfPageUp scrolls the detail viewport up half a page.
func (t *LibraryTab) HalfPageUp() {
	t.viewport.HalfPageUp()
}

// HalfPageDown scrolls the detail viewport down half a page.
func (t *LibraryTab) HalfPageDown() {
	t.viewport.HalfPageDown()
}

// RenderList renders the left/top Library lessons list pane content purely without mutating state.
func (t LibraryTab) RenderList(innerW, innerH int) string {
	var b strings.Builder
	b.WriteString(t.theme.SectionTitle.Render(render.TruncateWidth(fmt.Sprintf("Library (%d)", len(t.entries)), innerW)))
	b.WriteString("\n")

	if !t.loaded {
		b.WriteString(t.theme.Muted.Render(render.TruncateWidth("Loading library...", innerW)))
		return b.String()
	}
	if len(t.entries) == 0 {
		b.WriteString(t.theme.Muted.Render(render.TruncateWidth("No library lessons committed yet.", innerW)))
		return b.String()
	}

	maxVisible := visibleListItemCount(innerH)
	start := t.listOffset
	if start < 0 {
		start = 0
	}
	if start >= len(t.entries) {
		start = maxInt(0, len(t.entries)-1)
	}
	end := minInt(len(t.entries), start+maxVisible)
	for i := start; i < end; i++ {
		e := t.entries[i]
		line1, line2 := formatLibraryListItem(e, innerW, i == t.selected, t.theme)
		b.WriteString(line1)
		b.WriteString("\n")
		b.WriteString(line2)
		if i < end-1 {
			b.WriteString("\n")
		}
	}
	return b.String()
}

func formatLibraryListItem(e api.LibraryEntry, innerW int, selected bool, theme render.Theme) (string, string) {
	prefix := "  "
	if selected {
		prefix = "▸ "
	}

	trans := FormatLibraryVersionTransition(e)
	ts := render.FormatTimestampShort(e.CreatedAt)
	cueExcerpt := render.TruncateWidth(render.SingleLine(e.Cue), maxInt(4, innerW-4))

	if selected {
		confLabel := compactConfidenceLabel(e.Confidence)
		raw1 := fmt.Sprintf("%s%-4s %s", prefix, confLabel, trans)
		gap := maxInt(1, innerW-lipgloss.Width(raw1)-lipgloss.Width(ts))
		line1 := render.TruncateWidth(raw1+strings.Repeat(" ", gap)+ts, innerW)
		line2 := render.TruncateWidth("    "+cueExcerpt, innerW)
		return theme.SelectedItem.Width(innerW).MaxWidth(innerW).Render(line1),
			theme.SelectedItem.Width(innerW).MaxWidth(innerW).Render(line2)
	}

	badge := render.RenderConfidenceBadge(e.Confidence, theme)
	transStyled := theme.Accent.Render(trans)
	if e.HarnessVersionAfter == nil {
		transStyled = theme.Error.Render(trans)
	}

	left1 := fmt.Sprintf("%s%s  %s", prefix, badge, transStyled)
	right1 := theme.Muted.Render(ts)
	gap1 := maxInt(1, innerW-lipgloss.Width(left1)-lipgloss.Width(right1))
	line1 := lipgloss.NewStyle().MaxWidth(innerW).Render(left1 + strings.Repeat(" ", gap1) + right1)

	line2 := "    " + theme.NormalItem.Render(cueExcerpt)
	return line1, lipgloss.NewStyle().MaxWidth(innerW).Render(line2)
}

func compactConfidenceLabel(conf string) string {
	switch strings.ToLower(strings.TrimSpace(conf)) {
	case "high":
		return "HIGH"
	case "medium", "med":
		return "MED"
	case "low":
		return "LOW"
	default:
		return strings.ToUpper(strings.TrimSpace(conf))
	}
}

// FormatLibraryVersionTransition formats a library entry's version arrow,
// rendering rollback anti-patterns (HarnessVersionAfter == nil) as "vBefore→✗".
func FormatLibraryVersionTransition(e api.LibraryEntry) string {
	if e.HarnessVersionAfter == nil {
		return fmt.Sprintf("v%d→✗", e.HarnessVersionBefore)
	}
	return fmt.Sprintf("v%d→v%d", e.HarnessVersionBefore, *e.HarnessVersionAfter)
}

// RenderDetail renders the right/bottom Library detail pane purely without mutating state.
func (t LibraryTab) RenderDetail() string {
	if _, ok := t.SelectedEntry(); !ok {
		if !t.loaded {
			return t.theme.Muted.Render("Loading library details...")
		}
		return t.theme.Muted.Render("Select a lesson to inspect cue, lesson, and evidence.")
	}

	divider := t.theme.Muted.Render(strings.Repeat("─", maxInt(1, t.detailInnerWidth)))
	return t.topHeader + "\n" + divider + "\n" + t.viewport.View()
}

func (t LibraryTab) buildTopHeader(e api.LibraryEntry) string {
	trans := FormatLibraryVersionTransition(e)
	transStyled := t.theme.Accent.Render(trans)
	if e.HarnessVersionAfter == nil {
		transStyled = t.theme.Error.Render(trans + " (rollback anti-pattern)")
	}
	line1 := fmt.Sprintf(
		"%s  %s  %s",
		render.RenderConfidenceBadge(e.Confidence, t.theme),
		t.theme.Title.Render(e.EntryID),
		transStyled,
	)
	line2 := fmt.Sprintf(
		"%s %s   %s %s",
		t.theme.Label.Render("Source Run:"),
		t.theme.Value.Render(e.SourceRunID),
		t.theme.Label.Render("Created:"),
		t.theme.Muted.Render(render.FormatTimestamp(e.CreatedAt)),
	)
	return lipgloss.NewStyle().MaxWidth(t.detailInnerWidth).Render(line1) + "\n" +
		lipgloss.NewStyle().MaxWidth(t.detailInnerWidth).Render(line2)
}

func (t *LibraryTab) syncViewportContent(resetTop bool) {
	e, ok := t.SelectedEntry()
	if !ok {
		t.topHeader = ""
		t.viewport.SetWidth(maxInt(1, t.detailInnerWidth))
		t.viewport.SetHeight(maxInt(1, t.detailInnerHeight))
		t.viewport.SetContent("")
		return
	}
	rawHeader := t.buildTopHeader(e)
	clampedHeader, vpHeight := fitDetailHeaderAndViewport(rawHeader, t.detailInnerHeight)
	t.topHeader = clampedHeader
	t.viewport.SetWidth(maxInt(1, t.detailInnerWidth))
	t.viewport.SetHeight(vpHeight)

	var b strings.Builder
	b.WriteString(t.theme.SectionTitle.Render("Cue"))
	b.WriteString("\n")
	b.WriteString(t.theme.Value.Render(e.Cue))
	b.WriteString("\n\n")

	b.WriteString(t.theme.SectionTitle.Render("Lesson"))
	b.WriteString("\n")
	b.WriteString(t.theme.Value.Render(e.Lesson))
	b.WriteString("\n\n")

	b.WriteString(t.theme.SectionTitle.Render("Evidence"))
	b.WriteString("\n")
	b.WriteString(t.theme.Value.Render(e.Evidence))

	t.viewport.SetContent(b.String())
	if resetTop {
		t.viewport.GotoTop()
	}
}
