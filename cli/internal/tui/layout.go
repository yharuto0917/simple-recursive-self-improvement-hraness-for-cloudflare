package tui

import (
	"fmt"
	"strings"
	"time"

	"charm.land/lipgloss/v2"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/render"
)

const (
	// WideLayoutThreshold is the minimum terminal width for side-by-side 2-pane layout.
	WideLayoutThreshold = 100

	// HeaderHeight is the fixed line count of the dashboard header.
	HeaderHeight = 2

	// FooterHeight is the fixed line count of the dashboard footer.
	FooterHeight = 1

	// DefaultWidth and DefaultHeight are fallback dimensions prior to WindowSizeMsg.
	DefaultWidth  = 120
	DefaultHeight = 36

	minLayoutWidth  = 40
	minLayoutHeight = 14

	// Pane frame: rounded border (2) + horizontal padding (2) = 4 cols; vertical border = 2 rows.
	paneFrameX = 4
	paneFrameY = 2
)

// Layout holds computed responsive dimensions for the 2-pane dashboard frame.
type Layout struct {
	Width             int
	Height            int
	IsWide            bool
	HeaderHeight      int
	FooterHeight      int
	BodyHeight        int
	ListWidth         int
	ListHeight        int
	DetailWidth       int
	DetailHeight      int
	ListInnerWidth    int
	ListInnerHeight   int
	DetailInnerWidth  int
	DetailInnerHeight int
}

// ComputeLayout computes wide (>=100 cols: 34%/66% split) or stacked (<100 cols) pane geometry.
func ComputeLayout(width, height int) Layout {
	if width <= 0 {
		width = DefaultWidth
	}
	if height <= 0 {
		height = DefaultHeight
	}
	if width < minLayoutWidth {
		width = minLayoutWidth
	}
	if height < minLayoutHeight {
		height = minLayoutHeight
	}

	bodyHeight := height - HeaderHeight - FooterHeight
	if bodyHeight < 6 {
		bodyHeight = 6
	}

	isWide := width >= WideLayoutThreshold
	var listW, listH, detailW, detailH int

	if isWide {
		listW = width * 34 / 100
		if listW < 28 {
			listW = 28
		}
		if maxList := width - 40; listW > maxList {
			listW = maxList
		}
		detailW = width - listW
		listH = bodyHeight
		detailH = bodyHeight
	} else {
		listW = width
		detailW = width
		listH = bodyHeight * 35 / 100
		if listH < 5 {
			listH = 5
		}
		if maxListH := bodyHeight - 5; listH > maxListH {
			listH = maxListH
		}
		detailH = bodyHeight - listH
		if detailH < 5 {
			detailH = 5
		}
	}

	return Layout{
		Width:             width,
		Height:            height,
		IsWide:            isWide,
		HeaderHeight:      HeaderHeight,
		FooterHeight:      FooterHeight,
		BodyHeight:        bodyHeight,
		ListWidth:         listW,
		ListHeight:        listH,
		DetailWidth:       detailW,
		DetailHeight:      detailH,
		ListInnerWidth:    maxInt(1, listW-paneFrameX),
		ListInnerHeight:   maxInt(1, listH-paneFrameY),
		DetailInnerWidth:  maxInt(1, detailW-paneFrameX),
		DetailInnerHeight: maxInt(1, detailH-paneFrameY),
	}
}

// HeaderData carries the values rendered in the 2-line dashboard header.
type HeaderData struct {
	Domain          string
	ActiveVersion   int
	EffectiveConfig api.RunConfig
	HasConfig       bool
	IsLive          bool
	SpinnerView     string
	PollInterval    time.Duration
	LastUpdated     time.Time
	ActiveTab       Tab
	LibraryCount    int
}

// RenderHeader renders the 2-line dashboard header (status/config bar + tab/hotkey bar).
func RenderHeader(data HeaderData, width int, theme render.Theme) string {
	if width <= 0 {
		width = DefaultWidth
	}

	// Line 1 right side: live/idle indicator + last updated timestamp.
	var statusBadge string
	if data.IsLive {
		spin := strings.TrimSpace(data.SpinnerView)
		if spin == "" {
			spin = "⠋"
		}
		statusBadge = theme.LiveBadge.Render(fmt.Sprintf("%s LIVE %s", spin, formatPollDuration(data.PollInterval)))
	} else {
		statusBadge = theme.IdleBadge.Render("IDLE")
	}
	updatedStr := theme.HeaderMeta.Render(render.FormatTimeClock(data.LastUpdated))
	rightLine1 := statusBadge + "  " + updatedStr

	// Line 1 left side: Harness² | domain:<name> | v<activeVer> | S:<solver> I:<improver> T:<turns>.
	verLabel := "v-"
	if data.ActiveVersion > 0 {
		verLabel = fmt.Sprintf("v%d", data.ActiveVersion)
	}
	cfgText := formatHeaderConfig(data.EffectiveConfig, data.HasConfig, width)
	sep := theme.Muted.Render(" | ")
	leftParts := []string{
		theme.AppTitle.Render("Harness²"),
		theme.HeaderBar.Render("domain:" + data.Domain),
		theme.Accent.Render(verLabel),
		theme.HeaderMeta.Render(cfgText),
	}
	leftLine1 := strings.Join(leftParts, sep)
	if lipgloss.Width(leftLine1)+lipgloss.Width(rightLine1)+2 > width {
		// Compact model names on narrow terminals so Line 1 stays single-line without clipping T:<turns>.
		prefixW := lipgloss.Width(strings.Join(leftParts[:3], sep) + sep)
		cfgBudget := width - lipgloss.Width(rightLine1) - prefixW - 2
		compactCfg := formatHeaderConfigCompact(data.EffectiveConfig, data.HasConfig, cfgBudget)
		leftParts[3] = theme.HeaderMeta.Render(compactCfg)
		leftLine1 = strings.Join(leftParts, sep)
	}
	line1 := joinHeaderRow(leftLine1, rightLine1, width)

	// Line 2 left side: 3 top-level tabs.
	tab1Label := "[1] Runs"
	tab2Label := "[2] Harness"
	tab3Label := fmt.Sprintf("[3] Library (%d)", data.LibraryCount)

	renderTab := func(tab Tab, label string) string {
		if data.ActiveTab == tab {
			return theme.TabActive.Render(label)
		}
		return theme.TabInactive.Render(label)
	}
	leftLine2 := strings.Join([]string{
		renderTab(TabRuns, tab1Label),
		renderTab(TabHarness, tab2Label),
		renderTab(TabLibrary, tab3Label),
	}, " ")

	// Line 2 right side: global hotkeys.
	rightLine2 := theme.HeaderMeta.Render("[m] Models  [r] Refresh  [?] Help  [q] Quit")
	if lipgloss.Width(leftLine2)+lipgloss.Width(rightLine2)+2 > width {
		rightLine2 = theme.HeaderMeta.Render("[m] [r] [?] [q]")
	}
	line2 := joinHeaderRow(leftLine2, rightLine2, width)

	return line1 + "\n" + line2
}

// FooterData carries transient error/toast state and navigation context for the 1-line footer.
type FooterData struct {
	ActiveTab    Tab
	Focus        FocusPane
	ErrorMessage string
	ToastMessage string
	ToastIsError bool
}

// RenderFooter renders the 1-line status/key-guide footer.
func RenderFooter(data FooterData, width int, theme render.Theme) string {
	if width <= 0 {
		width = DefaultWidth
	}
	if data.ErrorMessage != "" {
		msg := "Error: " + render.SingleLine(data.ErrorMessage) + " (press r to retry)"
		return theme.ToastError.Render(render.Truncate(msg, width))
	}
	if data.ToastMessage != "" {
		msg := render.SingleLine(data.ToastMessage)
		if data.ToastIsError {
			return theme.ToastError.Render(render.Truncate(msg, width))
		}
		return theme.ToastSuccess.Render(render.Truncate(msg, width))
	}

	focusHint := "list"
	if data.Focus == FocusDetail {
		focusHint = "detail"
	}
	guide := fmt.Sprintf(
		"Focus:%s  j/k:nav  Tab:focus  [/]:subtab  Enter:open  PgUp/Dn:scroll  m:models  r:refresh  ?:help  q:quit",
		focusHint,
	)
	if width < 96 {
		guide = fmt.Sprintf("Focus:%s  j/k:nav  Tab:pane  [/]:subtab  m:models  r:refresh  ?:help  q:quit", focusHint)
	}
	return theme.Footer.Render(render.Truncate(guide, width))
}

// RenderPane wraps content in a bordered pane sized to outer (width, height).
func RenderPane(content string, width, height int, focused bool, theme render.Theme) string {
	base := theme.Pane
	if focused {
		base = theme.PaneFocused
	}
	return base.
		Padding(0, 1).
		Width(width).
		Height(height).
		MaxWidth(width).
		MaxHeight(height).
		Render(content)
}

// RenderMainPanes arranges the left/top list pane and right/bottom detail pane according to Layout.
func RenderMainPanes(layout Layout, listView, detailView string) string {
	if layout.IsWide {
		return lipgloss.JoinHorizontal(lipgloss.Top, listView, detailView)
	}
	return lipgloss.JoinVertical(lipgloss.Left, listView, detailView)
}

// RenderHelpOverlay renders the centered keyboard-shortcut help modal.
func RenderHelpOverlay(width, height int, theme render.Theme) string {
	if width <= 0 {
		width = DefaultWidth
	}
	if height <= 0 {
		height = DefaultHeight
	}

	row := func(k, desc string) string {
		return fmt.Sprintf("  %s  %s", theme.KeyHint.Render(fmt.Sprintf("%-18s", k)), theme.Value.Render(desc))
	}

	lines := []string{
		theme.ModalTitle.Render("Harness² TUI Keybindings"),
		"",
		theme.SectionTitle.Render("Navigation"),
		row("1 / 2 / 3", "Switch tabs (Runs / Harness / Library)"),
		row("j / k, ↑ / ↓", "Move selection (list) or scroll line (detail)"),
		row("Tab", "Toggle focus between list and detail pane"),
		row("Enter", "Reload selected run detail & focus detail pane"),
		"",
		theme.SectionTitle.Render("Detail Viewport & Subtabs"),
		row("[ / ], h / l", "Switch previous / next detail subtab"),
		row("PgUp / PgDn", "Scroll detail viewport up / down one page"),
		row("Ctrl+u / Ctrl+d", "Scroll detail viewport up / down half page"),
		"",
		theme.SectionTitle.Render("Actions & Config Modal"),
		row("m", "Open Models & Max Tool Turns config modal"),
		row("r", "Manual refresh (runs, detail, harness, library, config)"),
		row("?", "Toggle this help overlay"),
		row("Esc", "Close help overlay or config modal"),
		row("q / Ctrl+c", "Quit dashboard"),
		"",
		theme.Muted.Render("Press ? or Esc to close"),
	}

	boxWidth := minInt(72, maxInt(36, width-6))
	box := theme.ModalBox.Width(boxWidth).Render(strings.Join(lines, "\n"))
	return lipgloss.Place(width, height, lipgloss.Center, lipgloss.Center, box)
}

func formatPollDuration(d time.Duration) string {
	if d <= 0 {
		d = DefaultPollInterval
	}
	if d%time.Second == 0 {
		return fmt.Sprintf("%ds", int(d/time.Second))
	}
	return d.String()
}

func formatHeaderConfig(cfg api.RunConfig, hasConfig bool, width int) string {
	if !hasConfig || (cfg.SolverModel == "" && cfg.ImproverModel == "" && cfg.MaxToolTurns == 0) {
		return "S:- I:- T:-"
	}
	solver := cfg.SolverModel
	improver := cfg.ImproverModel
	if width < 115 {
		solver = render.Truncate(solver, 18)
		improver = render.Truncate(improver, 18)
	}
	return fmt.Sprintf("S:%s I:%s T:%d", solver, improver, cfg.MaxToolTurns)
}

func formatHeaderConfigCompact(cfg api.RunConfig, hasConfig bool, budget int) string {
	if !hasConfig || (cfg.SolverModel == "" && cfg.ImproverModel == "" && cfg.MaxToolTurns == 0) {
		return "S:- I:- T:-"
	}
	turnsSuffix := fmt.Sprintf(" T:%d", cfg.MaxToolTurns)
	// Fixed overhead for "S:" (2) + " I:" (3) + " T:<n>".
	fixedOverhead := 5 + len(turnsSuffix)
	availModels := budget - fixedOverhead
	if availModels < 4 {
		return strings.TrimSpace(turnsSuffix)
	}
	maxModel := availModels / 2
	return fmt.Sprintf(
		"S:%s I:%s%s",
		render.Truncate(cfg.SolverModel, maxModel),
		render.Truncate(cfg.ImproverModel, maxModel),
		turnsSuffix,
	)
}

func joinHeaderRow(left, right string, width int) string {
	leftW := lipgloss.Width(left)
	rightW := lipgloss.Width(right)
	gap := width - leftW - rightW
	if gap >= 1 {
		return left + strings.Repeat(" ", gap) + right
	}
	if rightW >= width {
		return lipgloss.NewStyle().MaxWidth(width).Render(right)
	}
	availLeft := maxInt(1, width-rightW-1)
	clippedLeft := lipgloss.NewStyle().MaxWidth(availLeft).Render(left)
	gap = maxInt(1, width-lipgloss.Width(clippedLeft)-rightW)
	return clippedLeft + strings.Repeat(" ", gap) + right
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
