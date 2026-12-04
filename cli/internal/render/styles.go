package render

import (
	"image/color"
	"math"
	"strings"

	"charm.land/lipgloss/v2"
)

// CacheTier classifies a prompt cache hit rate into display color tiers.
type CacheTier int

const (
	// CacheTierLow represents cache hit rates strictly below 20%.
	CacheTierLow CacheTier = iota
	// CacheTierMedium represents cache hit rates from 20% up to (excluding) 50%.
	CacheTierMedium
	// CacheTierHigh represents cache hit rates at or above 50%.
	CacheTierHigh
)

const (
	// CacheHighThreshold is the minimum ratio (0.0..1.0) for the green cache tier.
	CacheHighThreshold = 0.50
	// CacheMediumThreshold is the minimum ratio (0.0..1.0) for the yellow cache tier.
	CacheMediumThreshold = 0.20
)

// Palette stores explicit foreground, background, border, and semantic colors
// resolved for either a dark or light terminal background.
type Palette struct {
	Text          color.Color
	Muted         color.Color
	Subtle        color.Color
	Border        color.Color
	BorderFocused color.Color
	Surface       color.Color
	HighlightBg   color.Color
	HighlightFg   color.Color
	Accent        color.Color
	Secondary     color.Color
	Success       color.Color
	Warning       color.Color
	Error         color.Color
	Info          color.Color
	BadgeFg       color.Color

	DiffAdd    color.Color
	DiffRemove color.Color
	DiffHunk   color.Color
	DiffHeader color.Color

	TagAssistant        color.Color
	TagAction           color.Color
	TagObservation      color.Color
	TagObservationError color.Color
	TagHookBlock        color.Color
	TagHint             color.Color

	CacheHigh   color.Color
	CacheMedium color.Color
	CacheLow    color.Color
}

// Theme provides reusable Lip Gloss v2 styles shared by the CLI and TUI layers.
type Theme struct {
	IsDark  bool
	Palette Palette

	// Layout and chrome styles.
	AppTitle       lipgloss.Style
	HeaderBar      lipgloss.Style
	HeaderMeta     lipgloss.Style
	LiveBadge      lipgloss.Style
	IdleBadge      lipgloss.Style
	Footer         lipgloss.Style
	KeyHint        lipgloss.Style
	TabActive      lipgloss.Style
	TabInactive    lipgloss.Style
	SubTabActive   lipgloss.Style
	SubTabInactive lipgloss.Style
	Pane           lipgloss.Style
	PaneFocused    lipgloss.Style
	ModalBox       lipgloss.Style
	ModalTitle     lipgloss.Style
	ModalLabel     lipgloss.Style
	SelectedItem   lipgloss.Style
	NormalItem     lipgloss.Style

	// Typography and semantic text styles.
	Title        lipgloss.Style
	SectionTitle lipgloss.Style
	Label        lipgloss.Style
	Value        lipgloss.Style
	Muted        lipgloss.Style
	Accent       lipgloss.Style
	Success      lipgloss.Style
	Warning      lipgloss.Style
	Error        lipgloss.Style
	Info         lipgloss.Style
	ToastSuccess lipgloss.Style
	ToastError   lipgloss.Style

	// Run status styles.
	StatusRunning   lipgloss.Style
	StatusQueued    lipgloss.Style
	StatusCompleted lipgloss.Style
	StatusFailed    lipgloss.Style

	// 6-step progress styles.
	StepDone    lipgloss.Style
	StepActive  lipgloss.Style
	StepPending lipgloss.Style
	StepSkipped lipgloss.Style
	StepFailed  lipgloss.Style

	// Decision badge styles.
	DecisionAdopt    lipgloss.Style
	DecisionKeep     lipgloss.Style
	DecisionRollback lipgloss.Style

	// Confidence badge styles.
	ConfidenceHigh lipgloss.Style
	ConfidenceMed  lipgloss.Style
	ConfidenceLow  lipgloss.Style

	// Attribution verdict styles.
	VerdictHelped     lipgloss.Style
	VerdictHurt       lipgloss.Style
	VerdictNeutral    lipgloss.Style
	VerdictConfounded lipgloss.Style

	// Diff line styles.
	DiffAdd     lipgloss.Style
	DiffRemove  lipgloss.Style
	DiffHunk    lipgloss.Style
	DiffHeader  lipgloss.Style
	DiffMeta    lipgloss.Style
	DiffContext lipgloss.Style

	// Trajectory 5-tag styles (+ inline hint).
	TagAssistant        lipgloss.Style
	TagAction           lipgloss.Style
	TagObservation      lipgloss.Style
	TagObservationError lipgloss.Style
	TagHookBlock        lipgloss.Style
	TagHint             lipgloss.Style

	// Prompt cache hit rate tier styles.
	CacheHigh   lipgloss.Style
	CacheMedium lipgloss.Style
	CacheLow    lipgloss.Style
}

// DefaultTheme returns the default dark-background theme without querying a TTY.
func DefaultTheme() Theme {
	return NewTheme(true)
}

// NewPalette returns an explicit color palette for dark or light terminals.
func NewPalette(isDark bool) Palette {
	ld := lipgloss.LightDark(isDark)
	pick := func(lightHex, darkHex string) color.Color {
		return ld(lipgloss.Color(lightHex), lipgloss.Color(darkHex))
	}

	return Palette{
		Text:          pick("#1F2937", "#F3F4F6"),
		Muted:         pick("#6B7280", "#9CA3AF"),
		Subtle:        pick("#9CA3AF", "#6B7280"),
		Border:        pick("#D1D5DB", "#4B5563"),
		BorderFocused: pick("#2563EB", "#60A5FA"),
		Surface:       pick("#F3F4F6", "#1F2937"),
		HighlightBg:   pick("#DBEAFE", "#1E3A8A"),
		HighlightFg:   pick("#1E3A8A", "#EFF6FF"),
		Accent:        pick("#2563EB", "#60A5FA"),
		Secondary:     pick("#7C3AED", "#A78BFA"),
		Success:       pick("#15803D", "#4ADE80"),
		Warning:       pick("#B45309", "#FBBF24"),
		Error:         pick("#B91C1C", "#F87171"),
		Info:          pick("#0E7490", "#22D3EE"),
		BadgeFg:       pick("#FFFFFF", "#111827"),

		DiffAdd:    pick("#15803D", "#4ADE80"),
		DiffRemove: pick("#B91C1C", "#F87171"),
		DiffHunk:   pick("#0E7490", "#22D3EE"),
		DiffHeader: pick("#6D28D9", "#C084FC"),

		TagAssistant:        pick("#1D4ED8", "#60A5FA"),
		TagAction:           pick("#0F766E", "#2DD4BF"),
		TagObservation:      pick("#4B5563", "#9CA3AF"),
		TagObservationError: pick("#B91C1C", "#F87171"),
		TagHookBlock:        pick("#A21CAF", "#E879F9"),
		TagHint:             pick("#B45309", "#FBBF24"),

		CacheHigh:   pick("#15803D", "#4ADE80"),
		CacheMedium: pick("#B45309", "#FBBF24"),
		CacheLow:    pick("#6B7280", "#9CA3AF"),
	}
}

// NewTheme builds a deterministic Theme for dark or light terminal backgrounds.
func NewTheme(isDark bool) Theme {
	p := NewPalette(isDark)
	pill := func(bg color.Color) lipgloss.Style {
		return lipgloss.NewStyle().
			Foreground(p.BadgeFg).
			Background(bg).
			Bold(true).
			Padding(0, 1)
	}

	return Theme{
		IsDark:  isDark,
		Palette: p,

		AppTitle:       lipgloss.NewStyle().Foreground(p.Accent).Bold(true),
		HeaderBar:      lipgloss.NewStyle().Foreground(p.Text),
		HeaderMeta:     lipgloss.NewStyle().Foreground(p.Muted),
		LiveBadge:      lipgloss.NewStyle().Foreground(p.Success).Bold(true),
		IdleBadge:      lipgloss.NewStyle().Foreground(p.Muted),
		Footer:         lipgloss.NewStyle().Foreground(p.Muted),
		KeyHint:        lipgloss.NewStyle().Foreground(p.Accent).Bold(true),
		TabActive:      pill(p.Accent),
		TabInactive:    lipgloss.NewStyle().Foreground(p.Muted).Padding(0, 1),
		SubTabActive:   lipgloss.NewStyle().Foreground(p.Accent).Bold(true).Underline(true),
		SubTabInactive: lipgloss.NewStyle().Foreground(p.Muted),
		Pane: lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(p.Border),
		PaneFocused: lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(p.BorderFocused),
		ModalBox: lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(p.BorderFocused).
			Padding(1, 2),
		ModalTitle:   lipgloss.NewStyle().Foreground(p.Accent).Bold(true),
		ModalLabel:   lipgloss.NewStyle().Foreground(p.Text).Bold(true),
		SelectedItem: lipgloss.NewStyle().Foreground(p.HighlightFg).Background(p.HighlightBg).Bold(true),
		NormalItem:   lipgloss.NewStyle().Foreground(p.Text),

		Title:        lipgloss.NewStyle().Foreground(p.Text).Bold(true),
		SectionTitle: lipgloss.NewStyle().Foreground(p.Secondary).Bold(true),
		Label:        lipgloss.NewStyle().Foreground(p.Muted).Bold(true),
		Value:        lipgloss.NewStyle().Foreground(p.Text),
		Muted:        lipgloss.NewStyle().Foreground(p.Muted),
		Accent:       lipgloss.NewStyle().Foreground(p.Accent).Bold(true),
		Success:      lipgloss.NewStyle().Foreground(p.Success),
		Warning:      lipgloss.NewStyle().Foreground(p.Warning),
		Error:        lipgloss.NewStyle().Foreground(p.Error).Bold(true),
		Info:         lipgloss.NewStyle().Foreground(p.Info),
		ToastSuccess: lipgloss.NewStyle().Foreground(p.Success).Bold(true),
		ToastError:   lipgloss.NewStyle().Foreground(p.Error).Bold(true),

		StatusRunning:   lipgloss.NewStyle().Foreground(p.Info).Bold(true),
		StatusQueued:    lipgloss.NewStyle().Foreground(p.Warning).Bold(true),
		StatusCompleted: lipgloss.NewStyle().Foreground(p.Success).Bold(true),
		StatusFailed:    lipgloss.NewStyle().Foreground(p.Error).Bold(true),

		StepDone:    lipgloss.NewStyle().Foreground(p.Success),
		StepActive:  lipgloss.NewStyle().Foreground(p.Info).Bold(true),
		StepPending: lipgloss.NewStyle().Foreground(p.Muted),
		StepSkipped: lipgloss.NewStyle().Foreground(p.Subtle).Faint(true),
		StepFailed:  lipgloss.NewStyle().Foreground(p.Error).Bold(true),

		DecisionAdopt:    pill(p.Success),
		DecisionKeep:     pill(p.Warning),
		DecisionRollback: pill(p.Error),

		ConfidenceHigh: lipgloss.NewStyle().Foreground(p.Success).Bold(true),
		ConfidenceMed:  lipgloss.NewStyle().Foreground(p.Warning).Bold(true),
		ConfidenceLow:  lipgloss.NewStyle().Foreground(p.Muted).Bold(true),

		VerdictHelped:     lipgloss.NewStyle().Foreground(p.Success).Bold(true),
		VerdictHurt:       lipgloss.NewStyle().Foreground(p.Error).Bold(true),
		VerdictNeutral:    lipgloss.NewStyle().Foreground(p.Muted),
		VerdictConfounded: lipgloss.NewStyle().Foreground(p.Warning),

		DiffAdd:     lipgloss.NewStyle().Foreground(p.DiffAdd),
		DiffRemove:  lipgloss.NewStyle().Foreground(p.DiffRemove),
		DiffHunk:    lipgloss.NewStyle().Foreground(p.DiffHunk).Bold(true),
		DiffHeader:  lipgloss.NewStyle().Foreground(p.DiffHeader).Bold(true),
		DiffMeta:    lipgloss.NewStyle().Foreground(p.Subtle),
		DiffContext: lipgloss.NewStyle(),

		TagAssistant:        lipgloss.NewStyle().Foreground(p.TagAssistant).Bold(true),
		TagAction:           lipgloss.NewStyle().Foreground(p.TagAction).Bold(true),
		TagObservation:      lipgloss.NewStyle().Foreground(p.TagObservation).Bold(true),
		TagObservationError: lipgloss.NewStyle().Foreground(p.TagObservationError).Bold(true),
		TagHookBlock:        lipgloss.NewStyle().Foreground(p.TagHookBlock).Bold(true),
		TagHint:             lipgloss.NewStyle().Foreground(p.TagHint).Bold(true),

		CacheHigh:   lipgloss.NewStyle().Foreground(p.CacheHigh).Bold(true),
		CacheMedium: lipgloss.NewStyle().Foreground(p.CacheMedium).Bold(true),
		CacheLow:    lipgloss.NewStyle().Foreground(p.CacheLow),
	}
}

// StatusIcon returns the single-glyph run status indicator.
func StatusIcon(status string) string {
	switch strings.ToLower(strings.TrimSpace(status)) {
	case "running":
		return "●"
	case "queued":
		return "○"
	case "completed":
		return "✓"
	case "failed":
		return "✗"
	default:
		return "·"
	}
}

// StatusStyle returns the style corresponding to a run status value.
func (t Theme) StatusStyle(status string) lipgloss.Style {
	switch strings.ToLower(strings.TrimSpace(status)) {
	case "running":
		return t.StatusRunning
	case "queued":
		return t.StatusQueued
	case "completed":
		return t.StatusCompleted
	case "failed":
		return t.StatusFailed
	default:
		return t.Muted
	}
}

// RenderStatusBadge renders a run status with its icon and semantic color.
func RenderStatusBadge(status string, theme Theme) string {
	trimmed := strings.TrimSpace(status)
	if trimmed == "" {
		return theme.Muted.Render("-")
	}
	norm := strings.ToLower(trimmed)
	return theme.StatusStyle(norm).Render(StatusIcon(norm) + " " + norm)
}

// DecisionStyle returns the badge style for a run or compose decision.
func (t Theme) DecisionStyle(decision string) lipgloss.Style {
	switch strings.ToLower(strings.TrimSpace(decision)) {
	case "adopt", "adopt_inv", "adopt_dom", "synthesize":
		return t.DecisionAdopt
	case "keep", "keep_base":
		return t.DecisionKeep
	case "rollback":
		return t.DecisionRollback
	default:
		return t.Muted
	}
}

// RenderDecisionBadge renders a normalized decision badge (ADOPT, KEEP, ROLLBACK).
func RenderDecisionBadge(decision string, theme Theme) string {
	trimmed := strings.TrimSpace(decision)
	if trimmed == "" {
		return theme.Muted.Render("-")
	}
	switch strings.ToLower(trimmed) {
	case "adopt":
		return theme.DecisionAdopt.Render("ADOPT")
	case "keep", "keep_base":
		return theme.DecisionKeep.Render("KEEP")
	case "rollback":
		return theme.DecisionRollback.Render("ROLLBACK")
	case "adopt_inv", "adopt_dom", "synthesize":
		return theme.DecisionAdopt.Render(strings.ToUpper(trimmed))
	default:
		return theme.Muted.Render(strings.ToUpper(trimmed))
	}
}

// ConfidenceStyle returns the style for a library confidence level.
func (t Theme) ConfidenceStyle(confidence string) lipgloss.Style {
	switch strings.ToLower(strings.TrimSpace(confidence)) {
	case "high":
		return t.ConfidenceHigh
	case "medium", "med":
		return t.ConfidenceMed
	case "low":
		return t.ConfidenceLow
	default:
		return t.Muted
	}
}

// RenderConfidenceBadge renders a normalized confidence badge (HIGH, MED, LOW).
func RenderConfidenceBadge(confidence string, theme Theme) string {
	trimmed := strings.TrimSpace(confidence)
	if trimmed == "" {
		return theme.Muted.Render("-")
	}
	switch strings.ToLower(trimmed) {
	case "high":
		return theme.ConfidenceHigh.Render("HIGH")
	case "medium", "med":
		return theme.ConfidenceMed.Render("MED")
	case "low":
		return theme.ConfidenceLow.Render("LOW")
	default:
		return theme.Muted.Render(strings.ToUpper(trimmed))
	}
}

// VerdictStyle returns the style for an attribution verdict value.
func (t Theme) VerdictStyle(verdict string) lipgloss.Style {
	switch strings.ToLower(strings.TrimSpace(verdict)) {
	case "helped":
		return t.VerdictHelped
	case "hurt":
		return t.VerdictHurt
	case "confounded":
		return t.VerdictConfounded
	case "no_effect":
		return t.VerdictNeutral
	default:
		return t.Muted
	}
}

// RenderVerdictBadge renders a styled attribution verdict label.
func RenderVerdictBadge(verdict string, theme Theme) string {
	trimmed := strings.TrimSpace(verdict)
	if trimmed == "" {
		return theme.Muted.Render("-")
	}
	norm := strings.ToLower(trimmed)
	return theme.VerdictStyle(norm).Render(norm)
}

// ClassifyCacheRate maps a cache hit ratio (0.0..1.0) to its display tier.
func ClassifyCacheRate(rate float64) CacheTier {
	if math.IsNaN(rate) || math.IsInf(rate, -1) {
		return CacheTierLow
	}
	clamped := ClampRatio(rate)
	if clamped >= CacheHighThreshold {
		return CacheTierHigh
	}
	if clamped >= CacheMediumThreshold {
		return CacheTierMedium
	}
	return CacheTierLow
}

// CacheRateStyle returns the color style corresponding to a cache hit ratio.
func (t Theme) CacheRateStyle(rate float64) lipgloss.Style {
	switch ClassifyCacheRate(rate) {
	case CacheTierHigh:
		return t.CacheHigh
	case CacheTierMedium:
		return t.CacheMedium
	default:
		return t.CacheLow
	}
}
