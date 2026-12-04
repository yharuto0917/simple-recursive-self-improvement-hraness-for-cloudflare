package render

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"charm.land/lipgloss/v2"
)

const (
	// DefaultCacheBarWidth is the default cell width of the cache hit gauge bar.
	DefaultCacheBarWidth = 10

	// Exact trajectory event tag prefixes emitted by src/executor/trajectory.ts.
	TagPrefixAssistant        = "[ASSISTANT]"
	TagPrefixAction           = "[ACTION]"
	TagPrefixObservation      = "[OBSERVATION]"
	TagPrefixObservationError = "[OBSERVATION ERROR]"
	TagPrefixHookBlock        = "[HOOK BLOCK]"
	TagPrefixHint             = "[HINT]"
	TagPrefixOmitted          = "[... omitted "

	noChangesText = "No changes."
)

// ClampRatio clamps a floating-point ratio to [0.0, 1.0].
// NaN and -Inf map to 0.0; +Inf maps to 1.0.
func ClampRatio(ratio float64) float64 {
	if math.IsNaN(ratio) || ratio <= 0 {
		return 0
	}
	if math.IsInf(ratio, 1) || ratio >= 1 {
		return 1
	}
	return ratio
}

// RenderDiff colorizes a Workers editsMd diff document line-by-line by prefix
// (+, -, @@, ##). Empty inputs and "No changes." render in muted style.
func RenderDiff(editsMd string, theme Theme) string {
	normalized := strings.ReplaceAll(editsMd, "\r\n", "\n")
	trimmed := strings.TrimSpace(normalized)
	if trimmed == "" || trimmed == noChangesText {
		return theme.Muted.Render(noChangesText)
	}

	lines := strings.Split(normalized, "\n")
	out := make([]string, len(lines))
	for i, line := range lines {
		switch {
		case strings.HasPrefix(line, "## ") || line == "##":
			out[i] = theme.DiffHeader.Render(line)
		case strings.HasPrefix(line, "@@"):
			out[i] = theme.DiffHunk.Render(line)
		case strings.HasPrefix(line, "+"):
			out[i] = theme.DiffAdd.Render(line)
		case strings.HasPrefix(line, "-"):
			out[i] = theme.DiffRemove.Render(line)
		case strings.HasPrefix(line, "```") || strings.HasPrefix(line, "... (truncated"):
			out[i] = theme.DiffMeta.Render(line)
		default:
			out[i] = theme.DiffContext.Render(line)
		}
	}
	return strings.Join(out, "\n")
}

type trajectorySection int

const (
	sectionNone trajectorySection = iota
	sectionAssistant
	sectionAction
	sectionObservation
	sectionObservationError
	sectionHookBlock
)

// RenderTrajectory colorizes an executor trajectory string according to the
// 5 Workers event tags ([ASSISTANT], [ACTION], [OBSERVATION],
// [OBSERVATION ERROR], [HOOK BLOCK]) plus inline [HINT] and omission markers.
func RenderTrajectory(trajectory string, theme Theme) string {
	if trajectory == "" {
		return ""
	}
	normalized := strings.ReplaceAll(trajectory, "\r\n", "\n")
	lines := strings.Split(normalized, "\n")
	out := make([]string, len(lines))

	current := sectionNone
	for i, line := range lines {
		// Check [OBSERVATION ERROR] before [OBSERVATION] because both share a prefix.
		switch {
		case strings.HasPrefix(line, TagPrefixObservationError):
			current = sectionObservationError
			out[i] = renderObservationErrorLine(line, theme)
		case strings.HasPrefix(line, TagPrefixHookBlock):
			current = sectionHookBlock
			out[i] = theme.TagHookBlock.Render(line)
		case strings.HasPrefix(line, TagPrefixAssistant):
			current = sectionAssistant
			out[i] = renderTaggedLine(TagPrefixAssistant, line, theme.TagAssistant, theme.Value)
		case strings.HasPrefix(line, TagPrefixAction):
			current = sectionAction
			out[i] = renderTaggedLine(TagPrefixAction, line, theme.TagAction, theme.Value)
		case strings.HasPrefix(line, TagPrefixObservation):
			current = sectionObservation
			out[i] = renderTaggedLine(TagPrefixObservation, line, theme.TagObservation, theme.Muted)
		case strings.HasPrefix(line, TagPrefixOmitted):
			current = sectionNone
			out[i] = theme.Muted.Render(line)
		default:
			out[i] = renderContinuationLine(line, current, theme)
		}
	}
	return strings.Join(out, "\n")
}

func renderTaggedLine(prefix, line string, tagStyle, bodyStyle lipgloss.Style) string {
	rest := strings.TrimPrefix(line, prefix)
	if rest == "" {
		return tagStyle.Render(prefix)
	}
	return tagStyle.Render(prefix) + bodyStyle.Render(rest)
}

func renderObservationErrorLine(line string, theme Theme) string {
	idx := strings.Index(line, TagPrefixHint)
	if idx < 0 {
		return theme.TagObservationError.Render(line)
	}
	errPart := line[:idx]
	hintPart := line[idx:]
	return theme.TagObservationError.Render(errPart) + theme.TagHint.Render(hintPart)
}

func renderContinuationLine(line string, section trajectorySection, theme Theme) string {
	if line == "" {
		return ""
	}
	switch section {
	case sectionObservationError:
		return renderObservationErrorLine(line, theme)
	case sectionHookBlock:
		return theme.TagHookBlock.Render(line)
	case sectionObservation:
		return theme.Muted.Render(line)
	default:
		return theme.Value.Render(line)
	}
}

// RenderBar builds a bracketed block-character gauge bar, e.g. "[███████░░░]".
// Non-positive widths default to DefaultCacheBarWidth.
func RenderBar(ratio float64, width int) string {
	if width <= 0 {
		width = DefaultCacheBarWidth
	}
	clamped := ClampRatio(ratio)
	filled := int(math.Round(clamped * float64(width)))
	if filled < 0 {
		filled = 0
	}
	if filled > width {
		filled = width
	}
	return "[" + strings.Repeat("█", filled) + strings.Repeat("░", width-filled) + "]"
}

// RenderCacheGauge renders a colorized prompt cache hit rate gauge, e.g.
// "70.0% [███████░░░]", colored by tier (>=50% green, 20-49% yellow, <20% gray).
func RenderCacheGauge(rate float64, width int, theme Theme) string {
	clamped := ClampRatio(rate)
	text := fmt.Sprintf("%s %s", FormatPercent(clamped), RenderBar(clamped, width))
	return theme.CacheRateStyle(clamped).Render(text)
}

// FormatInt formats an integer with ASCII thousands separators (e.g. "12,345").
func FormatInt(n int) string {
	return FormatInt64(int64(n))
}

// FormatInt64 formats a 64-bit integer with ASCII thousands separators.
func FormatInt64(n int64) string {
	raw := strconv.FormatInt(n, 10)
	neg := strings.HasPrefix(raw, "-")
	digits := raw
	if neg {
		digits = raw[1:]
	}
	if len(digits) <= 3 {
		return raw
	}

	var b strings.Builder
	b.Grow(len(raw) + (len(digits)-1)/3)
	if neg {
		b.WriteByte('-')
	}
	lead := len(digits) % 3
	if lead == 0 {
		lead = 3
	}
	b.WriteString(digits[:lead])
	for i := lead; i < len(digits); i += 3 {
		b.WriteByte(',')
		b.WriteString(digits[i : i+3])
	}
	return b.String()
}

// FormatPercent formats a ratio in [0.0, 1.0] as a 1-decimal percentage ("70.0%").
func FormatPercent(ratio float64) string {
	return fmt.Sprintf("%.1f%%", ClampRatio(ratio)*100)
}

// FormatPercentCompact formats a ratio in [0.0, 1.0] as a rounded integer percentage ("70%").
func FormatPercentCompact(ratio float64) string {
	return fmt.Sprintf("%.0f%%", ClampRatio(ratio)*100)
}

// FormatTimestamp formats an ISO8601/RFC3339 timestamp into a deterministic UTC
// display string ("2006-01-02 15:04:05Z"). Empty values return "-"; unparseable
// values return the trimmed input unchanged.
func FormatTimestamp(iso string) string {
	trimmed := strings.TrimSpace(iso)
	if trimmed == "" {
		return "-"
	}
	parsed, ok := parseISO8601(trimmed)
	if !ok {
		return trimmed
	}
	return parsed.UTC().Format("2006-01-02 15:04:05Z")
}

// FormatTimestampShort formats an ISO8601/RFC3339 timestamp into a compact UTC
// display string ("01-02 15:04:05") suitable for narrow tables and panes.
func FormatTimestampShort(iso string) string {
	trimmed := strings.TrimSpace(iso)
	if trimmed == "" {
		return "-"
	}
	parsed, ok := parseISO8601(trimmed)
	if !ok {
		return trimmed
	}
	return parsed.UTC().Format("01-02 15:04:05")
}

// FormatTimeClock formats a time.Time as a deterministic UTC clock ("15:04:05Z").
func FormatTimeClock(t time.Time) string {
	if t.IsZero() {
		return "-"
	}
	return t.UTC().Format("15:04:05Z")
}

func parseISO8601(s string) (time.Time, bool) {
	if t, err := time.Parse(time.RFC3339Nano, s); err == nil {
		return t, true
	}
	if t, err := time.Parse(time.RFC3339, s); err == nil {
		return t, true
	}
	return time.Time{}, false
}

// Truncate shortens s to at most maxRunes Unicode code points, appending "…"
// when truncated and maxRunes >= 2.
func Truncate(s string, maxRunes int) string {
	if maxRunes <= 0 {
		return ""
	}
	if utf8.RuneCountInString(s) <= maxRunes {
		return s
	}
	runes := []rune(s)
	if maxRunes == 1 {
		return string(runes[:1])
	}
	return string(runes[:maxRunes-1]) + "…"
}

// SingleLine collapses newlines and repeated whitespace into single spaces.
func SingleLine(s string) string {
	return strings.Join(strings.Fields(s), " ")
}
