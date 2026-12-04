package render

import (
	"math"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"charm.land/lipgloss/v2"
)

func TestNewThemeDarkAndLight(t *testing.T) {
	dark := NewTheme(true)
	light := NewTheme(false)
	def := DefaultTheme()

	if !dark.IsDark {
		t.Fatal("expected NewTheme(true).IsDark to be true")
	}
	if light.IsDark {
		t.Fatal("expected NewTheme(false).IsDark to be false")
	}
	if !def.IsDark {
		t.Fatal("expected DefaultTheme().IsDark to be true")
	}

	// Dark and light palettes must produce distinct rendered ANSI output.
	if dark.DiffAdd.Render("+a") == light.DiffAdd.Render("+a") {
		t.Errorf("expected dark and light DiffAdd styles to differ, both rendered %q", dark.DiffAdd.Render("+a"))
	}
	if dark.Accent.Render("Harness²") == light.Accent.Render("Harness²") {
		t.Errorf("expected dark and light Accent styles to differ")
	}
	if dark.CacheHigh.Render("70%") == light.CacheHigh.Render("70%") {
		t.Errorf("expected dark and light CacheHigh styles to differ")
	}
}

func TestDeterministicNonTTYOutput(t *testing.T) {
	theme := DefaultTheme()
	sampleDiff := "## system (modified)\n@@ -1,2 +1,2 @@\n-old\n+new"

	first := RenderDiff(sampleDiff, theme)
	second := RenderDiff(sampleDiff, theme)
	if first != second {
		t.Fatalf("expected deterministic output:\nfirst:  %q\nsecond: %q", first, second)
	}
	// Lip Gloss v2 emits ANSI SGR codes deterministically even without a TTY.
	if !strings.Contains(first, "\x1b[") {
		t.Errorf("expected ANSI styling in non-TTY RenderDiff output, got %q", first)
	}
}

func TestRenderDiff(t *testing.T) {
	theme := DefaultTheme()

	t.Run("no changes and empty inputs", func(t *testing.T) {
		want := theme.Muted.Render("No changes.")
		for _, input := range []string{"", "   \n\t ", "No changes.", "No changes.\n"} {
			if got := RenderDiff(input, theme); got != want {
				t.Errorf("RenderDiff(%q) = %q, want %q", input, got, want)
			}
		}
	})

	t.Run("line prefixes colorized distinctly", func(t *testing.T) {
		input := strings.Join([]string{
			"## system (modified)",
			"Modified system prompt (+1/-1 lines)",
			"",
			"```diff",
			"@@ -1,3 +1,3 @@",
			" context line",
			"-removed line",
			"+added line",
			"```",
			"... (truncated to 12000 chars)",
		}, "\r\n")

		got := RenderDiff(input, theme)
		lines := strings.Split(got, "\n")
		if len(lines) != 10 {
			t.Fatalf("expected 10 lines, got %d: %q", len(lines), got)
		}

		checks := []struct {
			idx  int
			name string
			want string
		}{
			{0, "## header", theme.DiffHeader.Render("## system (modified)")},
			{1, "summary context", theme.DiffContext.Render("Modified system prompt (+1/-1 lines)")},
			{3, "code fence", theme.DiffMeta.Render("```diff")},
			{4, "@@ hunk", theme.DiffHunk.Render("@@ -1,3 +1,3 @@")},
			{5, "context", theme.DiffContext.Render(" context line")},
			{6, "- removed", theme.DiffRemove.Render("-removed line")},
			{7, "+ added", theme.DiffAdd.Render("+added line")},
			{8, "closing fence", theme.DiffMeta.Render("```")},
			{9, "truncation meta", theme.DiffMeta.Render("... (truncated to 12000 chars)")},
		}
		for _, tc := range checks {
			if lines[tc.idx] != tc.want {
				t.Errorf("%s (line %d):\ngot  %q\nwant %q", tc.name, tc.idx, lines[tc.idx], tc.want)
			}
		}

		// Verify all 4 diff prefix styles produce distinct ANSI wrappers.
		styled := map[string]string{
			"header": theme.DiffHeader.Render("x"),
			"hunk":   theme.DiffHunk.Render("x"),
			"add":    theme.DiffAdd.Render("x"),
			"remove": theme.DiffRemove.Render("x"),
		}
		seen := make(map[string]string, len(styled))
		for name, rendered := range styled {
			if prev, dup := seen[rendered]; dup {
				t.Errorf("diff style %q collided with %q (%q)", name, prev, rendered)
			}
			seen[rendered] = name
		}
	})
}

func TestRenderTrajectoryFiveTags(t *testing.T) {
	theme := DefaultTheme()

	if got := RenderTrajectory("", theme); got != "" {
		t.Fatalf("RenderTrajectory(\"\") = %q, want empty", got)
	}

	input := strings.Join([]string{
		`[ASSISTANT] Let me inspect the workspace.`,
		`[ACTION] read_file({"name":"data.txt"})`,
		`[OBSERVATION] read_file: {"content":"hello"}`,
		`...[truncated 120 chars]...`,
		`[OBSERVATION ERROR] read_file: File not found [HINT] Check list_files first.`,
		`[HOOK BLOCK] [hook:require-summary] Missing summary artifact (artifact missing)`,
		`[... omitted 4 middle trajectory event(s); preserved 1 error/block event(s) ...]`,
	}, "\n")

	got := RenderTrajectory(input, theme)
	lines := strings.Split(got, "\n")
	if len(lines) != 7 {
		t.Fatalf("expected 7 lines, got %d", len(lines))
	}

	wantLines := []string{
		theme.TagAssistant.Render("[ASSISTANT]") + theme.Value.Render(" Let me inspect the workspace."),
		theme.TagAction.Render("[ACTION]") + theme.Value.Render(` read_file({"name":"data.txt"})`),
		theme.TagObservation.Render("[OBSERVATION]") + theme.Muted.Render(` read_file: {"content":"hello"}`),
		theme.Muted.Render("...[truncated 120 chars]..."),
		theme.TagObservationError.Render("[OBSERVATION ERROR] read_file: File not found ") + theme.TagHint.Render("[HINT] Check list_files first."),
		theme.TagHookBlock.Render("[HOOK BLOCK] [hook:require-summary] Missing summary artifact (artifact missing)"),
		theme.Muted.Render("[... omitted 4 middle trajectory event(s); preserved 1 error/block event(s) ...]"),
	}

	for i, want := range wantLines {
		if lines[i] != want {
			t.Errorf("line %d:\ngot  %q\nwant %q", i, lines[i], want)
		}
	}

	// Ensure [OBSERVATION ERROR] is NOT misclassified as [OBSERVATION].
	errWithoutHint := RenderTrajectory("[OBSERVATION ERROR] boom", theme)
	if errWithoutHint != theme.TagObservationError.Render("[OBSERVATION ERROR] boom") {
		t.Errorf("[OBSERVATION ERROR] without hint mismatch: got %q", errWithoutHint)
	}

	// Verify all 5 tags have distinct colors.
	tagRenders := map[string]string{
		"assistant":         theme.TagAssistant.Render("tag"),
		"action":            theme.TagAction.Render("tag"),
		"observation":       theme.TagObservation.Render("tag"),
		"observation_error": theme.TagObservationError.Render("tag"),
		"hook_block":        theme.TagHookBlock.Render("tag"),
	}
	seen := make(map[string]string, len(tagRenders))
	for name, rendered := range tagRenders {
		if prev, dup := seen[rendered]; dup {
			t.Errorf("trajectory tag style %q collided with %q (%q)", name, prev, rendered)
		}
		seen[rendered] = name
	}
}

func TestCacheGaugeTiersAndBars(t *testing.T) {
	theme := DefaultTheme()

	cases := []struct {
		name     string
		rate     float64
		width    int
		wantTier CacheTier
		wantText string
	}{
		{"high 70%", 0.70, 10, CacheTierHigh, "70.0% [███████░░░]"},
		{"high boundary 50%", 0.50, 10, CacheTierHigh, "50.0% [█████░░░░░]"},
		{"high 100%", 1.0, 10, CacheTierHigh, "100.0% [██████████]"},
		{"high clamped >1", 1.5, 10, CacheTierHigh, "100.0% [██████████]"},
		{"medium upper 49.9%", 0.499, 10, CacheTierMedium, "49.9% [█████░░░░░]"},
		{"medium 30%", 0.30, 10, CacheTierMedium, "30.0% [███░░░░░░░]"},
		{"medium boundary 20%", 0.20, 10, CacheTierMedium, "20.0% [██░░░░░░░░]"},
		{"low upper 19.9%", 0.199, 10, CacheTierLow, "19.9% [██░░░░░░░░]"},
		{"low 0%", 0.0, 10, CacheTierLow, "0.0% [░░░░░░░░░░]"},
		{"low negative clamped", -0.25, 10, CacheTierLow, "0.0% [░░░░░░░░░░]"},
		{"low NaN clamped", math.NaN(), 10, CacheTierLow, "0.0% [░░░░░░░░░░]"},
		{"default width when <=0", 0.50, 0, CacheTierHigh, "50.0% [█████░░░░░]"},
		{"custom width 5", 0.60, 5, CacheTierHigh, "60.0% [███░░]"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tier := ClassifyCacheRate(tc.rate); tier != tc.wantTier {
				t.Errorf("ClassifyCacheRate(%v) = %v, want %v", tc.rate, tier, tc.wantTier)
			}
			got := RenderCacheGauge(tc.rate, tc.width, theme)
			want := theme.CacheRateStyle(tc.rate).Render(tc.wantText)
			if got != want {
				t.Errorf("RenderCacheGauge(%v, %d) = %q, want %q", tc.rate, tc.width, got, want)
			}
		})
	}

	// Ensure the 3 tiers render with distinct styles.
	high := theme.CacheRateStyle(0.75).Render("x")
	med := theme.CacheRateStyle(0.35).Render("x")
	low := theme.CacheRateStyle(0.10).Render("x")
	if high == med || med == low || high == low {
		t.Errorf("expected distinct styles across cache tiers: high=%q med=%q low=%q", high, med, low)
	}
}

func TestBadgesAndIcons(t *testing.T) {
	theme := DefaultTheme()

	statusCases := []struct {
		in   string
		icon string
		want string
	}{
		{"running", "●", theme.StatusRunning.Render("● running")},
		{"QUEUED", "○", theme.StatusQueued.Render("○ queued")},
		{"completed", "✓", theme.StatusCompleted.Render("✓ completed")},
		{"failed", "✗", theme.StatusFailed.Render("✗ failed")},
		{"unknown", "·", theme.Muted.Render("· unknown")},
		{"", "·", theme.Muted.Render("-")},
	}
	for _, tc := range statusCases {
		if got := StatusIcon(tc.in); got != tc.icon {
			t.Errorf("StatusIcon(%q) = %q, want %q", tc.in, got, tc.icon)
		}
		if got := RenderStatusBadge(tc.in, theme); got != tc.want {
			t.Errorf("RenderStatusBadge(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}

	decisionCases := []struct {
		in   string
		want string
	}{
		{"adopt", theme.DecisionAdopt.Render("ADOPT")},
		{"ADOPT", theme.DecisionAdopt.Render("ADOPT")},
		{"keep_base", theme.DecisionKeep.Render("KEEP")},
		{"KEEP", theme.DecisionKeep.Render("KEEP")},
		{"rollback", theme.DecisionRollback.Render("ROLLBACK")},
		{"SYNTHESIZE", theme.DecisionAdopt.Render("SYNTHESIZE")},
		{"", theme.Muted.Render("-")},
	}
	for _, tc := range decisionCases {
		if got := RenderDecisionBadge(tc.in, theme); got != tc.want {
			t.Errorf("RenderDecisionBadge(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}

	confCases := []struct {
		in   string
		want string
	}{
		{"high", theme.ConfidenceHigh.Render("HIGH")},
		{"HIGH", theme.ConfidenceHigh.Render("HIGH")},
		{"medium", theme.ConfidenceMed.Render("MED")},
		{"MED", theme.ConfidenceMed.Render("MED")},
		{"low", theme.ConfidenceLow.Render("LOW")},
		{"", theme.Muted.Render("-")},
	}
	for _, tc := range confCases {
		if got := RenderConfidenceBadge(tc.in, theme); got != tc.want {
			t.Errorf("RenderConfidenceBadge(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}

	verdictCases := []struct {
		in   string
		want string
	}{
		{"helped", theme.VerdictHelped.Render("helped")},
		{"hurt", theme.VerdictHurt.Render("hurt")},
		{"no_effect", theme.VerdictNeutral.Render("no_effect")},
		{"confounded", theme.VerdictConfounded.Render("confounded")},
		{"", theme.Muted.Render("-")},
	}
	for _, tc := range verdictCases {
		if got := RenderVerdictBadge(tc.in, theme); got != tc.want {
			t.Errorf("RenderVerdictBadge(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestNumberPercentAndTimestampFormatting(t *testing.T) {
	intCases := []struct {
		in   int64
		want string
	}{
		{0, "0"},
		{7, "7"},
		{999, "999"},
		{1000, "1,000"},
		{12345, "12,345"},
		{1234567, "1,234,567"},
		{-1000, "-1,000"},
		{-123456789, "-123,456,789"},
		{math.MinInt64, "-9,223,372,036,854,775,808"},
	}
	for _, tc := range intCases {
		if got := FormatInt64(tc.in); got != tc.want {
			t.Errorf("FormatInt64(%d) = %q, want %q", tc.in, got, tc.want)
		}
	}
	if got := FormatInt(24000); got != "24,000" {
		t.Errorf("FormatInt(24000) = %q, want 24,000", got)
	}

	if got := FormatPercent(0.704); got != "70.4%" {
		t.Errorf("FormatPercent(0.704) = %q, want 70.4%%", got)
	}
	if got := FormatPercentCompact(0.704); got != "70%" {
		t.Errorf("FormatPercentCompact(0.704) = %q, want 70%%", got)
	}
	if got := FormatPercent(math.Inf(1)); got != "100.0%" {
		t.Errorf("FormatPercent(+Inf) = %q, want 100.0%%", got)
	}

	tsCases := []struct {
		in        string
		wantFull  string
		wantShort string
	}{
		{"", "-", "-"},
		{"   ", "-", "-"},
		{"2026-04-12T10:23:45.123Z", "2026-04-12 10:23:45Z", "04-12 10:23:45"},
		{"2026-04-12T19:23:45+09:00", "2026-04-12 10:23:45Z", "04-12 10:23:45"},
		{"not-a-timestamp", "not-a-timestamp", "not-a-timestamp"},
	}
	for _, tc := range tsCases {
		if got := FormatTimestamp(tc.in); got != tc.wantFull {
			t.Errorf("FormatTimestamp(%q) = %q, want %q", tc.in, got, tc.wantFull)
		}
		if got := FormatTimestampShort(tc.in); got != tc.wantShort {
			t.Errorf("FormatTimestampShort(%q) = %q, want %q", tc.in, got, tc.wantShort)
		}
	}

	if got := FormatTimeClock(time.Time{}); got != "-" {
		t.Errorf("FormatTimeClock(zero) = %q, want -", got)
	}
	fixed := time.Date(2026, 4, 12, 19, 5, 9, 0, time.FixedZone("JST", 9*3600))
	if got := FormatTimeClock(fixed); got != "10:05:09Z" {
		t.Errorf("FormatTimeClock(fixed) = %q, want 10:05:09Z", got)
	}

	if got := Truncate("hello", 10); got != "hello" {
		t.Errorf("Truncate short = %q", got)
	}
	if got := Truncate("hello world", 5); got != "hell…" {
		t.Errorf("Truncate ASCII = %q, want hell…", got)
	}
	if got := Truncate("日本語のテスト", 4); got != "日本語…" {
		t.Errorf("Truncate multi-byte = %q, want 日本語…", got)
	}
	if got := Truncate("abc", 1); got != "a" {
		t.Errorf("Truncate 1 = %q, want a", got)
	}
	if got := Truncate("abc", 0); got != "" {
		t.Errorf("Truncate 0 = %q, want empty", got)
	}
	if got := SingleLine("  hello\n\tworld  \n foo "); got != "hello world foo" {
		t.Errorf("SingleLine = %q, want 'hello world foo'", got)
	}
}

func TestDisplayWidthAndTruncateWidth(t *testing.T) {
	if got := DisplayWidth("日本語"); got != 6 {
		t.Errorf("DisplayWidth(\"日本語\") = %d, want 6", got)
	}
	if got := DisplayWidth("abc"); got != 3 {
		t.Errorf("DisplayWidth(\"abc\") = %d, want 3", got)
	}

	cases := []struct {
		name    string
		input   string
		maxCols int
		want    string
	}{
		{"negative maxCols", "hello", -1, ""},
		{"zero maxCols", "hello", 0, ""},
		{"empty input", "", 5, ""},
		{"ascii fits exact", "hello", 5, "hello"},
		{"ascii fits wider", "hello", 10, "hello"},
		{"ascii width 1 truncated", "hello", 1, "…"},
		{"ascii width 2", "hello", 2, "h…"},
		{"ascii width 4", "hello", 4, "hel…"},
		{"cjk width 0", "日本語の教訓テスト", 0, ""},
		{"cjk width 1", "日本語の教訓テスト", 1, "…"},
		{"cjk width 2 cannot fit 2-cell+ellipsis", "日本語の教訓テスト", 2, "…"},
		{"cjk width 3", "日本語の教訓テスト", 3, "日…"},
		{"cjk width 4", "日本語の教訓テスト", 4, "日…"},
		{"cjk width 5", "日本語の教訓テスト", 5, "日本…"},
		{"cjk width 10", "日本語の教訓テスト", 10, "日本語の…"},
		{"cjk fits exact", "日本語", 6, "日本語"},
		{"mixed ascii+cjk width 4", "a日b本c", 4, "a日…"},
		{"mixed ascii+cjk width 5", "a日b本c", 5, "a日b…"},
		{"mixed ascii+cjk width 6", "a日b本c", 6, "a日b…"},
		{"mixed ascii+cjk fits", "a日b本c", 7, "a日b本c"},
		{"combining mark preserved", "e\u0301ab", 2, "e\u0301…"},
		{"combining mark fits", "e\u0301ab", 3, "e\u0301ab"},
		{"variation selector not split", "a\u2764\uFE0Fb", 3, "a…"},
		{"emoji width 2 cannot fit with ellipsis", "🚀abc", 2, "…"},
		{"emoji width 3", "🚀abc", 3, "🚀…"},
		{"emoji width 4", "🚀abc", 4, "🚀a…"},
		{"zwj family emoji width 2", "👨‍👩‍👧‍👦abc", 2, "…"},
		{"zwj family emoji width 3", "👨‍👩‍👧‍👦abc", 3, "👨‍👩‍👧‍👦…"},
		{"flag emoji width 2", "🇯🇵abc", 2, "…"},
		{"flag emoji width 3", "🇯🇵abc", 3, "🇯🇵…"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := TruncateWidth(tc.input, tc.maxCols)
			if got != tc.want {
				t.Errorf("TruncateWidth(%q, %d) = %q, want %q", tc.input, tc.maxCols, got, tc.want)
			}
			if !utf8.ValidString(got) {
				t.Errorf("TruncateWidth(%q, %d) produced invalid UTF-8: %q", tc.input, tc.maxCols, got)
			}
			wantBound := tc.maxCols
			if wantBound < 0 {
				wantBound = 0
			}
			if w := lipgloss.Width(got); w > wantBound {
				t.Errorf("lipgloss.Width(TruncateWidth(%q, %d)) = %d > %d (got %q)", tc.input, tc.maxCols, w, wantBound, got)
			}
		})
	}

	// Exhaustive sweep across widths 0..20 for tricky inputs to guarantee width invariant.
	inputs := []string{
		"hello world",
		"日本語の教訓テスト",
		"a日b本c語d",
		"e\u0301a\u0301b\u0301c\u0301",
		"🚀🔥✨test",
		"👨‍👩‍👧‍👦🇯🇵日本語abc",
		"a\u2764\uFE0Fb\u2764\uFE0Fc",
		"ab\ncdefgh",
	}
	for _, in := range inputs {
		for maxCols := 0; maxCols <= 20; maxCols++ {
			got := TruncateWidth(in, maxCols)
			if w := lipgloss.Width(got); w > maxCols {
				t.Fatalf("invariant violated: input=%q maxCols=%d got=%q width=%d", in, maxCols, got, w)
			}
			if !utf8.ValidString(got) {
				t.Fatalf("invalid UTF-8: input=%q maxCols=%d got=%q", in, maxCols, got)
			}
		}
	}
}
