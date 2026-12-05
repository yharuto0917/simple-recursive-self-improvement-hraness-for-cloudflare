package tui

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"charm.land/lipgloss/v2"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/render"
)

func marshalStep[T stepPayload](t *testing.T, v T) json.RawMessage {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("marshal step payload: %v", err)
	}
	return b
}

type stepPayload interface {
	api.RolloutResult | api.ProposeStepPayload | api.ComposeStepPayload | api.ReflectStepPayload
}

func TestRenderStepProgressBarStates(t *testing.T) {
	theme := render.DefaultTheme()

	// 1. Running at final-rollout with composeDecision=SYNTHESIZE
	runningRun := api.RunSummary{
		RunID:           "run_11111111-1111-1111-1111-111111111111",
		Status:          api.RunStatusRunning,
		CurrentStep:     strPtr(api.PhaseFinalRollout),
		ComposeDecision: strPtr(api.ComposeDecisionSynthesize),
	}
	barRunning := RenderStepProgressBar(runningRun, nil, "⠋", theme)
	plainRunning := stripANSI(barRunning)
	for _, want := range []string{"[✓ base]", "[✓ propose]", "[✓ probe]", "[✓ compose:SYNTHESIZE]", "[⠋ final]", "[· reflect]"} {
		if !strings.Contains(plainRunning, want) {
			t.Errorf("running progress bar missing %q: %s", want, plainRunning)
		}
	}
	// Verify spinner and active label are styled separately without nested ANSI reset breaking label styling.
	if !strings.Contains(barRunning, theme.StepActive.Render(" final]")) {
		t.Errorf("expected active step label to retain StepActive styling: %q", barRunning)
	}

	// 2. Completed normal adopt
	completedRun := api.RunSummary{
		Status:          api.RunStatusCompleted,
		ComposeDecision: strPtr(api.ComposeDecisionAdoptINV),
		Decision:        strPtr(api.RunDecisionAdopt),
	}
	barDone := stripANSI(RenderStepProgressBar(completedRun, nil, "⠋", theme))
	for _, want := range []string{"[✓ base]", "[✓ propose]", "[✓ probe]", "[✓ compose:ADOPT_INV]", "[✓ final]", "[✓ reflect]"} {
		if !strings.Contains(barDone, want) {
			t.Errorf("completed progress bar missing %q: %s", want, barDone)
		}
	}

	// 3. KEEP_BASE skips final & reflect as [– skip]
	keepBaseRun := api.RunSummary{
		Status:          api.RunStatusCompleted,
		ComposeDecision: strPtr(api.ComposeDecisionKeepBase),
		Decision:        strPtr(api.RunDecisionKeepBase),
	}
	barSkip := stripANSI(RenderStepProgressBar(keepBaseRun, nil, "⠋", theme))
	if !strings.Contains(barSkip, "[✓ compose:KEEP_BASE]") {
		t.Errorf("KEEP_BASE bar missing compose:KEEP_BASE: %s", barSkip)
	}
	if strings.Count(barSkip, "[– skip]") != 2 {
		t.Errorf("expected 2 [– skip] entries for final & reflect on KEEP_BASE, got: %s", barSkip)
	}

	// 4. Zero-diff compose (composeDecision=SYNTHESIZE, decision=keep_base, completed) ALSO skips final & reflect
	zeroDiffRun := api.RunSummary{
		Status:          api.RunStatusCompleted,
		ComposeDecision: strPtr(api.ComposeDecisionSynthesize),
		Decision:        strPtr(api.RunDecisionKeepBase),
	}
	barZeroDiff := stripANSI(RenderStepProgressBar(zeroDiffRun, nil, "⠋", theme))
	if !strings.Contains(barZeroDiff, "[✓ compose:SYNTHESIZE]") || strings.Count(barZeroDiff, "[– skip]") != 2 {
		t.Errorf("zero-diff keep_base bar should skip final & reflect, got: %s", barZeroDiff)
	}

	// 5. Failed at probe highlights failed step in red (theme.StepFailed)
	failedRun := api.RunSummary{
		Status:      api.RunStatusFailed,
		CurrentStep: strPtr(api.PhaseProbe),
	}
	barFail := RenderStepProgressBar(failedRun, nil, "⠋", theme)
	expectedRedProbe := theme.StepFailed.Render("[✗ probe]")
	if !strings.Contains(barFail, expectedRedProbe) {
		t.Errorf("expected failed probe styled with StepFailed %q in %q", expectedRedProbe, barFail)
	}
	if !strings.Contains(stripANSI(barFail), "[✓ base]") || !strings.Contains(stripANSI(barFail), "[✓ propose]") || !strings.Contains(stripANSI(barFail), "[· compose]") {
		t.Errorf("unexpected sibling step states on failed run: %s", stripANSI(barFail))
	}

	// 6. Alignment with CLI for currentStep == nil:
	// 6a. queued -> all 6 pending
	queuedBar := stripANSI(RenderStepProgressBar(api.RunSummary{Status: api.RunStatusQueued}, nil, "⠋", theme))
	for _, want := range []string{"[· base]", "[· propose]", "[· probe]", "[· compose]", "[· final]", "[· reflect]"} {
		if !strings.Contains(queuedBar, want) {
			t.Errorf("queued bar missing %q: %s", want, queuedBar)
		}
	}

	// 6b. running with currentStep == nil and no steps -> phase 0 (base) active
	runNilBar := stripANSI(RenderStepProgressBar(api.RunSummary{Status: api.RunStatusRunning}, nil, "⠋", theme))
	if !strings.Contains(runNilBar, "[⠋ base]") || !strings.Contains(runNilBar, "[· propose]") {
		t.Errorf("running with currentStep=nil should show base active, got: %s", runNilBar)
	}

	// 6c. failed with currentStep == nil and NO recorded steps -> all 6 pending (pre-step dispatch/init failure)
	failPreStepBar := stripANSI(RenderStepProgressBar(api.RunSummary{Status: api.RunStatusFailed}, nil, "⠋", theme))
	for _, want := range []string{"[· base]", "[· propose]", "[· probe]", "[· compose]", "[· final]", "[· reflect]"} {
		if !strings.Contains(failPreStepBar, want) {
			t.Errorf("pre-step failed bar should mark all 6 pending (missing %q): %s", want, failPreStepBar)
		}
	}

	// 6d. failed with currentStep == nil WITH base-rollout recorded -> base done, propose failed
	failAfterBase := RenderStepProgressBar(
		api.RunSummary{Status: api.RunStatusFailed},
		[]api.RunStepRecord{{StepName: api.StepBaseRollout}},
		"⠋",
		theme,
	)
	if !strings.Contains(stripANSI(failAfterBase), "[✓ base]") || !strings.Contains(failAfterBase, theme.StepFailed.Render("[✗ propose]")) {
		t.Errorf("failed after base-rollout should mark base done and propose failed: %s", stripANSI(failAfterBase))
	}
}

func TestRenderCacheAndModelsSummaryBreakdownAndAllZeroUsage(t *testing.T) {
	theme := render.DefaultTheme()
	run := api.RunSummary{
		EffectiveConfig: api.RunConfig{
			SolverModel:   "gemini-2.5-flash",
			ImproverModel: "gemini-2.5-pro",
			MaxToolTurns:  15,
		},
		TokenUsage: &api.RunTokenUsage{
			TokenUsageSummary: api.TokenUsageSummary{
				PromptTokens:        10000,
				CachedContentTokens: 7000,
				OutputTokens:        1200,
				ThoughtTokens:       450,
				TotalTokens:         11650,
				CacheHitRate:        0.70,
				LLMCalls:            6,
			},
			Solver: &api.TokenUsageSummary{
				PromptTokens:        6000,
				CachedContentTokens: 4800,
				OutputTokens:        700,
				ThoughtTokens:       200,
				TotalTokens:         6900,
				CacheHitRate:        0.80,
				LLMCalls:            4,
			},
			Improver: &api.TokenUsageSummary{
				PromptTokens:        4000,
				CachedContentTokens: 2200,
				OutputTokens:        500,
				ThoughtTokens:       250,
				TotalTokens:         4750,
				CacheHitRate:        0.55,
				LLMCalls:            2,
			},
		},
	}

	out := RenderCacheAndModelsSummary(run, 100, theme)
	plain := stripANSI(out)
	for _, want := range []string{
		"S:gemini-2.5-flash",
		"I:gemini-2.5-pro",
		"T:15",
		"70.0%",
		"[███████░░░]",
		"Prompt:10,000",
		"Cached:7,000",
		"Output:1,200",
		"Thought:450",
		"Solver:",
		"80.0%",
		"Improver:",
		"55.0%",
	} {
		if !strings.Contains(plain, want) {
			t.Errorf("cache/models summary missing %q:\n%s", want, plain)
		}
	}

	// Narrow width constraint: every line must strictly fit within width display cols.
	narrowOut := RenderCacheAndModelsSummary(run, 48, theme)
	for i, line := range strings.Split(narrowOut, "\n") {
		if w := lipgloss.Width(line); w > 48 {
			t.Errorf("narrow cache/models line %d exceeds width 48 (got %d): %q", i, w, stripANSI(line))
		}
	}

	// Workers realistic non-nil all-zero RunTokenUsage (queued run) must display unmeasured instead of 0%.
	zeroUsageRun := api.RunSummary{
		RunID:      "run_00000000-0000-0000-0000-000000000001",
		TaskID:     "queued-zero-usage",
		Status:     api.RunStatusQueued,
		TokenUsage: &api.RunTokenUsage{Solver: &api.TokenUsageSummary{}, Improver: &api.TokenUsageSummary{}},
		Timestamps: api.RunTimestamps{CreatedAt: "2026-04-12T12:00:00Z"},
	}
	zeroSummary := stripANSI(RenderCacheAndModelsSummary(zeroUsageRun, 80, theme))
	if !strings.Contains(zeroSummary, "no token usage yet") || strings.Contains(zeroSummary, "0.0%") || strings.Contains(zeroSummary, "Solver:") {
		t.Errorf("expected all-zero non-nil TokenUsage to render as unmeasured, got:\n%s", zeroSummary)
	}
	tab := NewRunsTab(theme)
	tab.SetSize(36, 12, 76, 24)
	tab.SetRuns([]api.RunSummary{zeroUsageRun}, "")
	listPlain := stripANSI(tab.RenderList(36, 12))
	if strings.Contains(listPlain, "0%") {
		t.Errorf("expected all-zero non-nil TokenUsage in Runs list to show '-', not '0%%':\n%s", listPlain)
	}
}

func buildFullRunDetailFixture(t *testing.T) (api.RunSummary, api.RunDetailResponse) {
	t.Helper()

	baseRollout := api.RolloutResult{
		Status:       api.RolloutStatusHookBlockLimitExceeded,
		Submitted:    false,
		FinalSummary: strPtr("Base rollout timed out on CSV parsing"),
		Artifacts:    map[string]string{"out.json": `{"ok":false}`},
		Trajectory: strings.Join([]string{
			"[ASSISTANT] Inspecting data.csv",
			"[ACTION] read_file data.csv",
			"[OBSERVATION] id,value\n1,42",
			"[OBSERVATION ERROR] malformed row [HINT] trim trailing commas",
			"[HOOK BLOCK] Missing required output.json artifact",
		}, "\n"),
		Metrics: api.RolloutMetrics{
			Turns:           8,
			ToolCalls:       10,
			ToolErrors:      3,
			HookBlocks:      2,
			CompactionCount: 1,
			LoadedSkills:    []string{"csv-parser"},
			TokenUsage: api.TokenUsageSummary{
				PromptTokens:        4000,
				CachedContentTokens: 1200,
				OutputTokens:        500,
				ThoughtTokens:       100,
				TotalTokens:         4600,
				CacheHitRate:        0.30,
				LLMCalls:            8,
				CacheHitCalls:       3,
			},
		},
	}

	invProp := api.ProposeStepPayload{
		Role:       "INV",
		Hypothesis: "Add hook hint for trailing commas in CSV",
		Diff: api.HarnessDiff{
			HasChanges: true,
			EditsMd:    "## hooks\n@@ -1,1 +1,2 @@\n+appendHint: trim commas\n-old line",
			Changes: []api.HarnessEdit{
				{ChangeID: "chg_inv_1", Kind: api.HarnessChangeAdded, Summary: "Add CSV comma hint hook"},
			},
		},
		Attempts: 1,
		TokenUsage: api.TokenUsageSummary{
			PromptTokens: 2000, CachedContentTokens: 1000, OutputTokens: 300, TotalTokens: 2300, CacheHitRate: 0.50, LLMCalls: 1,
		},
	}
	invProbe := api.RolloutResult{
		Status:       api.RolloutStatusSubmitted,
		Submitted:    true,
		FinalSummary: strPtr("INV probe succeeded"),
		Trajectory:   "[ASSISTANT] Applied hint\n[ACTION] finish",
		Metrics: api.RolloutMetrics{
			Turns:      5,
			ToolCalls:  6,
			ToolErrors: 1,
			HookBlocks: 0,
			TokenUsage: api.TokenUsageSummary{CacheHitRate: 0.65, PromptTokens: 2500, CachedContentTokens: 1625, TotalTokens: 2800, LLMCalls: 5},
		},
	}

	domProp := api.ProposeStepPayload{
		Role:       "DOM",
		Hypothesis: "Refine domain skill for strict JSON output validation",
		Diff: api.HarnessDiff{
			HasChanges: true,
			EditsMd:    "## skills.csv-parser\n+Validate JSON keys before finish",
			Changes: []api.HarnessEdit{
				{ChangeID: "chg_dom_1", Kind: api.HarnessChangeModified, Summary: "Update csv-parser skill"},
			},
		},
		Attempts: 1,
	}
	domProbe := api.RolloutResult{
		Status:       api.RolloutStatusSubmitted,
		Submitted:    true,
		FinalSummary: strPtr("DOM probe validated schema"),
		Trajectory:   "[ASSISTANT] Schema checked",
		Metrics: api.RolloutMetrics{
			Turns:      4,
			ToolCalls:  5,
			ToolErrors: 0,
			HookBlocks: 0,
			TokenUsage: api.TokenUsageSummary{CacheHitRate: 0.72, PromptTokens: 2200, CachedContentTokens: 1584, TotalTokens: 2500, LLMCalls: 4},
		},
	}

	composePayload := api.ComposeStepPayload{
		Decision:  api.ComposeDecisionSynthesize,
		Reasoning: "Combine INV error hint with DOM schema validation skill",
		Diff: api.HarnessDiff{
			HasChanges: true,
			EditsMd:    "## system\n@@ -1,1 +1,2 @@\n+Use csv-parser and validate JSON",
			Changes: []api.HarnessEdit{
				{ChangeID: "chg_inv_1", Kind: api.HarnessChangeAdded, Summary: "Add CSV comma hint hook"},
				{ChangeID: "chg_dom_1", Kind: api.HarnessChangeModified, Summary: "Update csv-parser skill"},
			},
		},
		Attempts: 1,
	}

	finalRollout := api.RolloutResult{
		Status:       api.RolloutStatusSubmitted,
		Submitted:    true,
		FinalSummary: strPtr("Final rollout completed cleanly with valid JSON"),
		Artifacts:    map[string]string{"out.json": `{"ok":true}`},
		Trajectory:   "[ASSISTANT] Done cleanly\n[ACTION] finish\n[OBSERVATION] accepted",
		Metrics: api.RolloutMetrics{
			Turns:           3,
			ToolCalls:       4,
			ToolErrors:      0,
			HookBlocks:      0,
			CompactionCount: 0,
			TokenUsage: api.TokenUsageSummary{
				PromptTokens:        3000,
				CachedContentTokens: 2400,
				OutputTokens:        400,
				ThoughtTokens:       80,
				TotalTokens:         3480,
				CacheHitRate:        0.80,
				LLMCalls:            3,
				CacheHitCalls:       3,
			},
		},
	}

	reflectOutput := &api.ReflectOutput{
		AdoptCandidate: true,
		AdoptReasoning: "Final reduced turns from 8 to 3 and eliminated all tool errors.",
		Attributions: []api.ReflectAttribution{
			{ChangeID: "chg_inv_1", Verdict: api.AttributionVerdictHelped, Observation: "Prevented CSV parse retries"},
			{ChangeID: "chg_dom_1", Verdict: "", Observation: "Empty verdict alignment check"},
		},
		LibraryAction: api.LibraryActionCommit,
		LibraryEntry: &api.LibraryEntryInput{
			Cue:        "When parsing user CSV files",
			Lesson:     "Trim trailing commas and validate JSON keys before finish",
			Evidence:   "Turns dropped 8->3, tool errors 3->0",
			Confidence: api.LibraryConfidenceHigh,
		},
	}
	reflectStep := api.ReflectStepPayload{
		Reflection:             reflectOutput,
		Decision:               api.RunDecisionAdopt,
		Adopted:                true,
		EffectiveLibraryAction: api.LibraryActionCommit,
		EffectiveLibraryEntry:  reflectOutput.LibraryEntry,
	}

	summary := api.RunSummary{
		RunID:               "run_44444444-4444-4444-4444-444444444444",
		TaskID:              "csv-validation-task",
		Status:              api.RunStatusCompleted,
		CurrentStep:         strPtr(api.PhaseReflect),
		BaseHarnessVersion:  intPtr(1),
		FinalHarnessVersion: intPtr(2),
		ComposeDecision:     strPtr(api.ComposeDecisionSynthesize),
		Decision:            strPtr(api.RunDecisionAdopt),
		Adopted:             true,
		LibraryAction:       strPtr(api.LibraryActionCommit),
		EffectiveConfig: api.RunConfig{
			SolverModel:   "gemini-2.5-flash",
			ImproverModel: "gemini-2.5-pro",
			MaxToolTurns:  12,
		},
		TokenUsage: &api.RunTokenUsage{
			TokenUsageSummary: api.TokenUsageSummary{
				PromptTokens:        10000,
				CachedContentTokens: 7000,
				OutputTokens:        1200,
				ThoughtTokens:       200,
				TotalTokens:         11400,
				CacheHitRate:        0.70,
				LLMCalls:            10,
			},
			Solver: &api.TokenUsageSummary{
				PromptTokens:        6000,
				CachedContentTokens: 4500,
				OutputTokens:        700,
				ThoughtTokens:       100,
				TotalTokens:         6800,
				CacheHitRate:        0.75,
				LLMCalls:            6,
			},
			Improver: &api.TokenUsageSummary{
				PromptTokens:        4000,
				CachedContentTokens: 2500,
				OutputTokens:        500,
				ThoughtTokens:       100,
				TotalTokens:         4600,
				CacheHitRate:        0.625,
				LLMCalls:            4,
			},
		},
		Timestamps: api.RunTimestamps{CreatedAt: "2026-04-12T12:00:00Z"},
	}

	detail := api.RunDetailResponse{
		RunSummary:  summary,
		Domain:      "demo",
		Deliverable: &finalRollout,
		Reflection:  reflectOutput,
		Steps: []api.RunStepRecord{
			{StepName: api.StepBaseRollout, Payload: marshalStep(t, baseRollout)},
			{StepName: api.StepProposeINV, Payload: marshalStep(t, invProp)},
			{StepName: api.StepProbeINV, Payload: marshalStep(t, invProbe)},
			{StepName: api.StepProposeDOM, Payload: marshalStep(t, domProp)},
			{StepName: api.StepProbeDOM, Payload: marshalStep(t, domProbe)},
			{StepName: api.StepCompose, Payload: marshalStep(t, composePayload)},
			{StepName: api.StepFinalRollout, Payload: marshalStep(t, finalRollout)},
			{StepName: api.StepReflect, Payload: marshalStep(t, reflectStep)},
		},
	}
	return summary, detail
}

func TestRunsTabAllSixSubTabsAndBaseVsFinalComparison(t *testing.T) {
	theme := render.DefaultTheme()
	summary, detail := buildFullRunDetailFixture(t)

	tab := NewRunsTab(theme)
	tab.SetSize(36, 20, 100, 48)
	tab.SetRuns([]api.RunSummary{summary}, "")
	tab.SetDetail(summary.RunID, detail)

	// 1. Overview (including committed lesson and empty-verdict attribution alignment)
	overview := stripANSI(tab.RenderDetail())
	for _, want := range []string{"Final rollout completed cleanly", "chg_inv_1", "helped", "Prevented CSV parse retries", "Committed Lesson", "When parsing user CSV files"} {
		if !strings.Contains(overview, want) {
			t.Errorf("Overview subtab missing %q:\n%s", want, overview)
		}
	}

	// 2. Base
	tab.NextSubTab()
	if tab.SubTab() != RunsSubBase {
		t.Fatalf("expected RunsSubBase, got %v", tab.SubTab())
	}
	baseView := stripANSI(tab.RenderDetail())
	for _, want := range []string{
		"Base Rollout",
		"compactions=1",
		"30.0%",
		"[ASSISTANT]",
		"[ACTION]",
		"[OBSERVATION]",
		"[OBSERVATION ERROR]",
		"[HOOK BLOCK]",
		"[HINT]",
	} {
		if !strings.Contains(baseView, want) {
			t.Errorf("Base subtab missing %q:\n%s", want, baseView)
		}
	}

	// 3. INV (hypothesis + colored editsMd diff + probe-inv)
	tab.NextSubTab()
	if tab.SubTab() != RunsSubINV {
		t.Fatalf("expected RunsSubINV, got %v", tab.SubTab())
	}
	invView := tab.RenderDetail()
	expectedColoredAdd := theme.DiffAdd.Render("+appendHint: trim commas")
	for _, want := range []string{"Add hook hint for trailing commas", expectedColoredAdd, "INV probe succeeded"} {
		if !strings.Contains(invView, want) {
			t.Errorf("INV subtab missing %q:\n%s", want, invView)
		}
	}

	// 4. DOM
	tab.NextSubTab()
	if tab.SubTab() != RunsSubDOM {
		t.Fatalf("expected RunsSubDOM, got %v", tab.SubTab())
	}
	domView := stripANSI(tab.RenderDetail())
	for _, want := range []string{"Refine domain skill for strict JSON output validation", "DOM probe validated schema"} {
		if !strings.Contains(domView, want) {
			t.Errorf("DOM subtab missing %q:\n%s", want, domView)
		}
	}

	// 5. Compose
	tab.NextSubTab()
	if tab.SubTab() != RunsSubCompose {
		t.Fatalf("expected RunsSubCompose, got %v", tab.SubTab())
	}
	composeView := stripANSI(tab.RenderDetail())
	for _, want := range []string{"SYNTHESIZE", "Combine INV error hint with DOM schema validation skill", "+Use csv-parser and validate JSON"} {
		if !strings.Contains(composeView, want) {
			t.Errorf("Compose subtab missing %q:\n%s", want, composeView)
		}
	}

	// 6. Final (Base vs Final side-by-side comparison with dynamic long-status column width)
	tab.NextSubTab()
	if tab.SubTab() != RunsSubFinal {
		t.Fatalf("expected RunsSubFinal, got %v", tab.SubTab())
	}
	finalView := stripANSI(tab.RenderDetail())
	for _, want := range []string{
		"Base vs Final Comparison",
		"METRIC",
		"BASE",
		"FINAL",
		"DELTA",
		"hook_block_limit_exceeded",
		"submitted",
		"Turns",
		"-5",
		"Tool Errors",
		"-3",
		"Hook Blocks",
		"-2",
		"Cache Hit Rate",
		"30.0%",
		"80.0%",
		"+50.0pp",
		"Final rollout completed cleanly",
	} {
		if !strings.Contains(finalView, want) {
			t.Errorf("Final subtab missing %q:\n%s", want, finalView)
		}
	}
	// Verify long status has whitespace separation from next column (no collision).
	if !strings.Contains(finalView, "hook_block_limit_exceeded   submitted") {
		t.Errorf("expected dynamic column spacing after hook_block_limit_exceeded:\n%s", finalView)
	}

	// KEEP_BASE Final subtab message
	kbRun := api.RunSummary{
		RunID:           "run_55555555-5555-5555-5555-555555555555",
		TaskID:          "keep-base-task",
		Status:          api.RunStatusCompleted,
		ComposeDecision: strPtr(api.ComposeDecisionKeepBase),
	}
	kbDetail := api.RunDetailResponse{RunSummary: kbRun}
	tab.SetRuns([]api.RunSummary{kbRun}, "")
	tab.SetDetail(kbRun.RunID, kbDetail)
	tab.SetSubTab(RunsSubFinal)
	if !strings.Contains(stripANSI(tab.RenderDetail()), "KEEP_BASE") {
		t.Errorf("expected KEEP_BASE skip notice on Final subtab")
	}

	// Zero-diff SYNTHESIZE + decision=keep_base skips Final and Reflection cleanly
	zdRun := api.RunSummary{
		RunID:           "run_55555555-5555-5555-5555-555555555556",
		TaskID:          "zero-diff-task",
		Status:          api.RunStatusCompleted,
		ComposeDecision: strPtr(api.ComposeDecisionSynthesize),
		Decision:        strPtr(api.RunDecisionKeepBase),
	}
	tab.SetRuns([]api.RunSummary{zdRun}, "")
	tab.SetDetail(zdRun.RunID, api.RunDetailResponse{RunSummary: zdRun})
	tab.SetSubTab(RunsSubFinal)
	if !strings.Contains(stripANSI(tab.RenderDetail()), "kept base harness") {
		t.Errorf("expected zero-diff skip notice on Final subtab, got:\n%s", stripANSI(tab.RenderDetail()))
	}
	tab.SetSubTab(RunsSubOverview)
	if !strings.Contains(stripANSI(tab.RenderDetail()), "Reflection skipped (no candidate diff") {
		t.Errorf("expected zero-diff reflection skip notice on Overview subtab, got:\n%s", stripANSI(tab.RenderDetail()))
	}

	// Failed run error detail in Overview
	errRun := api.RunSummary{
		RunID:  "run_66666666-6666-6666-6666-666666666666",
		TaskID: "failed-task",
		Status: api.RunStatusFailed,
		Error:  strPtr("Gemini quota exceeded"),
	}
	tab.SetRuns([]api.RunSummary{errRun}, "")
	tab.SetSubTab(RunsSubOverview)
	if !strings.Contains(stripANSI(tab.RenderDetail()), "Gemini quota exceeded") {
		t.Errorf("expected error detail in Overview subtab")
	}
}

func TestRunsOverviewGuardRejectedLibraryLessonNotShownAsCommitted(t *testing.T) {
	theme := render.DefaultTheme()

	rawReflection := &api.ReflectOutput{
		AdoptCandidate: true,
		AdoptReasoning: "Candidate improved turns.",
		Attributions: []api.ReflectAttribution{
			{ChangeID: "chg_1", Verdict: api.AttributionVerdictConfounded, Observation: "Confounded signal"},
		},
		LibraryAction: api.LibraryActionCommit,
		LibraryEntry: &api.LibraryEntryInput{
			Cue:        "REJECTED_DRAFT_CUE_MUST_NOT_DISPLAY",
			Lesson:     "REJECTED_DRAFT_LESSON_MUST_NOT_DISPLAY",
			Evidence:   "Weak evidence",
			Confidence: api.LibraryConfidenceLow,
		},
	}

	// Case 1: WITH reflect step present (EffectiveLibraryAction=NO_ENTRY, EffectiveLibraryEntry=nil)
	reflectStep := api.ReflectStepPayload{
		Reflection:             rawReflection,
		Decision:               api.RunDecisionAdopt,
		Adopted:                true,
		EffectiveLibraryAction: api.LibraryActionNoEntry,
		EffectiveLibraryEntry:  nil,
		GuardReasons:           []string{`Library COMMIT blocked: libraryEntry confidence "low" is not permitted.`},
	}
	run1 := api.RunSummary{
		RunID:         "run_77777777-7777-7777-7777-777777777771",
		TaskID:        "guarded-with-step",
		Status:        api.RunStatusCompleted,
		Decision:      strPtr(api.RunDecisionAdopt),
		LibraryAction: strPtr(api.LibraryActionNoEntry),
	}
	detail1 := api.RunDetailResponse{
		RunSummary: run1,
		Reflection: rawReflection,
		Steps: []api.RunStepRecord{
			{StepName: api.StepReflect, Payload: marshalStep(t, reflectStep)},
		},
	}

	tab := NewRunsTab(theme)
	tab.SetSize(36, 20, 100, 48)
	tab.SetRuns([]api.RunSummary{run1}, "")
	tab.SetDetail(run1.RunID, detail1)

	out1 := stripANSI(tab.RenderDetail())
	if !strings.Contains(out1, "NO_ENTRY (guarded)") {
		t.Errorf("expected 'NO_ENTRY (guarded)' with reflect step, got:\n%s", out1)
	}
	if !strings.Contains(out1, `confidence "low" is not permitted`) {
		t.Errorf("expected guard reason displayed, got:\n%s", out1)
	}
	for _, forbidden := range []string{"Committed Lesson", "REJECTED_DRAFT_CUE_MUST_NOT_DISPLAY", "REJECTED_DRAFT_LESSON_MUST_NOT_DISPLAY"} {
		if strings.Contains(out1, forbidden) {
			t.Errorf("guard-rejected lesson must NOT appear (found %q):\n%s", forbidden, out1)
		}
	}

	// Case 2: WITHOUT reflect step (detail.Steps empty; run.LibraryAction=NO_ENTRY while raw reflection.LibraryAction=COMMIT)
	run2 := api.RunSummary{
		RunID:         "run_77777777-7777-7777-7777-777777777772",
		TaskID:        "guarded-without-step",
		Status:        api.RunStatusCompleted,
		Decision:      strPtr(api.RunDecisionAdopt),
		LibraryAction: strPtr(api.LibraryActionNoEntry),
	}
	detail2 := api.RunDetailResponse{
		RunSummary: run2,
		Reflection: rawReflection,
		Steps:      nil,
	}
	tab.SetRuns([]api.RunSummary{run2}, "")
	tab.SetDetail(run2.RunID, detail2)

	out2 := stripANSI(tab.RenderDetail())
	if !strings.Contains(out2, "NO_ENTRY (guarded)") {
		t.Errorf("expected 'NO_ENTRY (guarded)' without reflect step, got:\n%s", out2)
	}
	for _, forbidden := range []string{"Committed Lesson", "REJECTED_DRAFT_CUE_MUST_NOT_DISPLAY", "REJECTED_DRAFT_LESSON_MUST_NOT_DISPLAY"} {
		if strings.Contains(out2, forbidden) {
			t.Errorf("guard-rejected lesson without reflect step must NOT appear (found %q):\n%s", forbidden, out2)
		}
	}
}

func TestListScrollOffsetPersistsWithoutViewMutation(t *testing.T) {
	theme := render.DefaultTheme()

	// 25 runs in an 11-row list (1 header + 10 rows = 5 visible 2-line items).
	runs := make([]api.RunSummary, 25)
	for i := range runs {
		runs[i] = api.RunSummary{
			RunID:      fmt.Sprintf("run_88888888-8888-8888-8888-%012d", i),
			TaskID:     fmt.Sprintf("task-%02d", i),
			Status:     api.RunStatusCompleted,
			Timestamps: api.RunTimestamps{CreatedAt: "2026-04-12T12:00:00Z"},
		}
	}

	tab := NewRunsTab(theme)
	tab.SetSize(36, 11, 76, 30)
	tab.SetRuns(runs, "")

	for range 15 {
		tab.MoveSelection(1)
	}
	if tab.ListOffset() != 11 {
		t.Fatalf("expected listOffset=11 after moving down 15 in 5-item window, got %d", tab.ListOffset())
	}
	// Call value-receiver RenderList and verify offset persists when moving up 1 (selected=14 stays inside [11..15]).
	_ = tab.RenderList(36, 11)
	tab.MoveSelection(-1)
	if tab.ListOffset() != 11 {
		t.Fatalf("expected listOffset to remain 11 (cursor not stuck on bottom row) after moving up 1, got %d", tab.ListOffset())
	}
	listOut := stripANSI(tab.RenderList(36, 11))
	if !strings.Contains(listOut, "task-11") || !strings.Contains(listOut, "▸ ✓ task-14") || !strings.Contains(listOut, "task-15") {
		t.Errorf("expected window [11..15] with cursor on task-14 (row 4, not bottom), got:\n%s", listOut)
	}
}

func TestFullWidthCJKTruncationRespectsInnerWidth(t *testing.T) {
	theme := render.DefaultTheme()
	const innerW = 30

	// Runs list with full-width Japanese taskId
	runsTab := NewRunsTab(theme)
	runsTab.SetSize(innerW, 12, 60, 20)
	runsTab.SetRuns([]api.RunSummary{
		{
			RunID:               "run_99999999-9999-9999-9999-999999999991",
			TaskID:              "日本語の長いタスク名テスト全角文字列データ処理",
			Status:              api.RunStatusCompleted,
			BaseHarnessVersion:  intPtr(1),
			FinalHarnessVersion: intPtr(2),
			Decision:            strPtr(api.RunDecisionAdopt),
			Timestamps:          api.RunTimestamps{CreatedAt: "2026-04-12T12:00:00Z"},
		},
		{
			RunID:      "run_99999999-9999-9999-9999-999999999992",
			TaskID:     "二番目の日本語タスク名称テストデータ分析結果",
			Status:     api.RunStatusRunning,
			Timestamps: api.RunTimestamps{CreatedAt: "2026-04-12T12:05:00Z"},
		},
	}, "")
	for i, line := range strings.Split(runsTab.RenderList(innerW, 12), "\n") {
		if w := lipgloss.Width(line); w > innerW {
			t.Errorf("Runs list CJK line %d exceeds innerW=%d (got %d): %q", i, innerW, w, stripANSI(line))
		}
	}

	// Library list with full-width Japanese cue
	libTab := NewLibraryTab(theme)
	libTab.SetSize(innerW, 12, 60, 20)
	libTab.SetEntries([]api.LibraryEntry{
		{
			EntryID:              "lib_jp_1",
			SourceRunID:          "run_1",
			HarnessVersionBefore: 1,
			HarnessVersionAfter:  intPtr(2),
			Confidence:           api.LibraryConfidenceHigh,
			Cue:                  "日本語の教訓テスト全角文字列が非常に長い場合でも列幅を超えないこと",
			CreatedAt:            "2026-04-12T12:00:00Z",
		},
		{
			EntryID:              "lib_jp_2",
			SourceRunID:          "run_2",
			HarnessVersionBefore: 2,
			HarnessVersionAfter:  nil,
			Confidence:           api.LibraryConfidenceMedium,
			Cue:                  "ロールバック反面教師の日本語キューも列幅内に収まること",
			CreatedAt:            "2026-04-12T12:05:00Z",
		},
	})
	for i, line := range strings.Split(libTab.RenderList(innerW, 12), "\n") {
		if w := lipgloss.Width(line); w > innerW {
			t.Errorf("Library list CJK line %d exceeds innerW=%d (got %d): %q", i, innerW, w, stripANSI(line))
		}
	}
}

func TestHarnessTabAllFourSubTabsAndPastVersionSnapshot(t *testing.T) {
	theme := render.DefaultTheme()

	v2Tree := api.HarnessTree{
		System: "You are a strict solver.\n## Available Skills\n- sql-check",
		Skills: map[string]api.HarnessSkill{
			"sql-check": {Description: "Validate SQL queries", Body: "Always verify column names before executing SQL."},
		},
		Hooks: []api.HarnessHook{
			{
				ID:                   "require-report",
				Event:                api.HookEventBeforeFinish,
				RequireToolCalled:    []string{"write_file"},
				RequireArtifactNames: []string{"report.json"},
				RequireJSONKeys:      &api.RequireJSONKeysRule{Artifact: "report.json", Keys: []string{"summary", "status"}},
				BlockReason:          "Must write report.json with summary and status",
			},
			{
				ID:              "sql-syntax-hint",
				Event:           api.HookEventAfterTool,
				ToolName:        "run_sql",
				MatchErrorRegex: "syntax error",
				AppendHint:      "Check SQLite quoting rules.",
			},
		},
	}
	v1Tree := api.HarnessTree{
		System: "Seed baseline system prompt",
		Skills: map[string]api.HarnessSkill{},
		Hooks:  []api.HarnessHook{},
	}

	resp := api.HarnessResponse{
		Domain:        "demo",
		TotalVersions: 2,
		Current: api.CurrentHarnessInfo{
			Version: 2,
			Harness: v2Tree,
		},
		Versions: []api.HarnessVersionSummary{
			{
				Version:       2,
				ParentVersion: intPtr(1),
				SourceRunID:   strPtr("run_44444444-4444-4444-4444-444444444444"),
				IsActive:      true,
				EditsMd:       "## system\n@@ -1,1 +1,2 @@\n+Use sql-check skill\n-Old line",
				Edits: []api.HarnessEdit{
					{ChangeID: "chg_1", Kind: api.HarnessChangeAdded, Summary: "Added sql-check skill and hooks"},
				},
				CreatedAt: "2026-04-12T12:00:00Z",
				Harness:   &v2Tree,
			},
			{
				Version:   1,
				IsActive:  false,
				EditsMd:   "No changes.",
				CreatedAt: "2026-04-12T10:00:00Z",
				Harness:   &v1Tree,
			},
		},
	}

	tab := NewHarnessTab(theme)
	tab.SetSize(40, 20, 100, 40)
	tab.SetData(resp)

	// Left list shows v2 (active) and v1 (seed)
	listOut := stripANSI(tab.RenderList(40, 20))
	for _, want := range []string{"v2 (active)", "v1 (seed)", "1 edit"} {
		if !strings.Contains(listOut, want) {
			t.Errorf("Harness list missing %q:\n%s", want, listOut)
		}
	}

	// Subtab 1: Diff (default)
	diffOut := tab.RenderDetail()
	if !strings.Contains(diffOut, theme.DiffAdd.Render("+Use sql-check skill")) || !strings.Contains(diffOut, "chg_1") {
		t.Errorf("Harness Diff subtab missing colored diff or edit list:\n%s", diffOut)
	}

	// Subtab 2: System (text + / 8,000 chars gauge)
	tab.NextSubTab()
	if tab.SubTab() != HarnessSubSystem {
		t.Fatalf("expected HarnessSubSystem")
	}
	sysOut := stripANSI(tab.RenderDetail())
	for _, want := range []string{"8,000 chars", "You are a strict solver."} {
		if !strings.Contains(sysOut, want) {
			t.Errorf("Harness System subtab missing %q:\n%s", want, sysOut)
		}
	}

	// Subtab 3: Skills (skill content + / 24,000 chars gauge)
	tab.NextSubTab()
	if tab.SubTab() != HarnessSubSkills {
		t.Fatalf("expected HarnessSubSkills")
	}
	skillsOut := stripANSI(tab.RenderDetail())
	for _, want := range []string{"24,000 chars", "sql-check", "Validate SQL queries", "Always verify column names"} {
		if !strings.Contains(skillsOut, want) {
			t.Errorf("Harness Skills subtab missing %q:\n%s", want, skillsOut)
		}
	}

	// Subtab 4: Hooks (beforeFinish + afterTool fields)
	tab.NextSubTab()
	if tab.SubTab() != HarnessSubHooks {
		t.Fatalf("expected HarnessSubHooks")
	}
	hooksOut := stripANSI(tab.RenderDetail())
	for _, want := range []string{"require-report", "beforeFinish", "report.json", "sql-syntax-hint", "afterTool", "syntax error", "Check SQLite quoting rules."} {
		if !strings.Contains(hooksOut, want) {
			t.Errorf("Harness Hooks subtab missing %q:\n%s", want, hooksOut)
		}
	}

	// Subtab 5: Tools (empty state + / 32,000 chars gauge, wraps back to Diff)
	tab.NextSubTab()
	if tab.SubTab() != HarnessSubTools {
		t.Fatalf("expected HarnessSubTools, got %v", tab.SubTab())
	}
	toolsEmptyOut := stripANSI(tab.RenderDetail())
	for _, want := range []string{"[Tools]", "Custom Tools (0 / 8)", "32,000 chars", "No custom tools defined"} {
		if !strings.Contains(toolsEmptyOut, want) {
			t.Errorf("Harness Tools empty subtab missing %q:\n%s", want, toolsEmptyOut)
		}
	}
	tab.NextSubTab()
	if tab.SubTab() != HarnessSubDiff {
		t.Fatalf("expected wrap back to HarnessSubDiff after Tools, got %v", tab.SubTab())
	}

	// Move to past version v1 (seed) and switch to System -> displays v1Tree snapshot
	tab.MoveSelection(1)
	tab.SetSubTab(HarnessSubSystem)
	v1SysOut := stripANSI(tab.RenderDetail())
	if !strings.Contains(v1SysOut, "Seed baseline system prompt") {
		t.Errorf("expected past version v1 system snapshot from IncludeHarness=true:\n%s", v1SysOut)
	}
}

func TestLibraryTabListDetailAndRollbackAntiPattern(t *testing.T) {
	theme := render.DefaultTheme()
	entries := []api.LibraryEntry{
		{
			EntryID:              "lib_adopt",
			SourceRunID:          "run_11111111-1111-1111-1111-111111111111",
			HarnessVersionBefore: 1,
			HarnessVersionAfter:  intPtr(2),
			Confidence:           api.LibraryConfidenceHigh,
			Cue:                  "When JSON schemas have nested keys",
			Lesson:               "Add a beforeFinish hook verifying required JSON keys",
			Evidence:             "Eliminated 2 failed submissions",
			CreatedAt:            "2026-04-12T12:00:00Z",
		},
		{
			EntryID:              "lib_rollback",
			SourceRunID:          "run_22222222-2222-2222-2222-222222222222",
			HarnessVersionBefore: 2,
			HarnessVersionAfter:  nil, // rollback anti-pattern!
			Confidence:           api.LibraryConfidenceMedium,
			Cue:                  "When tightening tool output truncation too aggressively",
			Lesson:               "Avoid truncating stack traces below 400 chars",
			Evidence:             "Final rollout regressed from 3 turns to 9 turns",
			CreatedAt:            "2026-04-12T13:00:00Z",
		},
	}

	tab := NewLibraryTab(theme)
	tab.SetSize(44, 20, 90, 30)
	tab.SetEntries(entries)

	listOut := stripANSI(tab.RenderList(44, 20))
	for _, want := range []string{"HIGH", "MED", "v1→v2", "v2→✗", "When JSON schemas"} {
		if !strings.Contains(listOut, want) {
			t.Errorf("Library list missing %q:\n%s", want, listOut)
		}
	}

	// Detail for first entry
	detail1 := stripANSI(tab.RenderDetail())
	for _, want := range []string{"lib_adopt", "v1→v2", "Cue", "Lesson", "Evidence", "Eliminated 2 failed submissions"} {
		if !strings.Contains(detail1, want) {
			t.Errorf("Library detail #1 missing %q:\n%s", want, detail1)
		}
	}

	// Move to rollback anti-pattern entry
	tab.MoveSelection(1)
	detail2 := stripANSI(tab.RenderDetail())
	for _, want := range []string{"lib_rollback", "v2→✗", "rollback anti-pattern", "Avoid truncating stack traces"} {
		if !strings.Contains(detail2, want) {
			t.Errorf("Library rollback detail missing %q:\n%s", want, detail2)
		}
	}

	// Verify viewport resets to top when selected entry changes across refresh.
	tab.SetSize(44, 20, 60, 8)
	tab.ScrollLines(5)
	tab.SetEntries([]api.LibraryEntry{
		{
			EntryID:              "lib_brand_new",
			SourceRunID:          "run_3",
			HarnessVersionBefore: 3,
			HarnessVersionAfter:  intPtr(4),
			Confidence:           api.LibraryConfidenceHigh,
			Cue:                  "Top cue after refresh",
			Lesson:               "Reset scroll to top",
			Evidence:             "Verified",
			CreatedAt:            "2026-04-12T14:00:00Z",
		},
	})
	if tab.viewport.YOffset() != 0 {
		t.Fatalf("expected LibraryTab viewport YOffset reset to 0 on selected entry change, got %d", tab.viewport.YOffset())
	}
}

func TestHarnessTabToolsSubTabCandidateStatsAndHistoricalGuard(t *testing.T) {
	theme := render.DefaultTheme()

	v2Code := "export function run(args) {\n  return { sum: Number(args.a) + Number(args.b) };\n}"
	v1Code := "export function run(args) {\n  return { sum: 0 };\n}"
	v2Hash := api.ComputeCodeHash(v2Code)

	v2Tree := api.HarnessTree{
		System: "Use csv_sum, helper_sandbox, and old_grad.",
		Skills: map[string]api.HarnessSkill{},
		Hooks:  []api.HarnessHook{},
		CustomTools: map[string]api.HarnessCustomTool{
			"csv_sum": {
				Description: "Sum two numbers reliably",
				ArgsSchema:  `{"a":"number","b":"number"}`,
				Code:        v2Code,
			},
			"helper_sandbox": {
				Description: "Unproven sandbox helper",
				ArgsSchema:  `{}`,
				Code:        "export function run() { return { ok: true }; }",
			},
			"old_grad": {
				Description: "Already graduated tool",
				ArgsSchema:  `{}`,
				Code:        "export function run() { return { done: true }; }",
				Graduated:   true,
			},
		},
	}
	v1Tree := api.HarnessTree{
		System: "Use csv_sum.",
		Skills: map[string]api.HarnessSkill{},
		Hooks:  []api.HarnessHook{},
		CustomTools: map[string]api.HarnessCustomTool{
			"csv_sum": {
				Description: "Older broken version",
				ArgsSchema:  `{"a":"number"}`,
				Code:        v1Code,
			},
		},
	}

	resp := api.HarnessResponse{
		Domain:        "demo",
		TotalVersions: 2,
		Current:       api.CurrentHarnessInfo{Version: 2, Harness: v2Tree},
		Versions: []api.HarnessVersionSummary{
			{Version: 2, ParentVersion: intPtr(1), IsActive: true, CreatedAt: "2026-12-05T02:00:00Z", Harness: &v2Tree},
			{Version: 1, IsActive: false, CreatedAt: "2026-12-05T01:00:00Z", Harness: &v1Tree},
		},
	}

	tab := NewHarnessTab(theme)
	tab.SetSize(40, 20, 110, 60)
	tab.SetData(resp)
	tab.SetSubTab(HarnessSubTools)
	tab.SetToolCandidates(api.ToolCandidatesResponse{
		Domain: "demo",
		Candidates: []api.ToolCandidate{
			{
				Name:        "csv_sum",
				Description: "Sum two numbers reliably",
				ArgsSchema:  `{"a":"number","b":"number"}`,
				Code:        v2Code,
				CodeHash:    v2Hash,
				Stats: api.ToolCandidateStats{
					TotalCalls:    5,
					SuccessCalls:  4,
					FailureCalls:  1,
					AvgDurationMs: 9.5,
					HelpedRuns:    2,
				},
				Samples: []api.ToolInvocationSample{
					{ArgsJSON: `{"a":1,"b":2}`, OutputJSON: `{"sum":3}`},
				},
			},
		},
	})

	// Active v2 shows candidate badge + stats + graduate hint, sandbox badge, and graduated badge
	v2Out := stripANSI(tab.RenderDetail())
	for _, want := range []string{
		"Custom Tools (3 / 8)",
		"32,000 chars",
		"## csv_sum",
		"[GRADUATION CANDIDATE]",
		"calls=5 (ok=4 fail=1 rate=80.0%)",
		"avg=9.5ms",
		"helped=2",
		"samples=1",
		"cf-rsi-harness tools graduate csv_sum",
		"Number(args.a) + Number(args.b)",
		"## helper_sandbox",
		"[SANDBOX]",
		"## old_grad",
		"[GRADUATED]",
	} {
		if !strings.Contains(v2Out, want) {
			t.Errorf("v2 Tools subtab missing %q:\n%s", want, v2Out)
		}
	}

	// Historical v1 has different csv_sum codeHash -> must NOT display active candidate badge/stats!
	tab.MoveSelection(1)
	v1Out := stripANSI(tab.RenderDetail())
	if !strings.Contains(v1Out, "Older broken version") || !strings.Contains(v1Out, "[SANDBOX]") {
		t.Errorf("v1 Tools subtab missing historical code/sandbox badge:\n%s", v1Out)
	}
	if strings.Contains(v1Out, "[GRADUATION CANDIDATE]") || strings.Contains(v1Out, "calls=5") {
		t.Errorf("historical v1 with different codeHash must NOT show active graduation stats:\n%s", v1Out)
	}
}
