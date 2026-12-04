package tui

import (
	"encoding/json"
	"strings"
	"testing"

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
	for _, want := range []string{"[✓ base]", "[✓ propose]", "[✓ probe]", "[✓ compose:SYNTHESIZE]", "[⠋ final]", "[· reflect]"} {
		if !strings.Contains(barRunning, want) {
			t.Errorf("running progress bar missing %q: %s", want, barRunning)
		}
	}

	// 2. Completed normal adopt
	completedRun := api.RunSummary{
		Status:          api.RunStatusCompleted,
		ComposeDecision: strPtr(api.ComposeDecisionAdoptINV),
		Decision:        strPtr(api.RunDecisionAdopt),
	}
	barDone := RenderStepProgressBar(completedRun, nil, "⠋", theme)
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
	barSkip := RenderStepProgressBar(keepBaseRun, nil, "⠋", theme)
	if !strings.Contains(barSkip, "[✓ compose:KEEP_BASE]") {
		t.Errorf("KEEP_BASE bar missing compose:KEEP_BASE: %s", barSkip)
	}
	if strings.Count(barSkip, "[– skip]") != 2 {
		t.Errorf("expected 2 [– skip] entries for final & reflect on KEEP_BASE, got: %s", barSkip)
	}

	// 4. Failed at probe highlights failed step in red (theme.StepFailed)
	failedRun := api.RunSummary{
		Status:      api.RunStatusFailed,
		CurrentStep: strPtr(api.PhaseProbe),
	}
	barFail := RenderStepProgressBar(failedRun, nil, "⠋", theme)
	expectedRedProbe := theme.StepFailed.Render("[✗ probe]")
	if !strings.Contains(barFail, expectedRedProbe) {
		t.Errorf("expected failed probe styled with StepFailed %q in %q", expectedRedProbe, barFail)
	}
	if !strings.Contains(barFail, "[✓ base]") || !strings.Contains(barFail, "[✓ propose]") || !strings.Contains(barFail, "[· compose]") {
		t.Errorf("unexpected sibling step states on failed run: %s", barFail)
	}
}

func TestRenderCacheAndModelsSummaryBreakdown(t *testing.T) {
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
				CacheHitRate:        0.70,
			},
			Solver: &api.TokenUsageSummary{
				PromptTokens:        6000,
				CachedContentTokens: 4800,
				OutputTokens:        700,
				ThoughtTokens:       200,
				CacheHitRate:        0.80,
			},
			Improver: &api.TokenUsageSummary{
				PromptTokens:        4000,
				CachedContentTokens: 2200,
				OutputTokens:        500,
				ThoughtTokens:       250,
				CacheHitRate:        0.55,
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
}

func buildFullRunDetailFixture(t *testing.T) (api.RunSummary, api.RunDetailResponse) {
	t.Helper()

	baseRollout := api.RolloutResult{
		Status:       api.RolloutStatusMaxTurnsExceeded,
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
			PromptTokens: 2000, CachedContentTokens: 1000, OutputTokens: 300, CacheHitRate: 0.50,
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
			TokenUsage: api.TokenUsageSummary{CacheHitRate: 0.65, PromptTokens: 2500, CachedContentTokens: 1625},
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
			TokenUsage: api.TokenUsageSummary{CacheHitRate: 0.72, PromptTokens: 2200, CachedContentTokens: 1584},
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
			{ChangeID: "chg_dom_1", Verdict: api.AttributionVerdictHelped, Observation: "Ensured JSON output passed hook"},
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
				CacheHitRate:        0.70,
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
	tab.SetSize(100, 48)
	tab.SetRuns([]api.RunSummary{summary}, "")
	tab.SetDetail(summary.RunID, detail)

	// 1. Overview
	overview := tab.RenderDetail()
	for _, want := range []string{"Final rollout completed cleanly", "chg_inv_1", "helped", "Prevented CSV parse retries"} {
		if !strings.Contains(overview, want) {
			t.Errorf("Overview subtab missing %q:\n%s", want, overview)
		}
	}

	// 2. Base
	tab.NextSubTab()
	if tab.SubTab() != RunsSubBase {
		t.Fatalf("expected RunsSubBase, got %v", tab.SubTab())
	}
	baseView := tab.RenderDetail()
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
	domView := tab.RenderDetail()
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
	composeView := tab.RenderDetail()
	for _, want := range []string{"SYNTHESIZE", "Combine INV error hint with DOM schema validation skill", "+Use csv-parser and validate JSON"} {
		if !strings.Contains(composeView, want) {
			t.Errorf("Compose subtab missing %q:\n%s", want, composeView)
		}
	}

	// 6. Final (Base vs Final side-by-side comparison + trajectory/deliverable)
	tab.NextSubTab()
	if tab.SubTab() != RunsSubFinal {
		t.Fatalf("expected RunsSubFinal, got %v", tab.SubTab())
	}
	finalView := tab.RenderDetail()
	for _, want := range []string{
		"Base vs Final Comparison",
		"METRIC",
		"BASE",
		"FINAL",
		"DELTA",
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
	if !strings.Contains(tab.RenderDetail(), "KEEP_BASE") {
		t.Errorf("expected KEEP_BASE skip notice on Final subtab")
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
	if !strings.Contains(tab.RenderDetail(), "Gemini quota exceeded") {
		t.Errorf("expected error detail in Overview subtab")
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
	tab.SetSize(100, 40)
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
	sysOut := tab.RenderDetail()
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
	skillsOut := tab.RenderDetail()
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
	hooksOut := tab.RenderDetail()
	for _, want := range []string{"require-report", "beforeFinish", "report.json", "sql-syntax-hint", "afterTool", "syntax error", "Check SQLite quoting rules."} {
		if !strings.Contains(hooksOut, want) {
			t.Errorf("Harness Hooks subtab missing %q:\n%s", want, hooksOut)
		}
	}

	// Move to past version v1 (seed) and switch to System -> displays v1Tree snapshot
	tab.MoveSelection(1)
	tab.SetSubTab(HarnessSubSystem)
	v1SysOut := tab.RenderDetail()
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
	tab.SetSize(90, 30)
	tab.SetEntries(entries)

	listOut := tab.RenderList(44, 20)
	for _, want := range []string{"HIGH", "MED", "v1→v2", "v2→✗", "When JSON schemas"} {
		if !strings.Contains(listOut, want) {
			t.Errorf("Library list missing %q:\n%s", want, listOut)
		}
	}

	// Detail for first entry
	detail1 := tab.RenderDetail()
	for _, want := range []string{"lib_adopt", "v1→v2", "Cue", "Lesson", "Evidence", "Eliminated 2 failed submissions"} {
		if !strings.Contains(detail1, want) {
			t.Errorf("Library detail #1 missing %q:\n%s", want, detail1)
		}
	}

	// Move to rollback anti-pattern entry
	tab.MoveSelection(1)
	detail2 := tab.RenderDetail()
	for _, want := range []string{"lib_rollback", "v2→✗", "rollback anti-pattern", "Avoid truncating stack traces"} {
		if !strings.Contains(detail2, want) {
			t.Errorf("Library rollback detail missing %q:\n%s", want, detail2)
		}
	}
}
