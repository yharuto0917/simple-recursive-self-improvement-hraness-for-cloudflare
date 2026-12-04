package tui

import (
	"fmt"
	"sort"
	"strings"

	"charm.land/lipgloss/v2"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/render"
)

func renderRunsSubTabContent(
	sub RunsSubTab,
	run api.RunSummary,
	detail *api.RunDetailResponse,
	loading bool,
	width int,
	theme render.Theme,
) string {
	switch sub {
	case RunsSubOverview:
		return renderRunsOverview(run, detail, loading, width, theme)
	case RunsSubBase:
		return renderRunsBase(run, detail, loading, width, theme)
	case RunsSubINV:
		return renderRunsBranch("INV", api.StepProposeINV, api.StepProbeINV, run, detail, loading, width, theme)
	case RunsSubDOM:
		return renderRunsBranch("DOM", api.StepProposeDOM, api.StepProbeDOM, run, detail, loading, width, theme)
	case RunsSubCompose:
		return renderRunsCompose(run, detail, loading, width, theme)
	case RunsSubFinal:
		return renderRunsFinal(run, detail, loading, width, theme)
	default:
		return renderRunsOverview(run, detail, loading, width, theme)
	}
}

func renderRunsOverview(
	run api.RunSummary,
	detail *api.RunDetailResponse,
	loading bool,
	width int,
	theme render.Theme,
) string {
	var b strings.Builder

	b.WriteString(theme.SectionTitle.Render("Run Summary"))
	b.WriteString("\n")
	writeKV(&b, "Run ID", run.RunID, theme)
	writeKV(&b, "Task ID", run.TaskID, theme)
	writeKV(&b, "Status", render.RenderStatusBadge(run.Status, theme), theme)
	writeKV(&b, "Current Step", derefOrDash(run.CurrentStep), theme)
	writeKV(&b, "Versions", formatVersionTransition(run.BaseHarnessVersion, run.FinalHarnessVersion), theme)
	writeKV(&b, "Compose", renderOptionalDecision(run.ComposeDecision, theme), theme)
	writeKV(&b, "Decision", renderOptionalDecision(run.Decision, theme), theme)
	writeKV(&b, "Adopted", formatBool(run.Adopted), theme)
	writeKV(&b, "Library Action", derefOrDash(run.LibraryAction), theme)
	writeKV(&b, "Created", render.FormatTimestamp(run.Timestamps.CreatedAt), theme)
	if run.Timestamps.StartedAt != nil {
		writeKV(&b, "Started", render.FormatTimestamp(*run.Timestamps.StartedAt), theme)
	}
	if run.Timestamps.CompletedAt != nil {
		writeKV(&b, "Completed", render.FormatTimestamp(*run.Timestamps.CompletedAt), theme)
	}

	if run.Error != nil && strings.TrimSpace(*run.Error) != "" {
		b.WriteString("\n")
		b.WriteString(theme.Error.Render("Error Detail"))
		b.WriteString("\n")
		b.WriteString(theme.Error.Render(*run.Error))
		b.WriteString("\n")
	}

	if detail == nil {
		b.WriteString("\n")
		if loading {
			b.WriteString(theme.Muted.Render("Loading run detail and steps..."))
		} else {
			b.WriteString(theme.Muted.Render("Press Enter or r to load full run detail and steps."))
		}
		return b.String()
	}

	b.WriteString("\n")
	b.WriteString(theme.SectionTitle.Render("Deliverable"))
	b.WriteString("\n")
	if detail.Deliverable == nil {
		b.WriteString(theme.Muted.Render("No deliverable recorded yet."))
		b.WriteString("\n")
	} else {
		writeDeliverableSummary(&b, *detail.Deliverable, theme)
	}

	// Reflection & attributions table (enrich with reflect step when present).
	var reflectStep *api.ReflectStepPayload
	if rec, ok := api.FindStep(detail.Steps, api.StepReflect); ok {
		if decoded, err := api.DecodeReflect(rec.Payload); err == nil {
			reflectStep = &decoded
		}
	}

	reflection := detail.Reflection
	if reflection == nil && reflectStep != nil {
		reflection = reflectStep.Reflection
	}

	b.WriteString("\n")
	b.WriteString(theme.SectionTitle.Render("Reflection & Attributions"))
	b.WriteString("\n")
	if reflection == nil && reflectStep == nil {
		if isKeepBaseRun(run) {
			b.WriteString(theme.Muted.Render(keepBaseSkipCopy("Reflection", run)))
			b.WriteString("\n")
		} else {
			b.WriteString(theme.Muted.Render("No reflection recorded yet."))
			b.WriteString("\n")
		}
	} else {
		effectiveAction, effectiveEntry, guarded := resolveEffectiveLibraryOutcome(run, reflection, reflectStep)

		if reflection != nil {
			writeKV(&b, "Adopt Candidate", formatBool(reflection.AdoptCandidate), theme)
		}
		actionDisplay := effectiveAction
		if actionDisplay == "" {
			actionDisplay = "-"
		}
		if guarded {
			actionDisplay = api.LibraryActionNoEntry + " (guarded)"
		}
		writeKV(&b, "Library Action", actionDisplay, theme)

		if reflection != nil && strings.TrimSpace(reflection.AdoptReasoning) != "" {
			b.WriteString(theme.Label.Render("Reasoning: "))
			b.WriteString(theme.Value.Render(reflection.AdoptReasoning))
			b.WriteString("\n")
		}
		if reflectStep != nil && len(reflectStep.GuardReasons) > 0 {
			writeKV(&b, "Guard Reasons", strings.Join(reflectStep.GuardReasons, "; "), theme)
		}

		if reflection != nil && len(reflection.Attributions) > 0 {
			b.WriteString("\n")
			b.WriteString(renderAttributionsTable(reflection.Attributions, width, theme))
			b.WriteString("\n")
		} else {
			b.WriteString(theme.Muted.Render("No attributions recorded."))
			b.WriteString("\n")
		}

		// Only render a committed lesson when the effective library action is COMMIT.
		if effectiveAction == api.LibraryActionCommit && effectiveEntry != nil {
			b.WriteString("\n")
			b.WriteString(theme.SectionTitle.Render("Committed Lesson"))
			b.WriteString("\n")
			writeKV(&b, "Confidence", render.RenderConfidenceBadge(effectiveEntry.Confidence, theme), theme)
			writeKV(&b, "Cue", effectiveEntry.Cue, theme)
			writeKV(&b, "Lesson", effectiveEntry.Lesson, theme)
			writeKV(&b, "Evidence", effectiveEntry.Evidence, theme)
		}
	}

	return strings.TrimRight(b.String(), "\n")
}

// resolveEffectiveLibraryOutcome enforces Workers guard semantics:
// when a reflect step is present, ONLY EffectiveLibraryAction / EffectiveLibraryEntry are trusted;
// when no reflect step is present, run.LibraryAction governs whether reflection.LibraryEntry was committed.
func resolveEffectiveLibraryOutcome(
	run api.RunSummary,
	reflection *api.ReflectOutput,
	reflectStep *api.ReflectStepPayload,
) (effectiveAction string, effectiveEntry *api.LibraryEntryInput, guarded bool) {
	if reflectStep != nil {
		effectiveAction = strings.TrimSpace(reflectStep.EffectiveLibraryAction)
		if effectiveAction == api.LibraryActionCommit {
			effectiveEntry = reflectStep.EffectiveLibraryEntry
		}
	} else {
		if run.LibraryAction != nil {
			effectiveAction = strings.TrimSpace(*run.LibraryAction)
		}
		if effectiveAction == api.LibraryActionCommit && reflection != nil {
			effectiveEntry = reflection.LibraryEntry
		}
	}

	if reflection != nil &&
		strings.TrimSpace(reflection.LibraryAction) == api.LibraryActionCommit &&
		effectiveAction == api.LibraryActionNoEntry {
		guarded = true
	}
	return effectiveAction, effectiveEntry, guarded
}

func keepBaseSkipCopy(phaseName string, run api.RunSummary) string {
	if run.ComposeDecision != nil && strings.TrimSpace(*run.ComposeDecision) == api.ComposeDecisionKeepBase {
		return fmt.Sprintf("%s skipped (Compose decision: KEEP_BASE).", phaseName)
	}
	return fmt.Sprintf("%s skipped (no candidate diff — kept base harness).", phaseName)
}

func renderRunsBase(
	run api.RunSummary,
	detail *api.RunDetailResponse,
	loading bool,
	width int,
	theme render.Theme,
) string {
	_ = width
	if detail == nil {
		return renderStepPendingMessage("base-rollout", run.Status, loading, theme)
	}
	rec, ok := api.FindStep(detail.Steps, api.StepBaseRollout)
	if !ok {
		return renderStepPendingMessage("base-rollout", run.Status, loading, theme)
	}
	rollout, err := api.DecodeRollout(rec.Payload)
	if err != nil {
		return theme.Error.Render("Failed to decode base-rollout: " + err.Error())
	}

	var b strings.Builder
	b.WriteString(theme.SectionTitle.Render("Base Rollout"))
	b.WriteString("\n")
	writeRolloutDetails(&b, rollout, theme)
	return strings.TrimRight(b.String(), "\n")
}

func renderRunsBranch(
	role string,
	proposeStepName string,
	probeStepName string,
	run api.RunSummary,
	detail *api.RunDetailResponse,
	loading bool,
	width int,
	theme render.Theme,
) string {
	_ = width
	if detail == nil {
		return renderStepPendingMessage(proposeStepName, run.Status, loading, theme)
	}

	var b strings.Builder
	b.WriteString(theme.SectionTitle.Render(fmt.Sprintf("%s Proposal (%s)", role, proposeStepName)))
	b.WriteString("\n")

	propRec, hasProp := api.FindStep(detail.Steps, proposeStepName)
	var prop api.ProposeStepPayload
	var propLoaded bool
	if !hasProp {
		b.WriteString(renderStepPendingMessage(proposeStepName, run.Status, loading, theme))
		b.WriteString("\n")
	} else {
		decoded, err := api.DecodePropose(propRec.Payload)
		if err != nil {
			b.WriteString(theme.Error.Render(fmt.Sprintf("Failed to decode %s: %s", proposeStepName, err.Error())))
			b.WriteString("\n")
		} else {
			prop = decoded
			propLoaded = true
			writeKV(&b, "Role", prop.Role, theme)
			writeKV(&b, "Has Changes", formatBool(prop.Diff.HasChanges), theme)
			writeKV(&b, "Attempts", fmt.Sprintf("%d (fallback=%t)", prop.Attempts, prop.FallbackUsed), theme)
			writeTokenUsageLine(&b, "Tokens", prop.TokenUsage, theme)
			if len(prop.ValidationIssues) > 0 {
				b.WriteString(theme.Warning.Render(fmt.Sprintf("Validation Issues (%d):", len(prop.ValidationIssues))))
				b.WriteString("\n")
				for _, issue := range prop.ValidationIssues {
					b.WriteString(theme.Warning.Render(fmt.Sprintf("  - [%s] %s: %s", issue.Code, issue.Path, issue.Message)))
					b.WriteString("\n")
				}
			}
			b.WriteString("\n")
			b.WriteString(theme.Label.Render("Hypothesis:"))
			b.WriteString("\n")
			if strings.TrimSpace(prop.Hypothesis) == "" {
				b.WriteString(theme.Muted.Render("(empty)"))
			} else {
				b.WriteString(theme.Value.Render(prop.Hypothesis))
			}
			b.WriteString("\n\n")
			b.WriteString(theme.Label.Render("Diff (editsMd):"))
			b.WriteString("\n")
			b.WriteString(render.RenderDiff(prop.Diff.EditsMd, theme))
			b.WriteString("\n")
			if len(prop.Diff.Changes) > 0 {
				b.WriteString("\n")
				writeHarnessEditsList(&b, prop.Diff.Changes, theme)
			}
		}
	}

	b.WriteString("\n")
	b.WriteString(theme.SectionTitle.Render(fmt.Sprintf("%s Probe Rollout (%s)", role, probeStepName)))
	b.WriteString("\n")
	probeRec, hasProbe := api.FindStep(detail.Steps, probeStepName)
	if !hasProbe {
		if propLoaded && !prop.Diff.HasChanges {
			b.WriteString(theme.Muted.Render("Probe skipped (no changes proposed; base rollout reused)."))
		} else {
			b.WriteString(renderStepPendingMessage(probeStepName, run.Status, loading, theme))
		}
		return strings.TrimRight(b.String(), "\n")
	}

	probe, err := api.DecodeRollout(probeRec.Payload)
	if err != nil {
		b.WriteString(theme.Error.Render(fmt.Sprintf("Failed to decode %s: %s", probeStepName, err.Error())))
		return strings.TrimRight(b.String(), "\n")
	}
	writeRolloutDetails(&b, probe, theme)
	return strings.TrimRight(b.String(), "\n")
}

func renderRunsCompose(
	run api.RunSummary,
	detail *api.RunDetailResponse,
	loading bool,
	width int,
	theme render.Theme,
) string {
	_ = width
	if detail == nil {
		return renderStepPendingMessage(api.StepCompose, run.Status, loading, theme)
	}
	rec, ok := api.FindStep(detail.Steps, api.StepCompose)
	if !ok {
		return renderStepPendingMessage(api.StepCompose, run.Status, loading, theme)
	}
	comp, err := api.DecodeCompose(rec.Payload)
	if err != nil {
		return theme.Error.Render("Failed to decode compose step: " + err.Error())
	}

	var b strings.Builder
	b.WriteString(theme.SectionTitle.Render("Compose Decision"))
	b.WriteString("\n")
	writeKV(&b, "Decision", render.RenderDecisionBadge(comp.Decision, theme), theme)
	writeKV(&b, "Has Changes", formatBool(comp.Diff.HasChanges), theme)
	writeKV(&b, "Skipped LLM", formatBool(comp.SkippedLLM), theme)
	writeKV(&b, "Attempts", fmt.Sprintf("%d (fallback=%t)", comp.Attempts, comp.FallbackUsed), theme)
	writeTokenUsageLine(&b, "Tokens", comp.TokenUsage, theme)

	if len(comp.ValidationIssues) > 0 {
		b.WriteString(theme.Warning.Render(fmt.Sprintf("Validation Issues (%d):", len(comp.ValidationIssues))))
		b.WriteString("\n")
		for _, issue := range comp.ValidationIssues {
			b.WriteString(theme.Warning.Render(fmt.Sprintf("  - [%s] %s: %s", issue.Code, issue.Path, issue.Message)))
			b.WriteString("\n")
		}
	}

	b.WriteString("\n")
	b.WriteString(theme.Label.Render("Reasoning:"))
	b.WriteString("\n")
	if strings.TrimSpace(comp.Reasoning) == "" {
		b.WriteString(theme.Muted.Render("(none)"))
	} else {
		b.WriteString(theme.Value.Render(comp.Reasoning))
	}
	b.WriteString("\n\n")
	b.WriteString(theme.Label.Render("Merged Diff (editsMd):"))
	b.WriteString("\n")
	b.WriteString(render.RenderDiff(comp.Diff.EditsMd, theme))
	b.WriteString("\n")
	if len(comp.Diff.Changes) > 0 {
		b.WriteString("\n")
		writeHarnessEditsList(&b, comp.Diff.Changes, theme)
	}

	return strings.TrimRight(b.String(), "\n")
}

func renderRunsFinal(
	run api.RunSummary,
	detail *api.RunDetailResponse,
	loading bool,
	width int,
	theme render.Theme,
) string {
	_ = width
	if detail == nil {
		if isKeepBaseRun(run) {
			return theme.Muted.Render(keepBaseSkipCopy("Final rollout", run))
		}
		return renderStepPendingMessage(api.StepFinalRollout, run.Status, loading, theme)
	}

	finalRec, hasFinal := api.FindStep(detail.Steps, api.StepFinalRollout)
	if !hasFinal {
		if isKeepBaseRun(run) {
			return theme.Muted.Render(keepBaseSkipCopy("Final rollout", run))
		}
		return renderStepPendingMessage(api.StepFinalRollout, run.Status, loading, theme)
	}

	finalRollout, err := api.DecodeRollout(finalRec.Payload)
	if err != nil {
		return theme.Error.Render("Failed to decode final-rollout: " + err.Error())
	}

	var baseRollout *api.RolloutResult
	if baseRec, ok := api.FindStep(detail.Steps, api.StepBaseRollout); ok {
		if decoded, decErr := api.DecodeRollout(baseRec.Payload); decErr == nil {
			baseRollout = &decoded
		}
	}

	var b strings.Builder
	b.WriteString(theme.SectionTitle.Render("Base vs Final Comparison"))
	b.WriteString("\n")
	b.WriteString(renderBaseVsFinalTable(baseRollout, finalRollout, theme))
	b.WriteString("\n\n")
	b.WriteString(theme.SectionTitle.Render("Final Rollout"))
	b.WriteString("\n")
	writeRolloutDetails(&b, finalRollout, theme)
	return strings.TrimRight(b.String(), "\n")
}

func renderBaseVsFinalTable(base *api.RolloutResult, final api.RolloutResult, theme render.Theme) string {
	statusBase := "-"
	if base != nil {
		statusBase = base.Status
	}

	baseColW := maxInt(14, lipgloss.Width(statusBase)+2)
	finalColW := maxInt(14, lipgloss.Width(final.Status)+2)
	rowFmt := fmt.Sprintf("%%-18s %%-%ds %%-%ds %%s", baseColW, finalColW)

	var b strings.Builder
	header := fmt.Sprintf(rowFmt, "METRIC", "BASE", "FINAL", "DELTA")
	b.WriteString(theme.Label.Render(header))
	b.WriteString("\n")

	b.WriteString(fmt.Sprintf(rowFmt+"\n", "Status", statusBase, final.Status, compareStatus(base, final, theme)))

	if base == nil {
		b.WriteString(fmt.Sprintf(rowFmt+"\n", "Turns", "-", fmt.Sprintf("%d", final.Metrics.Turns), "-"))
		b.WriteString(fmt.Sprintf(rowFmt+"\n", "Tool Calls", "-", fmt.Sprintf("%d", final.Metrics.ToolCalls), "-"))
		b.WriteString(fmt.Sprintf(rowFmt+"\n", "Tool Errors", "-", fmt.Sprintf("%d", final.Metrics.ToolErrors), "-"))
		b.WriteString(fmt.Sprintf(rowFmt+"\n", "Hook Blocks", "-", fmt.Sprintf("%d", final.Metrics.HookBlocks), "-"))
		b.WriteString(fmt.Sprintf(rowFmt+"\n", "Compactions", "-", fmt.Sprintf("%d", final.Metrics.CompactionCount), "-"))
		finalCache := "-"
		if final.Metrics.TokenUsage.HasUsage() {
			finalCache = render.FormatPercent(final.Metrics.TokenUsage.CacheHitRate)
		}
		b.WriteString(fmt.Sprintf(rowFmt, "Cache Hit Rate", "-", finalCache, "-"))
		return b.String()
	}

	bm := base.Metrics
	fm := final.Metrics
	b.WriteString(fmt.Sprintf(rowFmt+"\n", "Turns", fmt.Sprintf("%d", bm.Turns), fmt.Sprintf("%d", fm.Turns), formatLowerBetterDelta(fm.Turns-bm.Turns, theme)))
	b.WriteString(fmt.Sprintf(rowFmt+"\n", "Tool Calls", fmt.Sprintf("%d", bm.ToolCalls), fmt.Sprintf("%d", fm.ToolCalls), formatNeutralIntDelta(fm.ToolCalls-bm.ToolCalls, theme)))
	b.WriteString(fmt.Sprintf(rowFmt+"\n", "Tool Errors", fmt.Sprintf("%d", bm.ToolErrors), fmt.Sprintf("%d", fm.ToolErrors), formatLowerBetterDelta(fm.ToolErrors-bm.ToolErrors, theme)))
	b.WriteString(fmt.Sprintf(rowFmt+"\n", "Hook Blocks", fmt.Sprintf("%d", bm.HookBlocks), fmt.Sprintf("%d", fm.HookBlocks), formatLowerBetterDelta(fm.HookBlocks-bm.HookBlocks, theme)))
	b.WriteString(fmt.Sprintf(rowFmt+"\n", "Compactions", fmt.Sprintf("%d", bm.CompactionCount), fmt.Sprintf("%d", fm.CompactionCount), formatLowerBetterDelta(fm.CompactionCount-bm.CompactionCount, theme)))

	baseCache := "-"
	finalCache := "-"
	cacheDelta := theme.Muted.Render("-")
	if bm.TokenUsage.HasUsage() {
		baseCache = render.FormatPercent(bm.TokenUsage.CacheHitRate)
	}
	if fm.TokenUsage.HasUsage() {
		finalCache = render.FormatPercent(fm.TokenUsage.CacheHitRate)
	}
	if bm.TokenUsage.HasUsage() && fm.TokenUsage.HasUsage() {
		cacheDelta = formatCacheDelta(fm.TokenUsage.CacheHitRate-bm.TokenUsage.CacheHitRate, theme)
	}
	b.WriteString(fmt.Sprintf(rowFmt, "Cache Hit Rate", baseCache, finalCache, cacheDelta))
	return b.String()
}

func compareStatus(base *api.RolloutResult, final api.RolloutResult, theme render.Theme) string {
	if base == nil {
		return theme.Muted.Render("-")
	}
	if base.Status == final.Status {
		return theme.Muted.Render("same")
	}
	if final.Submitted && !base.Submitted {
		return theme.Success.Render("improved")
	}
	if !final.Submitted && base.Submitted {
		return theme.Error.Render("regressed")
	}
	return theme.Warning.Render("changed")
}

func formatLowerBetterDelta(delta int, theme render.Theme) string {
	if delta == 0 {
		return theme.Muted.Render("0")
	}
	if delta < 0 {
		return theme.Success.Render(fmt.Sprintf("%d", delta))
	}
	return theme.Error.Render(fmt.Sprintf("+%d", delta))
}

func formatNeutralIntDelta(delta int, theme render.Theme) string {
	if delta == 0 {
		return theme.Muted.Render("0")
	}
	if delta > 0 {
		return theme.Value.Render(fmt.Sprintf("+%d", delta))
	}
	return theme.Value.Render(fmt.Sprintf("%d", delta))
}

func formatCacheDelta(delta float64, theme render.Theme) string {
	pct := delta * 100
	if pct > -0.05 && pct < 0.05 {
		return theme.Muted.Render("0.0pp")
	}
	if pct > 0 {
		return theme.Success.Render(fmt.Sprintf("+%.1fpp", pct))
	}
	return theme.Warning.Render(fmt.Sprintf("%.1fpp", pct))
}

func renderAttributionsTable(attrs []api.ReflectAttribution, width int, theme render.Theme) string {
	var b strings.Builder
	b.WriteString(theme.Label.Render(fmt.Sprintf("%-20s %-12s %s", "CHANGE ID", "VERDICT", "OBSERVATION")))
	b.WriteString("\n")
	obsBudget := maxInt(20, width-36)
	for _, a := range attrs {
		verdict := render.RenderVerdictBadge(a.Verdict, theme)
		pad := maxInt(1, 13-lipgloss.Width(verdict))
		idCol := render.TruncateWidth(a.ChangeID, 20)
		idPad := maxInt(1, 21-lipgloss.Width(idCol))
		b.WriteString(fmt.Sprintf(
			"%s%s%s%s%s\n",
			idCol,
			strings.Repeat(" ", idPad),
			verdict,
			strings.Repeat(" ", pad),
			render.TruncateWidth(render.SingleLine(a.Observation), obsBudget),
		))
	}
	return strings.TrimRight(b.String(), "\n")
}

func writeDeliverableSummary(b *strings.Builder, r api.RolloutResult, theme render.Theme) {
	writeKV(b, "Status", fmt.Sprintf("%s (submitted=%t)", r.Status, r.Submitted), theme)
	writeKV(
		b,
		"Metrics",
		fmt.Sprintf(
			"turns=%d  toolCalls=%d  toolErrors=%d  hookBlocks=%d  compactions=%d",
			r.Metrics.Turns,
			r.Metrics.ToolCalls,
			r.Metrics.ToolErrors,
			r.Metrics.HookBlocks,
			r.Metrics.CompactionCount,
		),
		theme,
	)
	writeTokenUsageLine(b, "Cache & Tokens", r.Metrics.TokenUsage, theme)
	if r.FinalSummary != nil && strings.TrimSpace(*r.FinalSummary) != "" {
		b.WriteString(theme.Label.Render("Final Summary: "))
		b.WriteString(theme.Value.Render(*r.FinalSummary))
		b.WriteString("\n")
	}
	if len(r.Artifacts) > 0 {
		names := make([]string, 0, len(r.Artifacts))
		for k := range r.Artifacts {
			names = append(names, k)
		}
		sort.Strings(names)
		parts := make([]string, 0, len(names))
		for _, name := range names {
			chars := api.UTF16Len(r.Artifacts[name])
			if meta, ok := r.ArtifactMetadata[name]; ok && meta.Chars > 0 {
				chars = meta.Chars
			}
			parts = append(parts, fmt.Sprintf("%s (%s chars)", name, render.FormatInt(chars)))
		}
		writeKV(b, "Artifacts", strings.Join(parts, ", "), theme)
	}
}

func writeRolloutDetails(b *strings.Builder, r api.RolloutResult, theme render.Theme) {
	writeDeliverableSummary(b, r, theme)
	if len(r.Metrics.LoadedSkills) > 0 {
		writeKV(b, "Loaded Skills", strings.Join(r.Metrics.LoadedSkills, ", "), theme)
	}
	b.WriteString("\n")
	b.WriteString(theme.Label.Render("Trajectory:"))
	b.WriteString("\n")
	if strings.TrimSpace(r.Trajectory) == "" {
		b.WriteString(theme.Muted.Render("(empty trajectory)"))
	} else {
		b.WriteString(render.RenderTrajectory(r.Trajectory, theme))
	}
}

func writeTokenUsageLine(b *strings.Builder, label string, u api.TokenUsageSummary, theme render.Theme) {
	if !u.HasUsage() {
		writeKV(b, label, theme.Muted.Render("- (no token usage recorded)"), theme)
		return
	}
	gauge := render.RenderCacheGauge(u.CacheHitRate, render.DefaultCacheBarWidth, theme)
	val := fmt.Sprintf(
		"%s  Prompt:%s Cached:%s Output:%s Thought:%s (calls:%d hit:%d)",
		gauge,
		render.FormatInt(u.PromptTokens),
		render.FormatInt(u.CachedContentTokens),
		render.FormatInt(u.OutputTokens),
		render.FormatInt(u.ThoughtTokens),
		u.LLMCalls,
		u.CacheHitCalls,
	)
	writeKV(b, label, val, theme)
}

func writeHarnessEditsList(b *strings.Builder, edits []api.HarnessEdit, theme render.Theme) {
	b.WriteString(theme.Label.Render(fmt.Sprintf("Structured Edits (%d):", len(edits))))
	b.WriteString("\n")
	for _, e := range edits {
		kindStyled := styleEditKind(e.Kind, theme)
		b.WriteString(fmt.Sprintf("  %s %s — %s\n", kindStyled, theme.Accent.Render(e.ChangeID), theme.Value.Render(e.Summary)))
		if strings.TrimSpace(e.Detail) != "" {
			b.WriteString("    " + theme.Muted.Render(render.SingleLine(e.Detail)) + "\n")
		}
	}
}

func styleEditKind(kind string, theme render.Theme) string {
	switch strings.ToLower(strings.TrimSpace(kind)) {
	case api.HarnessChangeAdded:
		return theme.Success.Render("[added]")
	case api.HarnessChangeModified:
		return theme.Warning.Render("[modified]")
	case api.HarnessChangeRemoved:
		return theme.Error.Render("[removed]")
	default:
		return theme.Muted.Render("[" + kind + "]")
	}
}

func renderStepPendingMessage(stepName, runStatus string, loading bool, theme render.Theme) string {
	if loading {
		return theme.Muted.Render(fmt.Sprintf("Loading step %q...", stepName))
	}
	if runStatus == api.RunStatusRunning || runStatus == api.RunStatusQueued {
		return theme.Muted.Render(fmt.Sprintf("Step %q has not completed yet.", stepName))
	}
	return theme.Muted.Render(fmt.Sprintf("Step %q was not recorded for this run.", stepName))
}

func writeKV(b *strings.Builder, label, value string, theme render.Theme) {
	b.WriteString(theme.Label.Render(fmt.Sprintf("%-16s", label+":")))
	b.WriteString(" ")
	b.WriteString(value)
	b.WriteString("\n")
}

func derefOrDash(s *string) string {
	if s == nil || strings.TrimSpace(*s) == "" {
		return "-"
	}
	return *s
}

func renderOptionalDecision(d *string, theme render.Theme) string {
	if d == nil || strings.TrimSpace(*d) == "" {
		return theme.Muted.Render("-")
	}
	return render.RenderDecisionBadge(*d, theme)
}

func formatVersionTransition(base, final *int) string {
	bStr := "v-"
	if base != nil {
		bStr = fmt.Sprintf("v%d", *base)
	}
	fStr := "-"
	if final != nil {
		fStr = fmt.Sprintf("v%d", *final)
	}
	return bStr + "→" + fStr
}

func formatBool(v bool) string {
	if v {
		return "yes"
	}
	return "no"
}
