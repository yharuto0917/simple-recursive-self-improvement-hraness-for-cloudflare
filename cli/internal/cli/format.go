package cli

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/render"
)

// JSONPayload restricts WriteJSON to known Workers API and CLI response DTOs without using empty interfaces.
type JSONPayload interface {
	api.EnqueueTaskResponse |
		api.RunListResponse |
		api.RunDetailResponse |
		api.HarnessResponse |
		api.LibraryResponse |
		api.DomainConfigResponse |
		api.ToolCandidatesResponse |
		api.MarkToolGraduatedResponse |
		ToolGraduateResult
}

// WriteJSON encodes value as indented JSON to w without HTML escaping.
func WriteJSON[T JSONPayload](w io.Writer, value T) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	enc.SetEscapeHTML(false)
	if err := enc.Encode(value); err != nil {
		return fmt.Errorf("encode JSON output: %w", err)
	}
	return nil
}

// FormatEnqueueResponse renders a concise summary of a newly enqueued task run.
func FormatEnqueueResponse(w io.Writer, resp api.EnqueueTaskResponse, theme render.Theme) error {
	var buf bytes.Buffer
	fmt.Fprintf(&buf, "%s %s\n", theme.Title.Render("Enqueued Run:"), resp.RunID)
	fmt.Fprintf(&buf, "  %-16s %s\n", "Domain:", resp.Domain)
	fmt.Fprintf(&buf, "  %-16s %s\n", "Task ID:", resp.TaskID)
	fmt.Fprintf(&buf, "  %-16s %s (queue position: %d)\n", "Status:", render.RenderStatusBadge(resp.Status, theme), resp.QueuePosition)
	fmt.Fprintf(
		&buf,
		"  %-16s solver=%s  improver=%s  maxToolTurns=%d\n",
		"Effective:",
		resp.EffectiveConfig.SolverModel,
		resp.EffectiveConfig.ImproverModel,
		resp.EffectiveConfig.MaxToolTurns,
	)
	fmt.Fprintf(&buf, "  %-16s %s\n", "Created:", render.FormatTimestamp(resp.CreatedAt))
	_, err := w.Write(buf.Bytes())
	return err
}

// FormatRunList renders runs in a tabular overview matching Issue #6 Section 2.
func FormatRunList(w io.Writer, resp api.RunListResponse, theme render.Theme) error {
	var buf bytes.Buffer
	fmt.Fprintf(&buf, "%s %s (%d runs)\n", theme.Title.Render("Runs:"), resp.Domain, resp.Count)
	if len(resp.Runs) == 0 {
		fmt.Fprintln(&buf, theme.Muted.Render("No runs found."))
		_, err := w.Write(buf.Bytes())
		return err
	}

	tw := tabwriter.NewWriter(&buf, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "RUN ID\tTASK\tSTATUS\tSTEP\tDECISION\tVER\tMODELS\tCACHE%\tCREATED")
	for _, run := range resp.Runs {
		cachePct := "-"
		if run.TokenUsage.HasUsage() {
			cachePct = render.FormatPercentCompact(run.TokenUsage.CacheHitRate)
		}
		models := fmt.Sprintf("%s/%s", run.EffectiveConfig.SolverModel, run.EffectiveConfig.ImproverModel)
		fmt.Fprintf(
			tw,
			"%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
			run.RunID,
			render.TruncateWidth(run.TaskID, 24),
			run.Status,
			derefString(run.CurrentStep, "-"),
			formatRunDecisionColumn(run.Decision, run.ComposeDecision),
			formatVersionTransition(run.BaseHarnessVersion, run.FinalHarnessVersion),
			models,
			cachePct,
			render.FormatTimestampShort(run.Timestamps.CreatedAt),
		)
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	_, err := w.Write(buf.Bytes())
	return err
}

type effectiveLibraryDisplay struct {
	hasAction    bool
	action       string
	entry        *api.LibraryEntryInput
	guarded      bool
	guardReasons []string
}

func (d effectiveLibraryDisplay) actionLabel() string {
	if !d.hasAction {
		return "-"
	}
	if d.guarded {
		return d.action + " (guarded)"
	}
	return d.action
}

func resolveEffectiveLibraryFromStep(payload api.ReflectStepPayload) effectiveLibraryDisplay {
	action := strings.TrimSpace(payload.EffectiveLibraryAction)
	if action == "" {
		action = api.LibraryActionNoEntry
	}
	var entry *api.LibraryEntryInput
	if action == api.LibraryActionCommit && payload.EffectiveLibraryEntry != nil {
		entry = payload.EffectiveLibraryEntry
	}
	rawAction := ""
	if payload.Reflection != nil {
		rawAction = strings.TrimSpace(payload.Reflection.LibraryAction)
	}
	guarded := rawAction == api.LibraryActionCommit && action != api.LibraryActionCommit
	return effectiveLibraryDisplay{
		hasAction:    true,
		action:       action,
		entry:        entry,
		guarded:      guarded,
		guardReasons: payload.GuardReasons,
	}
}

func resolveEffectiveLibrary(detail api.RunDetailResponse, decodedReflect *api.ReflectStepPayload) effectiveLibraryDisplay {
	if decodedReflect != nil {
		out := resolveEffectiveLibraryFromStep(*decodedReflect)
		if !out.guarded && detail.Reflection != nil &&
			strings.TrimSpace(detail.Reflection.LibraryAction) == api.LibraryActionCommit &&
			out.action != api.LibraryActionCommit {
			out.guarded = true
		}
		return out
	}

	rawAction := ""
	if detail.Reflection != nil {
		rawAction = strings.TrimSpace(detail.Reflection.LibraryAction)
	}

	effectiveAction := ""
	hasAction := false
	if detail.LibraryAction != nil && strings.TrimSpace(*detail.LibraryAction) != "" {
		effectiveAction = strings.TrimSpace(*detail.LibraryAction)
		hasAction = true
	} else if detail.Reflection != nil {
		// Without an explicit committed LibraryAction on the run summary, never treat a raw
		// reflection entry as committed.
		effectiveAction = api.LibraryActionNoEntry
		hasAction = true
	}

	var entry *api.LibraryEntryInput
	if effectiveAction == api.LibraryActionCommit && detail.Reflection != nil && detail.Reflection.LibraryEntry != nil {
		entry = detail.Reflection.LibraryEntry
	}
	guarded := rawAction == api.LibraryActionCommit && effectiveAction != api.LibraryActionCommit

	return effectiveLibraryDisplay{
		hasAction: hasAction,
		action:    effectiveAction,
		entry:     entry,
		guarded:   guarded,
	}
}

// FormatRunDetail renders a full run summary, 6-step overview, cache/token breakdown,
// deliverable summary, reflection, and optional decoded step payloads.
func FormatRunDetail(w io.Writer, detail api.RunDetailResponse, showSteps bool, theme render.Theme) error {
	var buf bytes.Buffer

	var decodedReflect *api.ReflectStepPayload
	if reflectStep, ok := api.FindStep(detail.Steps, api.StepReflect); ok {
		if parsed, err := api.DecodeReflect(reflectStep.Payload); err == nil {
			decodedReflect = &parsed
		}
	}
	libDisplay := resolveEffectiveLibrary(detail, decodedReflect)

	fmt.Fprintf(&buf, "%s %s\n", theme.Title.Render("Run:"), detail.RunID)
	fmt.Fprintf(&buf, "  %-18s %s\n", "Domain:", detail.Domain)
	fmt.Fprintf(&buf, "  %-18s %s\n", "Task ID:", detail.TaskID)
	fmt.Fprintf(&buf, "  %-18s %s  (step: %s)\n", "Status:", render.RenderStatusBadge(detail.Status, theme), derefString(detail.CurrentStep, "-"))
	fmt.Fprintf(
		&buf,
		"  %-18s %s  compose=%s  decision=%s  adopted=%t\n",
		"Harness / Outcome:",
		formatVersionTransition(detail.BaseHarnessVersion, detail.FinalHarnessVersion),
		derefString(detail.ComposeDecision, "-"),
		render.RenderDecisionBadge(derefString(detail.Decision, ""), theme),
		detail.Adopted,
	)
	fmt.Fprintf(&buf, "  %-18s %s\n", "Library Action:", libDisplay.actionLabel())
	fmt.Fprintf(
		&buf,
		"  %-18s solver=%s  improver=%s  maxToolTurns=%d\n",
		"Effective Models:",
		detail.EffectiveConfig.SolverModel,
		detail.EffectiveConfig.ImproverModel,
		detail.EffectiveConfig.MaxToolTurns,
	)
	fmt.Fprintf(
		&buf,
		"  %-18s created=%s  started=%s  completed=%s\n",
		"Timestamps:",
		render.FormatTimestamp(detail.Timestamps.CreatedAt),
		formatOptionalTimestamp(detail.Timestamps.StartedAt),
		formatOptionalTimestamp(detail.Timestamps.CompletedAt),
	)
	if detail.Error != nil && strings.TrimSpace(*detail.Error) != "" {
		fmt.Fprintf(&buf, "  %-18s %s\n", "Error:", theme.Error.Render(*detail.Error))
	}

	fmt.Fprintf(&buf, "\n%s\n  %s\n", theme.SectionTitle.Render("Workflow Steps"), formatSixStepOverview(detail, theme))

	if detail.TokenUsage.HasUsage() {
		fmt.Fprintf(&buf, "\n%s\n", theme.SectionTitle.Render("Token Usage & Prompt Cache"))
		writeTokenUsageSection(&buf, *detail.TokenUsage, theme)
	}

	if detail.Deliverable != nil {
		fmt.Fprintf(&buf, "\n%s\n", theme.SectionTitle.Render("Deliverable"))
		writeDeliverableSummary(&buf, *detail.Deliverable, theme)
	}

	if detail.Reflection != nil {
		fmt.Fprintf(&buf, "\n%s\n", theme.SectionTitle.Render("Reflection"))
		writeReflectionSummary(&buf, *detail.Reflection, libDisplay, theme)
	} else if decodedReflect != nil && decodedReflect.Reflection != nil {
		fmt.Fprintf(&buf, "\n%s\n", theme.SectionTitle.Render("Reflection"))
		writeReflectionSummary(&buf, *decodedReflect.Reflection, libDisplay, theme)
	}

	if showSteps {
		fmt.Fprintf(&buf, "\n%s\n", theme.SectionTitle.Render(fmt.Sprintf("Step Details (%d)", len(detail.Steps))))
		if len(detail.Steps) == 0 {
			fmt.Fprintln(&buf, "  "+theme.Muted.Render("No step payloads recorded yet."))
		} else {
			for _, step := range detail.Steps {
				writeStepRecord(&buf, step, theme)
			}
		}
	}

	_, err := w.Write(buf.Bytes())
	return err
}

type harnessDiffTarget struct {
	Version int
	Edits   []api.HarnessEdit
	EditsMd string
}

func findHarnessDiffTarget(resp api.HarnessResponse, version int) (harnessDiffTarget, bool) {
	for _, v := range resp.Versions {
		if v.Version == version {
			return harnessDiffTarget{
				Version: v.Version,
				Edits:   v.Edits,
				EditsMd: v.EditsMd,
			}, true
		}
	}
	if resp.Current.Version == version {
		return harnessDiffTarget{
			Version: resp.Current.Version,
			Edits:   resp.Current.Edits,
			EditsMd: resp.Current.EditsMd,
		}, true
	}
	return harnessDiffTarget{}, false
}

// FormatHarness renders the active harness summary, version history table, and colored editsMd diff.
func FormatHarness(
	w io.Writer,
	resp api.HarnessResponse,
	diffVersion int,
	diffSelected bool,
	includeHarness bool,
	theme render.Theme,
) error {
	var buf bytes.Buffer

	cur := resp.Current
	fmt.Fprintf(&buf, "%s %s (active v%d, %d total versions)\n", theme.Title.Render("Harness:"), resp.Domain, cur.Version, resp.TotalVersions)
	fmt.Fprintf(
		&buf,
		"  parent=%s  sourceRun=%s  created=%s\n",
		formatVersionPtr(cur.ParentVersion),
		derefString(cur.SourceRunID, "-"),
		render.FormatTimestamp(cur.CreatedAt),
	)

	sysChars := api.UTF16Len(cur.Harness.System)
	fmt.Fprintf(
		&buf,
		"\n%s (%s / %s chars)\n",
		theme.SectionTitle.Render("System Prompt"),
		render.FormatInt(sysChars),
		render.FormatInt(api.MaxSystemChars),
	)
	if strings.TrimSpace(cur.Harness.System) == "" {
		fmt.Fprintln(&buf, "  "+theme.Muted.Render("(empty)"))
	} else {
		for _, line := range strings.Split(strings.TrimRight(cur.Harness.System, "\n"), "\n") {
			fmt.Fprintf(&buf, "  %s\n", line)
		}
	}

	skillNames := make([]string, 0, len(cur.Harness.Skills))
	skillsTotalChars := 0
	for name, sk := range cur.Harness.Skills {
		skillNames = append(skillNames, name)
		skillsTotalChars += api.UTF16Len(sk.Description) + api.UTF16Len(sk.Body)
	}
	sort.Strings(skillNames)
	fmt.Fprintf(
		&buf,
		"\n%s (%d skills, %s / %s chars)\n",
		theme.SectionTitle.Render("Skills"),
		len(skillNames),
		render.FormatInt(skillsTotalChars),
		render.FormatInt(api.MaxSkillsTotalChars),
	)
	if len(skillNames) == 0 {
		fmt.Fprintln(&buf, "  "+theme.Muted.Render("(none)"))
	} else {
		for _, name := range skillNames {
			sk := cur.Harness.Skills[name]
			skillChars := api.UTF16Len(sk.Description) + api.UTF16Len(sk.Body)
			fmt.Fprintf(&buf, "  - %s (%s chars): %s\n", name, render.FormatInt(skillChars), render.SingleLine(sk.Description))
			if includeHarness && strings.TrimSpace(sk.Body) != "" {
				for _, line := range strings.Split(strings.TrimRight(sk.Body, "\n"), "\n") {
					fmt.Fprintf(&buf, "      %s\n", line)
				}
			}
		}
	}

	fmt.Fprintf(&buf, "\n%s (%d hooks)\n", theme.SectionTitle.Render("Hooks"), len(cur.Harness.Hooks))
	if len(cur.Harness.Hooks) == 0 {
		fmt.Fprintln(&buf, "  "+theme.Muted.Render("(none)"))
	} else {
		for _, hook := range cur.Harness.Hooks {
			fmt.Fprintf(&buf, "  - %s\n", formatHookSummary(hook))
		}
	}

	toolNames := make([]string, 0, len(cur.Harness.CustomTools))
	toolsTotalChars := 0
	for name, tool := range cur.Harness.CustomTools {
		toolNames = append(toolNames, name)
		toolsTotalChars += api.UTF16Len(tool.Description) + api.UTF16Len(tool.ArgsSchema) + api.UTF16Len(tool.Code)
	}
	sort.Strings(toolNames)
	fmt.Fprintf(
		&buf,
		"\n%s (%d / %d tools, %s / %s chars)\n",
		theme.SectionTitle.Render("Custom Tools"),
		len(toolNames),
		api.MaxCustomTools,
		render.FormatInt(toolsTotalChars),
		render.FormatInt(api.MaxCustomToolsTotalChars),
	)
	if len(toolNames) == 0 {
		fmt.Fprintln(&buf, "  "+theme.Muted.Render("(none)"))
	} else {
		for _, name := range toolNames {
			tool := cur.Harness.CustomTools[name]
			toolChars := api.UTF16Len(tool.Description) + api.UTF16Len(tool.ArgsSchema) + api.UTF16Len(tool.Code)
			badge := ""
			if tool.Graduated {
				badge = " [graduated]"
			}
			fmt.Fprintf(&buf, "  - %s%s (%s chars): %s\n", name, badge, render.FormatInt(toolChars), render.SingleLine(tool.Description))
			if includeHarness && strings.TrimSpace(tool.Code) != "" {
				for _, line := range strings.Split(strings.TrimRight(tool.Code, "\n"), "\n") {
					fmt.Fprintf(&buf, "      %s\n", line)
				}
			}
		}
	}

	fmt.Fprintf(&buf, "\n%s\n", theme.SectionTitle.Render("Version History"))
	if len(resp.Versions) == 0 {
		fmt.Fprintln(&buf, "  "+theme.Muted.Render("No version history available."))
	} else {
		tw := tabwriter.NewWriter(&buf, 0, 0, 2, ' ', 0)
		if includeHarness {
			fmt.Fprintln(tw, "VERSION\tACTIVE\tPARENT\tCHANGES\tSOURCE RUN\tHARNESS\tCREATED")
		} else {
			fmt.Fprintln(tw, "VERSION\tACTIVE\tPARENT\tCHANGES\tSOURCE RUN\tCREATED")
		}
		for _, v := range resp.Versions {
			activeMark := ""
			if v.IsActive {
				activeMark = "active"
			}
			if includeHarness {
				harnessSummary := "-"
				if v.Harness != nil {
					harnessSummary = fmt.Sprintf(
						"sys:%d skills:%d hooks:%d tools:%d",
						api.UTF16Len(v.Harness.System),
						len(v.Harness.Skills),
						len(v.Harness.Hooks),
						len(v.Harness.CustomTools),
					)
				}
				fmt.Fprintf(
					tw,
					"v%d\t%s\t%s\t%d\t%s\t%s\t%s\n",
					v.Version,
					activeMark,
					formatVersionPtr(v.ParentVersion),
					len(v.Edits),
					derefString(v.SourceRunID, "-"),
					harnessSummary,
					render.FormatTimestampShort(v.CreatedAt),
				)
			} else {
				fmt.Fprintf(
					tw,
					"v%d\t%s\t%s\t%d\t%s\t%s\n",
					v.Version,
					activeMark,
					formatVersionPtr(v.ParentVersion),
					len(v.Edits),
					derefString(v.SourceRunID, "-"),
					render.FormatTimestampShort(v.CreatedAt),
				)
			}
		}
		if err := tw.Flush(); err != nil {
			return err
		}
	}

	target := harnessDiffTarget{
		Version: cur.Version,
		Edits:   cur.Edits,
		EditsMd: cur.EditsMd,
	}
	if diffSelected {
		if found, ok := findHarnessDiffTarget(resp, diffVersion); ok {
			target = found
		}
	}

	fmt.Fprintf(&buf, "\n%s\n", theme.SectionTitle.Render(fmt.Sprintf("Diff (v%d)", target.Version)))
	if len(target.Edits) > 0 {
		for _, ed := range target.Edits {
			fmt.Fprintf(&buf, "  [%s] %s: %s\n", ed.Kind, ed.ChangeID, ed.Summary)
		}
		fmt.Fprintln(&buf)
	}
	fmt.Fprintln(&buf, render.RenderDiff(target.EditsMd, theme))

	_, err := w.Write(buf.Bytes())
	return err
}

// FormatLibrary renders accumulated reflection lessons with confidence badges and version transitions.
func FormatLibrary(w io.Writer, resp api.LibraryResponse, theme render.Theme) error {
	var buf bytes.Buffer
	fmt.Fprintf(&buf, "%s %s (%d entries)\n", theme.Title.Render("Library:"), resp.Domain, resp.Count)
	if len(resp.Entries) == 0 {
		fmt.Fprintln(&buf, theme.Muted.Render("No library entries found."))
		_, err := w.Write(buf.Bytes())
		return err
	}

	for i, entry := range resp.Entries {
		if i > 0 {
			fmt.Fprintln(&buf)
		}
		transition := formatLibraryTransition(entry.HarnessVersionBefore, entry.HarnessVersionAfter)
		fmt.Fprintf(
			&buf,
			"[%s] %s  %s  source=%s  created=%s\n",
			render.RenderConfidenceBadge(entry.Confidence, theme),
			transition,
			entry.EntryID,
			entry.SourceRunID,
			render.FormatTimestamp(entry.CreatedAt),
		)
		fmt.Fprintf(&buf, "  Cue:      %s\n", entry.Cue)
		fmt.Fprintf(&buf, "  Lesson:   %s\n", entry.Lesson)
		fmt.Fprintf(&buf, "  Evidence: %s\n", entry.Evidence)
	}

	_, err := w.Write(buf.Bytes())
	return err
}

// FormatDomainConfig renders overrides, defaults, and effective config in a table.
func FormatDomainConfig(w io.Writer, resp api.DomainConfigResponse, theme render.Theme) error {
	var buf bytes.Buffer
	fmt.Fprintf(
		&buf,
		"%s %s  (updated: %s)\n",
		theme.Title.Render("Domain Config:"),
		resp.Domain,
		formatOptionalTimestamp(resp.UpdatedAt),
	)

	tw := tabwriter.NewWriter(&buf, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "KEY\tOVERRIDE\tDEFAULT\tEFFECTIVE")
	fmt.Fprintf(
		tw,
		"solverModel\t%s\t%s\t%s\n",
		derefString(resp.Overrides.SolverModel, "-"),
		resp.Defaults.SolverModel,
		resp.Effective.SolverModel,
	)
	fmt.Fprintf(
		tw,
		"improverModel\t%s\t%s\t%s\n",
		derefString(resp.Overrides.ImproverModel, "-"),
		resp.Defaults.ImproverModel,
		resp.Effective.ImproverModel,
	)
	fmt.Fprintf(
		tw,
		"maxToolTurns\t%s\t%s\t%s\n",
		derefInt(resp.Overrides.MaxToolTurns, "-"),
		strconv.Itoa(resp.Defaults.MaxToolTurns),
		strconv.Itoa(resp.Effective.MaxToolTurns),
	)
	if err := tw.Flush(); err != nil {
		return err
	}
	_, err := w.Write(buf.Bytes())
	return err
}

// FormatToolCandidates renders graduation candidates in a tabular overview.
func FormatToolCandidates(w io.Writer, resp api.ToolCandidatesResponse, theme render.Theme) error {
	var buf bytes.Buffer
	fmt.Fprintf(&buf, "%s %s (%d candidates)\n", theme.Title.Render("Tool Graduation Candidates:"), resp.Domain, len(resp.Candidates))
	if len(resp.Candidates) == 0 {
		fmt.Fprintln(&buf, theme.Muted.Render("No graduation candidates found."))
		_, err := w.Write(buf.Bytes())
		return err
	}

	tw := tabwriter.NewWriter(&buf, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "TOOL\tSUCCESS\tFAIL\tRATE\tAVG MS\tHELPED\tSAMPLES\tCODE HASH")
	for _, cand := range resp.Candidates {
		rate := "-"
		if cand.Stats.TotalCalls > 0 {
			rate = render.FormatPercent(float64(cand.Stats.SuccessCalls) / float64(cand.Stats.TotalCalls))
		}
		shortHash := cand.CodeHash
		if len(shortHash) > 12 {
			shortHash = shortHash[:12]
		}
		fmt.Fprintf(
			tw,
			"%s\t%d\t%d\t%s\t%.1f\t%d\t%d\t%s\n",
			cand.Name,
			cand.Stats.SuccessCalls,
			cand.Stats.FailureCalls,
			rate,
			cand.Stats.AvgDurationMs,
			cand.Stats.HelpedRuns,
			len(cand.Samples),
			shortHash,
		)
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	_, err := w.Write(buf.Bytes())
	return err
}

// FormatToolGraduateResult renders generated static tool files (or dry-run previews) and optional PR info.
func FormatToolGraduateResult(w io.Writer, res ToolGraduateResult, theme render.Theme) error {
	var buf bytes.Buffer
	header := "Graduated Tool:"
	if res.DryRun {
		header = "Graduate Tool Preview (dry-run):"
	}
	fmt.Fprintf(&buf, "%s %s (domain=%s, codeHash=%s)\n", theme.Title.Render(header), res.ToolName, res.Domain, res.CodeHash)
	if res.IncludeSamples {
		fmt.Fprintf(&buf, "  %-16s %d included, %d skipped (%d redacted)\n", "Samples:", res.IncludedSamples, res.SkippedSamples, res.RedactedSamples)
	} else {
		fmt.Fprintf(&buf, "  %-16s %s\n", "Samples:", "omitted by default (pass --include-samples after reviewing data)")
	}
	if res.Branch != "" {
		fmt.Fprintf(&buf, "  %-16s %s (base: %s)\n", "Branch:", res.Branch, res.BaseBranch)
		if res.GeneratedTestsRan {
			fmt.Fprintf(&buf, "  %-16s %s\n", "Verification:", "full npm run check (including Vitest tests)")
		} else {
			fmt.Fprintf(&buf, "  %-16s %s\n", "Verification:", "static checks only (Biome + tsc; all Vitest execution deferred to human review + CI)")
		}
	}
	if res.PRURL != "" {
		fmt.Fprintf(&buf, "  %-16s %s\n", "Pull Request:", res.PRURL)
	}

	if res.DryRun {
		for _, f := range res.Files {
			fmt.Fprintf(&buf, "\n%s %s\n", theme.SectionTitle.Render("---"), f.Path)
			fmt.Fprint(&buf, f.Content)
			if !strings.HasSuffix(f.Content, "\n") {
				fmt.Fprintln(&buf)
			}
		}
	} else {
		fmt.Fprintf(&buf, "\n%s\n", theme.SectionTitle.Render("Generated / Updated Files"))
		for _, f := range res.Files {
			fmt.Fprintf(&buf, "  - %s\n", f.Path)
		}
		if res.PRURL == "" {
			fmt.Fprintf(&buf, "\n%s\n", theme.Muted.Render("Next: run `npm run check`, review changes, open a PR, deploy, then run `cf-rsi-harness tools mark-graduated "+res.ToolName+"`."))
		}
	}

	_, err := w.Write(buf.Bytes())
	return err
}

// FormatMarkGraduated renders the DO synchronization result after tool graduation.
func FormatMarkGraduated(w io.Writer, resp api.MarkToolGraduatedResponse, keptCustomTool bool, theme render.Theme) error {
	var buf bytes.Buffer
	action := "removed from customTools"
	if keptCustomTool {
		action = "flagged graduated=true (kept in customTools)"
	}
	fmt.Fprintf(&buf, "%s %s\n", theme.Title.Render("Marked Tool Graduated:"), resp.ToolName)
	fmt.Fprintf(&buf, "  %-16s %s\n", "Domain:", resp.Domain)
	fmt.Fprintf(&buf, "  %-16s v%d -> v%d\n", "Harness Ver:", resp.PreviousVersion, resp.NewVersion)
	fmt.Fprintf(&buf, "  %-16s %s\n", "Action:", action)
	fmt.Fprintf(&buf, "  %-16s %s\n", "Graduated At:", render.FormatTimestamp(resp.GraduatedAt))
	_, err := w.Write(buf.Bytes())
	return err
}

var workflowPhases = []string{
	api.PhaseBaseRollout,
	api.PhasePropose,
	api.PhaseProbe,
	api.PhaseCompose,
	api.PhaseFinalRollout,
	api.PhaseReflect,
}

func isKeepBaseRun(detail api.RunDetailResponse) bool {
	return (detail.ComposeDecision != nil && *detail.ComposeDecision == api.ComposeDecisionKeepBase) ||
		(detail.Decision != nil && *detail.Decision == api.RunDecisionKeepBase)
}

func formatSixStepOverview(detail api.RunDetailResponse, theme render.Theme) string {
	curStep := derefString(detail.CurrentStep, "")
	curIdx := phaseIndex(curStep)
	keepBase := isKeepBaseRun(detail)

	recorded := make([]bool, len(workflowPhases))
	maxRecordedIdx := -1
	for _, step := range detail.Steps {
		if idx := phaseIndex(step.StepName); idx >= 0 && idx < len(workflowPhases) {
			recorded[idx] = true
			if idx > maxRecordedIdx {
				maxRecordedIdx = idx
			}
		}
	}

	parts := make([]string, 0, len(workflowPhases))
	for i, phase := range workflowPhases {
		label := phase
		if phase == api.PhaseCompose && detail.ComposeDecision != nil && *detail.ComposeDecision != "" {
			label = fmt.Sprintf("%s:%s", phase, *detail.ComposeDecision)
		}

		switch {
		case keepBase && (phase == api.PhaseFinalRollout || phase == api.PhaseReflect):
			parts = append(parts, theme.StepSkipped.Render(fmt.Sprintf("[– %s]", phase)))
		case detail.Status == api.RunStatusCompleted:
			parts = append(parts, theme.StepDone.Render(fmt.Sprintf("[✓ %s]", label)))
		case detail.Status == api.RunStatusQueued:
			parts = append(parts, theme.StepPending.Render(fmt.Sprintf("[· %s]", label)))
		case detail.Status == api.RunStatusFailed:
			if curIdx >= 0 {
				if i < curIdx {
					parts = append(parts, theme.StepDone.Render(fmt.Sprintf("[✓ %s]", label)))
				} else if i == curIdx {
					parts = append(parts, theme.StepFailed.Render(fmt.Sprintf("[✗ %s]", label)))
				} else {
					parts = append(parts, theme.StepPending.Render(fmt.Sprintf("[· %s]", label)))
				}
			} else if maxRecordedIdx >= 0 {
				failIdx := maxRecordedIdx + 1
				if recorded[i] {
					parts = append(parts, theme.StepDone.Render(fmt.Sprintf("[✓ %s]", label)))
				} else if i == failIdx {
					parts = append(parts, theme.StepFailed.Render(fmt.Sprintf("[✗ %s]", label)))
				} else {
					parts = append(parts, theme.StepPending.Render(fmt.Sprintf("[· %s]", label)))
				}
			} else {
				parts = append(parts, theme.StepPending.Render(fmt.Sprintf("[· %s]", label)))
			}
		case detail.Status == api.RunStatusRunning:
			activeIdx := curIdx
			if activeIdx < 0 {
				if maxRecordedIdx >= 0 {
					activeIdx = maxRecordedIdx + 1
					if activeIdx >= len(workflowPhases) {
						activeIdx = len(workflowPhases) - 1
					}
				} else {
					activeIdx = 0
				}
			}
			if i < activeIdx {
				parts = append(parts, theme.StepDone.Render(fmt.Sprintf("[✓ %s]", label)))
			} else if i == activeIdx {
				parts = append(parts, theme.StepActive.Render(fmt.Sprintf("[● %s]", label)))
			} else {
				parts = append(parts, theme.StepPending.Render(fmt.Sprintf("[· %s]", label)))
			}
		default:
			parts = append(parts, theme.StepPending.Render(fmt.Sprintf("[· %s]", label)))
		}
	}
	return strings.Join(parts, " -> ")
}

func phaseIndex(step string) int {
	switch step {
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

func writeTokenUsageSection(buf *bytes.Buffer, usage api.RunTokenUsage, theme render.Theme) {
	fmt.Fprintf(
		buf,
		"  Cache Hit: %s\n",
		render.RenderCacheGauge(usage.CacheHitRate, render.DefaultCacheBarWidth, theme),
	)
	fmt.Fprintf(buf, "  Total:     %s\n", formatTokenSummaryLine(usage.TokenUsageSummary))
	if usage.Solver.HasUsage() {
		fmt.Fprintf(buf, "  Solver:    %s\n", formatTokenSummaryLine(*usage.Solver))
	}
	if usage.Improver.HasUsage() {
		fmt.Fprintf(buf, "  Improver:  %s\n", formatTokenSummaryLine(*usage.Improver))
	}
}

func formatTokenSummaryLine(s api.TokenUsageSummary) string {
	return fmt.Sprintf(
		"cache=%s  prompt=%s (cached=%s uncached=%s)  output=%s  thought=%s  total=%s  calls=%d/%d",
		render.FormatPercent(s.CacheHitRate),
		render.FormatInt(s.PromptTokens),
		render.FormatInt(s.CachedContentTokens),
		render.FormatInt(s.UncachedPromptTokens),
		render.FormatInt(s.OutputTokens),
		render.FormatInt(s.ThoughtTokens),
		render.FormatInt(s.TotalTokens),
		s.CacheHitCalls,
		s.LLMCalls,
	)
}

func writeDeliverableSummary(buf *bytes.Buffer, d api.RolloutResult, theme render.Theme) {
	fmt.Fprintf(buf, "  Status:     %s (submitted=%t)\n", d.Status, d.Submitted)
	fmt.Fprintf(
		buf,
		"  Metrics:    turns=%d  toolCalls=%d  toolErrors=%d  hookBlocks=%d  compactions=%d\n",
		d.Metrics.Turns,
		d.Metrics.ToolCalls,
		d.Metrics.ToolErrors,
		d.Metrics.HookBlocks,
		d.Metrics.CompactionCount,
	)
	if len(d.Metrics.LoadedSkills) > 0 {
		fmt.Fprintf(buf, "  Skills:     %s\n", strings.Join(d.Metrics.LoadedSkills, ", "))
	}
	if d.FinalSummary != nil && strings.TrimSpace(*d.FinalSummary) != "" {
		fmt.Fprintf(buf, "  Summary:    %s\n", render.SingleLine(*d.FinalSummary))
	}
	if len(d.Artifacts) > 0 {
		names := make([]string, 0, len(d.Artifacts))
		for name := range d.Artifacts {
			names = append(names, name)
		}
		sort.Strings(names)
		entries := make([]string, 0, len(names))
		for _, name := range names {
			chars := api.UTF16Len(d.Artifacts[name])
			if meta, ok := d.ArtifactMetadata[name]; ok {
				chars = meta.Chars
			}
			entries = append(entries, fmt.Sprintf("%s (%s chars)", name, render.FormatInt(chars)))
		}
		fmt.Fprintf(buf, "  Artifacts:  %s\n", strings.Join(entries, ", "))
	} else {
		fmt.Fprintf(buf, "  Artifacts:  %s\n", theme.Muted.Render("(none)"))
	}
}

func writeReflectionSummary(buf *bytes.Buffer, ref api.ReflectOutput, lib effectiveLibraryDisplay, theme render.Theme) {
	fmt.Fprintf(buf, "  Adopt:      %t  libraryAction=%s\n", ref.AdoptCandidate, lib.actionLabel())
	if strings.TrimSpace(ref.AdoptReasoning) != "" {
		fmt.Fprintf(buf, "  Reasoning:  %s\n", render.SingleLine(ref.AdoptReasoning))
	}
	if len(lib.guardReasons) > 0 {
		fmt.Fprintf(buf, "  Guards:     %s\n", strings.Join(lib.guardReasons, "; "))
	}
	if len(ref.Attributions) > 0 {
		fmt.Fprintln(buf, "  Attributions:")
		for _, attr := range ref.Attributions {
			fmt.Fprintf(
				buf,
				"    - %s [%s]: %s\n",
				attr.ChangeID,
				render.RenderVerdictBadge(attr.Verdict, theme),
				render.SingleLine(attr.Observation),
			)
		}
	}
	if lib.action == api.LibraryActionCommit && lib.entry != nil {
		fmt.Fprintf(
			buf,
			"  Lesson:     [%s] cue=%s | lesson=%s\n",
			render.RenderConfidenceBadge(lib.entry.Confidence, theme),
			render.SingleLine(lib.entry.Cue),
			render.SingleLine(lib.entry.Lesson),
		)
	}
}

func writeStepRecord(buf *bytes.Buffer, step api.RunStepRecord, theme render.Theme) {
	fmt.Fprintf(
		buf,
		"\n  %s %s\n",
		theme.Accent.Render("["+step.StepName+"]"),
		theme.Muted.Render(render.FormatTimestamp(step.CreatedAt)),
	)

	switch step.StepName {
	case api.StepBaseRollout, api.StepProbeINV, api.StepProbeDOM, api.StepFinalRollout:
		rollout, err := api.DecodeRollout(step.Payload)
		if err != nil {
			fmt.Fprintf(buf, "    %s\n", theme.Error.Render("decode error: "+err.Error()))
			return
		}
		cacheDisplay := "-"
		if rollout.Metrics.TokenUsage.HasUsage() {
			cacheDisplay = render.RenderCacheGauge(rollout.Metrics.TokenUsage.CacheHitRate, render.DefaultCacheBarWidth, theme)
		}
		fmt.Fprintf(
			buf,
			"    status=%s submitted=%t turns=%d toolCalls=%d toolErrors=%d hookBlocks=%d compactions=%d cache=%s\n",
			rollout.Status,
			rollout.Submitted,
			rollout.Metrics.Turns,
			rollout.Metrics.ToolCalls,
			rollout.Metrics.ToolErrors,
			rollout.Metrics.HookBlocks,
			rollout.Metrics.CompactionCount,
			cacheDisplay,
		)
		if rollout.FinalSummary != nil && strings.TrimSpace(*rollout.FinalSummary) != "" {
			fmt.Fprintf(buf, "    summary: %s\n", render.SingleLine(*rollout.FinalSummary))
		}
		if strings.TrimSpace(rollout.Trajectory) != "" {
			fmt.Fprintln(buf, "    trajectory:")
			writeIndented(buf, render.RenderTrajectory(rollout.Trajectory, theme), "      ")
		}

	case api.StepProposeINV, api.StepProposeDOM:
		propose, err := api.DecodePropose(step.Payload)
		if err != nil {
			fmt.Fprintf(buf, "    %s\n", theme.Error.Render("decode error: "+err.Error()))
			return
		}
		cacheDisplay := "-"
		if propose.TokenUsage.HasUsage() {
			cacheDisplay = render.FormatPercent(propose.TokenUsage.CacheHitRate)
		}
		fmt.Fprintf(
			buf,
			"    role=%s attempts=%d fallback=%t changes=%d cache=%s\n",
			propose.Role,
			propose.Attempts,
			propose.FallbackUsed,
			len(propose.Diff.Changes),
			cacheDisplay,
		)
		if strings.TrimSpace(propose.Hypothesis) != "" {
			fmt.Fprintf(buf, "    hypothesis: %s\n", render.SingleLine(propose.Hypothesis))
		}
		writeIndented(buf, render.RenderDiff(propose.Diff.EditsMd, theme), "    ")

	case api.StepCompose:
		compose, err := api.DecodeCompose(step.Payload)
		if err != nil {
			fmt.Fprintf(buf, "    %s\n", theme.Error.Render("decode error: "+err.Error()))
			return
		}
		cacheDisplay := "-"
		if compose.TokenUsage.HasUsage() {
			cacheDisplay = render.FormatPercent(compose.TokenUsage.CacheHitRate)
		}
		fmt.Fprintf(
			buf,
			"    decision=%s skippedLlm=%t attempts=%d fallback=%t cache=%s\n",
			render.RenderDecisionBadge(compose.Decision, theme),
			compose.SkippedLLM,
			compose.Attempts,
			compose.FallbackUsed,
			cacheDisplay,
		)
		if strings.TrimSpace(compose.Reasoning) != "" {
			fmt.Fprintf(buf, "    reasoning: %s\n", render.SingleLine(compose.Reasoning))
		}
		writeIndented(buf, render.RenderDiff(compose.Diff.EditsMd, theme), "    ")

	case api.StepReflect:
		ref, err := api.DecodeReflect(step.Payload)
		if err != nil {
			fmt.Fprintf(buf, "    %s\n", theme.Error.Render("decode error: "+err.Error()))
			return
		}
		stepLib := resolveEffectiveLibraryFromStep(ref)
		cacheDisplay := "-"
		if ref.TokenUsage.HasUsage() {
			cacheDisplay = render.FormatPercent(ref.TokenUsage.CacheHitRate)
		}
		fmt.Fprintf(
			buf,
			"    decision=%s adopted=%t libraryAction=%s attempts=%d fallback=%t cache=%s\n",
			render.RenderDecisionBadge(ref.Decision, theme),
			ref.Adopted,
			stepLib.actionLabel(),
			ref.Attempts,
			ref.FallbackUsed,
			cacheDisplay,
		)
		if len(ref.GuardReasons) > 0 && ref.Reflection == nil {
			fmt.Fprintf(buf, "    guards: %s\n", strings.Join(ref.GuardReasons, "; "))
		}
		if ref.Reflection != nil {
			writeReflectionSummary(buf, *ref.Reflection, stepLib, theme)
		}

	default:
		fmt.Fprintf(buf, "    %s\n", theme.Muted.Render(fmt.Sprintf("unrecognized step %q (%d bytes)", step.StepName, len(step.Payload))))
	}
}

func writeIndented(buf *bytes.Buffer, text string, indent string) {
	for _, line := range strings.Split(strings.TrimRight(text, "\n"), "\n") {
		fmt.Fprintf(buf, "%s%s\n", indent, line)
	}
}

func formatHookSummary(hook api.HarnessHook) string {
	parts := []string{fmt.Sprintf("%s (%s)", hook.ID, hook.Event)}
	if len(hook.RequireToolCalled) > 0 {
		parts = append(parts, "requireTools=["+strings.Join(hook.RequireToolCalled, ",")+"]")
	}
	if len(hook.RequireArtifactNames) > 0 {
		parts = append(parts, "requireArtifacts=["+strings.Join(hook.RequireArtifactNames, ",")+"]")
	}
	if hook.RequireJSONKeys != nil {
		parts = append(parts, fmt.Sprintf("requireJsonKeys(%s)=[%s]", hook.RequireJSONKeys.Artifact, strings.Join(hook.RequireJSONKeys.Keys, ",")))
	}
	if hook.ToolName != "" {
		parts = append(parts, "tool="+hook.ToolName)
	}
	if hook.MatchErrorRegex != "" {
		parts = append(parts, "matchError=/"+hook.MatchErrorRegex+"/")
	}
	if hook.BlockReason != "" {
		parts = append(parts, "block="+render.SingleLine(hook.BlockReason))
	}
	if hook.AppendHint != "" {
		parts = append(parts, "hint="+render.SingleLine(hook.AppendHint))
	}
	return strings.Join(parts, "  ")
}

func formatRunDecisionColumn(decision *string, composeDecision *string) string {
	if decision != nil && strings.TrimSpace(*decision) != "" {
		return strings.ToUpper(strings.TrimSpace(*decision))
	}
	if composeDecision != nil && strings.TrimSpace(*composeDecision) != "" {
		return strings.ToUpper(strings.TrimSpace(*composeDecision))
	}
	return "-"
}

func formatVersionTransition(base *int, final *int) string {
	if base == nil {
		return "-"
	}
	if final == nil {
		return fmt.Sprintf("v%d->-", *base)
	}
	return fmt.Sprintf("v%d->v%d", *base, *final)
}

func formatLibraryTransition(before int, after *int) string {
	if after == nil {
		return fmt.Sprintf("v%d->x", before)
	}
	return fmt.Sprintf("v%d->v%d", before, *after)
}

func formatVersionPtr(v *int) string {
	if v == nil {
		return "-"
	}
	return fmt.Sprintf("v%d", *v)
}

func formatOptionalTimestamp(ts *string) string {
	if ts == nil {
		return "-"
	}
	return render.FormatTimestamp(*ts)
}

func derefString(p *string, fallback string) string {
	if p == nil || strings.TrimSpace(*p) == "" {
		return fallback
	}
	return *p
}

func derefInt(p *int, fallback string) string {
	if p == nil {
		return fallback
	}
	return strconv.Itoa(*p)
}
