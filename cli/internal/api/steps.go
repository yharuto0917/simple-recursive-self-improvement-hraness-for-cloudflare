package api

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
)

// Persisted run_steps stepName constants matching src/agent/types.ts RUN_STEP_NAMES.
const (
	StepBaseRollout  = "base-rollout"
	StepProposeINV   = "propose-inv"
	StepProposeDOM   = "propose-dom"
	StepProbeINV     = "probe-inv"
	StepProbeDOM     = "probe-dom"
	StepCompose      = "compose"
	StepFinalRollout = "final-rollout"
	StepReflect      = "reflect"
)

// Workflow progress currentStep phase constants matching src/agent/types.ts RUN_PHASE_STEPS.
const (
	PhaseBaseRollout  = "base-rollout"
	PhasePropose      = "propose"
	PhaseProbe        = "probe"
	PhaseCompose      = "compose"
	PhaseFinalRollout = "final-rollout"
	PhaseReflect      = "reflect"
)

// ProposeStepPayload matches src/improver/types.ts ProposeResult saved by propose-inv / propose-dom.
type ProposeStepPayload struct {
	Role             string                   `json:"role"` // INV | DOM
	Hypothesis       string                   `json:"hypothesis"`
	Harness          HarnessTree              `json:"harness"`
	Diff             HarnessDiff              `json:"diff"`
	Attempts         int                      `json:"attempts"`
	FallbackUsed     bool                     `json:"fallbackUsed"`
	ValidationIssues []HarnessValidationIssue `json:"validationIssues"`
	TokenUsage       TokenUsageSummary        `json:"tokenUsage"`
}

// ComposeStepPayload matches src/improver/types.ts ComposeResult saved by compose.
type ComposeStepPayload struct {
	Decision         string                   `json:"decision"` // KEEP_BASE | ADOPT_INV | ADOPT_DOM | SYNTHESIZE
	Reasoning        string                   `json:"reasoning"`
	CandidateHarness HarnessTree              `json:"candidateHarness"`
	Diff             HarnessDiff              `json:"diff"`
	SkippedLLM       bool                     `json:"skippedLlm"`
	Attempts         int                      `json:"attempts"`
	FallbackUsed     bool                     `json:"fallbackUsed"`
	ValidationIssues []HarnessValidationIssue `json:"validationIssues"`
	TokenUsage       TokenUsageSummary        `json:"tokenUsage"`
}

// ReflectStepPayload matches src/improver/types.ts ReflectEvaluation saved by reflect.
type ReflectStepPayload struct {
	Reflection             *ReflectOutput     `json:"reflection"`
	Decision               string             `json:"decision"` // adopt | keep_base | rollback
	Adopted                bool               `json:"adopted"`
	EffectiveLibraryAction string             `json:"effectiveLibraryAction"` // COMMIT | NO_ENTRY
	EffectiveLibraryEntry  *LibraryEntryInput `json:"effectiveLibraryEntry"`
	GuardReasons           []string           `json:"guardReasons"`
	Attempts               int                `json:"attempts"`
	FallbackUsed           bool               `json:"fallbackUsed"`
	TokenUsage             TokenUsageSummary  `json:"tokenUsage"`
}

func validateRawStepJSON(raw json.RawMessage) ([]byte, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil, errors.New("step payload is empty or null")
	}
	return trimmed, nil
}

// DecodeRollout decodes a base-rollout, probe-inv, probe-dom, or final-rollout payload.
func DecodeRollout(raw json.RawMessage) (RolloutResult, error) {
	trimmed, err := validateRawStepJSON(raw)
	if err != nil {
		return RolloutResult{}, fmt.Errorf("decode rollout step payload: %w", err)
	}
	var out RolloutResult
	if err := json.Unmarshal(trimmed, &out); err != nil {
		return RolloutResult{}, fmt.Errorf("decode rollout step payload: %w", err)
	}
	return out, nil
}

// DecodePropose decodes a propose-inv or propose-dom payload.
func DecodePropose(raw json.RawMessage) (ProposeStepPayload, error) {
	trimmed, err := validateRawStepJSON(raw)
	if err != nil {
		return ProposeStepPayload{}, fmt.Errorf("decode propose step payload: %w", err)
	}
	var out ProposeStepPayload
	if err := json.Unmarshal(trimmed, &out); err != nil {
		return ProposeStepPayload{}, fmt.Errorf("decode propose step payload: %w", err)
	}
	return out, nil
}

// DecodeCompose decodes a compose step payload.
func DecodeCompose(raw json.RawMessage) (ComposeStepPayload, error) {
	trimmed, err := validateRawStepJSON(raw)
	if err != nil {
		return ComposeStepPayload{}, fmt.Errorf("decode compose step payload: %w", err)
	}
	var out ComposeStepPayload
	if err := json.Unmarshal(trimmed, &out); err != nil {
		return ComposeStepPayload{}, fmt.Errorf("decode compose step payload: %w", err)
	}
	return out, nil
}

// DecodeReflect decodes a reflect step payload (ReflectEvaluation).
func DecodeReflect(raw json.RawMessage) (ReflectStepPayload, error) {
	trimmed, err := validateRawStepJSON(raw)
	if err != nil {
		return ReflectStepPayload{}, fmt.Errorf("decode reflect step payload: %w", err)
	}
	var out ReflectStepPayload
	if err := json.Unmarshal(trimmed, &out); err != nil {
		return ReflectStepPayload{}, fmt.Errorf("decode reflect step payload: %w", err)
	}
	return out, nil
}

// FindStep locates a step record by stepName in a RunDetailResponse.Steps slice.
func FindStep(steps []RunStepRecord, stepName string) (RunStepRecord, bool) {
	for _, s := range steps {
		if s.StepName == stepName {
			return s, true
		}
	}
	return RunStepRecord{}, false
}
