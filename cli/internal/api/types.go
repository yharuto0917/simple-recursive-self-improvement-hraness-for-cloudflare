package api

import (
	"bytes"
	"encoding/json"
	"fmt"
)

// Domain status, decision, hook, library, and error code constants matching Workers TypeScript enums.
const (
	RunStatusQueued    = "queued"
	RunStatusRunning   = "running"
	RunStatusCompleted = "completed"
	RunStatusFailed    = "failed"

	ComposeDecisionKeepBase   = "KEEP_BASE"
	ComposeDecisionAdoptINV   = "ADOPT_INV"
	ComposeDecisionAdoptDOM   = "ADOPT_DOM"
	ComposeDecisionSynthesize = "SYNTHESIZE"

	RunDecisionAdopt    = "adopt"
	RunDecisionKeepBase = "keep_base"
	RunDecisionRollback = "rollback"

	LibraryActionCommit  = "COMMIT"
	LibraryActionNoEntry = "NO_ENTRY"

	LibraryConfidenceHigh   = "high"
	LibraryConfidenceMedium = "medium"
	LibraryConfidenceLow    = "low"

	AttributionVerdictHelped     = "helped"
	AttributionVerdictHurt       = "hurt"
	AttributionVerdictNoEffect   = "no_effect"
	AttributionVerdictConfounded = "confounded"

	RolloutStatusSubmitted              = "submitted"
	RolloutStatusMaxTurnsExceeded       = "max_turns_exceeded"
	RolloutStatusStoppedWithoutSubmit   = "stopped_without_submit"
	RolloutStatusHookBlockLimitExceeded = "hook_block_limit_exceeded"

	HarnessChangeAdded    = "added"
	HarnessChangeModified = "modified"
	HarnessChangeRemoved  = "removed"

	HookEventBeforeFinish = "beforeFinish"
	HookEventAfterTool    = "afterTool"

	ErrCodeInvalidDomain    = "INVALID_DOMAIN"
	ErrCodeInvalidRequest   = "INVALID_REQUEST"
	ErrCodeValidationError  = "VALIDATION_ERROR"
	ErrCodePayloadTooLarge  = "PAYLOAD_TOO_LARGE"
	ErrCodeNotFound         = "NOT_FOUND"
	ErrCodeRunNotFound      = "RUN_NOT_FOUND"
	ErrCodeToolNotFound     = "TOOL_NOT_FOUND"
	ErrCodeConflict         = "CONFLICT"
	ErrCodeMethodNotAllowed = "METHOD_NOT_ALLOWED"
	ErrCodeInternalError    = "INTERNAL_ERROR"
)

// OptionalField represents a 3-state PATCH field: omitted, explicit null, or set value.
type OptionalField[T string | int] struct {
	Present bool
	Value   *T
}

// Some constructs an OptionalField carrying a concrete value.
func Some[T string | int](v T) OptionalField[T] {
	return OptionalField[T]{Present: true, Value: &v}
}

// Null constructs an OptionalField serialized as JSON null to reset a domain override.
func Null[T string | int]() OptionalField[T] {
	return OptionalField[T]{Present: true, Value: nil}
}

// Unset constructs an omitted OptionalField.
func Unset[T string | int]() OptionalField[T] {
	return OptionalField[T]{Present: false, Value: nil}
}

// ConfigPatchRequest is the payload for PATCH /domains/:domain/config.
type ConfigPatchRequest struct {
	SolverModel   OptionalField[string]
	ImproverModel OptionalField[string]
	MaxToolTurns  OptionalField[int]
}

// HasChanges reports whether at least one field is marked Present.
func (r ConfigPatchRequest) HasChanges() bool {
	return r.SolverModel.Present || r.ImproverModel.Present || r.MaxToolTurns.Present
}

// MarshalJSON serializes only Present fields, encoding nil Value as explicit JSON null.
func (r ConfigPatchRequest) MarshalJSON() ([]byte, error) {
	var buf bytes.Buffer
	buf.WriteByte('{')
	first := true

	writeKey := func(key string) {
		if !first {
			buf.WriteByte(',')
		}
		first = false
		buf.WriteByte('"')
		buf.WriteString(key)
		buf.WriteString(`":`)
	}

	if r.SolverModel.Present {
		writeKey("solverModel")
		if r.SolverModel.Value == nil {
			buf.WriteString("null")
		} else {
			b, err := json.Marshal(*r.SolverModel.Value)
			if err != nil {
				return nil, fmt.Errorf("marshal solverModel: %w", err)
			}
			buf.Write(b)
		}
	}

	if r.ImproverModel.Present {
		writeKey("improverModel")
		if r.ImproverModel.Value == nil {
			buf.WriteString("null")
		} else {
			b, err := json.Marshal(*r.ImproverModel.Value)
			if err != nil {
				return nil, fmt.Errorf("marshal improverModel: %w", err)
			}
			buf.Write(b)
		}
	}

	if r.MaxToolTurns.Present {
		writeKey("maxToolTurns")
		if r.MaxToolTurns.Value == nil {
			buf.WriteString("null")
		} else {
			b, err := json.Marshal(*r.MaxToolTurns.Value)
			if err != nil {
				return nil, fmt.Errorf("marshal maxToolTurns: %w", err)
			}
			buf.Write(b)
		}
	}

	buf.WriteByte('}')
	return buf.Bytes(), nil
}

// APIErrorBody matches Workers { "code": ..., "message": ... } inside APIErrorResponse.
type APIErrorBody struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

// APIErrorResponse matches Workers { "error": { "code", "message" } }.
type APIErrorResponse struct {
	Error APIErrorBody `json:"error"`
}

// APIError represents a non-2xx HTTP response returned by the Workers API.
type APIError struct {
	StatusCode int
	Code       string
	Message    string
}

func (e *APIError) Error() string {
	if e.Code != "" {
		return fmt.Sprintf("API error %d (%s): %s", e.StatusCode, e.Code, e.Message)
	}
	return fmt.Sprintf("API error %d: %s", e.StatusCode, e.Message)
}

// TokenUsageSummary matches src/llm/types.ts TokenUsageSummary.
type TokenUsageSummary struct {
	PromptTokens         int     `json:"promptTokens"`
	CachedContentTokens  int     `json:"cachedContentTokens"`
	UncachedPromptTokens int     `json:"uncachedPromptTokens"`
	OutputTokens         int     `json:"outputTokens"`
	ThoughtTokens        int     `json:"thoughtTokens"`
	TotalTokens          int     `json:"totalTokens"`
	CacheHitRate         float64 `json:"cacheHitRate"` // 0.0..1.0
	LLMCalls             int     `json:"llmCalls"`
	CacheHitCalls        int     `json:"cacheHitCalls"`
}

// HasUsage reports whether LLM calls or tokens were recorded.
func (s *TokenUsageSummary) HasUsage() bool {
	return s != nil && (s.LLMCalls > 0 || s.TotalTokens > 0)
}

// RunTokenUsage matches src/llm/types.ts RunTokenUsage (flattened totals + solver/improver breakdown).
type RunTokenUsage struct {
	TokenUsageSummary
	Solver   *TokenUsageSummary `json:"solver,omitempty"`
	Improver *TokenUsageSummary `json:"improver,omitempty"`
}

// HasUsage reports whether LLM calls or tokens were recorded across total, solver, or improver usage.
func (u *RunTokenUsage) HasUsage() bool {
	return u != nil && (u.LLMCalls > 0 || u.TotalTokens > 0 || u.Solver.HasUsage() || u.Improver.HasUsage())
}

// RunConfig matches src/harness/types.ts RunConfig.
type RunConfig struct {
	SolverModel   string `json:"solverModel"`
	ImproverModel string `json:"improverModel"`
	MaxToolTurns  int    `json:"maxToolTurns"`
}

// RunConfigOverrides matches src/harness/types.ts RunConfigOverrides.
type RunConfigOverrides struct {
	SolverModel   *string `json:"solverModel"`
	ImproverModel *string `json:"improverModel"`
	MaxToolTurns  *int    `json:"maxToolTurns"`
}

// DomainConfigResponse matches GET and PATCH /domains/:domain/config.
type DomainConfigResponse struct {
	Domain    string             `json:"domain"`
	Overrides RunConfigOverrides `json:"overrides"`
	Defaults  RunConfig          `json:"defaults"`
	Effective RunConfig          `json:"effective"`
	UpdatedAt *string            `json:"updatedAt"`
}

// TaskConfigOverride holds optional per-task config overrides (nulls not permitted).
type TaskConfigOverride struct {
	SolverModel   *string `json:"solverModel,omitempty"`
	ImproverModel *string `json:"improverModel,omitempty"`
	MaxToolTurns  *int    `json:"maxToolTurns,omitempty"`
}

// EnqueueTaskRequest is the body for POST /domains/:domain/tasks.
type EnqueueTaskRequest struct {
	TaskID string              `json:"taskId"`
	Prompt string              `json:"prompt"`
	Files  map[string]string   `json:"files,omitempty"`
	Config *TaskConfigOverride `json:"config,omitempty"`
}

// EnqueueTaskResponse is the 202 response for POST /domains/:domain/tasks.
type EnqueueTaskResponse struct {
	RunID           string    `json:"runId"`
	Domain          string    `json:"domain"`
	TaskID          string    `json:"taskId"`
	Status          string    `json:"status"`
	QueuePosition   int       `json:"queuePosition"`
	EffectiveConfig RunConfig `json:"effectiveConfig"`
	CreatedAt       string    `json:"createdAt"`
}

// RunTimestamps matches src/agent/types.ts RunTimestamps.
type RunTimestamps struct {
	CreatedAt   string  `json:"createdAt"`
	StartedAt   *string `json:"startedAt"`
	CompletedAt *string `json:"completedAt"`
}

// RunSummary matches src/agent/types.ts RunSummary.
type RunSummary struct {
	RunID               string         `json:"runId"`
	TaskID              string         `json:"taskId"`
	Status              string         `json:"status"` // queued | running | completed | failed
	CurrentStep         *string        `json:"currentStep"`
	BaseHarnessVersion  *int           `json:"baseHarnessVersion"`
	FinalHarnessVersion *int           `json:"finalHarnessVersion"`
	ComposeDecision     *string        `json:"composeDecision"`
	Decision            *string        `json:"decision"` // adopt | keep_base | rollback
	Adopted             bool           `json:"adopted"`
	LibraryAction       *string        `json:"libraryAction"`
	EffectiveConfig     RunConfig      `json:"effectiveConfig"`
	TokenUsage          *RunTokenUsage `json:"tokenUsage,omitempty"`
	Error               *string        `json:"error"`
	Timestamps          RunTimestamps  `json:"timestamps"`
}

// RunListResponse matches GET /domains/:domain/runs.
type RunListResponse struct {
	Domain string       `json:"domain"`
	Count  int          `json:"count"`
	Runs   []RunSummary `json:"runs"`
}

// RunStepRecord matches src/agent/types.ts RunStepRecord.
type RunStepRecord struct {
	StepName  string          `json:"stepName"`
	Payload   json.RawMessage `json:"payload"`
	CreatedAt string          `json:"createdAt"`
}

// RunDetailResponse matches GET /domains/:domain/runs/:runId.
type RunDetailResponse struct {
	RunSummary
	Domain      string          `json:"domain"`
	Deliverable *RolloutResult  `json:"deliverable"`
	Reflection  *ReflectOutput  `json:"reflection"`
	Steps       []RunStepRecord `json:"steps,omitempty"`
}

// RolloutMetrics matches src/executor/types.ts RolloutMetrics.
type RolloutMetrics struct {
	Turns           int               `json:"turns"`
	ToolCalls       int               `json:"toolCalls"`
	ToolErrors      int               `json:"toolErrors"`
	HookBlocks      int               `json:"hookBlocks"`
	LoadedSkills    []string          `json:"loadedSkills"`
	CompactionCount int               `json:"compactionCount"`
	TokenUsage      TokenUsageSummary `json:"tokenUsage"`
}

// RolloutArtifactMetadata matches src/executor/types.ts RolloutArtifactMetadata.
type RolloutArtifactMetadata struct {
	Chars  int    `json:"chars"`
	SHA256 string `json:"sha256"`
}

// CustomToolInvocation matches src/executor/types.ts CustomToolInvocationRecord.
type CustomToolInvocation struct {
	ToolName   string  `json:"toolName"`
	CodeHash   string  `json:"codeHash"`
	ArgsJSON   string  `json:"argsJson"`
	OK         bool    `json:"ok"`
	OutputJSON *string `json:"outputJson,omitempty"`
	Error      *string `json:"error,omitempty"`
	DurationMs int     `json:"durationMs"`
}

// RolloutResult matches src/executor/types.ts RolloutResult.
type RolloutResult struct {
	Status                string                             `json:"status"`
	Submitted             bool                               `json:"submitted"`
	FinalSummary          *string                            `json:"finalSummary"`
	Artifacts             map[string]string                  `json:"artifacts"`
	ArtifactMetadata      map[string]RolloutArtifactMetadata `json:"artifactMetadata,omitempty"`
	Trajectory            string                             `json:"trajectory"`
	Metrics               RolloutMetrics                     `json:"metrics"`
	CustomToolInvocations []CustomToolInvocation             `json:"customToolInvocations,omitempty"`
}

// HarnessSkill matches src/harness/types.ts HarnessSkill.
type HarnessSkill struct {
	Description string `json:"description"`
	Body        string `json:"body"`
}

// RequireJSONKeysRule matches src/harness/types.ts RequireJsonKeysRule.
type RequireJSONKeysRule struct {
	Artifact string   `json:"artifact"`
	Keys     []string `json:"keys"`
}

// HarnessHook matches src/harness/types.ts DeclarativeHook (BeforeFinishHook | AfterToolHook).
type HarnessHook struct {
	ID                   string               `json:"id"`
	Event                string               `json:"event"` // beforeFinish | afterTool
	RequireToolCalled    []string             `json:"requireToolCalled,omitempty"`
	RequireArtifactNames []string             `json:"requireArtifactNames,omitempty"`
	RequireJSONKeys      *RequireJSONKeysRule `json:"requireJsonKeys,omitempty"`
	BlockReason          string               `json:"blockReason,omitempty"`
	ToolName             string               `json:"toolName,omitempty"`
	MatchErrorRegex      string               `json:"matchErrorRegex,omitempty"`
	AppendHint           string               `json:"appendHint,omitempty"`
}

// HarnessCustomTool matches src/harness/types.ts HarnessCustomTool.
type HarnessCustomTool struct {
	Description string `json:"description"`
	ArgsSchema  string `json:"argsSchema"`
	Code        string `json:"code"`
	Graduated   bool   `json:"graduated,omitempty"`
}

// HarnessTree matches src/harness/types.ts HarnessTree.
type HarnessTree struct {
	System      string                       `json:"system"`
	Skills      map[string]HarnessSkill      `json:"skills"`
	Hooks       []HarnessHook                `json:"hooks"`
	CustomTools map[string]HarnessCustomTool `json:"customTools,omitempty"`
}

// HarnessEdit matches src/harness/types.ts HarnessChange.
type HarnessEdit struct {
	ChangeID string `json:"changeId"`
	Kind     string `json:"kind"` // added | modified | removed
	Summary  string `json:"summary"`
	Detail   string `json:"detail"`
}

// HarnessDiff matches src/harness/types.ts HarnessDiff.
type HarnessDiff struct {
	HasChanges bool          `json:"hasChanges"`
	Changes    []HarnessEdit `json:"changes"`
	EditsMd    string        `json:"editsMd"`
}

// HarnessValidationIssue matches src/harness/types.ts HarnessValidationIssue.
type HarnessValidationIssue struct {
	Code    string `json:"code"`
	Path    string `json:"path"`
	Message string `json:"message"`
}

// CurrentHarnessInfo matches src/agent/types.ts CurrentHarnessInfo.
type CurrentHarnessInfo struct {
	Version       int           `json:"version"`
	ParentVersion *int          `json:"parentVersion"`
	SourceRunID   *string       `json:"sourceRunId"`
	Harness       HarnessTree   `json:"harness"`
	EditsMd       string        `json:"editsMd"`
	Edits         []HarnessEdit `json:"edits"`
	CreatedAt     string        `json:"createdAt"`
}

// HarnessVersionSummary matches src/agent/types.ts HarnessVersionSummary.
type HarnessVersionSummary struct {
	Version       int           `json:"version"`
	ParentVersion *int          `json:"parentVersion"`
	SourceRunID   *string       `json:"sourceRunId"`
	IsActive      bool          `json:"isActive"`
	EditsMd       string        `json:"editsMd"`
	Edits         []HarnessEdit `json:"edits"`
	CreatedAt     string        `json:"createdAt"`
	Harness       *HarnessTree  `json:"harness,omitempty"`
}

// HarnessResponse matches GET /domains/:domain/harness.
type HarnessResponse struct {
	Domain        string                  `json:"domain"`
	Current       CurrentHarnessInfo      `json:"current"`
	TotalVersions int                     `json:"totalVersions"`
	Versions      []HarnessVersionSummary `json:"versions"`
}

// LibraryEntryInput matches src/prompts.ts LibraryEntryInput.
type LibraryEntryInput struct {
	Cue        string `json:"cue"`
	Lesson     string `json:"lesson"`
	Evidence   string `json:"evidence"`
	Confidence string `json:"confidence"` // high | medium | low
}

// LibraryEntry matches src/prompts.ts LibraryEntry.
type LibraryEntry struct {
	EntryID              string `json:"entryId"`
	SourceRunID          string `json:"sourceRunId"`
	HarnessVersionBefore int    `json:"harnessVersionBefore"`
	HarnessVersionAfter  *int   `json:"harnessVersionAfter"`
	Cue                  string `json:"cue"`
	Lesson               string `json:"lesson"`
	Evidence             string `json:"evidence"`
	Confidence           string `json:"confidence"` // high | medium | low
	CreatedAt            string `json:"createdAt"`
}

// LibraryResponse matches GET /domains/:domain/library.
type LibraryResponse struct {
	Domain  string         `json:"domain"`
	Count   int            `json:"count"`
	Entries []LibraryEntry `json:"entries"`
}

// ReflectAttribution matches src/improver/types.ts AttributionItem.
type ReflectAttribution struct {
	ChangeID    string `json:"changeId"`
	Verdict     string `json:"verdict"` // helped | hurt | no_effect | confounded
	Observation string `json:"observation"`
}

// ReflectOutput matches src/improver/types.ts ReflectOutput.
type ReflectOutput struct {
	AdoptCandidate bool                 `json:"adoptCandidate"`
	AdoptReasoning string               `json:"adoptReasoning"`
	Attributions   []ReflectAttribution `json:"attributions"`
	LibraryAction  string               `json:"libraryAction"` // COMMIT | NO_ENTRY
	LibraryEntry   *LibraryEntryInput   `json:"libraryEntry,omitempty"`
}

// ToolCandidateStats matches GET /domains/:domain/tools/candidates candidate.stats.
type ToolCandidateStats struct {
	TotalCalls    int     `json:"totalCalls"`
	SuccessCalls  int     `json:"successCalls"`
	FailureCalls  int     `json:"failureCalls"`
	AvgDurationMs float64 `json:"avgDurationMs"`
	HelpedRuns    int     `json:"helpedRuns"`
}

// ToolInvocationSample matches GET /domains/:domain/tools/candidates candidate.samples[].
type ToolInvocationSample struct {
	ArgsJSON   string            `json:"argsJson"`
	OutputJSON string            `json:"outputJson"`
	RunID      string            `json:"runId"`
	CreatedAt  string            `json:"createdAt"`
	Inputs     map[string]string `json:"inputs,omitempty"`
}

// ToolCandidate matches GET /domains/:domain/tools/candidates candidates[].
type ToolCandidate struct {
	Name        string                 `json:"name"`
	Description string                 `json:"description"`
	ArgsSchema  string                 `json:"argsSchema"`
	Code        string                 `json:"code"`
	CodeHash    string                 `json:"codeHash"`
	Stats       ToolCandidateStats     `json:"stats"`
	Samples     []ToolInvocationSample `json:"samples"`
}

// ToolCandidatesResponse matches GET /domains/:domain/tools/candidates.
type ToolCandidatesResponse struct {
	Domain     string          `json:"domain"`
	Candidates []ToolCandidate `json:"candidates"`
}

// MarkToolGraduatedRequest is the body for POST /domains/:domain/tools/:toolName/mark-graduated.
type MarkToolGraduatedRequest struct {
	ExpectedCodeHash      string `json:"expectedCodeHash"`
	PRURL                 string `json:"prUrl,omitempty"`
	RemoveFromCustomTools *bool  `json:"removeFromCustomTools,omitempty"`
}

// MarkToolGraduatedResponse matches POST /domains/:domain/tools/:toolName/mark-graduated.
type MarkToolGraduatedResponse struct {
	Domain          string `json:"domain"`
	ToolName        string `json:"toolName"`
	PreviousVersion int    `json:"previousVersion"`
	NewVersion      int    `json:"newVersion"`
	GraduatedAt     string `json:"graduatedAt"`
}
