package api

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/url"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Validation and query bounds matching Workers src/http/validators.ts,
// src/harness/types.ts, and src/agent/types.ts.
const (
	MaxTaskIDChars     = 128
	MaxPromptChars     = 32_000
	MaxFilesCount      = 50
	MaxSingleFileBytes = 128 * 1024
	MaxTotalFilesBytes = 384 * 1024

	MaxTaskBodyBytes   = 512 * 1024
	MaxConfigBodyBytes = 16 * 1024

	MinToolTurns = 1
	MaxToolTurns = 30

	MaxFilenameChars         = 128
	MaxSystemChars           = 8_000
	MaxSkillsTotalChars      = 24_000
	MaxCustomTools           = 8
	MaxCustomToolDescChars   = 300
	MaxCustomToolSchemaChars = 1_000
	MaxCustomToolCodeChars   = 8_000
	MaxCustomToolsTotalChars = 32_000

	DefaultRunsLimit      = 20
	MinRunsLimit          = 1
	MaxRunsLimit          = 100
	DefaultHarnessLimit   = 20
	MinHarnessLimit       = 1
	MaxHarnessLimit       = 100
	DefaultLibraryLimit   = 50
	MinLibraryLimit       = 1
	MaxLibraryLimit       = 200
	DefaultMinSuccesses   = 3
	MinSuccessesLimit     = 1
	MaxSuccessesLimit     = 100
	DefaultMaxFailureRate = 0.2
	MaxPRURLChars         = 2_000
)

var (
	domainRegex          = regexp.MustCompile(`\A[a-z0-9][a-z0-9_-]{0,63}\z`)
	runIDRegex           = regexp.MustCompile(`\Arun_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\z`)
	modelNameRegex       = regexp.MustCompile(`\A[a-z0-9][a-z0-9._-]{0,127}\z`)
	virtualFilenameRegex = regexp.MustCompile(`\A[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*\z`)
	toolNameRegex        = regexp.MustCompile(`\A[a-z0-9][a-z0-9_-]{0,47}\z`)
	codeHashRegex        = regexp.MustCompile(`\A[0-9a-f]{64}\z`)

	reservedCustomToolNames = map[string]struct{}{
		"list_inputs":        {},
		"read_input":         {},
		"load_skill":         {},
		"write_artifact":     {},
		"submit_deliverable": {},
		"run_custom_tool":    {},
		"index":              {},
		"registry":           {},
		"types":              {},
	}
)

func hasControlChar(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] <= 0x1f || s[i] == 0x7f {
			return true
		}
	}
	return false
}

// UTF16Len returns the string length in UTF-16 code units, matching JavaScript String.length.
func UTF16Len(s string) int {
	n := 0
	for _, r := range s {
		if r > 0xFFFF {
			n += 2
		} else {
			n++
		}
	}
	return n
}

// ValidateDomain checks that domain matches /^[a-z0-9][a-z0-9_-]{0,63}$/.
func ValidateDomain(domain string) error {
	if !domainRegex.MatchString(domain) {
		return fmt.Errorf("invalid domain %q: must match ^[a-z0-9][a-z0-9_-]{0,63}$", domain)
	}
	return nil
}

// ValidateRunID checks that runID matches /^run_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.
func ValidateRunID(runID string) error {
	if !runIDRegex.MatchString(runID) {
		return fmt.Errorf("invalid runId %q: expected format run_<uuid>", runID)
	}
	return nil
}

// ValidateAPIURL trims surrounding whitespace and trailing slashes and validates http/https scheme and host.
func ValidateAPIURL(raw string) (string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return "", errors.New("API URL must not be empty")
	}

	u, err := url.Parse(trimmed)
	if err != nil {
		return "", fmt.Errorf("invalid API URL %q: %w", raw, err)
	}

	scheme := strings.ToLower(u.Scheme)
	if scheme != "http" && scheme != "https" {
		return "", fmt.Errorf("invalid API URL %q: scheme must be http or https", raw)
	}
	if u.User != nil {
		return "", fmt.Errorf("invalid API URL %q: embedded userinfo/credentials are not allowed", raw)
	}
	if u.Host == "" || u.Hostname() == "" {
		return "", fmt.Errorf("invalid API URL %q: host is required", raw)
	}
	if strings.HasSuffix(u.Host, ":") {
		return "", fmt.Errorf("invalid API URL %q: port must not be empty", raw)
	}
	if portStr := u.Port(); portStr != "" {
		for i := 0; i < len(portStr); i++ {
			if portStr[i] < '0' || portStr[i] > '9' {
				return "", fmt.Errorf("invalid API URL %q: port %q must be numeric", raw, portStr)
			}
		}
		portNum, err := strconv.Atoi(portStr)
		if err != nil || portNum < 1 || portNum > 65535 {
			return "", fmt.Errorf("invalid API URL %q: port %q must be between 1 and 65535", raw, portStr)
		}
	}
	if u.RawQuery != "" || u.ForceQuery || u.Fragment != "" || strings.Contains(trimmed, "#") {
		return "", fmt.Errorf("invalid API URL %q: query string and fragment are not allowed", raw)
	}

	u.Scheme = scheme
	u.Path = strings.TrimRight(u.Path, "/")
	u.RawPath = ""
	return strings.TrimRight(u.String(), "/"), nil
}

// ValidateModelName checks that model matches /^[a-z0-9][a-z0-9._-]{0,127}$/ with no outer whitespace.
func ValidateModelName(model string) error {
	if model == "" {
		return errors.New("model name must not be empty")
	}
	if strings.TrimSpace(model) != model {
		return fmt.Errorf("invalid model name %q: must not contain leading or trailing whitespace", model)
	}
	if !modelNameRegex.MatchString(model) {
		return fmt.Errorf("invalid model name %q: must match ^[a-z0-9][a-z0-9._-]{0,127}$", model)
	}
	return nil
}

// ValidateMaxToolTurns checks that turns is within 1..30 inclusive.
func ValidateMaxToolTurns(turns int) error {
	if turns < MinToolTurns || turns > MaxToolTurns {
		return fmt.Errorf("maxToolTurns must be between %d and %d (got %d)", MinToolTurns, MaxToolTurns, turns)
	}
	return nil
}

// ValidateVirtualFilename validates a virtual input/artifact path matching src/harness/index.ts.
func ValidateVirtualFilename(name string) error {
	if name == "" {
		return errors.New("filename must be a non-empty string")
	}
	if UTF16Len(name) > MaxFilenameChars {
		return fmt.Errorf("filename %q exceeds maximum length of %d characters", name, MaxFilenameChars)
	}
	if hasControlChar(name) {
		return fmt.Errorf("filename %q must not contain control characters", name)
	}
	if strings.Contains(name, `\`) {
		return fmt.Errorf("filename %q must not contain backslashes", name)
	}
	if strings.HasPrefix(name, "/") {
		return fmt.Errorf("filename %q must be a relative path without a leading '/'", name)
	}
	if !virtualFilenameRegex.MatchString(name) {
		return fmt.Errorf("filename %q must contain only [A-Za-z0-9._-] segments separated by single '/'", name)
	}
	for _, seg := range strings.Split(name, "/") {
		if seg == "." || seg == ".." {
			return fmt.Errorf("filename %q must not contain '.' or '..' path segments", name)
		}
	}
	return nil
}

// ValidateTaskID validates taskId matching src/http/validators.ts.
func ValidateTaskID(taskID string) error {
	if !utf8.ValidString(taskID) {
		return errors.New("taskId must be valid UTF-8")
	}
	if hasControlChar(taskID) {
		return errors.New("taskId must not contain control characters")
	}
	trimmed := strings.TrimSpace(taskID)
	n := UTF16Len(trimmed)
	if n < 1 || n > MaxTaskIDChars {
		return fmt.Errorf("taskId must be between 1 and %d characters after trimming", MaxTaskIDChars)
	}
	return nil
}

// ValidatePrompt validates prompt matching src/http/validators.ts.
func ValidatePrompt(prompt string) error {
	if !utf8.ValidString(prompt) {
		return errors.New("prompt must be valid UTF-8")
	}
	trimmed := strings.TrimSpace(prompt)
	n := UTF16Len(trimmed)
	if n < 1 || n > MaxPromptChars {
		return fmt.Errorf("prompt must be between 1 and %d characters after trimming", MaxPromptChars)
	}
	return nil
}

// ValidateFileSize checks a single file's byte size against MaxSingleFileBytes.
func ValidateFileSize(name string, sizeBytes int) error {
	if sizeBytes < 0 {
		return fmt.Errorf("file %q has negative size %d", name, sizeBytes)
	}
	if sizeBytes > MaxSingleFileBytes {
		return fmt.Errorf("file %q exceeds maximum allowed size of %d bytes (got %d)", name, MaxSingleFileBytes, sizeBytes)
	}
	return nil
}

// ValidateFiles validates file count (<=50), virtual filenames, single file size (<=128 KiB),
// and total file bytes (<=384 KiB), matching src/http/validators.ts.
func ValidateFiles(files map[string]string) error {
	if len(files) == 0 {
		return nil
	}
	if len(files) > MaxFilesCount {
		return fmt.Errorf("files must contain at most %d entries (got %d)", MaxFilesCount, len(files))
	}

	names := make([]string, 0, len(files))
	for name := range files {
		names = append(names, name)
	}
	sort.Strings(names)

	totalBytes := 0
	for _, name := range names {
		if err := ValidateVirtualFilename(name); err != nil {
			return fmt.Errorf("invalid filename %q: %w", name, err)
		}
		content := files[name]
		if !utf8.ValidString(content) {
			return fmt.Errorf("file %q content must be valid UTF-8", name)
		}
		fileBytes := len(content)
		if err := ValidateFileSize(name, fileBytes); err != nil {
			return err
		}
		totalBytes += fileBytes
		if totalBytes > MaxTotalFilesBytes {
			return fmt.Errorf("total files size exceeds maximum allowed size of %d bytes", MaxTotalFilesBytes)
		}
	}
	return nil
}

// ValidateLimit validates an integer query parameter against inclusive [min, max] bounds.
func ValidateLimit(limit, minVal, maxVal int, name string) error {
	if limit < minVal || limit > maxVal {
		return fmt.Errorf("query parameter %q must be between %d and %d (got %d)", name, minVal, maxVal, limit)
	}
	return nil
}

// ValidateEnqueueTaskRequest performs pre-flight validation of POST /domains/:domain/tasks.
func ValidateEnqueueTaskRequest(req EnqueueTaskRequest) error {
	if err := ValidateTaskID(req.TaskID); err != nil {
		return err
	}
	if err := ValidatePrompt(req.Prompt); err != nil {
		return err
	}
	if err := ValidateFiles(req.Files); err != nil {
		return err
	}
	if req.Config != nil {
		if req.Config.SolverModel != nil {
			if err := ValidateModelName(*req.Config.SolverModel); err != nil {
				return fmt.Errorf("config.solverModel: %w", err)
			}
		}
		if req.Config.ImproverModel != nil {
			if err := ValidateModelName(*req.Config.ImproverModel); err != nil {
				return fmt.Errorf("config.improverModel: %w", err)
			}
		}
		if req.Config.MaxToolTurns != nil {
			if err := ValidateMaxToolTurns(*req.Config.MaxToolTurns); err != nil {
				return fmt.Errorf("config.maxToolTurns: %w", err)
			}
		}
	}
	marshaled, err := json.Marshal(req)
	if err != nil {
		return fmt.Errorf("encode enqueue task request: %w", err)
	}
	if len(marshaled) > MaxTaskBodyBytes {
		return fmt.Errorf("request body exceeds maximum allowed size of %d bytes (got %d)", MaxTaskBodyBytes, len(marshaled))
	}
	return nil
}

// ValidateConfigPatchRequest performs pre-flight validation of PATCH /domains/:domain/config.
func ValidateConfigPatchRequest(req ConfigPatchRequest) error {
	if !req.HasChanges() {
		return errors.New("config patch must specify at least one of: solverModel, improverModel, maxToolTurns")
	}
	marshaled, err := json.Marshal(req)
	if err != nil {
		return fmt.Errorf("encode config patch request: %w", err)
	}
	if len(marshaled) > MaxConfigBodyBytes {
		return fmt.Errorf("config patch body exceeds maximum allowed size of %d bytes (got %d)", MaxConfigBodyBytes, len(marshaled))
	}
	if req.SolverModel.Present && req.SolverModel.Value != nil {
		if err := ValidateModelName(*req.SolverModel.Value); err != nil {
			return fmt.Errorf("solverModel: %w", err)
		}
	}
	if req.ImproverModel.Present && req.ImproverModel.Value != nil {
		if err := ValidateModelName(*req.ImproverModel.Value); err != nil {
			return fmt.Errorf("improverModel: %w", err)
		}
	}
	if req.MaxToolTurns.Present && req.MaxToolTurns.Value != nil {
		if err := ValidateMaxToolTurns(*req.MaxToolTurns.Value); err != nil {
			return fmt.Errorf("maxToolTurns: %w", err)
		}
	}
	return nil
}

// ComputeCodeHash returns the 64-character lowercase SHA-256 hex digest of raw UTF-8 code,
// matching Workers src/harness/hash.ts computeSha256Hex.
func ComputeCodeHash(code string) string {
	sum := sha256.Sum256([]byte(code))
	return fmt.Sprintf("%x", sum)
}

// ValidateToolName validates a custom tool name against ^[a-z0-9][a-z0-9_-]{0,47}$ and rejects
// the 6 built-in executor tools and 3 static tool module filenames (index, registry, types).
func ValidateToolName(name string) error {
	if !toolNameRegex.MatchString(name) {
		return fmt.Errorf("invalid tool name %q: must match ^[a-z0-9][a-z0-9_-]{0,47}$", name)
	}
	if _, reserved := reservedCustomToolNames[name]; reserved {
		return fmt.Errorf("invalid tool name %q: name is reserved", name)
	}
	return nil
}

// ValidateMinSuccesses checks that minSuccesses is within 1..100 inclusive.
func ValidateMinSuccesses(minSuccesses int) error {
	return ValidateLimit(minSuccesses, MinSuccessesLimit, MaxSuccessesLimit, "minSuccesses")
}

// ValidateMaxFailureRate checks that maxFailureRate is a finite float in [0.0, 1.0].
func ValidateMaxFailureRate(rate float64) error {
	if math.IsNaN(rate) || math.IsInf(rate, 0) || rate < 0 || rate > 1 {
		return fmt.Errorf("query parameter %q must be a finite number between 0 and 1 (got %v)", "maxFailureRate", rate)
	}
	return nil
}

// ValidateCodeHash checks that hash is a 64-character lowercase SHA-256 hex digest.
func ValidateCodeHash(hash string) error {
	if !codeHashRegex.MatchString(hash) {
		return fmt.Errorf("invalid codeHash %q: must be a 64-character lowercase SHA-256 hex digest", hash)
	}
	return nil
}

// ValidatePRURL validates an optional PR URL (must be http/https with host, no userinfo or control chars).
func ValidatePRURL(raw string) error {
	if raw == "" {
		return errors.New("prUrl must not be empty")
	}
	if strings.TrimSpace(raw) != raw {
		return fmt.Errorf("invalid prUrl %q: must not contain leading or trailing whitespace", raw)
	}
	if hasControlChar(raw) {
		return fmt.Errorf("invalid prUrl %q: must not contain control characters", raw)
	}
	if UTF16Len(raw) > MaxPRURLChars {
		return fmt.Errorf("prUrl exceeds maximum length of %d characters", MaxPRURLChars)
	}
	u, err := url.Parse(raw)
	if err != nil {
		return fmt.Errorf("invalid prUrl %q: %w", raw, err)
	}
	scheme := strings.ToLower(u.Scheme)
	if scheme != "http" && scheme != "https" {
		return fmt.Errorf("invalid prUrl %q: scheme must be http or https", raw)
	}
	if u.User != nil {
		return fmt.Errorf("invalid prUrl %q: embedded userinfo/credentials are not allowed", raw)
	}
	if u.Host == "" || u.Hostname() == "" {
		return fmt.Errorf("invalid prUrl %q: host is required", raw)
	}
	return nil
}

// ValidateMarkToolGraduatedRequest performs pre-flight validation of POST /domains/:domain/tools/:toolName/mark-graduated.
func ValidateMarkToolGraduatedRequest(req MarkToolGraduatedRequest) error {
	if err := ValidateCodeHash(req.ExpectedCodeHash); err != nil {
		return fmt.Errorf("expectedCodeHash: %w", err)
	}
	if req.PRURL != "" {
		if err := ValidatePRURL(req.PRURL); err != nil {
			return fmt.Errorf("prUrl: %w", err)
		}
	}
	marshaled, err := json.Marshal(req)
	if err != nil {
		return fmt.Errorf("encode mark-graduated request: %w", err)
	}
	if len(marshaled) > MaxConfigBodyBytes {
		return fmt.Errorf("mark-graduated body exceeds maximum allowed size of %d bytes (got %d)", MaxConfigBodyBytes, len(marshaled))
	}
	return nil
}
