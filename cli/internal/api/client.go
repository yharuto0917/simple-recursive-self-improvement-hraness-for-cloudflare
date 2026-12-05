package api

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

const (
	// DefaultTimeout is the default HTTP client timeout for API requests.
	DefaultTimeout = 30 * time.Second

	maxResponseBodyBytes = 16 * 1024 * 1024 // 16 MiB safety cap
	maxErrorPreviewBytes = 512
)

// ListRunsOptions configures query parameters for GET /domains/:domain/runs.
type ListRunsOptions struct {
	// Limit bounds the returned runs (1..100). Zero omits the parameter (server default: 20).
	Limit int
}

// GetRunOptions configures query parameters for GET /domains/:domain/runs/:runId.
type GetRunOptions struct {
	IncludeSteps bool
}

// GetHarnessOptions configures query parameters for GET /domains/:domain/harness.
type GetHarnessOptions struct {
	// Limit bounds the returned versions (1..100). Zero omits the parameter (server default: 20).
	Limit          int
	IncludeHarness bool
}

// ListLibraryOptions configures query parameters for GET /domains/:domain/library.
type ListLibraryOptions struct {
	// Limit bounds the returned entries (1..200). Zero omits the parameter (server default: 50).
	Limit int
}

// ListToolCandidatesOptions configures query parameters for GET /domains/:domain/tools/candidates.
type ListToolCandidatesOptions struct {
	// MinSuccesses bounds minimum success invocations (1..100). Zero omits the parameter (server default: 3).
	MinSuccesses int
	// MaxFailureRate bounds maximum failure rate (0.0..1.0). Nil omits the parameter (server default: 0.2).
	MaxFailureRate *float64
}

type clientOptions struct {
	httpClient *http.Client
	hasTimeout bool
	timeout    time.Duration
}

// ClientOption configures a Client constructed with NewClient.
type ClientOption func(*clientOptions)

// WithHTTPClient injects a custom *http.Client.
func WithHTTPClient(hc *http.Client) ClientOption {
	return func(o *clientOptions) {
		o.httpClient = hc
	}
}

// WithTimeout configures the per-request timeout on the underlying *http.Client.
func WithTimeout(d time.Duration) ClientOption {
	return func(o *clientOptions) {
		o.hasTimeout = true
		o.timeout = d
	}
}

// Client calls the Harness2 Workers HTTP API endpoints.
type Client struct {
	baseURL    string
	httpClient *http.Client
}

// NewClient validates baseURL, strips trailing slashes, and returns a configured HTTP client.
func NewClient(baseURL string, opts ...ClientOption) (*Client, error) {
	normalizedURL, err := ValidateAPIURL(baseURL)
	if err != nil {
		return nil, err
	}

	var cfg clientOptions
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}

	if cfg.hasTimeout && cfg.timeout <= 0 {
		return nil, fmt.Errorf("client timeout must be positive (got %s)", cfg.timeout)
	}

	var hc *http.Client
	if cfg.httpClient != nil {
		copied := *cfg.httpClient
		if cfg.hasTimeout {
			copied.Timeout = cfg.timeout
		}
		hc = &copied
	} else {
		timeout := DefaultTimeout
		if cfg.hasTimeout {
			timeout = cfg.timeout
		}
		hc = &http.Client{Timeout: timeout}
	}

	return &Client{
		baseURL:    normalizedURL,
		httpClient: hc,
	}, nil
}

// BaseURL returns the normalized base URL (without trailing slash).
func (c *Client) BaseURL() string {
	return c.baseURL
}

type apiResponse interface {
	EnqueueTaskResponse |
		RunListResponse |
		RunDetailResponse |
		HarnessResponse |
		LibraryResponse |
		DomainConfigResponse |
		ToolCandidatesResponse |
		MarkToolGraduatedResponse
}

func doJSON[Res apiResponse](
	c *Client,
	ctx context.Context,
	method string,
	path string,
	query url.Values,
	reqBody []byte,
) (Res, error) {
	var zero Res
	if ctx == nil {
		return zero, errors.New("request context must not be nil")
	}

	fullURL := c.baseURL + path
	if len(query) > 0 {
		fullURL += "?" + query.Encode()
	}

	var bodyReader io.Reader
	if reqBody != nil {
		bodyReader = bytes.NewReader(reqBody)
	}

	req, err := http.NewRequestWithContext(ctx, method, fullURL, bodyReader)
	if err != nil {
		return zero, fmt.Errorf("build %s %s request: %w", method, path, err)
	}
	req.Header.Set("Accept", "application/json")
	if reqBody != nil {
		req.Header.Set("Content-Type", "application/json; charset=utf-8")
	}

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return zero, fmt.Errorf("%s %s: %w", method, path, err)
	}
	defer resp.Body.Close()

	limited := io.LimitReader(resp.Body, maxResponseBodyBytes+1)
	respBytes, err := io.ReadAll(limited)
	if err != nil {
		return zero, fmt.Errorf("read %s %s response: %w", method, path, err)
	}
	if len(respBytes) > maxResponseBodyBytes {
		return zero, fmt.Errorf("%s %s response exceeds maximum allowed size of %d bytes", method, path, maxResponseBodyBytes)
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return zero, parseAPIError(resp.StatusCode, respBytes)
	}

	var out Res
	if err := json.Unmarshal(respBytes, &out); err != nil {
		return zero, fmt.Errorf("decode %s %s response: %w", method, path, err)
	}
	return out, nil
}

func truncateUTF8Bytes(s string, maxBytes int) string {
	valid := strings.ToValidUTF8(s, "\ufffd")
	if maxBytes <= 0 {
		return ""
	}
	if len(valid) <= maxBytes {
		return valid
	}
	cut := maxBytes
	for cut > 0 && !utf8.RuneStart(valid[cut]) {
		cut--
	}
	return valid[:cut] + "..."
}

func parseAPIError(statusCode int, body []byte) *APIError {
	var parsed APIErrorResponse
	if err := json.Unmarshal(body, &parsed); err == nil && (parsed.Error.Code != "" || parsed.Error.Message != "") {
		return &APIError{
			StatusCode: statusCode,
			Code:       parsed.Error.Code,
			Message:    parsed.Error.Message,
		}
	}

	preview := strings.TrimSpace(truncateUTF8Bytes(strings.TrimSpace(string(body)), maxErrorPreviewBytes))
	if preview == "" {
		preview = http.StatusText(statusCode)
		if preview == "" {
			preview = "HTTP error"
		}
	}
	return &APIError{
		StatusCode: statusCode,
		Message:    preview,
	}
}

// EnqueueTask calls POST /domains/:domain/tasks.
func (c *Client) EnqueueTask(ctx context.Context, domain string, req EnqueueTaskRequest) (EnqueueTaskResponse, error) {
	if err := ValidateDomain(domain); err != nil {
		return EnqueueTaskResponse{}, err
	}
	if err := ValidateEnqueueTaskRequest(req); err != nil {
		return EnqueueTaskResponse{}, err
	}
	body, err := json.Marshal(req)
	if err != nil {
		return EnqueueTaskResponse{}, fmt.Errorf("encode enqueue task request: %w", err)
	}
	path := fmt.Sprintf("/domains/%s/tasks", url.PathEscape(domain))
	return doJSON[EnqueueTaskResponse](c, ctx, http.MethodPost, path, nil, body)
}

// ListRuns calls GET /domains/:domain/runs.
func (c *Client) ListRuns(ctx context.Context, domain string, opts ListRunsOptions) (RunListResponse, error) {
	if err := ValidateDomain(domain); err != nil {
		return RunListResponse{}, err
	}
	var query url.Values
	if opts.Limit != 0 {
		if err := ValidateLimit(opts.Limit, MinRunsLimit, MaxRunsLimit, "limit"); err != nil {
			return RunListResponse{}, err
		}
		query = url.Values{"limit": {strconv.Itoa(opts.Limit)}}
	}
	path := fmt.Sprintf("/domains/%s/runs", url.PathEscape(domain))
	return doJSON[RunListResponse](c, ctx, http.MethodGet, path, query, nil)
}

// GetRun calls GET /domains/:domain/runs/:runId.
func (c *Client) GetRun(ctx context.Context, domain string, runID string, opts GetRunOptions) (RunDetailResponse, error) {
	if err := ValidateDomain(domain); err != nil {
		return RunDetailResponse{}, err
	}
	if err := ValidateRunID(runID); err != nil {
		return RunDetailResponse{}, err
	}
	var query url.Values
	if opts.IncludeSteps {
		query = url.Values{"includeSteps": {"true"}}
	}
	path := fmt.Sprintf("/domains/%s/runs/%s", url.PathEscape(domain), url.PathEscape(runID))
	return doJSON[RunDetailResponse](c, ctx, http.MethodGet, path, query, nil)
}

// GetHarness calls GET /domains/:domain/harness.
func (c *Client) GetHarness(ctx context.Context, domain string, opts GetHarnessOptions) (HarnessResponse, error) {
	if err := ValidateDomain(domain); err != nil {
		return HarnessResponse{}, err
	}
	query := url.Values{}
	if opts.Limit != 0 {
		if err := ValidateLimit(opts.Limit, MinHarnessLimit, MaxHarnessLimit, "limit"); err != nil {
			return HarnessResponse{}, err
		}
		query.Set("limit", strconv.Itoa(opts.Limit))
	}
	if opts.IncludeHarness {
		query.Set("includeHarness", "true")
	}
	path := fmt.Sprintf("/domains/%s/harness", url.PathEscape(domain))
	return doJSON[HarnessResponse](c, ctx, http.MethodGet, path, query, nil)
}

// ListLibrary calls GET /domains/:domain/library.
func (c *Client) ListLibrary(ctx context.Context, domain string, opts ListLibraryOptions) (LibraryResponse, error) {
	if err := ValidateDomain(domain); err != nil {
		return LibraryResponse{}, err
	}
	var query url.Values
	if opts.Limit != 0 {
		if err := ValidateLimit(opts.Limit, MinLibraryLimit, MaxLibraryLimit, "limit"); err != nil {
			return LibraryResponse{}, err
		}
		query = url.Values{"limit": {strconv.Itoa(opts.Limit)}}
	}
	path := fmt.Sprintf("/domains/%s/library", url.PathEscape(domain))
	return doJSON[LibraryResponse](c, ctx, http.MethodGet, path, query, nil)
}

// GetConfig calls GET /domains/:domain/config.
func (c *Client) GetConfig(ctx context.Context, domain string) (DomainConfigResponse, error) {
	if err := ValidateDomain(domain); err != nil {
		return DomainConfigResponse{}, err
	}
	path := fmt.Sprintf("/domains/%s/config", url.PathEscape(domain))
	return doJSON[DomainConfigResponse](c, ctx, http.MethodGet, path, nil, nil)
}

// PatchConfig calls PATCH /domains/:domain/config.
func (c *Client) PatchConfig(ctx context.Context, domain string, req ConfigPatchRequest) (DomainConfigResponse, error) {
	if err := ValidateDomain(domain); err != nil {
		return DomainConfigResponse{}, err
	}
	if err := ValidateConfigPatchRequest(req); err != nil {
		return DomainConfigResponse{}, err
	}
	body, err := json.Marshal(req)
	if err != nil {
		return DomainConfigResponse{}, fmt.Errorf("encode config patch request: %w", err)
	}
	path := fmt.Sprintf("/domains/%s/config", url.PathEscape(domain))
	return doJSON[DomainConfigResponse](c, ctx, http.MethodPatch, path, nil, body)
}

// ListToolCandidates calls GET /domains/:domain/tools/candidates.
func (c *Client) ListToolCandidates(ctx context.Context, domain string, opts ListToolCandidatesOptions) (ToolCandidatesResponse, error) {
	if err := ValidateDomain(domain); err != nil {
		return ToolCandidatesResponse{}, err
	}
	query := url.Values{}
	if opts.MinSuccesses != 0 {
		if err := ValidateMinSuccesses(opts.MinSuccesses); err != nil {
			return ToolCandidatesResponse{}, err
		}
		query.Set("minSuccesses", strconv.Itoa(opts.MinSuccesses))
	}
	if opts.MaxFailureRate != nil {
		if err := ValidateMaxFailureRate(*opts.MaxFailureRate); err != nil {
			return ToolCandidatesResponse{}, err
		}
		query.Set("maxFailureRate", strconv.FormatFloat(*opts.MaxFailureRate, 'f', -1, 64))
	}
	path := fmt.Sprintf("/domains/%s/tools/candidates", url.PathEscape(domain))
	return doJSON[ToolCandidatesResponse](c, ctx, http.MethodGet, path, query, nil)
}

// MarkToolGraduated calls POST /domains/:domain/tools/:toolName/mark-graduated.
func (c *Client) MarkToolGraduated(ctx context.Context, domain string, toolName string, req MarkToolGraduatedRequest) (MarkToolGraduatedResponse, error) {
	if err := ValidateDomain(domain); err != nil {
		return MarkToolGraduatedResponse{}, err
	}
	if err := ValidateToolName(toolName); err != nil {
		return MarkToolGraduatedResponse{}, err
	}
	if err := ValidateMarkToolGraduatedRequest(req); err != nil {
		return MarkToolGraduatedResponse{}, err
	}
	body, err := json.Marshal(req)
	if err != nil {
		return MarkToolGraduatedResponse{}, fmt.Errorf("encode mark-graduated request: %w", err)
	}
	path := fmt.Sprintf("/domains/%s/tools/%s/mark-graduated", url.PathEscape(domain), url.PathEscape(toolName))
	return doJSON[MarkToolGraduatedResponse](c, ctx, http.MethodPost, path, nil, body)
}
