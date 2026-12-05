// Package gate implements Tarmac's fast correctness, capability, and cross-recipe
// parity verification gate plus an append-only JSONL results ledger.
//
// It sits between `tarmac bench` (throughput & prior calibration) and multi-hour
// evaluation suites, catching silent engine/quant corruption, broken chat templates,
// tool-call regressions, greedy sampler defaults, collapsed effort levels, broken
// prefix caching, long-context recall failures, and cross-recipe drift.
package gate

import (
	"context"
	"time"
)

// Status is the outcome of a single check or an overall gate run.
type Status string

const (
	StatusPass Status = "PASS"
	StatusWarn Status = "WARN"
	StatusFail Status = "FAIL"
	StatusSkip Status = "SKIP"
)

// Well-known check names accepted by --checks.
const (
	CheckCoherence = "coherence"
	CheckSampler   = "sampler"
	CheckTools     = "tools"
	CheckThinking  = "thinking"
	CheckCache     = "cache"
	CheckNeedle    = "needle"
	CheckParity    = "parity"
)

// AllChecks is the canonical execution order of gate checks.
var AllChecks = []string{
	CheckCoherence,
	CheckSampler,
	CheckTools,
	CheckThinking,
	CheckCache,
	CheckNeedle,
	CheckParity,
}

// Target identifies one pinned (or unpinned) placement on the coordinator.
type Target struct {
	Model  string `json:"model"`
	Node   string `json:"node,omitempty"`
	Recipe string `json:"recipe,omitempty"`
}

// Pin returns the X-Tarmac-Pin header value ("recipe@node", "recipe", "@node", or "").
func (t Target) Pin() string {
	switch {
	case t.Recipe != "" && t.Node != "":
		return t.Recipe + "@" + t.Node
	case t.Recipe != "":
		return t.Recipe
	case t.Node != "":
		return "@" + t.Node
	default:
		return ""
	}
}

// Label returns a human-readable placement label.
func (t Target) Label() string {
	if p := t.Pin(); p != "" {
		return p
	}
	return t.Model
}

// Options configures a gate run.
type Options struct {
	Target Target
	// Ref is an optional reference placement for cross-recipe parity (e.g. Q8 V100 vs Q4/IQ3).
	Ref *Target
	// Checks lists the check names to run; empty runs AllChecks (parity runs only when Ref != nil).
	Checks []string
	// ContextTokens is the model/recipe context ceiling used to size the near-ceiling needle check.
	// Zero auto-sizes from coordinator status or defaults to 16384.
	ContextTokens int
	// NeedleCeilingPct is the target fraction of ContextTokens for the long needle check (default 0.75).
	NeedleCeilingPct float64
	// MaxNeedleTokens caps the auto-sized long needle check so default runs stay fast (default 32768;
	// ignored when ContextTokens is explicitly set > MaxNeedleTokens via --context).
	MaxNeedleTokens int
	// EffortLevels lists reasoning_effort values to compare (default ["low", "high"]).
	EffortLevels []string
	// SkipAnthropic disables /v1/messages checks (runs OpenAI /v1/chat/completions only).
	SkipAnthropic bool
	// AllowGreedy turns a deterministic/greedy default sampler result from FAIL into WARN.
	AllowGreedy bool
	// Timeout bounds each individual upstream HTTP request (default 5m).
	Timeout time.Duration
	// Note is an optional user label persisted to the ledger (e.g. "chinook-a0885e0").
	Note string
	// OnProgress, if non-nil, is called before/after each check completes for live CLI output.
	OnProgress func(check string, res *CheckResult)
}

// CheckResult is the structured outcome of one gate check.
type CheckResult struct {
	Name      string         `json:"name"`
	Status    Status         `json:"status"`
	DurationS float64        `json:"duration_s"`
	Summary   string         `json:"summary"`
	Metrics   map[string]any `json:"metrics,omitempty"`
	Errors    []string       `json:"errors,omitempty"`
	Warnings  []string       `json:"warnings,omitempty"`
}

// Report is the complete result of a `tarmac gate` run and the unit stored per line in the JSONL ledger.
type Report struct {
	RunID         string        `json:"run_id"`
	Timestamp     time.Time     `json:"timestamp"`
	Model         string        `json:"model"`
	Recipe        string        `json:"recipe,omitempty"`
	Node          string        `json:"node,omitempty"`
	RefRecipe     string        `json:"ref_recipe,omitempty"`
	RefNode       string        `json:"ref_node,omitempty"`
	Note          string        `json:"note,omitempty"`
	Verdict       Status        `json:"verdict"`
	DurationS     float64       `json:"duration_s"`
	ContextTokens int           `json:"context_tokens,omitempty"`
	Checks        []CheckResult `json:"checks"`
}

// KeyMetrics extracts a compact summary map from Checks for tabular display and diffing.
type KeyMetrics struct {
	TTFTMS         *float64 `json:"ttft_ms,omitempty"`
	DecodeTPS      *float64 `json:"decode_tps,omitempty"`
	CacheHitPct    *float64 `json:"cache_hit_pct,omitempty"`
	NeedleRecall   *float64 `json:"needle_recall,omitempty"`
	ParityKLD      *float64 `json:"parity_kld,omitempty"`
	ParityExactPct *float64 `json:"parity_exact_pct,omitempty"`
}

// CheckFunc is the uniform signature implemented by every gate check.
type CheckFunc func(ctx context.Context, client *Client, opts Options) CheckResult

// OpenAI / Anthropic wire response abstractions returned by Client.

// ToolCall represents one structured function/tool call returned by either protocol.
type ToolCall struct {
	ID        string `json:"id,omitempty"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"` // raw JSON object text
}

// TokenLogprob holds top-k logprobs for one generated token (OpenAI logprobs format).
type TokenLogprob struct {
	Token   string             `json:"token"`
	Logprob float64            `json:"logprob"`
	Top     map[string]float64 `json:"top,omitempty"`
}

// ChatResponse is the normalized result of a single OpenAI or Anthropic call.
type ChatResponse struct {
	Protocol         string         `json:"protocol"` // "openai" | "anthropic"
	StatusCode       int            `json:"status_code"`
	Node             string         `json:"node,omitempty"`
	Recipe           string         `json:"recipe,omitempty"`
	Model            string         `json:"model,omitempty"`
	FallbackFrom     string         `json:"fallback_from,omitempty"`
	RequestID        string         `json:"request_id,omitempty"`
	FinishReason     string         `json:"finish_reason,omitempty"`
	Content          string         `json:"content"`
	Reasoning        string         `json:"reasoning,omitempty"`
	ToolCalls        []ToolCall     `json:"tool_calls,omitempty"`
	Logprobs         []TokenLogprob `json:"logprobs,omitempty"`
	PromptTokens     int            `json:"prompt_tokens"`
	CachedTokens     int            `json:"cached_tokens"`
	CompletionTokens int            `json:"completion_tokens"`
	ReasoningTokens  int            `json:"reasoning_tokens"`
	DurationS        float64        `json:"duration_s"`
	TTFTMS           float64        `json:"ttft_ms"`
	PrefillTPS       float64        `json:"prefill_tps"`
	DecodeTPS        float64        `json:"decode_tps"`
	RawBody          string         `json:"-"`
}
