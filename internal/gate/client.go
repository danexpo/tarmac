package gate

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/danexpo/tarmac/internal/envelope"
)

const (
	defaultRequestTimeout = 5 * time.Minute
	maxResponseBytes      = 8 << 20 // 8 MiB
)

// Client talks to a Tarmac coordinator over OpenAI (/v1/chat/completions) and
// Anthropic (/v1/messages) endpoints with strict pin verification.
type Client struct {
	BaseURL string
	Token   string
	HTTP    *http.Client
}

// NewClient constructs a gate HTTP Client.
func NewClient(baseURL, token string, timeout time.Duration) *Client {
	if timeout <= 0 {
		timeout = defaultRequestTimeout
	}
	return &Client{
		BaseURL: strings.TrimRight(baseURL, "/"),
		Token:   strings.TrimSpace(token),
		HTTP:    &http.Client{Timeout: timeout},
	}
}

// Nonce returns a short random hex string so each gate run gets novel prompts and fresh sessions.
func Nonce() string {
	var b [6]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Sprintf("%x", time.Now().UnixNano())
	}
	return hex.EncodeToString(b[:])
}

// OpenAIChat sends a non-streaming POST /v1/chat/completions request pinned to target.
// extra is merged into the JSON body (e.g., tools, temperature, seed, reasoning_effort, logprobs).
// If sessionID is empty, a fresh unique X-Tarmac-Session is generated so KV cache is not shared unintentionally.
func (c *Client) OpenAIChat(ctx context.Context, target Target, messages []map[string]any, sessionID string, extra map[string]any) (*ChatResponse, error) {
	payload := map[string]any{
		"model":    target.Model,
		"messages": messages,
		"stream":   false,
	}
	for k, v := range extra {
		payload[k] = v
	}
	raw, respHdr, status, dur, err := c.postJSON(ctx, "/v1/chat/completions", target, sessionID, payload, false)
	if err != nil {
		return nil, err
	}
	out := &ChatResponse{
		Protocol:     "openai",
		StatusCode:   status,
		Node:         respHdr.Get("X-Tarmac-Node"),
		Recipe:       respHdr.Get("X-Tarmac-Recipe"),
		Model:        respHdr.Get("X-Tarmac-Model"),
		FallbackFrom: respHdr.Get("X-Tarmac-Fallback-From"),
		RequestID:    respHdr.Get("X-Tarmac-Request-Id"),
		DurationS:    dur.Seconds(),
		TTFTMS:       float64(dur.Milliseconds()),
		RawBody:      string(raw),
	}
	if err := verifyPin(target, out); err != nil {
		return out, err
	}
	if status >= 300 {
		return out, fmt.Errorf("HTTP %d: %s", status, trimSnippet(string(raw), 240))
	}
	if err := parseOpenAIResponse(raw, out); err != nil {
		return out, err
	}
	return out, nil
}

// AnthropicMessage sends a non-streaming POST /v1/messages request pinned to target.
func (c *Client) AnthropicMessage(ctx context.Context, target Target, system string, messages []map[string]any, sessionID string, extra map[string]any) (*ChatResponse, error) {
	payload := map[string]any{
		"model":      target.Model,
		"messages":   messages,
		"max_tokens": 1024,
		"stream":     false,
	}
	if system != "" {
		payload["system"] = system
	}
	for k, v := range extra {
		payload[k] = v
	}
	raw, respHdr, status, dur, err := c.postJSON(ctx, "/v1/messages", target, sessionID, payload, true)
	if err != nil {
		return nil, err
	}
	out := &ChatResponse{
		Protocol:     "anthropic",
		StatusCode:   status,
		Node:         respHdr.Get("X-Tarmac-Node"),
		Recipe:       respHdr.Get("X-Tarmac-Recipe"),
		Model:        respHdr.Get("X-Tarmac-Model"),
		FallbackFrom: respHdr.Get("X-Tarmac-Fallback-From"),
		RequestID:    respHdr.Get("X-Tarmac-Request-Id"),
		DurationS:    dur.Seconds(),
		TTFTMS:       float64(dur.Milliseconds()),
		RawBody:      string(raw),
	}
	if err := verifyPin(target, out); err != nil {
		return out, err
	}
	if status >= 300 {
		return out, fmt.Errorf("HTTP %d: %s", status, trimSnippet(string(raw), 240))
	}
	if err := parseAnthropicResponse(raw, out); err != nil {
		return out, err
	}
	return out, nil
}

func (c *Client) postJSON(ctx context.Context, path string, target Target, sessionID string, payload map[string]any, anthropic bool) ([]byte, http.Header, int, time.Duration, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, nil, 0, 0, fmt.Errorf("marshal request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+path, bytes.NewReader(body))
	if err != nil {
		return nil, nil, 0, 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	if c.Token != "" {
		if anthropic {
			req.Header.Set("x-api-key", c.Token)
		} else {
			req.Header.Set("Authorization", "Bearer "+c.Token)
		}
	}
	if anthropic {
		req.Header.Set("anthropic-version", "2023-06-01")
	}
	if pin := target.Pin(); pin != "" {
		req.Header.Set(envelope.HeaderPin, pin)
	}
	req.Header.Set(envelope.HeaderPriority, "interactive")
	if sessionID == "" {
		sessionID = "tarmac-gate-" + Nonce()
	}
	req.Header.Set(envelope.HeaderSession, sessionID)

	hc := c.HTTP
	if hc == nil {
		hc = &http.Client{Timeout: defaultRequestTimeout}
	}
	start := time.Now()
	resp, err := hc.Do(req)
	if err != nil {
		return nil, nil, 0, time.Since(start), err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	dur := time.Since(start)
	if err != nil {
		return nil, resp.Header, resp.StatusCode, dur, fmt.Errorf("read response: %w", err)
	}
	return raw, resp.Header, resp.StatusCode, dur, nil
}

func verifyPin(target Target, out *ChatResponse) error {
	if target.Pin() == "" {
		return nil
	}
	if out.FallbackFrom != "" {
		return fmt.Errorf("pinned target %s fell back from %s to %s/%s", target.Pin(), out.FallbackFrom, out.Node, out.Recipe)
	}
	if target.Node != "" && out.Node != "" && out.Node != target.Node {
		return fmt.Errorf("pinned node %q routed to %q", target.Node, out.Node)
	}
	if target.Recipe != "" && out.Recipe != "" && out.Recipe != target.Recipe {
		return fmt.Errorf("pinned recipe %q routed to %q", target.Recipe, out.Recipe)
	}
	return nil
}

func parseOpenAIResponse(raw []byte, out *ChatResponse) error {
	var wire struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
				Reasoning        string `json:"reasoning"`
				ToolCalls        []struct {
					ID       string `json:"id"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
			Logprobs *struct {
				Content []struct {
					Token       string  `json:"token"`
					Logprob     float64 `json:"logprob"`
					TopLogprobs []struct {
						Token   string  `json:"token"`
						Logprob float64 `json:"logprob"`
					} `json:"top_logprobs"`
				} `json:"content"`
			} `json:"logprobs"`
		} `json:"choices"`
		Usage *struct {
			PromptTokens        int `json:"prompt_tokens"`
			CompletionTokens    int `json:"completion_tokens"`
			PromptTokensDetails *struct {
				CachedTokens int `json:"cached_tokens"`
			} `json:"prompt_tokens_details"`
			CompletionTokensDetails *struct {
				ReasoningTokens int `json:"reasoning_tokens"`
			} `json:"completion_tokens_details"`
		} `json:"usage"`
		Timings *struct {
			PromptN            int     `json:"prompt_n"`
			CacheN             int     `json:"cache_n"`
			PredictedN         int     `json:"predicted_n"`
			PromptMS           float64 `json:"prompt_ms"`
			PredictedMS        float64 `json:"predicted_ms"`
			PromptPerSecond    float64 `json:"prompt_per_second"`
			PredictedPerSecond float64 `json:"predicted_per_second"`
		} `json:"timings"`
	}
	if err := json.Unmarshal(raw, &wire); err != nil {
		return fmt.Errorf("decode openai response: %w", err)
	}
	if len(wire.Choices) == 0 {
		return fmt.Errorf("openai response has no choices")
	}
	ch := wire.Choices[0]
	out.FinishReason = ch.FinishReason
	out.Content = ch.Message.Content
	out.Reasoning = ch.Message.ReasoningContent
	if out.Reasoning == "" {
		out.Reasoning = ch.Message.Reasoning
	}
	for _, tc := range ch.Message.ToolCalls {
		out.ToolCalls = append(out.ToolCalls, ToolCall{
			ID:        tc.ID,
			Name:      tc.Function.Name,
			Arguments: tc.Function.Arguments,
		})
	}
	if ch.Logprobs != nil {
		for _, lp := range ch.Logprobs.Content {
			top := make(map[string]float64, len(lp.TopLogprobs))
			for _, t := range lp.TopLogprobs {
				top[t.Token] = t.Logprob
			}
			out.Logprobs = append(out.Logprobs, TokenLogprob{
				Token:   lp.Token,
				Logprob: lp.Logprob,
				Top:     top,
			})
		}
	}
	if wire.Usage != nil {
		out.PromptTokens = wire.Usage.PromptTokens
		out.CompletionTokens = wire.Usage.CompletionTokens
		if wire.Usage.PromptTokensDetails != nil {
			out.CachedTokens = wire.Usage.PromptTokensDetails.CachedTokens
		}
		if wire.Usage.CompletionTokensDetails != nil {
			out.ReasoningTokens = wire.Usage.CompletionTokensDetails.ReasoningTokens
		}
	}
	if wire.Timings != nil {
		if out.CachedTokens == 0 && wire.Timings.CacheN > 0 {
			out.CachedTokens = wire.Timings.CacheN
		}
		if out.PromptTokens == 0 && (wire.Timings.PromptN > 0 || wire.Timings.CacheN > 0) {
			out.PromptTokens = wire.Timings.PromptN + wire.Timings.CacheN
		}
		if out.CompletionTokens == 0 && wire.Timings.PredictedN > 0 {
			out.CompletionTokens = wire.Timings.PredictedN
		}
		if wire.Timings.PromptMS > 0 {
			out.TTFTMS = wire.Timings.PromptMS
		}
		if wire.Timings.PromptPerSecond > 0 {
			out.PrefillTPS = wire.Timings.PromptPerSecond
		} else if wire.Timings.PromptN > 0 && wire.Timings.PromptMS > 0 {
			out.PrefillTPS = float64(wire.Timings.PromptN) / (wire.Timings.PromptMS / 1000.0)
		}
		if wire.Timings.PredictedPerSecond > 0 {
			out.DecodeTPS = wire.Timings.PredictedPerSecond
		} else if wire.Timings.PredictedN > 0 && wire.Timings.PredictedMS > 0 {
			out.DecodeTPS = float64(wire.Timings.PredictedN) / (wire.Timings.PredictedMS / 1000.0)
		}
	}
	if out.DecodeTPS == 0 && out.CompletionTokens > 0 && out.DurationS > 0 {
		out.DecodeTPS = float64(out.CompletionTokens) / out.DurationS
	}
	return nil
}

func parseAnthropicResponse(raw []byte, out *ChatResponse) error {
	var wire struct {
		StopReason string `json:"stop_reason"`
		Content    []struct {
			Type     string          `json:"type"`
			Text     string          `json:"text"`
			Thinking string          `json:"thinking"`
			ID       string          `json:"id"`
			Name     string          `json:"name"`
			Input    json.RawMessage `json:"input"`
		} `json:"content"`
		Usage *struct {
			InputTokens          int `json:"input_tokens"`
			OutputTokens         int `json:"output_tokens"`
			CacheReadInputTokens int `json:"cache_read_input_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(raw, &wire); err != nil {
		return fmt.Errorf("decode anthropic response: %w", err)
	}
	out.FinishReason = wire.StopReason
	var texts, thoughts []string
	for _, blk := range wire.Content {
		switch blk.Type {
		case "text":
			texts = append(texts, blk.Text)
		case "thinking":
			thoughts = append(thoughts, blk.Thinking)
		case "tool_use":
			args := strings.TrimSpace(string(blk.Input))
			if args == "" {
				args = "{}"
			}
			out.ToolCalls = append(out.ToolCalls, ToolCall{
				ID:        blk.ID,
				Name:      blk.Name,
				Arguments: args,
			})
		}
	}
	out.Content = strings.Join(texts, "")
	out.Reasoning = strings.Join(thoughts, "\n")
	if wire.Usage != nil {
		out.PromptTokens = wire.Usage.InputTokens + wire.Usage.CacheReadInputTokens
		out.CachedTokens = wire.Usage.CacheReadInputTokens
		out.CompletionTokens = wire.Usage.OutputTokens
	}
	if out.DecodeTPS == 0 && out.CompletionTokens > 0 && out.DurationS > 0 {
		out.DecodeTPS = float64(out.CompletionTokens) / out.DurationS
	}
	return nil
}

func trimSnippet(s string, maxLen int) string {
	s = strings.ReplaceAll(strings.ReplaceAll(s, "\r", " "), "\n", " ")
	if len(s) <= maxLen {
		return s
	}
	return s[:maxLen] + "..."
}
