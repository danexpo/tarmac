package proxy

import (
	"bytes"
	"encoding/json"
)

// usageMetrics holds only numeric token counts extracted from an upstream response.
// Prompt and reply text are never retained.
type usageMetrics struct {
	PromptTokens     int
	ReusedTokens     int
	CompletionTokens int
	PromptMS         float64
	PredictedMS      float64
	StreamError      bool
}

// sseUsageSniffer inspects SSE lines incrementally as chunks stream through,
// retaining at most a single incomplete line buffer (capped at 64 KiB).
type sseUsageSniffer struct {
	buf     []byte
	metrics usageMetrics
}

const maxSniffLineBytes = 64 * 1024

func (s *sseUsageSniffer) Feed(chunk []byte) {
	for len(chunk) > 0 {
		nl := bytes.IndexByte(chunk, '\n')
		if nl < 0 {
			if len(s.buf)+len(chunk) <= maxSniffLineBytes {
				s.buf = append(s.buf, chunk...)
			} else {
				s.buf = s.buf[:0] // oversized line (e.g. giant text delta), skip
			}
			return
		}
		var line []byte
		if len(s.buf) > 0 {
			if len(s.buf)+nl <= maxSniffLineBytes {
				s.buf = append(s.buf, chunk[:nl]...)
				line = s.buf
			}
			s.buf = s.buf[:0]
		} else {
			line = chunk[:nl]
		}
		chunk = chunk[nl+1:]
		s.parseLine(line)
	}
}

func (s *sseUsageSniffer) parseLine(line []byte) {
	line = bytes.TrimSpace(line)
	if !bytes.HasPrefix(line, []byte("data:")) {
		return
	}
	payload := bytes.TrimSpace(line[5:])
	if len(payload) == 0 || bytes.Equal(payload, []byte("[DONE]")) {
		return
	}
	// Fast path: ignore chunks that don't mention usage, timings, token counts, or errors.
	if !bytes.Contains(payload, []byte("usage")) &&
		!bytes.Contains(payload, []byte("input_tokens")) &&
		!bytes.Contains(payload, []byte("timings")) &&
		!bytes.Contains(payload, []byte(`"error"`)) {
		return
	}
	s.extractFromJSON(payload)
}

func (s *sseUsageSniffer) extractFromJSON(data []byte) {
	var raw struct {
		Type    string          `json:"type"`
		Error   json.RawMessage `json:"error"`
		Usage   *jsonUsage      `json:"usage"`
		Timings *struct {
			PromptN     int     `json:"prompt_n"`
			CacheN      int     `json:"cache_n"`
			PredictedN  int     `json:"predicted_n"`
			PromptMS    float64 `json:"prompt_ms"`
			PredictedMS float64 `json:"predicted_ms"`
		} `json:"timings"`
		Message *struct {
			Usage *jsonUsage `json:"usage"`
		} `json:"message"`
		Response *struct {
			Usage *jsonUsage `json:"usage"`
		} `json:"response"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return
	}
	if len(raw.Error) > 0 && !bytes.Equal(bytes.TrimSpace(raw.Error), []byte("null")) {
		s.metrics.StreamError = true
	}
	if raw.Type == "error" {
		s.metrics.StreamError = true
	}
	if raw.Usage != nil {
		s.merge(raw.Usage)
	}
	if raw.Timings != nil {
		if s.metrics.PromptTokens == 0 && (raw.Timings.PromptN > 0 || raw.Timings.CacheN > 0) {
			s.metrics.PromptTokens = raw.Timings.PromptN + raw.Timings.CacheN
		}
		if s.metrics.ReusedTokens == 0 && raw.Timings.CacheN > 0 {
			s.metrics.ReusedTokens = raw.Timings.CacheN
		}
		if s.metrics.CompletionTokens == 0 && raw.Timings.PredictedN > 0 {
			s.metrics.CompletionTokens = raw.Timings.PredictedN
		}
		if raw.Timings.PromptMS > 0 {
			s.metrics.PromptMS = raw.Timings.PromptMS
		}
		if raw.Timings.PredictedMS > 0 {
			s.metrics.PredictedMS = raw.Timings.PredictedMS
		}
	}
	if raw.Message != nil && raw.Message.Usage != nil {
		s.merge(raw.Message.Usage)
	}
	if raw.Response != nil && raw.Response.Usage != nil {
		s.merge(raw.Response.Usage)
	}
}

type jsonUsage struct {
	// OpenAI Chat / Responses
	PromptTokens        int `json:"prompt_tokens"`
	CompletionTokens    int `json:"completion_tokens"`
	PromptTokensDetails *struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	// Anthropic Messages / OpenAI Responses
	InputTokens          int `json:"input_tokens"`
	OutputTokens         int `json:"output_tokens"`
	CacheReadInputTokens int `json:"cache_read_input_tokens"`
}

func (s *sseUsageSniffer) merge(u *jsonUsage) {
	if u.PromptTokens > 0 {
		s.metrics.PromptTokens = u.PromptTokens
	} else if u.InputTokens > 0 {
		s.metrics.PromptTokens = u.InputTokens
	}
	if u.CompletionTokens > 0 {
		s.metrics.CompletionTokens = u.CompletionTokens
	} else if u.OutputTokens > 0 {
		s.metrics.CompletionTokens = u.OutputTokens
	}
	if u.PromptTokensDetails != nil && u.PromptTokensDetails.CachedTokens > 0 {
		s.metrics.ReusedTokens = u.PromptTokensDetails.CachedTokens
	} else if u.CacheReadInputTokens > 0 {
		s.metrics.ReusedTokens = u.CacheReadInputTokens
	}
}

func parseNonStreamUsage(data []byte) usageMetrics {
	var sniffer sseUsageSniffer
	sniffer.extractFromJSON(data)
	return sniffer.metrics
}
