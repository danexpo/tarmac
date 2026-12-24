package proxy

import "testing"

func TestSSEUsageSnifferDetectsStreamError(t *testing.T) {
	var sniffer sseUsageSniffer
	sniffer.Feed([]byte("data: {\"error\":{\"type\":\"server_error\",\"message\":\"the engine stopped unexpectedly (exit code 3)\"}}\n\n"))
	if !sniffer.metrics.StreamError {
		t.Fatalf("expected StreamError=true for OpenAI-style SSE error chunk")
	}

	var sniffer2 sseUsageSniffer
	sniffer2.Feed([]byte("event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"boom\"}}\n\n"))
	if !sniffer2.metrics.StreamError {
		t.Fatalf("expected StreamError=true for Anthropic-style SSE error chunk")
	}

	var normal sseUsageSniffer
	normal.Feed([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\n"))
	if normal.metrics.StreamError {
		t.Fatalf("expected StreamError=false for normal SSE chunk")
	}
	if normal.metrics.PromptTokens != 10 || normal.metrics.CompletionTokens != 2 {
		t.Fatalf("unexpected usage: %+v", normal.metrics)
	}
}
