package envelope

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

var (
	secret = []byte("test-cluster-secret")
	now    = time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC)
)

func mustJSON(t *testing.T, v any) []byte {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func extract(t *testing.T, p types.ProtocolKind, h http.Header, body any) *types.Request {
	t.Helper()
	req, err := Extract(p, h, mustJSON(t, body), "claude-code", secret, now, nil)
	if err != nil {
		t.Fatalf("Extract: %v", err)
	}
	return req
}

func bigBase64(n int) string {
	return base64.StdEncoding.EncodeToString([]byte(strings.Repeat("\x89PNG", n/4)))
}

func TestOpenAIChatBasics(t *testing.T) {
	img := "data:image/png;base64," + bigBase64(2<<20)
	body := map[string]any{
		"model":                 "qwen4",
		"max_completion_tokens": 512,
		"tools":                 []any{map[string]any{"type": "function", "function": map[string]any{"name": "read_file", "parameters": map[string]any{"type": "object"}}}},
		"messages": []any{
			map[string]any{"role": "system", "content": "You are helpful."},
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "text", "text": "What is in this picture?"},
				map[string]any{"type": "image_url", "image_url": map[string]any{"url": img}},
			}},
		},
	}
	req := extract(t, types.ProtocolOpenAIChat, nil, body)
	if req.RequestedModel != "qwen4" || req.MaxTokens != 512 || !req.HasTools || !req.HasImage {
		t.Fatalf("req = %+v", req)
	}
	if req.Protocol != types.ProtocolOpenAIChat || req.APIKeyName != "claude-code" || !req.Arrival.Equal(now) || !strings.HasPrefix(req.ID, "req_") {
		t.Errorf("metadata = %+v", req)
	}
	// 2 MiB of base64 must not inflate the estimate: one image = 1024 tokens plus a little text.
	if req.EstPromptTokens < MediaTokens || req.EstPromptTokens > MediaTokens+200 {
		t.Errorf("EstPromptTokens = %d", req.EstPromptTokens)
	}
	if len(req.PrefixHashes) != 2+2 {
		t.Errorf("prefix hashes = %d", len(req.PrefixHashes))
	}
	if req.Priority != types.PriorityUnset || req.MaxWait != 0 || req.PinNode != "" || req.PinRecipe != "" {
		t.Errorf("header fields set without headers: %+v", req)
	}
}

func TestMaxTokensVariants(t *testing.T) {
	msgs := []any{map[string]any{"role": "user", "content": "hi"}}
	if r := extract(t, types.ProtocolAnthropicMessages, nil, map[string]any{"model": "m", "max_tokens": 1000, "messages": msgs}); r.MaxTokens != 1000 {
		t.Errorf("max_tokens = %d", r.MaxTokens)
	}
	if r := extract(t, types.ProtocolOpenAIResponses, nil, map[string]any{"model": "m", "max_output_tokens": 77, "input": "hi"}); r.MaxTokens != 77 {
		t.Errorf("max_output_tokens = %d", r.MaxTokens)
	}
	if r := extract(t, types.ProtocolOpenAIChat, nil, map[string]any{"model": "m", "messages": msgs, "tools": []any{}}); r.MaxTokens != 0 || r.HasTools {
		t.Errorf("no max / empty tools = %+v", r)
	}
}

func TestAnthropicNestedToolResultImage(t *testing.T) {
	body := map[string]any{
		"model":      "deepseek",
		"max_tokens": 4096,
		"system":     "sys",
		"messages": []any{
			map[string]any{"role": "user", "content": "take a screenshot"},
			map[string]any{"role": "assistant", "content": []any{
				map[string]any{"type": "tool_use", "id": "tu1", "name": "screenshot", "input": map[string]any{}},
			}},
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "tool_result", "tool_use_id": "tu1", "content": []any{
					map[string]any{"type": "text", "text": "done"},
					map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": bigBase64(1 << 20)}},
				}},
			}},
		},
	}
	req := extract(t, types.ProtocolAnthropicMessages, nil, body)
	if !req.HasImage {
		t.Fatal("image nested in tool_result not detected")
	}
	if req.EstPromptTokens > MediaTokens+200 {
		t.Errorf("EstPromptTokens = %d", req.EstPromptTokens)
	}
	if req.HasTools {
		t.Error("HasTools without tools field")
	}
}

func TestDocumentsAndSchemas(t *testing.T) {
	// Base64 PDF: fixed allowance, not an image.
	pdf := map[string]any{"model": "m", "messages": []any{map[string]any{"role": "user", "content": []any{
		map[string]any{"type": "document", "source": map[string]any{"type": "base64", "media_type": "application/pdf", "data": bigBase64(1 << 20)}},
	}}}}
	r := extract(t, types.ProtocolAnthropicMessages, nil, pdf)
	if r.HasImage || r.EstPromptTokens < MediaTokens || r.EstPromptTokens > MediaTokens+100 {
		t.Errorf("pdf: image=%v est=%d", r.HasImage, r.EstPromptTokens)
	}

	// Plain-text document: counted as text, no fixed allowance.
	text := strings.Repeat("abcd ", 2000)
	txt := map[string]any{"model": "m", "messages": []any{map[string]any{"role": "user", "content": []any{
		map[string]any{"type": "document", "source": map[string]any{"type": "text", "media_type": "text/plain", "data": text}},
	}}}}
	r = extract(t, types.ProtocolAnthropicMessages, nil, txt)
	if r.HasImage || r.EstPromptTokens < len(text)/4 || r.EstPromptTokens >= MediaTokens*3 {
		t.Errorf("text doc: image=%v est=%d", r.HasImage, r.EstPromptTokens)
	}

	// A tool schema or tool_use input shaped like a media part is just JSON.
	tools := map[string]any{"model": "m",
		"tools": []any{map[string]any{"name": "draw", "input_schema": map[string]any{"type": "object", "properties": map[string]any{
			"img": map[string]any{"type": "image", "image_url": "x"}}}}},
		"messages": []any{
			map[string]any{"role": "user", "content": "draw"},
			map[string]any{"role": "assistant", "content": []any{map[string]any{"type": "tool_use", "id": "1", "name": "draw",
				"input": map[string]any{"type": "image", "source": "x"}}}},
		}}
	if r = extract(t, types.ProtocolAnthropicMessages, nil, tools); r.HasImage || r.EstPromptTokens >= MediaTokens {
		t.Errorf("schema/tool_use input treated as media: image=%v est=%d", r.HasImage, r.EstPromptTokens)
	}
}

func TestResponsesAPI(t *testing.T) {
	_, err := Extract(types.ProtocolOpenAIResponses, nil, []byte(`{"model":"m","input":"hi","previous_response_id":"resp_123"}`), "k", secret, now, nil)
	if !errors.Is(err, ErrStatefulResponsesUnsupported) || !errors.Is(err, ErrInvalidRequest) {
		t.Fatalf("previous_response_id err = %v", err)
	}
	_, err = Extract(types.ProtocolOpenAIResponses, nil, []byte(`{"model":"m","input":"hi","conversation":"conv_1"}`), "k", secret, now, nil)
	if !errors.Is(err, ErrStatefulResponsesUnsupported) {
		t.Fatalf("conversation err = %v", err)
	}
	// Null / empty previous_response_id is stateless.
	if _, err := Extract(types.ProtocolOpenAIResponses, nil, []byte(`{"model":"m","input":"hi","previous_response_id":null}`), "k", secret, now, nil); err != nil {
		t.Fatalf("null previous_response_id: %v", err)
	}

	body := map[string]any{
		"model":        "qwen4",
		"instructions": "be brief",
		"input": []any{
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "input_text", "text": "describe"},
				map[string]any{"type": "input_image", "image_url": "data:image/jpeg;base64," + bigBase64(4096)},
			}},
			map[string]any{"type": "reasoning", "encrypted_content": strings.Repeat("Z", 50000)},
		},
		"tools": []any{map[string]any{"type": "function", "name": "f"}},
	}
	req := extract(t, types.ProtocolOpenAIResponses, nil, body)
	if !req.HasImage || !req.HasTools || len(req.PrefixHashes) != 4 {
		t.Fatalf("responses req = %+v", req)
	}
	if req.EstPromptTokens > MediaTokens+100 {
		t.Errorf("encrypted reasoning counted: est=%d", req.EstPromptTokens)
	}
}

func TestCountTokensProtocol(t *testing.T) {
	body := map[string]any{"model": "m", "system": []any{map[string]any{"type": "text", "text": "sys"}},
		"messages": []any{map[string]any{"role": "user", "content": "hello"}}}
	ct := extract(t, types.ProtocolAnthropicCountTokens, nil, body)
	msg := extract(t, types.ProtocolAnthropicMessages, nil, body)
	if ct.Protocol != types.ProtocolAnthropicCountTokens {
		t.Error("protocol not recorded")
	}
	if strings.Join(ct.PrefixHashes, ",") != strings.Join(msg.PrefixHashes, ",") || ct.SessionKey != msg.SessionKey {
		t.Error("count_tokens and messages should hash identically")
	}
}

func TestHeaders(t *testing.T) {
	body := map[string]any{"model": "m", "messages": []any{map[string]any{"role": "user", "content": "x"}}}
	h := http.Header{}
	h.Set(HeaderPriority, "Batch")
	h.Set(HeaderPin, "qwen4-pc-fnfl@node-rocm")
	h.Set(HeaderMaxWaitMs, "2500")
	req := extract(t, types.ProtocolOpenAIChat, h, body)
	if req.Priority != types.PriorityBatch || req.PinRecipe != "qwen4-pc-fnfl" || req.PinNode != "node-rocm" || req.MaxWait != 2500*time.Millisecond {
		t.Fatalf("headers = %+v", req)
	}

	h.Set(HeaderMaxWaitMs, "0")
	if req = extract(t, types.ProtocolOpenAIChat, h, body); req.MaxWait != time.Millisecond {
		t.Errorf("max wait 0 = %v", req.MaxWait)
	}
	h.Set(HeaderMaxWaitMs, "99999999999999999")
	if req = extract(t, types.ProtocolOpenAIChat, h, body); req.MaxWait != maxWaitLimit {
		t.Errorf("huge max wait = %v", req.MaxWait)
	}

	for _, bad := range []struct{ header, value string }{
		{HeaderPriority, "urgent"},
		{HeaderPin, "@"},
		{HeaderPin, "a@b@c"},
		{HeaderPin, "node:"},
		{HeaderMaxWaitMs, "-1"},
		{HeaderMaxWaitMs, "1.5"},
	} {
		h := http.Header{}
		h.Set(bad.header, bad.value)
		if _, err := Extract(types.ProtocolOpenAIChat, h, mustJSON(t, body), "k", secret, now, nil); !errors.Is(err, ErrInvalidRequest) {
			t.Errorf("%s: %q err = %v", bad.header, bad.value, err)
		}
	}
}

func TestParsePin(t *testing.T) {
	for _, tc := range []struct{ in, node, recipe string }{
		{"qwen4-pc-fnfl", "", "qwen4-pc-fnfl"},
		{"qwen4-pc-fnfl@node-rocm", "node-rocm", "qwen4-pc-fnfl"},
		{"@node-cuda", "node-cuda", ""},
		{"node:node-cuda", "node-cuda", ""},
		{"recipe:xs", "", "xs"},
		{" xs @ box ", "box", "xs"},
	} {
		node, recipe, err := ParsePin(tc.in)
		if err != nil || node != tc.node || recipe != tc.recipe {
			t.Errorf("ParsePin(%q) = %q %q %v", tc.in, node, recipe, err)
		}
	}
}

func TestInvalidBodies(t *testing.T) {
	for _, tc := range []struct {
		p    types.ProtocolKind
		body string
	}{
		{types.ProtocolOpenAIChat, `not json`},
		{types.ProtocolOpenAIChat, `[1,2]`},
		{types.ProtocolOpenAIChat, `{"model":"m","messages":[]} {"x":1}`},
		{types.ProtocolOpenAIChat, `{"model":"m"}`},
		{types.ProtocolOpenAIChat, `{"model":"m","messages":"hi"}`},
		{types.ProtocolOpenAIChat, `{"model":5,"messages":[]}`},
		{types.ProtocolOpenAIChat, `{"model":"m","messages":[],"max_tokens":-1}`},
		{types.ProtocolOpenAIChat, `{"model":"m","messages":[],"max_tokens":1.5}`},
		{types.ProtocolOpenAIChat, `{"model":"m","messages":[],"tools":{}}`},
		{types.ProtocolAnthropicMessages, `{"model":"m","system":"s"}`},
		{types.ProtocolOpenAIResponses, `{"model":"m"}`},
		{types.ProtocolOpenAIResponses, `{"model":"m","input":5}`},
	} {
		if _, err := Extract(tc.p, nil, []byte(tc.body), "k", secret, now, nil); !errors.Is(err, ErrInvalidRequest) {
			t.Errorf("%s %s: err = %v", tc.p, tc.body, err)
		}
	}
	if _, err := Extract(types.ProtocolHTTPPassthrough, nil, []byte(`{}`), "k", secret, now, nil); !errors.Is(err, ErrUnsupportedProtocol) {
		t.Errorf("passthrough err = %v", err)
	}
	if _, err := Extract(types.ProtocolOpenAIChat, nil, []byte(`{"messages":[]}`), "k", nil, now, nil); !errors.Is(err, ErrMissingClusterSecret) {
		t.Errorf("missing secret err = %v", err)
	}
}

// claudeTurn builds an Anthropic conversation the way Claude Code does: the
// latest message carries cache_control, which moves on the next turn.
func claudeTurn(turns int, withMetadata bool) map[string]any {
	msgs := []any{}
	for i := 0; i < turns; i++ {
		msgs = append(msgs,
			map[string]any{"role": "user", "content": []any{map[string]any{"type": "text", "text": fmt.Sprintf("question %d", i)}}},
			map[string]any{"role": "assistant", "content": []any{
				map[string]any{"type": "thinking", "thinking": "hmm", "signature": fmt.Sprintf("sig-%d-%d", i, turns)},
				map[string]any{"type": "text", "text": fmt.Sprintf("answer %d", i)},
			}},
		)
	}
	msgs = append(msgs, map[string]any{"role": "user", "content": []any{
		map[string]any{"type": "text", "text": "next", "cache_control": map[string]any{"type": "ephemeral"}},
	}})
	body := map[string]any{
		"model": "deepseek", "max_tokens": 32000,
		"system":   []any{map[string]any{"type": "text", "text": "You are Claude Code.", "cache_control": map[string]any{"type": "ephemeral"}}},
		"tools":    []any{map[string]any{"name": "Read", "input_schema": map[string]any{"type": "object"}}},
		"messages": msgs,
	}
	if withMetadata {
		body["metadata"] = map[string]any{"user_id": "user_abc_session_123"}
	}
	return body
}

func TestPrefixHashesAcrossTurns(t *testing.T) {
	t1 := extract(t, types.ProtocolAnthropicMessages, nil, claudeTurn(1, false))
	t2 := extract(t, types.ProtocolAnthropicMessages, nil, claudeTurn(2, false))
	if len(t1.PrefixHashes) != 2+3 || len(t2.PrefixHashes) != 2+5 {
		t.Fatalf("lengths %d %d", len(t1.PrefixHashes), len(t2.PrefixHashes))
	}
	// Tools, system, first user msg and first assistant msg are shared: moved
	// cache_control markers and per-turn thinking signatures must not matter.
	for i := 0; i < 4; i++ {
		if t1.PrefixHashes[i] != t2.PrefixHashes[i] {
			t.Errorf("boundary %d differs across turns", i)
		}
	}
	if t1.PrefixHashes[4] == t2.PrefixHashes[4] {
		t.Error("diverging messages produced equal cumulative hash")
	}
	if t1.SessionKey == "" || t1.SessionKey != t2.SessionKey {
		t.Errorf("fallback session key not stable: %q vs %q", t1.SessionKey, t2.SessionKey)
	}
	for _, h := range append(t2.PrefixHashes, t2.SessionKey) {
		if len(h) != hashHexLen {
			t.Errorf("hash length %d", len(h))
		}
	}

	// A different first question is a different fallback session.
	other := claudeTurn(1, false)
	other["messages"].([]any)[0] = map[string]any{"role": "user", "content": "other question"}
	if extract(t, types.ProtocolAnthropicMessages, nil, other).SessionKey == t1.SessionKey {
		t.Error("different conversations share a fallback session key")
	}

	// String vs single text-block content hash identically.
	a := map[string]any{"model": "m", "system": "S", "messages": []any{map[string]any{"role": "user", "content": "hi"}}}
	b := map[string]any{"model": "m", "system": []any{map[string]any{"type": "text", "text": "S"}},
		"messages": []any{map[string]any{"role": "user", "content": []any{map[string]any{"type": "text", "text": "hi"}}}}}
	ra, rb := extract(t, types.ProtocolAnthropicMessages, nil, a), extract(t, types.ProtocolAnthropicMessages, nil, b)
	if strings.Join(ra.PrefixHashes, ",") != strings.Join(rb.PrefixHashes, ",") {
		t.Error("string and block content hash differently")
	}

	// Tools and system are separate boundaries: changing only the system prompt keeps [0].
	c := map[string]any{"model": "m", "system": "T", "messages": []any{map[string]any{"role": "user", "content": "hi"}}}
	rc := extract(t, types.ProtocolAnthropicMessages, nil, c)
	if rc.PrefixHashes[0] != ra.PrefixHashes[0] || rc.PrefixHashes[1] == ra.PrefixHashes[1] {
		t.Error("system change should only affect boundaries from [1] on")
	}
}

func TestAnthropicBillingHeaderNormalization(t *testing.T) {
	// Block-array Anthropic system prompt with changing cch= fingerprint.
	makeAnthropic := func(cch string) map[string]any {
		return map[string]any{
			"model": "qwen4",
			"system": []any{
				map[string]any{"type": "text", "text": fmt.Sprintf("x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=%s;", cch)},
				map[string]any{"type": "text", "text": "You are Claude Code."},
			},
			"messages": []any{map[string]any{"role": "user", "content": "hello"}},
		}
	}
	r1 := extract(t, types.ProtocolAnthropicMessages, nil, makeAnthropic("a5145"))
	r2 := extract(t, types.ProtocolAnthropicMessages, nil, makeAnthropic("9f2b1"))
	if strings.Join(r1.PrefixHashes, ",") != strings.Join(r2.PrefixHashes, ",") {
		t.Errorf("changing cch= in Anthropic system blocks broke prefix hashes: %v vs %v", r1.PrefixHashes, r2.PrefixHashes)
	}
	if r1.SessionKey != r2.SessionKey {
		t.Errorf("changing cch= broke fallback session key: %q vs %q", r1.SessionKey, r2.SessionKey)
	}

	// Single-string Anthropic system prompt with inline billing header prefix.
	s1 := extract(t, types.ProtocolAnthropicMessages, nil, map[string]any{
		"model":    "qwen4",
		"system":   "x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=12345;You are Claude Code.",
		"messages": []any{map[string]any{"role": "user", "content": "hello"}},
	})
	s2 := extract(t, types.ProtocolAnthropicMessages, nil, map[string]any{
		"model":    "qwen4",
		"system":   "x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=abcde;You are Claude Code.",
		"messages": []any{map[string]any{"role": "user", "content": "hello"}},
	})
	if strings.Join(s1.PrefixHashes, ",") != strings.Join(s2.PrefixHashes, ",") {
		t.Errorf("changing cch= in string system prompt broke prefix hashes")
	}

	// OpenAI chat system message carrying a translated billing header.
	oa1 := extract(t, types.ProtocolOpenAIChat, nil, map[string]any{
		"model": "qwen4",
		"messages": []any{
			map[string]any{"role": "system", "content": "x-anthropic-billing-header: cc_version=2.1.101.e51; cch=11111;\nYou are Claude Code."},
			map[string]any{"role": "user", "content": "hello"},
		},
	})
	oa2 := extract(t, types.ProtocolOpenAIChat, nil, map[string]any{
		"model": "qwen4",
		"messages": []any{
			map[string]any{"role": "system", "content": "x-anthropic-billing-header: cc_version=2.1.101.e51; cch=22222;\nYou are Claude Code."},
			map[string]any{"role": "user", "content": "hello"},
		},
	})
	if strings.Join(oa1.PrefixHashes, ",") != strings.Join(oa2.PrefixHashes, ",") {
		t.Errorf("changing cch= in OpenAI system message broke prefix hashes")
	}

	// Non-billing system text mentioning cch= must NOT be normalized.
	p1 := extract(t, types.ProtocolAnthropicMessages, nil, map[string]any{
		"model":    "qwen4",
		"system":   "debug cch=11111; end",
		"messages": []any{map[string]any{"role": "user", "content": "hello"}},
	})
	p2 := extract(t, types.ProtocolAnthropicMessages, nil, map[string]any{
		"model":    "qwen4",
		"system":   "debug cch=22222; end",
		"messages": []any{map[string]any{"role": "user", "content": "hello"}},
	})
	if p1.PrefixHashes[1] == p2.PrefixHashes[1] {
		t.Error("ordinary system text containing cch= was unexpectedly normalized")
	}
}

func TestSessionKeySourcesAndNamespacing(t *testing.T) {
	body := mustJSON(t, claudeTurn(1, true))
	get := func(key string, sec []byte, h http.Header, b []byte) *types.Request {
		t.Helper()
		r, err := Extract(types.ProtocolAnthropicMessages, h, b, key, sec, now, nil)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	withMeta := get("claude-code", secret, nil, body)
	noMeta := get("claude-code", secret, nil, mustJSON(t, claudeTurn(1, false)))
	if withMeta.SessionKey == noMeta.SessionKey {
		t.Error("metadata.user_id ignored")
	}
	// metadata.user_id is stable even as the conversation changes.
	if get("claude-code", secret, nil, mustJSON(t, claudeTurn(3, true))).SessionKey != withMeta.SessionKey {
		t.Error("metadata session key not stable across turns")
	}

	h := http.Header{}
	h.Set(HeaderSession, "my-session")
	hdr := get("claude-code", secret, h, body)
	if hdr.SessionKey == withMeta.SessionKey || strings.Contains(hdr.SessionKey, "my-session") {
		t.Errorf("header session key = %q", hdr.SessionKey)
	}
	// Same header from another API key or cluster secret maps elsewhere.
	if get("swarm-workers", secret, h, body).SessionKey == hdr.SessionKey {
		t.Error("header session key not namespaced by key name")
	}
	if get("claude-code", []byte("other-secret"), h, body).SessionKey == hdr.SessionKey {
		t.Error("header session key not keyed by cluster secret")
	}
	if get("swarm-workers", secret, nil, body).PrefixHashes[0] == withMeta.PrefixHashes[0] {
		t.Error("prefix hashes not namespaced by key name")
	}

	// OpenAI prompt_cache_key.
	oa := map[string]any{"model": "m", "messages": []any{map[string]any{"role": "user", "content": "x"}}}
	plain := extract(t, types.ProtocolOpenAIChat, nil, oa)
	oa["prompt_cache_key"] = "conv-9"
	keyed := extract(t, types.ProtocolOpenAIChat, nil, oa)
	if plain.SessionKey == keyed.SessionKey {
		t.Error("prompt_cache_key ignored")
	}

	// No user message: falls back to the whole prefix (tools + system).
	sysOnly := extract(t, types.ProtocolAnthropicMessages, nil, map[string]any{"model": "m", "system": "s", "messages": []any{}})
	if sysOnly.SessionKey == "" || len(sysOnly.PrefixHashes) != 2 {
		t.Errorf("system-only = %+v", sysOnly)
	}
}

func TestNoPromptTextInRequest(t *testing.T) {
	const marker = "PRIVTEST-zebra-octopus-4471"
	body := claudeTurn(2, true)
	body["system"] = marker
	msgs := body["messages"].([]any)
	msgs[0] = map[string]any{"role": "user", "content": marker + " secret question"}
	h := http.Header{}
	h.Set(HeaderSession, marker)
	req := extract(t, types.ProtocolAnthropicMessages, h, body)
	out := string(mustJSON(t, req))
	for _, leak := range []string{marker, "secret question", "user_abc_session_123", "You are Claude Code", "answer 0"} {
		if strings.Contains(out, leak) {
			t.Errorf("request leaks %q: %s", leak, out)
		}
	}
}

func TestCalibratorBasics(t *testing.T) {
	var nilCal *RatioCalibrator
	if nilCal.Ratio("s") != DefaultBytesPerToken || nilCal.Estimate("s", 36) != 10 || nilCal.Len() != 0 {
		t.Error("nil calibrator should use defaults")
	}
	nilCal.Observe("s", 100, 10)
	nilCal.Forget("s")

	c := NewRatioCalibrator()
	if c.Ratio("s") != DefaultBytesPerToken {
		t.Error("default ratio")
	}
	c.Observe("s", 4000, 1000) // first sample sets directly: 4.0
	if got := c.Ratio("s"); got != 4.0 {
		t.Errorf("first observation = %v", got)
	}
	c.Observe("s", 3000, 1000) // EWMA: 0.3*3 + 0.7*4 = 3.7
	if got := c.Ratio("s"); math.Abs(got-3.7) > 1e-9 {
		t.Errorf("ewma = %v", got)
	}
	if got := c.Estimate("s", 3700); got != 1000 {
		t.Errorf("estimate = %d", got)
	}
	c.Observe("low", 100, 1000)
	c.Observe("high", 100000, 10)
	if c.Ratio("low") != MinBytesPerToken || c.Ratio("high") != MaxBytesPerToken {
		t.Errorf("clamp: low=%v high=%v", c.Ratio("low"), c.Ratio("high"))
	}
	c.Observe("ignored", 0, 10)
	c.Observe("ignored", 10, 0)
	c.Observe("", 10, 10)
	if c.Ratio("ignored") != DefaultBytesPerToken || c.Len() != 3 {
		t.Errorf("non-positive observations should be ignored (len=%d)", c.Len())
	}
	c.ObserveMeasured("m", Measurement{EffectiveBytes: 2000, MediaParts: 1}, 1000+MediaTokens)
	if got := c.Ratio("m"); got != 2.0 {
		t.Errorf("ObserveMeasured = %v", got)
	}
	c.Forget("m")
	if c.Ratio("m") != DefaultBytesPerToken {
		t.Error("Forget")
	}

	var zero RatioCalibrator
	zero.Observe("z", 500, 100)
	if zero.Ratio("z") != 5.0 {
		t.Error("zero-value calibrator should work")
	}
}

func TestCalibratorEviction(t *testing.T) {
	c := NewRatioCalibratorWith(0.5, 2)
	c.Observe("a", 200, 100)
	c.Observe("b", 300, 100)
	_ = c.Ratio("a") // touch a so b is the oldest
	c.Observe("c", 400, 100)
	if c.Len() != 2 || c.Ratio("b") != DefaultBytesPerToken || c.Ratio("a") != 2.0 || c.Ratio("c") != 4.0 {
		t.Errorf("eviction: len=%d a=%v b=%v c=%v", c.Len(), c.Ratio("a"), c.Ratio("b"), c.Ratio("c"))
	}
}

func TestCalibratorConcurrent(t *testing.T) {
	c := NewRatioCalibratorWith(0.3, 64)
	var wg sync.WaitGroup
	for g := 0; g < 16; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 500; i++ {
				key := fmt.Sprintf("s%d", (g*31+i)%100)
				c.Observe(key, 3000+i, 1000)
				r := c.Ratio(key)
				if r < MinBytesPerToken || r > MaxBytesPerToken {
					t.Errorf("ratio out of bounds: %v", r)
					return
				}
				_ = c.Estimate(key, 1234)
			}
		}(g)
	}
	wg.Wait()
	if c.Len() > 64 {
		t.Errorf("len = %d exceeds capacity", c.Len())
	}
}

func TestExtractUsesCalibration(t *testing.T) {
	cal := NewRatioCalibrator()
	text := strings.Repeat("x", 6000)
	body := mustJSON(t, map[string]any{"model": "m", "messages": []any{map[string]any{"role": "user", "content": text}}})
	req, m, err := ExtractWithMeasurement(types.ProtocolOpenAIChat, nil, body, "k", secret, now, cal)
	if err != nil {
		t.Fatal(err)
	}
	if m.EffectiveBytes < len(text) || m.EffectiveBytes > len(text)+64 || m.MediaParts != 0 {
		t.Fatalf("measurement = %+v", m)
	}
	before := req.EstPromptTokens
	cal.ObserveMeasured(req.SessionKey, m, m.EffectiveBytes/2) // engine says 2 bytes/token
	req2, err := Extract(types.ProtocolOpenAIChat, nil, body, "k", secret, now, cal)
	if err != nil {
		t.Fatal(err)
	}
	if req2.EstPromptTokens != m.EffectiveBytes/2 || req2.EstPromptTokens <= before {
		t.Errorf("calibrated estimate = %d (before %d, bytes %d)", req2.EstPromptTokens, before, m.EffectiveBytes)
	}
	if req2.ID == req.ID {
		t.Error("request IDs should be unique")
	}
}

func TestExtractOpenAIEmbeddingsAndCompletions(t *testing.T) {
	// Embeddings: string input
	e1 := extract(t, types.ProtocolOpenAIEmbeddings, nil, map[string]any{
		"model": "bge-m3",
		"input": "hello local embeddings",
	})
	if e1.Protocol != types.ProtocolOpenAIEmbeddings || e1.RequestedModel != "bge-m3" || e1.EstPromptTokens == 0 {
		t.Fatalf("unexpected embeddings string envelope: %+v", e1)
	}

	// Embeddings: batch array of strings & token arrays
	e2 := extract(t, types.ProtocolOpenAIEmbeddings, nil, map[string]any{
		"model": "bge-m3",
		"input": []any{"first doc", "second doc"},
	})
	if len(e2.PrefixHashes) != 4 || e2.EstPromptTokens == 0 {
		t.Fatalf("unexpected embeddings batch envelope: %+v", e2)
	}

	// Embeddings: missing or invalid input rejected
	if _, err := Extract(types.ProtocolOpenAIEmbeddings, nil, []byte(`{"model":"bge-m3"}`), "k", secret, now, nil); !errors.Is(err, ErrInvalidRequest) {
		t.Fatalf("expected invalid request for missing embeddings input, got %v", err)
	}
	if _, err := Extract(types.ProtocolOpenAIEmbeddings, nil, []byte(`{"model":"bge-m3","input":42}`), "k", secret, now, nil); !errors.Is(err, ErrInvalidRequest) {
		t.Fatalf("expected invalid request for numeric embeddings input, got %v", err)
	}

	// Completions: string and array prompt
	c1 := extract(t, types.ProtocolOpenAICompletions, nil, map[string]any{
		"model":      "qwen4",
		"prompt":     "def fib(n):",
		"max_tokens": 128,
	})
	if c1.Protocol != types.ProtocolOpenAICompletions || c1.MaxTokens != 128 || c1.EstPromptTokens == 0 {
		t.Fatalf("unexpected completions envelope: %+v", c1)
	}
	c2 := extract(t, types.ProtocolOpenAICompletions, nil, map[string]any{
		"model":  "qwen4",
		"prompt": []any{"part 1", "part 2"},
	})
	if len(c2.PrefixHashes) != 4 {
		t.Fatalf("unexpected completions array envelope: %+v", c2)
	}
	if _, err := Extract(types.ProtocolOpenAICompletions, nil, []byte(`{"model":"qwen4"}`), "k", secret, now, nil); !errors.Is(err, ErrInvalidRequest) {
		t.Fatalf("expected invalid request for missing completions prompt, got %v", err)
	}
}

func TestExtractRoutingModeHeader(t *testing.T) {
	h := http.Header{}
	h.Set(HeaderRoutingMode, "throughput")
	req := extract(t, types.ProtocolOpenAIChat, h, map[string]any{
		"model":    "qwen4",
		"messages": []any{map[string]any{"role": "user", "content": "hi"}},
	})
	if req.RoutingMode != types.RoutingModeThroughput {
		t.Fatalf("RoutingMode = %q, want throughput", req.RoutingMode)
	}

	bad := http.Header{}
	bad.Set(HeaderRoutingMode, "warp-speed")
	body := mustJSON(t, map[string]any{
		"model":    "qwen4",
		"messages": []any{map[string]any{"role": "user", "content": "hi"}},
	})
	if _, err := Extract(types.ProtocolOpenAIChat, bad, body, "k", secret, now, nil); !errors.Is(err, ErrInvalidRequest) {
		t.Fatalf("expected invalid request for bad %s header, got %v", HeaderRoutingMode, err)
	}
}
