package gate

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"
)

// ---------------------------------------------------------------------------
// Mock coordinator
// ---------------------------------------------------------------------------

type btReply struct {
	status  int
	headers map[string]string
	body    any
}

type btHandler func(path string, body map[string]any) btReply

type btMock struct {
	mu    sync.Mutex
	calls []btCall
}

type btCall struct {
	path string
	body map[string]any
	hdr  http.Header
}

func btServer(t *testing.T, h btHandler) (*Client, *btMock) {
	t.Helper()
	m := &btMock{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		if err := json.Unmarshal(raw, &body); err != nil {
			http.Error(w, "bad json", 400)
			return
		}
		m.mu.Lock()
		m.calls = append(m.calls, btCall{path: r.URL.Path, body: body, hdr: r.Header.Clone()})
		m.mu.Unlock()
		rep := h(r.URL.Path, body)
		for k, v := range rep.headers {
			w.Header().Set(k, v)
		}
		w.Header().Set("Content-Type", "application/json")
		if rep.status == 0 {
			rep.status = 200
		}
		w.WriteHeader(rep.status)
		_ = json.NewEncoder(w).Encode(rep.body)
	}))
	t.Cleanup(srv.Close)
	return NewClient(srv.URL, "test-token", 10*time.Second), m
}

func (m *btMock) byPath(p string) []btCall {
	m.mu.Lock()
	defer m.mu.Unlock()
	var out []btCall
	for _, c := range m.calls {
		if c.path == p {
			out = append(out, c)
		}
	}
	return out
}

func btOpenAI(content, reasoning string, calls ...ToolCall) btReply {
	msg := map[string]any{"role": "assistant", "content": content}
	if reasoning != "" {
		msg["reasoning_content"] = reasoning
	}
	if len(calls) > 0 {
		var tcs []map[string]any
		for _, c := range calls {
			tcs = append(tcs, map[string]any{"id": c.ID, "type": "function",
				"function": map[string]any{"name": c.Name, "arguments": c.Arguments}})
		}
		msg["tool_calls"] = tcs
	}
	finish := "stop"
	if len(calls) > 0 {
		finish = "tool_calls"
	}
	return btReply{body: map[string]any{
		"choices": []any{map[string]any{"finish_reason": finish, "message": msg}},
		"usage":   map[string]any{"prompt_tokens": 20, "completion_tokens": 30},
		"timings": map[string]any{"prompt_n": 20, "prompt_ms": 50.0, "predicted_n": 30, "predicted_ms": 600.0,
			"prompt_per_second": 400.0, "predicted_per_second": 50.0},
	}}
}

func btAnthropic(content string, calls ...ToolCall) btReply {
	var blocks []any
	if content != "" {
		blocks = append(blocks, map[string]any{"type": "text", "text": content})
	}
	for _, c := range calls {
		blocks = append(blocks, map[string]any{"type": "tool_use", "id": c.ID, "name": c.Name, "input": json.RawMessage(c.Arguments)})
	}
	stop := "end_turn"
	if len(calls) > 0 {
		stop = "tool_use"
	}
	return btReply{body: map[string]any{
		"type": "message", "role": "assistant", "content": blocks, "stop_reason": stop,
		"usage": map[string]any{"input_tokens": 20, "output_tokens": 30},
	}}
}

// btAllText flattens every message (and the Anthropic system field) into one string.
func btAllText(body map[string]any) string {
	var sb strings.Builder
	if s, ok := body["system"].(string); ok {
		sb.WriteString(s + "\n")
	}
	msgs, _ := body["messages"].([]any)
	for _, m := range msgs {
		mm, _ := m.(map[string]any)
		switch c := mm["content"].(type) {
		case string:
			sb.WriteString(c + "\n")
		case []any:
			for _, b := range c {
				bb, _ := b.(map[string]any)
				for _, k := range []string{"text", "content"} {
					if s, ok := bb[k].(string); ok {
						sb.WriteString(s + "\n")
					}
				}
			}
		}
	}
	return sb.String()
}

func btLastUser(body map[string]any) string {
	msgs, _ := body["messages"].([]any)
	if len(msgs) == 0 {
		return ""
	}
	mm, _ := msgs[len(msgs)-1].(map[string]any)
	s, _ := mm["content"].(string)
	return s
}

func btHasTool(body map[string]any, name string) bool {
	tools, _ := body["tools"].([]any)
	for _, t := range tools {
		tm, _ := t.(map[string]any)
		if tm["name"] == name {
			return true
		}
		if fn, ok := tm["function"].(map[string]any); ok && fn["name"] == name {
			return true
		}
	}
	return false
}

func btOpts() Options { return Options{Target: Target{Model: "m"}} }

func btExpect(t *testing.T, res CheckResult, want Status) {
	t.Helper()
	if res.Status != want {
		t.Fatalf("status = %s, want %s\nsummary: %s\nerrors: %v\nwarnings: %v\nmetrics: %v",
			res.Status, want, res.Summary, res.Errors, res.Warnings, res.Metrics)
	}
}

func btContains(t *testing.T, list []string, sub string) {
	t.Helper()
	for _, s := range list {
		if strings.Contains(s, sub) {
			return
		}
	}
	t.Fatalf("no entry contains %q in %v", sub, list)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

func TestByteFallbackLeak(t *testing.T) {
	if got := HasByteFallbackLeak("hello<0x0A>world<0xe2><0x80>"); len(got) != 3 || got[0] != "<0x0A>" {
		t.Fatalf("got %v", got)
	}
	if got := HasByteFallbackLeak(strings.Repeat("<0xFF>", 9)); len(got) != 5 {
		t.Fatalf("want 5 capped matches, got %d", len(got))
	}
	for _, clean := range []string{"", "0x0A is a newline", "<0x0>", "<0xZZ>", "a < 0x0A > b"} {
		if got := HasByteFallbackLeak(clean); len(got) != 0 {
			t.Fatalf("false positive on %q: %v", clean, got)
		}
	}
}

func TestRepetitionLoop(t *testing.T) {
	loops := map[string]string{
		"substring": "Sure. " + strings.Repeat("I will now answer the question. ", 6),
		"lines":     "Answer:\n" + strings.Repeat("the fruit is a fruit\n", 7) + "ok\n",
		"char":      "Result: " + strings.Repeat("a", 45),
		"tail":      strings.Repeat("Normal varied prose sentence number x. ", 1) + strings.Repeat("<0x0A>loop loop loop loop ", 5),
	}
	for name, s := range loops {
		if ok, d := DetectRepetitionLoop(s); !ok {
			t.Errorf("%s: loop not detected", name)
		} else if d == "" {
			t.Errorf("%s: empty description", name)
		}
	}
	prettyJSON, _ := json.MarshalIndent(map[string]any{
		"items": []map[string]any{{"id": 1, "tags": []string{"a"}}, {"id": 2, "tags": []string{"b"}}, {"id": 3, "tags": []string{"c"}}},
		"meta":  map[string]any{"retries": 3, "path": "app.yaml"},
	}, "", "  ")
	clean := map[string]string{
		"empty":   "",
		"json":    `{"sum": 936, "word": "tarmac"}`,
		"pretty":  string(prettyJSON),
		"array":   `[{"x":0},{"x":0},{"x":0},{"x":1}]`,
		"go code": "func main() {\n\tif err != nil {\n\t\treturn\n\t}\n\tfor i := 0; i < 3; i++ {\n\t\tfmt.Println(i)\n\t}\n}\n}\n}\n",
		"markdown": "# Title\n\n" + strings.Repeat("-", 80) + "\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n" +
			strings.Repeat("=", 60) + "\nDone.",
		"prose": "GPUs use dedicated VRAM because it offers far higher bandwidth than system memory. " +
			"This lets thousands of cores stay fed with data during parallel workloads.",
		"indent": "x\n" + strings.Repeat(" ", 200) + "y",
	}
	for name, s := range clean {
		if ok, d := DetectRepetitionLoop(s); ok {
			t.Errorf("%s: false positive: %s", name, d)
		}
	}
}

// ---------------------------------------------------------------------------
// Coherence
// ---------------------------------------------------------------------------

var btMidTokRe = regexp.MustCompile(`MID-SYS-[0-9a-f]+`)

type btCoherence struct {
	json, prose, mid func(body map[string]any) btReply
}

func btCoherenceHandler(cfg btCoherence) btHandler {
	return func(path string, body map[string]any) btReply {
		text := btAllText(body)
		switch {
		case strings.Contains(text, "347 + 589"):
			if cfg.json != nil {
				return cfg.json(body)
			}
			return btOpenAI(`{"sum": 936, "word": "tarmac"}`, "")
		case strings.Contains(text, "VRAM"):
			if cfg.prose != nil {
				return cfg.prose(body)
			}
			return btOpenAI("GPUs use dedicated VRAM because it offers much higher bandwidth than system RAM. "+
				"That bandwidth keeps thousands of parallel cores fed with textures and tensors.", "")
		case strings.Contains(text, "MID-SYS-"):
			if cfg.mid != nil {
				return cfg.mid(body)
			}
			return btOpenAI("Acknowledged: "+btMidTokRe.FindString(text), "")
		}
		return btReply{status: 400, body: map[string]any{"error": "unexpected"}}
	}
}

func TestCoherencePass(t *testing.T) {
	c, m := btServer(t, btCoherenceHandler(btCoherence{}))
	res := RunCoherenceCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusPass)
	if res.Metrics["passed_probes"] != 3 || res.Metrics["mid_system_ok"] != true || res.Metrics["byte_leaks"] != 0 {
		t.Fatalf("metrics: %v", res.Metrics)
	}
	if res.Metrics["decode_tps"] != 50.0 || res.Metrics["prefill_tps"] != 400.0 || res.Metrics["ttft_ms"] != 50.0 {
		t.Fatalf("timing metrics: %v", res.Metrics)
	}
	calls := m.byPath("/v1/chat/completions")
	if len(calls) != 3 {
		t.Fatalf("want 3 calls, got %d", len(calls))
	}
	sessions := map[string]bool{}
	for _, cl := range calls {
		if cl.body["temperature"] != 0.0 || cl.body["max_tokens"] != 256.0 {
			t.Fatalf("bad sampler fields: %v", cl.body)
		}
		sessions[cl.hdr.Get("X-Tarmac-Session")] = true
	}
	if len(sessions) != 3 {
		t.Fatalf("probes should use fresh sessions, got %v", sessions)
	}
	// Mid-chat system message must be sent as a real system role at position 3.
	for _, cl := range calls {
		msgs := cl.body["messages"].([]any)
		if len(msgs) == 5 {
			if msgs[3].(map[string]any)["role"] != "system" {
				t.Fatalf("mid-chat message not system: %v", msgs[3])
			}
		}
	}
}

func TestCoherenceByteLeak(t *testing.T) {
	c, _ := btServer(t, btCoherenceHandler(btCoherence{prose: func(map[string]any) btReply {
		return btOpenAI("GPUs use VRAM<0x0A>because it is fast and close to the cores, which keeps them fed with data.", "")
	}}))
	res := RunCoherenceCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusFail)
	if res.Metrics["byte_leaks"] != 1 {
		t.Fatalf("byte_leaks = %v", res.Metrics["byte_leaks"])
	}
	btContains(t, res.Errors, "byte-fallback")
}

func TestCoherenceRepetitionLoop(t *testing.T) {
	c, _ := btServer(t, btCoherenceHandler(btCoherence{prose: func(map[string]any) btReply {
		return btOpenAI("GPUs use VRAM. "+strings.Repeat("Because VRAM is fast memory. ", 8), "")
	}}))
	res := RunCoherenceCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusFail)
	btContains(t, res.Errors, "repetition loop")
}

func TestCoherenceGarbage(t *testing.T) {
	c, _ := btServer(t, btCoherenceHandler(btCoherence{prose: func(map[string]any) btReply {
		return btOpenAI("@@##!! %%^^ ~~ ;; ][ {} $$ ++ == ** && ?? <> // \\\\ ||", "")
	}}))
	res := RunCoherenceCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusFail)
	btContains(t, res.Errors, "garbage")
}

func TestCoherenceWrongSum(t *testing.T) {
	c, _ := btServer(t, btCoherenceHandler(btCoherence{json: func(map[string]any) btReply {
		return btOpenAI("```json\n{\"sum\": 926, \"word\": \"tarmac\"}\n```", "")
	}}))
	res := RunCoherenceCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusFail)
	btContains(t, res.Errors, "want 936")
}

func TestCoherenceEmptyReasoningBudget(t *testing.T) {
	c, _ := btServer(t, btCoherenceHandler(btCoherence{json: func(map[string]any) btReply {
		return btOpenAI("", "Let me think about 347 plus 589 carefully")
	}}))
	res := RunCoherenceCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusFail)
	btContains(t, res.Errors, "empty content")
}

func TestCoherenceMidSystemDropped(t *testing.T) {
	c, _ := btServer(t, btCoherenceHandler(btCoherence{mid: func(map[string]any) btReply {
		return btOpenAI("Acknowledged.", "")
	}}))
	res := RunCoherenceCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusWarn)
	if res.Metrics["mid_system_ok"] != false || res.Metrics["passed_probes"] != 2 {
		t.Fatalf("metrics: %v", res.Metrics)
	}
	btContains(t, res.Warnings, "mid-conversation system")
}

func TestCoherenceMidSystemCrash(t *testing.T) {
	c, _ := btServer(t, btCoherenceHandler(btCoherence{mid: func(map[string]any) btReply {
		return btReply{status: 500, body: map[string]any{"error": "Jinja: System message must be at the beginning"}}
	}}))
	res := RunCoherenceCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusFail)
	btContains(t, res.Errors, "HTTP 500")
}

func TestCoherencePinMismatch(t *testing.T) {
	c, _ := btServer(t, func(path string, body map[string]any) btReply {
		r := btCoherenceHandler(btCoherence{})(path, body)
		r.headers = map[string]string{"X-Tarmac-Node": "other-node", "X-Tarmac-Recipe": "q4"}
		return r
	})
	opts := Options{Target: Target{Model: "m", Node: "pc", Recipe: "q4"}}
	res := RunCoherenceCheck(context.Background(), c, opts)
	btExpect(t, res, StatusFail)
	btContains(t, res.Errors, "pinned node")

	// Fallback header is also a pin violation.
	c2, m2 := btServer(t, func(path string, body map[string]any) btReply {
		r := btCoherenceHandler(btCoherence{})(path, body)
		r.headers = map[string]string{"X-Tarmac-Fallback-From": "q8@pc"}
		return r
	})
	res = RunSamplerCheck(context.Background(), c2, opts)
	btExpect(t, res, StatusFail)
	btContains(t, res.Errors, "fell back")
	if pin := m2.byPath("/v1/chat/completions")[0].hdr.Get("X-Tarmac-Pin"); pin != "q4@pc" {
		t.Fatalf("pin header = %q", pin)
	}
}

// ---------------------------------------------------------------------------
// Sampler
// ---------------------------------------------------------------------------

var btFruits = []string{
	"Glimmerberry: it tastes like honeyed pear with a fizzy lime finish. The aftertaste is faintly floral.",
	"Sunplum: sweet as mango at first, then tart like cranberry. It leaves a cool, minty glow.",
	"Velvet quince: creamy like banana custard with a hint of pepper. Each bite ends on a citrus note.",
	"Mooncurrant: dark and winey like blackberry, with a smoky caramel edge. It finishes clean and bright.",
}

func btSamplerHandler(t *testing.T, vary bool) btHandler {
	var mu sync.Mutex
	n := 0
	return func(path string, body map[string]any) btReply {
		for _, k := range []string{"temperature", "top_p", "top_k", "seed"} {
			if _, ok := body[k]; ok {
				t.Errorf("sampler request must not send %q", k)
			}
		}
		if body["max_tokens"] != 160.0 {
			t.Errorf("max_tokens = %v, want 160", body["max_tokens"])
		}
		mu.Lock()
		i := n
		n++
		mu.Unlock()
		text := btFruits[0]
		if vary {
			text = btFruits[i%len(btFruits)]
		}
		if path == "/v1/messages" {
			return btAnthropic(text)
		}
		return btOpenAI(text, "")
	}
}

func TestSamplerVaried(t *testing.T) {
	c, m := btServer(t, btSamplerHandler(t, true))
	res := RunSamplerCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusPass)
	if res.Metrics["openai_distinct"] != 3 || res.Metrics["openai_total"] != 3 ||
		res.Metrics["anthropic_distinct"] != 2 || res.Metrics["anthropic_total"] != 2 {
		t.Fatalf("metrics: %v", res.Metrics)
	}
	if len(m.byPath("/v1/messages")) != 2 || len(m.byPath("/v1/chat/completions")) != 3 {
		t.Fatalf("unexpected call counts")
	}
}

func TestSamplerGreedy(t *testing.T) {
	c, _ := btServer(t, btSamplerHandler(t, false))
	res := RunSamplerCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusFail)
	btContains(t, res.Errors, "greedy")
	if res.Metrics["openai_distinct"] != 1 {
		t.Fatalf("metrics: %v", res.Metrics)
	}

	opts := btOpts()
	opts.AllowGreedy = true
	res = RunSamplerCheck(context.Background(), c, opts)
	btExpect(t, res, StatusWarn)
	btContains(t, res.Warnings, "--allow-greedy")
}

func TestSamplerSkipAnthropic(t *testing.T) {
	c, m := btServer(t, btSamplerHandler(t, true))
	opts := btOpts()
	opts.SkipAnthropic = true
	res := RunSamplerCheck(context.Background(), c, opts)
	btExpect(t, res, StatusPass)
	if len(m.byPath("/v1/messages")) != 0 || res.Metrics["anthropic_total"] != 0 {
		t.Fatalf("anthropic should be skipped: %v", res.Metrics)
	}
}

func TestSamplerLoopAndLeak(t *testing.T) {
	var mu sync.Mutex
	n := 0
	c, _ := btServer(t, func(path string, body map[string]any) btReply {
		mu.Lock()
		i := n
		n++
		mu.Unlock()
		text := btFruits[i%len(btFruits)]
		if i == 1 {
			text = "Zestnut: " + strings.Repeat("sweet and sour and sweet and sour ", 6)
		}
		if i == 3 {
			text = "Bramblefig<0xE2> tastes like figs and brambles together on a summer day."
		}
		if path == "/v1/messages" {
			return btAnthropic(text)
		}
		return btOpenAI(text, "")
	})
	res := RunSamplerCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusFail)
	btContains(t, res.Errors, "repetition loop")
	btContains(t, res.Errors, "byte-fallback")
}

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

type btToolsCfg struct {
	nestedArgs   string // write_config arguments
	parallel     []string
	roundtripOut func(secret string) string
}

var btSecretRe = regexp.MustCompile(`OK-[0-9a-f]+`)

func btToolsHandler(t *testing.T, cfg btToolsCfg) btHandler {
	if cfg.nestedArgs == "" {
		cfg.nestedArgs = `{"path": "app.yaml", "metadata": {"tags": ["prod", "gpu"], "retries": 3}}`
	}
	if cfg.parallel == nil {
		cfg.parallel = []string{"alpha.go", "beta.go"}
	}
	if cfg.roundtripOut == nil {
		cfg.roundtripOut = func(s string) string { return "The secret code is " + s + "." }
	}
	return func(path string, body map[string]any) btReply {
		anth := path == "/v1/messages"
		reply := func(content string, calls ...ToolCall) btReply {
			if anth {
				return btAnthropic(content, calls...)
			}
			return btOpenAI(content, "", calls...)
		}
		switch {
		case btHasTool(body, "write_config"):
			return reply("", ToolCall{ID: "c1", Name: "write_config", Arguments: cfg.nestedArgs})
		case btHasTool(body, "read_file"):
			if !anth && body["parallel_tool_calls"] != true {
				t.Errorf("openai parallel request should set parallel_tool_calls")
			}
			var calls []ToolCall
			for i, f := range cfg.parallel {
				calls = append(calls, ToolCall{ID: fmt.Sprintf("r%d", i), Name: "read_file", Arguments: fmt.Sprintf(`{"path": %q}`, f)})
			}
			return reply("", calls...)
		case btHasTool(body, "get_secret"):
			msgs := body["messages"].([]any)
			last := msgs[len(msgs)-1].(map[string]any)
			var secret string
			if anth {
				// Must be a user turn carrying a tool_result block that references the tool_use id.
				blk := last["content"].([]any)[0].(map[string]any)
				prev := msgs[len(msgs)-2].(map[string]any)["content"].([]any)[0].(map[string]any)
				if last["role"] != "user" || blk["type"] != "tool_result" || prev["type"] != "tool_use" || blk["tool_use_id"] != prev["id"] {
					t.Errorf("bad anthropic round trip shape: %v", msgs)
				}
				secret = btSecretRe.FindString(blk["content"].(string))
			} else {
				prev := msgs[len(msgs)-2].(map[string]any)
				tcs := prev["tool_calls"].([]any)
				if last["role"] != "tool" || last["tool_call_id"] != tcs[0].(map[string]any)["id"] {
					t.Errorf("bad openai round trip shape: %v", msgs)
				}
				secret = btSecretRe.FindString(last["content"].(string))
			}
			return reply(cfg.roundtripOut(secret))
		}
		return btReply{status: 400, body: map[string]any{"error": "unexpected"}}
	}
}

func TestToolsPass(t *testing.T) {
	c, m := btServer(t, btToolsHandler(t, btToolsCfg{}))
	res := RunToolsCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusPass)
	for _, p := range []string{"openai", "anthropic"} {
		if res.Metrics[p+"_nested_ok"] != true || res.Metrics[p+"_parallel_count"] != 2 || res.Metrics[p+"_roundtrip_ok"] != true {
			t.Fatalf("metrics: %v", res.Metrics)
		}
	}
	if len(m.byPath("/v1/messages")) != 3 || len(m.byPath("/v1/chat/completions")) != 3 {
		t.Fatalf("unexpected call counts")
	}
	// Anthropic tools use input_schema; OpenAI tools use function.parameters.
	a := m.byPath("/v1/messages")[0].body["tools"].([]any)[0].(map[string]any)
	if _, ok := a["input_schema"]; !ok {
		t.Fatalf("anthropic tool missing input_schema: %v", a)
	}
}

func TestToolsSkipAnthropic(t *testing.T) {
	c, m := btServer(t, btToolsHandler(t, btToolsCfg{}))
	opts := btOpts()
	opts.SkipAnthropic = true
	res := RunToolsCheck(context.Background(), c, opts)
	btExpect(t, res, StatusPass)
	if len(m.byPath("/v1/messages")) != 0 {
		t.Fatal("anthropic should be skipped")
	}
}

func TestToolsParallelCollapsed(t *testing.T) {
	c, _ := btServer(t, btToolsHandler(t, btToolsCfg{parallel: []string{"alpha.go"}}))
	res := RunToolsCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusWarn)
	if res.Metrics["openai_parallel_count"] != 1 {
		t.Fatalf("metrics: %v", res.Metrics)
	}
	btContains(t, res.Warnings, "collapsed")
}

func TestToolsParallelDuplicateFile(t *testing.T) {
	c, _ := btServer(t, btToolsHandler(t, btToolsCfg{parallel: []string{"alpha.go", "./alpha.go"}}))
	res := RunToolsCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusWarn)
}

func TestToolsParallelNone(t *testing.T) {
	c, _ := btServer(t, btToolsHandler(t, btToolsCfg{parallel: []string{}}))
	res := RunToolsCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusFail)
	btContains(t, res.Errors, "no valid read_file")
}

func TestToolsNestedValidation(t *testing.T) {
	cases := map[string]string{
		"double-encoded": `{"path": "app.yaml", "metadata": "{\"tags\": [\"prod\", \"gpu\"], \"retries\": 3}"}`,
		"retries string": `{"path": "app.yaml", "metadata": {"tags": ["prod", "gpu"], "retries": "3"}}`,
		"wrong path":     `{"path": "config.yaml", "metadata": {"tags": ["prod", "gpu"], "retries": 3}}`,
		"tags not array": `{"path": "app.yaml", "metadata": {"tags": "prod,gpu", "retries": 3}}`,
		"invalid json":   `{"path": "app.yaml", "metadata": {"tags": ["prod", "gpu"], "retries": 3}`,
	}
	for name, args := range cases {
		t.Run(name, func(t *testing.T) {
			c, _ := btServer(t, btToolsHandler(t, btToolsCfg{nestedArgs: args}))
			res := RunToolsCheck(context.Background(), c, btOpts())
			btExpect(t, res, StatusFail)
			if res.Metrics["openai_nested_ok"] != false || res.Metrics["openai_roundtrip_ok"] != true {
				t.Fatalf("metrics: %v", res.Metrics)
			}
		})
	}
}

func TestToolsByteLeakInArgs(t *testing.T) {
	c, _ := btServer(t, btToolsHandler(t, btToolsCfg{
		nestedArgs: `{"path": "app<0x2E>yaml", "metadata": {"tags": ["prod", "gpu"], "retries": 3}}`,
	}))
	res := RunToolsCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusFail)
	if res.Metrics["byte_leaks"].(int) < 2 { // once per protocol
		t.Fatalf("byte_leaks = %v", res.Metrics["byte_leaks"])
	}
}

func TestToolsRoundtripFailures(t *testing.T) {
	cases := map[string]func(string) string{
		"markup garbage": func(s string) string { return "<tool_call>{\"name\": \"get_secret\"}</tool_call> " + s },
		"dropped result": func(string) string { return "I could not find a secret code." },
	}
	for name, out := range cases {
		t.Run(name, func(t *testing.T) {
			c, _ := btServer(t, btToolsHandler(t, btToolsCfg{roundtripOut: out}))
			res := RunToolsCheck(context.Background(), c, btOpts())
			btExpect(t, res, StatusFail)
			if res.Metrics["anthropic_roundtrip_ok"] != false || res.Metrics["anthropic_nested_ok"] != true {
				t.Fatalf("metrics: %v", res.Metrics)
			}
		})
	}
}

// ---------------------------------------------------------------------------
// Thinking
// ---------------------------------------------------------------------------

type btThinkCfg struct {
	reasoningByLevel map[string]int // chars of reasoning per effort level
	answer           string
	usageTokens      bool
	inline           bool
	loop             bool
}

func btThinkingHandler(t *testing.T, cfg btThinkCfg) btHandler {
	if cfg.answer == "" {
		cfg.answer = "42"
	}
	return func(path string, body map[string]any) btReply {
		level, _ := body["reasoning_effort"].(string)
		if body["max_tokens"] != 1024.0 {
			t.Errorf("max_tokens = %v", body["max_tokens"])
		}
		if level == "off" {
			kw, _ := body["chat_template_kwargs"].(map[string]any)
			if kw["enable_thinking"] != false {
				t.Errorf("off level must send enable_thinking=false: %v", body)
			}
		} else if _, ok := body["chat_template_kwargs"]; ok {
			t.Errorf("level %s should not send chat_template_kwargs", level)
		}
		n := cfg.reasoningByLevel[level]
		// Varied, non-looping reasoning text of roughly n chars.
		var sb strings.Builder
		for i := 0; sb.Len() < n; i++ {
			fmt.Fprintf(&sb, "Step %d: consider quantity %d and update the running total. ", i, i*7+3)
		}
		reasoning := sb.String()
		if len(reasoning) > n {
			reasoning = reasoning[:n]
		}
		content := "7*9=63, 63-15=48, 48+5=53, 53-11=42.\nANSWER: " + cfg.answer
		if cfg.loop {
			content = strings.Repeat("Let me recount the marbles again. ", 10)
		}
		if cfg.inline {
			content = "<think>" + strings.Repeat("hmm ", 3) + "</think>" + content
			reasoning = ""
		}
		r := btOpenAI(content, reasoning)
		if cfg.usageTokens {
			b := r.body.(map[string]any)
			b["usage"] = map[string]any{"prompt_tokens": 80, "completion_tokens": n/4 + 40,
				"completion_tokens_details": map[string]any{"reasoning_tokens": n / 4}}
		}
		return r
	}
}

func TestThinkingModulated(t *testing.T) {
	c, m := btServer(t, btThinkingHandler(t, btThinkCfg{
		reasoningByLevel: map[string]int{"low": 400, "high": 2400}, usageTokens: true,
	}))
	res := RunThinkingCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusPass)
	if res.Metrics["modulated"] != true {
		t.Fatalf("metrics: %v", res.Metrics)
	}
	levels := res.Metrics["levels"].(map[string]any)
	hi := levels["high"].(map[string]any)
	if hi["reasoning_tokens"] != 600 || hi["reasoning_tokens_source"] != "usage" || hi["content_ok"] != true {
		t.Fatalf("high level: %v", hi)
	}
	// Each level must use a unique prompt (nonce) so it is uncached.
	calls := m.byPath("/v1/chat/completions")
	if btLastUser(calls[0].body) == btLastUser(calls[1].body) {
		t.Fatal("prompts should differ per level")
	}
}

func TestThinkingCollapsed(t *testing.T) {
	c, _ := btServer(t, btThinkingHandler(t, btThinkCfg{
		reasoningByLevel: map[string]int{"low": 2000, "high": 2000},
	}))
	res := RunThinkingCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusWarn)
	if res.Metrics["modulated"] != false {
		t.Fatalf("metrics: %v", res.Metrics)
	}
	btContains(t, res.Warnings, "collapsed")
	lo := res.Metrics["levels"].(map[string]any)["low"].(map[string]any)
	if lo["reasoning_tokens"] != 500 || lo["reasoning_tokens_source"] != "chars/4" {
		t.Fatalf("estimate: %v", lo)
	}
}

func TestThinkingOffStillThinks(t *testing.T) {
	c, _ := btServer(t, btThinkingHandler(t, btThinkCfg{
		reasoningByLevel: map[string]int{"off": 900, "low": 400, "high": 2400},
	}))
	opts := btOpts()
	opts.EffortLevels = []string{"off", "low", "high"}
	res := RunThinkingCheck(context.Background(), c, opts)
	btExpect(t, res, StatusWarn)
	btContains(t, res.Warnings, "cannot be disabled")

	c2, _ := btServer(t, btThinkingHandler(t, btThinkCfg{
		reasoningByLevel: map[string]int{"off": 0, "low": 400, "high": 2400},
	}))
	res = RunThinkingCheck(context.Background(), c2, opts)
	btExpect(t, res, StatusPass)
}

func TestThinkingWrongEverywhere(t *testing.T) {
	c, _ := btServer(t, btThinkingHandler(t, btThinkCfg{
		reasoningByLevel: map[string]int{"low": 400, "high": 2400}, answer: "41",
	}))
	res := RunThinkingCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusFail)
	btContains(t, res.Errors, "wrong answer at every effort level")
}

func TestThinkingNoReasoningField(t *testing.T) {
	c, _ := btServer(t, btThinkingHandler(t, btThinkCfg{inline: true}))
	res := RunThinkingCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusWarn)
	btContains(t, res.Warnings, "no separate reasoning field")
	btContains(t, res.Warnings, "<think>")
}

func TestThinkingLoop(t *testing.T) {
	c, _ := btServer(t, btThinkingHandler(t, btThinkCfg{
		reasoningByLevel: map[string]int{"low": 400, "high": 2400}, loop: true,
	}))
	res := RunThinkingCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusFail)
	btContains(t, res.Errors, "repetition loop")
}

func TestThinkingRequestError(t *testing.T) {
	c, _ := btServer(t, func(path string, body map[string]any) btReply {
		if body["reasoning_effort"] == "high" {
			return btReply{status: 400, body: map[string]any{"error": "unsupported reasoning_effort"}}
		}
		return btThinkingHandler(t, btThinkCfg{reasoningByLevel: map[string]int{"low": 400}})(path, body)
	})
	res := RunThinkingCheck(context.Background(), c, btOpts())
	btExpect(t, res, StatusFail)
	btContains(t, res.Errors, "effort high: request failed")
}
