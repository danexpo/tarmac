package gate

import (
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"
)

// ---------------------------------------------------------------------------
// mock coordinator helpers (ctx-prefixed to avoid clashing with sibling tests)

type ctxMockReq struct {
	Messages []struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	} `json:"messages"`
	Temperature *float64 `json:"temperature"`
	MaxTokens   int      `json:"max_tokens"`
	Seed        *int     `json:"seed"`
	Logprobs    bool     `json:"logprobs"`
	TopLogprobs int      `json:"top_logprobs"`
	Session     string   `json:"-"`
	Pin         string   `json:"-"`
}

func (r ctxMockReq) allText() string {
	var b strings.Builder
	for _, m := range r.Messages {
		b.WriteString(m.Content)
		b.WriteByte('\n')
	}
	return b.String()
}

type ctxMockResp struct {
	Content      string
	Reasoning    string
	PromptTokens int
	CachedTokens int
	PromptMS     float64 // timings.prompt_ms -> TTFTMS
	DecodeTPS    float64
	Logprobs     []TokenLogprob
	Status       int
	Headers      map[string]string
}

func ctxServer(t *testing.T, fn func(ctxMockReq) ctxMockResp) *Client {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req ctxMockReq
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		req.Session = r.Header.Get("X-Tarmac-Session")
		req.Pin = r.Header.Get("X-Tarmac-Pin")
		out := fn(req)
		for k, v := range out.Headers {
			w.Header().Set(k, v)
		}
		if out.Status >= 300 {
			w.WriteHeader(out.Status)
			_, _ = w.Write([]byte(`{"error":"mock"}`))
			return
		}
		msg := map[string]any{"role": "assistant", "content": out.Content}
		if out.Reasoning != "" {
			msg["reasoning_content"] = out.Reasoning
		}
		choice := map[string]any{"finish_reason": "stop", "message": msg}
		if len(out.Logprobs) > 0 {
			var content []map[string]any
			for _, lp := range out.Logprobs {
				var top []map[string]any
				for tok, v := range lp.Top {
					top = append(top, map[string]any{"token": tok, "logprob": v})
				}
				content = append(content, map[string]any{"token": lp.Token, "logprob": lp.Logprob, "top_logprobs": top})
			}
			choice["logprobs"] = map[string]any{"content": content}
		}
		body := map[string]any{
			"choices": []any{choice},
			"usage": map[string]any{
				"prompt_tokens":         out.PromptTokens,
				"completion_tokens":     4,
				"prompt_tokens_details": map[string]any{"cached_tokens": out.CachedTokens},
			},
		}
		timings := map[string]any{}
		if out.PromptMS > 0 {
			timings["prompt_ms"] = out.PromptMS
		}
		if out.DecodeTPS > 0 {
			timings["predicted_per_second"] = out.DecodeTPS
		}
		if len(timings) > 0 {
			body["timings"] = timings
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(body)
	}))
	t.Cleanup(srv.Close)
	return NewClient(srv.URL, "", 10*time.Second)
}

func ctxOpts() Options { return Options{Target: Target{Model: "m"}} }

// ---------------------------------------------------------------------------
// cache

func ctxCacheMock(t *testing.T, cached2 int, ttft1, ttft2 float64) (*Client, *[]ctxMockReq) {
	var mu sync.Mutex
	var seen []ctxMockReq
	c := ctxServer(t, func(r ctxMockReq) ctxMockResp {
		mu.Lock()
		seen = append(seen, r)
		mu.Unlock()
		if len(r.Messages) <= 2 {
			return ctxMockResp{Content: "READY", PromptTokens: 3000, PromptMS: ttft1}
		}
		return ctxMockResp{Content: "CONFIRMED", PromptTokens: 3010, CachedTokens: cached2, PromptMS: ttft2}
	})
	return c, &seen
}

func TestCacheHighCachedTokensPass(t *testing.T) {
	c, seen := ctxCacheMock(t, 2990, 900, 60)
	res := RunCacheCheck(context.Background(), c, ctxOpts())
	if res.Status != StatusPass {
		t.Fatalf("status=%s summary=%q errors=%v", res.Status, res.Summary, res.Errors)
	}
	if got := res.Metrics["cache_hit_pct"].(float64); got < 99 || got > 100 {
		t.Fatalf("cache_hit_pct=%v", got)
	}
	if len(*seen) != 2 {
		t.Fatalf("requests=%d", len(*seen))
	}
	s := *seen
	if s[0].Session == "" || s[0].Session != s[1].Session || !strings.HasPrefix(s[0].Session, "tarmac-gate-cache-") {
		t.Fatalf("sticky session not reused: %q vs %q", s[0].Session, s[1].Session)
	}
	if s[0].Messages[0].Content != s[1].Messages[0].Content {
		t.Fatal("turn 2 did not reuse the exact prefix")
	}
	if s[1].Messages[2].Role != "assistant" || s[1].Messages[2].Content != "READY" {
		t.Fatalf("turn 2 missing assistant reply: %+v", s[1].Messages)
	}
	if est := ctxEstimateTokens(s[0].Messages[0].Content); est < 2700 || est > 3400 {
		t.Fatalf("cache prefix ~%d tokens, want ~3000", est)
	}
	if s[0].MaxTokens != contextCheckMaxTokens || s[0].Temperature == nil || *s[0].Temperature != 0 {
		t.Fatalf("bad sampling params: %+v", s[0])
	}
	for _, k := range []string{"prompt_tokens_1", "cached_tokens_2", "cache_hit_pct", "ttft_1_ms", "ttft_2_ms", "speedup_x"} {
		if _, ok := res.Metrics[k]; !ok {
			t.Errorf("missing metric %s", k)
		}
	}
}

func TestCachePartialWarnAndLowFail(t *testing.T) {
	c, _ := ctxCacheMock(t, 1000, 900, 600) // 33%
	if res := RunCacheCheck(context.Background(), c, ctxOpts()); res.Status != StatusWarn {
		t.Fatalf("33%% hit: status=%s %q", res.Status, res.Summary)
	}
	c, _ = ctxCacheMock(t, 300, 900, 850) // 10%
	if res := RunCacheCheck(context.Background(), c, ctxOpts()); res.Status != StatusFail {
		t.Fatalf("10%% hit: status=%s %q", res.Status, res.Summary)
	}
}

func TestCacheZeroCachedTokensFail(t *testing.T) {
	c, _ := ctxCacheMock(t, 0, 900, 880)
	res := RunCacheCheck(context.Background(), c, ctxOpts())
	if res.Status != StatusFail {
		t.Fatalf("status=%s summary=%q", res.Status, res.Summary)
	}
	if !strings.Contains(res.Summary, "cached_tokens=0 and no TTFT speedup") {
		t.Fatalf("summary=%q", res.Summary)
	}
}

func TestCacheTTFTFallbackPass(t *testing.T) {
	c, _ := ctxCacheMock(t, 0, 1200, 150) // 8x speedup, no cached_tokens reported
	res := RunCacheCheck(context.Background(), c, ctxOpts())
	if res.Status != StatusPass {
		t.Fatalf("status=%s summary=%q", res.Status, res.Summary)
	}
	if res.Metrics["cache_basis"] != "ttft" || res.Metrics["speedup_x"].(float64) < 7.9 {
		t.Fatalf("metrics=%v", res.Metrics)
	}
	// Fast turn 1 (< 150 ms) cannot prove reuse via TTFT.
	c, _ = ctxCacheMock(t, 0, 100, 20)
	if res := RunCacheCheck(context.Background(), c, ctxOpts()); res.Status != StatusFail {
		t.Fatalf("fast-ttft status=%s", res.Status)
	}
}

func TestCacheHTTPErrorFail(t *testing.T) {
	c := ctxServer(t, func(ctxMockReq) ctxMockResp { return ctxMockResp{Status: 500} })
	res := RunCacheCheck(context.Background(), c, ctxOpts())
	if res.Status != StatusFail || len(res.Errors) == 0 {
		t.Fatalf("status=%s errors=%v", res.Status, res.Errors)
	}
}

// ---------------------------------------------------------------------------
// needle

var ctxNeedleRe = regexp.MustCompile(`vault passkey for sector ([0-9a-f]+) is (TARMAC-KEY-[0-9a-f]+)\.`)

func ctxNeedleMock(t *testing.T, answer func(key string, est int) string) (*Client, *[]ctxMockReq) {
	var mu sync.Mutex
	var seen []ctxMockReq
	c := ctxServer(t, func(r ctxMockReq) ctxMockResp {
		mu.Lock()
		seen = append(seen, r)
		mu.Unlock()
		text := r.allText()
		mm := ctxNeedleRe.FindStringSubmatch(text)
		if mm == nil {
			return ctxMockResp{Content: "no needle"}
		}
		if !strings.Contains(text, "for sector "+mm[1]+"?") {
			return ctxMockResp{Content: "question does not ask for the planted sector"}
		}
		est := ctxEstimateTokens(text)
		return ctxMockResp{Content: answer(mm[2], est), PromptTokens: est, PromptMS: float64(est) / 2}
	})
	return c, &seen
}

func TestNeedleShortAndLongPass(t *testing.T) {
	c, seen := ctxNeedleMock(t, func(key string, _ int) string { return strings.ToLower(key) })
	opts := ctxOpts()
	opts.ContextTokens = 16384
	res := RunNeedleCheck(context.Background(), c, opts)
	if res.Status != StatusPass {
		t.Fatalf("status=%s summary=%q errors=%v", res.Status, res.Summary, res.Errors)
	}
	if len(*seen) != 2 {
		t.Fatalf("probes=%d", len(*seen))
	}
	if res.Metrics["recall_pct"].(float64) != 100 || res.Metrics["short_found"] != true || res.Metrics["long_found"] != true {
		t.Fatalf("metrics=%v", res.Metrics)
	}
	short, long := res.Metrics["short_tokens"].(int), res.Metrics["long_tokens"].(int)
	if short < 2600 || short > 3300 {
		t.Fatalf("short_tokens=%d", short)
	}
	// 0.75 * 16384 = 12288 target
	if long < 11500 || long > 12500 || long > 16384-1024 {
		t.Fatalf("long_tokens=%d", long)
	}
	if (*seen)[0].Session == (*seen)[1].Session {
		t.Fatal("needle probes must use fresh sessions")
	}
	for _, k := range []string{"short_prefill_tps", "long_prefill_tps", "long_ttft_ms"} {
		if v, ok := res.Metrics[k].(float64); !ok || v <= 0 {
			t.Errorf("metric %s=%v", k, res.Metrics[k])
		}
	}
}

func TestNeedleMissingFail(t *testing.T) {
	// Recalls the short needle, hallucinates on the long one.
	c, _ := ctxNeedleMock(t, func(key string, est int) string {
		if est > 5000 {
			return "TARMAC-KEY-000000000000"
		}
		return "The passkey is " + key + "."
	})
	res := RunNeedleCheck(context.Background(), c, ctxOpts())
	if res.Status != StatusFail {
		t.Fatalf("status=%s", res.Status)
	}
	if res.Metrics["recall_pct"].(float64) != 50 || res.Metrics["short_found"] != true || res.Metrics["long_found"] != false {
		t.Fatalf("metrics=%v", res.Metrics)
	}
	// Total miss.
	c, _ = ctxNeedleMock(t, func(string, int) string { return "I don't know" })
	res = RunNeedleCheck(context.Background(), c, ctxOpts())
	if res.Status != StatusFail || res.Metrics["recall_pct"].(float64) != 0 {
		t.Fatalf("status=%s metrics=%v", res.Status, res.Metrics)
	}
}

func TestNeedleKeyOnlyInReasoningFails(t *testing.T) {
	c := ctxServer(t, func(r ctxMockReq) ctxMockResp {
		mm := ctxNeedleRe.FindStringSubmatch(r.allText())
		return ctxMockResp{Content: "", Reasoning: "it is " + mm[2], PromptTokens: 3000}
	})
	opts := ctxOpts()
	opts.ContextTokens = 4096 // long probe skipped
	res := RunNeedleCheck(context.Background(), c, opts)
	if res.Status != StatusFail || len(res.Errors) != 1 || !strings.Contains(res.Errors[0], "only in reasoning") {
		t.Fatalf("status=%s errors=%v", res.Status, res.Errors)
	}
}

func TestNeedleSmallContextSkipsLong(t *testing.T) {
	c, seen := ctxNeedleMock(t, func(key string, _ int) string { return key })
	opts := ctxOpts()
	opts.ContextTokens = 6144
	res := RunNeedleCheck(context.Background(), c, opts)
	if res.Status != StatusPass || len(*seen) != 1 || res.Metrics["long_skipped"] != true {
		t.Fatalf("status=%s probes=%d metrics=%v", res.Status, len(*seen), res.Metrics)
	}
	if res.Metrics["recall_pct"].(float64) != 100 {
		t.Fatalf("recall=%v", res.Metrics["recall_pct"])
	}
}

func TestNeedleSizing(t *testing.T) {
	cases := []struct {
		opts      Options
		short     int
		long      int
		runLong   bool
		ctxTokens int
	}{
		{Options{}, 3000, 12288, true, 16384},
		{Options{ContextTokens: 131072}, 3000, 98304, true, 131072},
		{Options{ContextTokens: 131072, MaxNeedleTokens: 32768}, 3000, 32768, true, 131072},
		{Options{ContextTokens: 8192, NeedleCeilingPct: 0.95}, 3000, 7168, true, 8192},
		{Options{ContextTokens: 6144}, 3000, 0, false, 6144},
		{Options{ContextTokens: 3000}, 1976, 0, false, 3000},
	}
	for i, tc := range cases {
		s, l, run, ct := needleSizes(tc.opts)
		if s != tc.short || l != tc.long || run != tc.runLong || ct != tc.ctxTokens {
			t.Errorf("case %d: got (%d,%d,%v,%d) want (%d,%d,%v,%d)", i, s, l, run, ct, tc.short, tc.long, tc.runLong, tc.ctxTokens)
		}
	}
}

func TestNeedleNoncesNovelAcrossRuns(t *testing.T) {
	c, seen := ctxNeedleMock(t, func(key string, _ int) string { return key })
	opts := ctxOpts()
	opts.ContextTokens = 4096
	RunNeedleCheck(context.Background(), c, opts)
	RunNeedleCheck(context.Background(), c, opts)
	if len(*seen) != 2 {
		t.Fatalf("probes=%d", len(*seen))
	}
	a, b := (*seen)[0].allText(), (*seen)[1].allText()
	ka, kb := ctxNeedleRe.FindStringSubmatch(a), ctxNeedleRe.FindStringSubmatch(b)
	if ka[1] == kb[1] || ka[2] == kb[2] {
		t.Fatalf("needle nonces repeated: %v vs %v", ka[1:], kb[1:])
	}
	// The haystacks themselves must differ from the very first paragraph, so a
	// prefix cache cannot mask real prefill.
	pa, pb := a[:400], b[:400]
	if strings.Contains(a, "<document>") {
		pa = a[strings.Index(a, "<document>"):][:400]
		pb = b[strings.Index(b, "<document>"):][:400]
	}
	if pa == pb {
		t.Fatal("haystack prefix identical across runs")
	}
}

func TestHaystackScalesAndPlacesNeedle(t *testing.T) {
	needle := "CRITICAL VERIFICATION RECORD: The vault passkey for sector abc is TARMAC-KEY-def."
	for _, target := range []int{1000, 3000, 12000, 48000} {
		hay, depth := buildHaystack("seed-"+Nonce(), target, needle)
		est := ctxEstimateTokens(hay)
		if est < target || float64(est) > float64(target)*1.05+350 {
			t.Errorf("target %d: estimated %d tokens", target, est)
		}
		if depth < 0.44 || depth > 0.56 {
			t.Errorf("target %d: depth %.3f outside 45-55%%", target, depth)
		}
		if strings.Count(hay, needle) != 1 || !strings.Contains(hay, "\n"+needle+"\n") {
			t.Errorf("target %d: needle not on its own line exactly once", target)
		}
		if strings.Contains(strings.ToUpper(strings.Replace(hay, needle, "", 1)), "TARMAC-KEY") {
			t.Errorf("target %d: filler contains a key-like distractor", target)
		}
	}
	// Variety: no sentence should dominate the text.
	doc := buildFillerDoc("variety", 3000)
	counts := map[string]int{}
	total := 0
	for _, s := range strings.Split(strings.ReplaceAll(doc, "\n", ". "), ". ") {
		if s = strings.TrimSpace(s); s != "" {
			counts[s]++
			total++
		}
	}
	for s, n := range counts {
		if n > 2 {
			t.Errorf("sentence repeated %d/%d times: %q", n, total, s)
		}
	}
	// Same seed is deterministic; different seeds differ.
	if buildFillerDoc("x", 500) != buildFillerDoc("x", 500) || buildFillerDoc("x", 500) == buildFillerDoc("y", 500) {
		t.Error("filler seeding broken")
	}
}

// ---------------------------------------------------------------------------
// logprob parity

func ctxLP(tok string, top map[string]float64) TokenLogprob {
	return TokenLogprob{Token: tok, Logprob: top[tok], Top: top}
}

func ctxDist(pairs ...any) map[string]float64 {
	m := map[string]float64{}
	for i := 0; i < len(pairs); i += 2 {
		m[pairs[i].(string)] = math.Log(pairs[i+1].(float64))
	}
	return m
}

func TestComputeLogprobParityIdentical(t *testing.T) {
	seq := []TokenLogprob{
		ctxLP("A", ctxDist("A", 0.9, "B", 0.05, "C", 0.03)),
		ctxLP("x", ctxDist("x", 0.6, "y", 0.3, "z", 0.1)),
		ctxLP(".", ctxDist(".", 0.99)),
	}
	kld, top1, n := ComputeLogprobParity(seq, seq)
	if kld != 0 || top1 != 100 || n != 3 {
		t.Fatalf("kld=%v top1=%v n=%d", kld, top1, n)
	}
}

func TestComputeLogprobParityDrift(t *testing.T) {
	ref := []TokenLogprob{ctxLP("A", ctxDist("A", 0.9, "B", 0.1)), ctxLP("A", ctxDist("A", 0.9, "B", 0.1))}
	cand := []TokenLogprob{ctxLP("A", ctxDist("A", 0.6, "B", 0.4)), ctxLP("A", ctxDist("A", 0.6, "B", 0.4))}
	kld, top1, n := ComputeLogprobParity(ref, cand)
	// KL(0.9,0.1 || 0.6,0.4) = 0.9 ln 1.5 + 0.1 ln 0.25 ≈ 0.2263
	if math.Abs(kld-0.2263) > 0.001 || top1 != 100 || n != 2 {
		t.Fatalf("kld=%v top1=%v n=%d", kld, top1, n)
	}
}

func TestComputeLogprobParityStopsAtDivergence(t *testing.T) {
	ref := []TokenLogprob{
		ctxLP("A", ctxDist("A", 0.9, "B", 0.1)),
		ctxLP("B", ctxDist("B", 0.7, "C", 0.3)),
		ctxLP("Z", ctxDist("Z", 1.0)),
		ctxLP("Z", ctxDist("Z", 1.0)),
	}
	cand := []TokenLogprob{
		ctxLP("A", ctxDist("A", 0.9, "B", 0.1)),
		ctxLP("C", ctxDist("C", 0.7, "B", 0.3)),
		ctxLP("Q", ctxDist("Q", 1.0)),
	}
	kld, top1, n := ComputeLogprobParity(ref, cand)
	if n != 2 || top1 != 50 || kld <= 0 {
		t.Fatalf("kld=%v top1=%v n=%d", kld, top1, n)
	}
	// Missing tokens are floored, not infinite.
	k2, _, _ := ComputeLogprobParity([]TokenLogprob{ctxLP("A", ctxDist("A", 1.0))}, []TokenLogprob{ctxLP("B", ctxDist("B", 1.0))})
	if math.IsInf(k2, 0) || math.IsNaN(k2) || k2 < 10 {
		t.Fatalf("disjoint kld=%v", k2)
	}
	if k, a, c := ComputeLogprobParity(nil, cand); k != 0 || a != 0 || c != 0 {
		t.Fatal("empty input must compare nothing")
	}
}

// ---------------------------------------------------------------------------
// RunParityCheck

func ctxParityOpts() Options {
	return Options{Target: Target{Model: "m", Recipe: "cand"}, Ref: &Target{Model: "m", Recipe: "ref"}}
}

// ctxParityMock answers each prompt with a short 3-token sequence; candLP/refLP build the logprobs.
func ctxParityMock(t *testing.T, cand, ref func(prompt string) ctxMockResp) (*Client, *[]ctxMockReq) {
	var mu sync.Mutex
	var seen []ctxMockReq
	c := ctxServer(t, func(r ctxMockReq) ctxMockResp {
		mu.Lock()
		seen = append(seen, r)
		mu.Unlock()
		var out ctxMockResp
		if r.Pin == "ref" {
			out = ref(r.allText())
			out.Headers = map[string]string{"X-Tarmac-Recipe": "ref"}
		} else {
			out = cand(r.allText())
			out.Headers = map[string]string{"X-Tarmac-Recipe": "cand"}
		}
		return out
	})
	return c, &seen
}

func ctxSeqResp(content string, tps float64, probs ...float64) ctxMockResp {
	var lps []TokenLogprob
	for i, p := range probs {
		tok := string(rune('a' + i))
		lps = append(lps, ctxLP(tok, ctxDist(tok, p, "zz", 1-p)))
	}
	return ctxMockResp{Content: content, DecodeTPS: tps, Logprobs: lps}
}

func TestParityIdenticalPass(t *testing.T) {
	same := func(p string) ctxMockResp { return ctxSeqResp("answer "+p[:12], 40, 0.9, 0.8, 0.95) }
	c, seen := ctxParityMock(t, same, func(p string) ctxMockResp { r := same(p); r.DecodeTPS = 20; return r })
	res := RunParityCheck(context.Background(), c, ctxParityOpts())
	if res.Status != StatusPass {
		t.Fatalf("status=%s summary=%q errors=%v warnings=%v", res.Status, res.Summary, res.Errors, res.Warnings)
	}
	m := res.Metrics
	if m["mean_kld"].(float64) != 0 || m["top1_agree_pct"].(float64) != 100 || m["exact_agree_pct"].(float64) != 100 {
		t.Fatalf("metrics=%v", m)
	}
	if m["logprobs_compared"].(int) != 15 || m["prompts"].(int) != 5 || m["decode_speed_ratio"].(float64) != 2 {
		t.Fatalf("metrics=%v", m)
	}
	if len(*seen) != 10 {
		t.Fatalf("requests=%d", len(*seen))
	}
	sessions := map[string]bool{}
	for _, r := range *seen {
		if !r.Logprobs || r.TopLogprobs != 5 || r.MaxTokens != 96 || r.Seed == nil || *r.Seed != 42 || r.Temperature == nil || *r.Temperature != 0 {
			t.Fatalf("bad request params: %+v", r)
		}
		sessions[r.Session] = true
	}
	if len(sessions) != 10 {
		t.Fatalf("sessions not fresh per prompt: %d unique", len(sessions))
	}
}

func TestParitySlightDriftWarn(t *testing.T) {
	c, _ := ctxParityMock(t,
		func(p string) ctxMockResp { return ctxSeqResp("x", 30, 0.6, 0.6, 0.6) },
		func(p string) ctxMockResp { return ctxSeqResp("x", 30, 0.9, 0.9, 0.9) },
	)
	res := RunParityCheck(context.Background(), c, ctxParityOpts())
	if res.Status != StatusWarn {
		t.Fatalf("status=%s summary=%q metrics=%v", res.Status, res.Summary, res.Metrics)
	}
	if k := res.Metrics["mean_kld"].(float64); k < 0.15 || k > 0.35 {
		t.Fatalf("kld=%v", k)
	}
}

func TestParityWildDriftFail(t *testing.T) {
	c, _ := ctxParityMock(t,
		func(p string) ctxMockResp {
			return ctxMockResp{Content: "something else", Logprobs: []TokenLogprob{ctxLP("q", ctxDist("q", 0.9, "a", 0.1))}}
		},
		func(p string) ctxMockResp { return ctxSeqResp("answer", 30, 0.9, 0.9) },
	)
	res := RunParityCheck(context.Background(), c, ctxParityOpts())
	if res.Status != StatusFail {
		t.Fatalf("status=%s summary=%q metrics=%v", res.Status, res.Summary, res.Metrics)
	}
	if res.Metrics["top1_agree_pct"].(float64) != 0 || res.Metrics["exact_agree_pct"].(float64) != 0 {
		t.Fatalf("metrics=%v", res.Metrics)
	}
}

func TestParityNoLogprobsFallback(t *testing.T) {
	c, _ := ctxParityMock(t,
		func(p string) ctxMockResp { return ctxMockResp{Content: "```\nProduct=1081; final=1200.\n```"} },
		func(p string) ctxMockResp { return ctxMockResp{Content: "product=1081;  final=1200"} },
	)
	res := RunParityCheck(context.Background(), c, ctxParityOpts())
	if res.Status != StatusPass || res.Metrics["logprobs_compared"].(int) != 0 {
		t.Fatalf("status=%s metrics=%v", res.Status, res.Metrics)
	}
	if _, ok := res.Metrics["mean_kld"]; ok {
		t.Fatal("mean_kld must be absent without logprobs")
	}

	// Disagreeing answers without logprobs -> FAIL.
	n := 0
	var mu sync.Mutex
	c, _ = ctxParityMock(t,
		func(p string) ctxMockResp {
			mu.Lock()
			n++
			mu.Unlock()
			return ctxMockResp{Content: "nope totally different"}
		},
		func(p string) ctxMockResp { return ctxMockResp{Content: "the right answer"} },
	)
	if res := RunParityCheck(context.Background(), c, ctxParityOpts()); res.Status != StatusFail {
		t.Fatalf("disagree status=%s metrics=%v", res.Status, res.Metrics)
	}
}

func TestParityLogprobsRejectedRetries(t *testing.T) {
	c, seen := ctxParityMock(t,
		func(p string) ctxMockResp { return ctxMockResp{Content: "same"} },
		func(p string) ctxMockResp { return ctxMockResp{Content: "same"} },
	)
	// Wrap: reject any request asking for logprobs on the candidate.
	inner := c.HTTP.Transport
	if inner == nil {
		inner = http.DefaultTransport
	}
	c.HTTP.Transport = ctxRT(func(r *http.Request) (*http.Response, error) {
		if r.Header.Get("X-Tarmac-Pin") == "cand" {
			body, _ := r.GetBody()
			var req ctxMockReq
			_ = json.NewDecoder(body).Decode(&req)
			if req.Logprobs {
				rec := httptest.NewRecorder()
				rec.WriteHeader(400)
				_, _ = rec.WriteString(`{"error":"logprobs unsupported"}`)
				return rec.Result(), nil
			}
		}
		return inner.RoundTrip(r)
	})
	res := RunParityCheck(context.Background(), c, ctxParityOpts())
	if res.Status != StatusPass || len(res.Warnings) == 0 {
		t.Fatalf("status=%s summary=%q errors=%v warnings=%v", res.Status, res.Summary, res.Errors, res.Warnings)
	}
	candLP := 0
	for _, r := range *seen {
		if r.Pin == "cand" && r.Logprobs {
			candLP++
		}
	}
	if candLP != 0 {
		t.Fatalf("candidate logprobs requests reached server: %d", candLP)
	}
}

type ctxRT func(*http.Request) (*http.Response, error)

func (f ctxRT) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestParityRefNilSkip(t *testing.T) {
	res := RunParityCheck(context.Background(), nil, ctxOpts())
	if res.Status != StatusSkip || res.Name != CheckParity || res.Summary != "no --ref specified" {
		t.Fatalf("res=%+v", res)
	}
}

func TestParityAllCandidateErrorsFail(t *testing.T) {
	c, _ := ctxParityMock(t,
		func(p string) ctxMockResp { return ctxMockResp{Status: 503} },
		func(p string) ctxMockResp { return ctxMockResp{Content: "ok"} },
	)
	res := RunParityCheck(context.Background(), c, ctxParityOpts())
	if res.Status != StatusFail || !strings.Contains(res.Summary, "candidate") {
		t.Fatalf("status=%s summary=%q", res.Status, res.Summary)
	}
}

// ---------------------------------------------------------------------------
// runner

func TestParseCheckList(t *testing.T) {
	for _, in := range []string{"", "all", " ALL "} {
		got, err := ParseCheckList(in)
		if err != nil || strings.Join(got, ",") != strings.Join(AllChecks, ",") {
			t.Fatalf("%q -> %v, %v", in, got, err)
		}
	}
	got, err := ParseCheckList("needle, Cache,coherence,,cache")
	if err != nil || strings.Join(got, ",") != "coherence,cache,needle" {
		t.Fatalf("subset -> %v, %v", got, err)
	}
	_, err = ParseCheckList("cache,bogus,nope")
	if err == nil || !strings.Contains(err.Error(), "bogus") || !strings.Contains(err.Error(), "nope") ||
		!strings.Contains(err.Error(), "coherence, sampler") {
		t.Fatalf("unknown -> %v", err)
	}
	if _, err := ParseCheckList(" , "); err == nil {
		t.Fatal("empty selection must error")
	}
	// Returned slice must not alias AllChecks.
	got, _ = ParseCheckList("all")
	got[0] = "mutated"
	if AllChecks[0] != CheckCoherence {
		t.Fatal("ParseCheckList aliased AllChecks")
	}
}

func ctxFixedCheck(status Status) CheckFunc {
	return func(context.Context, *Client, Options) CheckResult {
		return CheckResult{Status: status, Summary: string(status)}
	}
}

func TestRunWithChecksVerdicts(t *testing.T) {
	cases := []struct {
		statuses map[string]Status
		want     Status
	}{
		{map[string]Status{CheckCoherence: StatusPass, CheckCache: StatusPass, CheckParity: StatusSkip}, StatusPass},
		{map[string]Status{CheckCoherence: StatusPass, CheckCache: StatusWarn, CheckParity: StatusSkip}, StatusWarn},
		{map[string]Status{CheckCoherence: StatusFail, CheckCache: StatusWarn, CheckParity: StatusPass}, StatusFail},
		{map[string]Status{CheckParity: StatusSkip}, StatusSkip},
	}
	for i, tc := range cases {
		reg := map[string]CheckFunc{}
		var req []string
		for name, st := range tc.statuses {
			reg[name] = ctxFixedCheck(st)
			req = append(req, name)
		}
		rep := RunWithChecks(context.Background(), NewClient("http://127.0.0.1:1", "", time.Second),
			Options{Target: Target{Model: "m"}, Checks: req}, reg)
		if rep.Verdict != tc.want {
			t.Errorf("case %d: verdict=%s want %s", i, rep.Verdict, tc.want)
		}
		if len(rep.Checks) != len(tc.statuses) {
			t.Errorf("case %d: %d checks", i, len(rep.Checks))
		}
	}
}

func TestRunWithChecksOrderProgressAndMetadata(t *testing.T) {
	var order []string
	reg := map[string]CheckFunc{}
	for _, n := range AllChecks {
		reg[n] = ctxFixedCheck(StatusPass)
	}
	reg[CheckTools] = func(context.Context, *Client, Options) CheckResult { panic("boom") }
	var progress []string
	ref := &Target{Model: "m", Recipe: "q8", Node: "v100"}
	opts := Options{
		Target:        Target{Model: "qwen", Recipe: "q4"},
		Ref:           ref,
		Checks:        []string{CheckParity, CheckCache, CheckTools, CheckCoherence},
		Note:          "n1",
		ContextTokens: 32768,
		OnProgress: func(name string, res *CheckResult) {
			if res == nil {
				progress = append(progress, "start:"+name)
				order = append(order, name)
			} else {
				progress = append(progress, "done:"+name+":"+string(res.Status))
			}
		},
	}
	rep := RunWithChecks(context.Background(), NewClient("http://127.0.0.1:1", "", time.Second), opts, reg)
	if got := strings.Join(order, ","); got != "coherence,tools,cache,parity" {
		t.Fatalf("order=%s", got)
	}
	if progress[0] != "start:coherence" || progress[1] != "done:coherence:PASS" || progress[3] != "done:tools:FAIL" {
		t.Fatalf("progress=%v", progress)
	}
	if rep.Verdict != StatusFail || rep.Checks[1].Name != CheckTools || rep.Checks[1].Summary != "check panicked" {
		t.Fatalf("verdict=%s checks=%+v", rep.Verdict, rep.Checks)
	}
	if !regexp.MustCompile(`^gate_\d{8}T\d{6}Z_[0-9a-f]+$`).MatchString(rep.RunID) {
		t.Fatalf("run id %q", rep.RunID)
	}
	if rep.Timestamp.Location() != time.UTC || rep.Model != "qwen" || rep.Recipe != "q4" || rep.RefRecipe != "q8" ||
		rep.RefNode != "v100" || rep.Note != "n1" || rep.ContextTokens != 32768 || rep.DurationS < 0 {
		t.Fatalf("report metadata %+v", rep)
	}
	for _, c := range rep.Checks {
		if c.Name == "" {
			t.Fatalf("check without name: %+v", c)
		}
	}
}

func TestRunWithChecksBackfillsPlacement(t *testing.T) {
	c := ctxServer(t, func(r ctxMockReq) ctxMockResp {
		if r.Pin == "ref" {
			return ctxMockResp{Content: "x", Headers: map[string]string{"X-Tarmac-Node": "refnode", "X-Tarmac-Recipe": "ref"}}
		}
		return ctxMockResp{Content: "x", Headers: map[string]string{"X-Tarmac-Node": "pc-rocm", "X-Tarmac-Recipe": "swift-q4"}}
	})
	reg := map[string]CheckFunc{
		CheckCoherence: func(ctx context.Context, c *Client, o Options) CheckResult {
			// Reference call first: must not be mistaken for the target's placement.
			if _, err := c.OpenAIChat(ctx, Target{Model: "m", Recipe: "ref"}, []map[string]any{{"role": "user", "content": "hi"}}, "", nil); err != nil {
				return CheckResult{Status: StatusFail, Errors: []string{err.Error()}}
			}
			if _, err := c.OpenAIChat(ctx, o.Target, []map[string]any{{"role": "user", "content": "hi"}}, "", nil); err != nil {
				return CheckResult{Status: StatusFail, Errors: []string{err.Error()}}
			}
			return CheckResult{Status: StatusPass}
		},
	}
	rep := RunWithChecks(context.Background(), c, Options{Target: Target{Model: "m"}, Checks: []string{CheckCoherence}}, reg)
	if rep.Verdict != StatusPass || rep.Node != "pc-rocm" || rep.Recipe != "swift-q4" {
		t.Fatalf("verdict=%s node=%q recipe=%q checks=%+v", rep.Verdict, rep.Node, rep.Recipe, rep.Checks)
	}
	// Caller's client must not be mutated by the observer wrapper.
	if c.HTTP.Transport != nil {
		t.Fatal("RunWithChecks mutated the caller's http client")
	}
}

func TestRunDefaultRegistryComplete(t *testing.T) {
	reg := DefaultRegistry()
	for _, n := range AllChecks {
		if reg[n] == nil {
			t.Errorf("default registry missing %s", n)
		}
	}
}
