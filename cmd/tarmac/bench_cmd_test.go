package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/types"
)

// benchMock is a fake coordinator: /v1/tarmac/status plus streaming
// /v1/chat/completions that answers with llama.cpp timings or OpenAI
// usage-only SSE chunks per recipe.
type benchMock struct {
	t          *testing.T
	statusCode int // 0 = 200
	usageOnly  map[string]bool
	failRecipe map[string]bool
	prefill    map[string]float64 // recipe -> timings.prompt_per_second
	decode     map[string]float64 // recipe -> timings.predicted_per_second
	waitFor    int                // measured requests block until this many are in flight
	tokenDelay time.Duration

	mu          sync.Mutex
	statusCalls int
	pins        []string
	sessions    []string
	priorities  []string
	auth        []string
	measured    int
	inflight    int
	maxInflight int
	cond        *sync.Cond
}

func newBenchMock(t *testing.T) *benchMock {
	m := &benchMock{
		t:          t,
		usageOnly:  map[string]bool{},
		failRecipe: map[string]bool{},
		prefill:    map[string]float64{"r-a": 5000, "r-b": 3100.4, "r-c": 7777},
		decode:     map[string]float64{"r-a": 42.4, "r-b": 0.3, "r-c": 88.6},
		tokenDelay: time.Millisecond,
	}
	m.cond = sync.NewCond(&m.mu)
	return m
}

func benchMockSnapshot() scheduler.StatusSnapshot {
	return scheduler.StatusSnapshot{Nodes: []scheduler.NodeStatusSummary{
		{ID: "n1", Health: types.NodeHealthy, Recipes: []string{"other", "r-a", "r-b"}, Instances: []scheduler.InstanceStatusSummary{
			{Recipe: "r-a", Model: "qwen4", Status: types.InstanceReady},
			{Recipe: "other", Model: "gemma", Status: types.InstanceReady},
		}},
		{ID: "n2", Health: types.NodeHealthy, Recipes: []string{"r-c"}, Instances: []scheduler.InstanceStatusSummary{
			{Recipe: "r-c", Model: "qwen4", Status: types.InstanceReady},
		}},
		{ID: "n3", Health: types.NodeOffline, Recipes: []string{"r-a"}, Instances: []scheduler.InstanceStatusSummary{
			{Recipe: "r-a", Model: "qwen4", Status: types.InstanceReady},
		}},
	}}
}

func (m *benchMock) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/v1/tarmac/status":
		m.mu.Lock()
		m.statusCalls++
		code := m.statusCode
		m.mu.Unlock()
		if code != 0 {
			http.Error(w, `{"error":"admin scope required"}`, code)
			return
		}
		_ = json.NewEncoder(w).Encode(benchMockSnapshot())
	case "/v1/chat/completions":
		m.chat(w, r)
	default:
		http.NotFound(w, r)
	}
}

func (m *benchMock) chat(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Model         string  `json:"model"`
		Stream        bool    `json:"stream"`
		Temperature   float64 `json:"temperature"`
		MaxTokens     int     `json:"max_tokens"`
		StreamOptions struct {
			IncludeUsage bool `json:"include_usage"`
		} `json:"stream_options"`
		Messages []struct {
			Content string `json:"content"`
		} `json:"messages"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		http.Error(w, err.Error(), 400)
		return
	}
	if !body.Stream || body.Temperature != 0 || !body.StreamOptions.IncludeUsage || body.MaxTokens < 1 || body.Model == "" || len(body.Messages) != 1 {
		m.t.Errorf("bad bench request body: %+v", body)
	}
	pin := r.Header.Get("X-Tarmac-Pin")
	measured := body.MaxTokens > 1

	m.mu.Lock()
	m.pins = append(m.pins, pin)
	m.sessions = append(m.sessions, r.Header.Get("X-Tarmac-Session"))
	m.priorities = append(m.priorities, r.Header.Get("X-Tarmac-Priority"))
	m.auth = append(m.auth, r.Header.Get("Authorization"))
	m.inflight++
	if m.inflight > m.maxInflight {
		m.maxInflight = m.inflight
	}
	if measured {
		m.measured++
	}
	if measured && m.waitFor > 0 {
		deadline := time.Now().Add(2 * time.Second)
		m.cond.Broadcast()
		for m.inflight < m.waitFor && time.Now().Before(deadline) {
			go func() { time.Sleep(20 * time.Millisecond); m.cond.Broadcast() }()
			m.cond.Wait()
		}
	}
	m.mu.Unlock()
	defer func() {
		m.mu.Lock()
		m.inflight--
		m.mu.Unlock()
	}()

	recipe, node, _ := strings.Cut(pin, "@")
	if pin == "" {
		recipe, node = "r-a", "n1"
	}
	if m.failRecipe[recipe] {
		http.Error(w, `{"error":"engine exploded"}`, http.StatusBadGateway)
		return
	}
	w.Header().Set("X-Tarmac-Node", node)
	w.Header().Set("X-Tarmac-Recipe", recipe)
	w.Header().Set("Content-Type", "text/event-stream")
	fl := w.(http.Flusher)
	send := func(v any) {
		b, _ := json.Marshal(v)
		fmt.Fprintf(w, "data: %s\n\n", b)
		fl.Flush()
	}
	send(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"role": "assistant", "content": ""}}}})
	time.Sleep(3 * time.Millisecond) // "prefill"
	for i := 1; i <= body.MaxTokens; i++ {
		send(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"content": fmt.Sprintf("%d\n", i)}}}})
		time.Sleep(m.tokenDelay)
	}
	usage := map[string]any{"prompt_tokens": 2000, "completion_tokens": body.MaxTokens}
	if m.usageOnly[recipe] {
		send(map[string]any{"choices": []any{}, "usage": usage})
	} else {
		send(map[string]any{
			"choices": []any{map[string]any{"delta": map[string]any{}, "finish_reason": "length"}},
			"timings": map[string]any{
				"prompt_n": 2000, "prompt_ms": 2000 / m.prefill[recipe] * 1000, "prompt_per_second": m.prefill[recipe],
				"predicted_n": body.MaxTokens, "predicted_ms": float64(body.MaxTokens) / m.decode[recipe] * 1000,
				"predicted_per_second": m.decode[recipe], "cache_n": 0,
			},
		})
		send(map[string]any{"choices": []any{}, "usage": usage})
	}
	fmt.Fprint(w, "data: [DONE]\n\n")
	fl.Flush()
}

func benchTestRun(t *testing.T, m *benchMock, args ...string) (benchReport, string, error) {
	t.Helper()
	srv := httptest.NewServer(m)
	t.Cleanup(srv.Close)
	t.Setenv("TARMAC_KEY", "test-key")
	t.Setenv("TARMAC_KEY_FILE", "")
	t.Setenv("TARMAC_URL", "")
	var out, errb bytes.Buffer
	full := append([]string{"--url", srv.URL, "--output-tokens", "12", "--prompt-tokens", "256"}, args...)
	err := runBenchTo(full, &out, &errb)
	var rep benchReport
	for _, a := range args {
		if a == "--json" {
			if jerr := json.Unmarshal(out.Bytes(), &rep); jerr != nil {
				t.Fatalf("json output: %v\n%s", jerr, out.String())
			}
		}
	}
	return rep, out.String() + errb.String(), err
}

func TestBenchSingleTargetTimings(t *testing.T) {
	m := newBenchMock(t)
	rep, out, err := benchTestRun(t, m, "--model", "qwen4", "--recipe", "r-a", "--node", "n1", "--json")
	if err != nil {
		t.Fatalf("runBench: %v\n%s", err, out)
	}
	if m.statusCalls != 0 {
		t.Fatalf("status queried %d times with an explicit recipe@node", m.statusCalls)
	}
	if len(rep.Results) != 1 {
		t.Fatalf("results = %d, want 1", len(rep.Results))
	}
	r := rep.Results[0]
	if r.Node != "n1" || r.Recipe != "r-a" || r.Pin != "r-a@n1" || r.Status != "ok" || r.OKRuns != 2 {
		t.Fatalf("result = %+v", r)
	}
	if r.PrefillTPS != 5000 || r.DecodeTPS != 42.4 || r.AggTPS != 42.4 {
		t.Fatalf("rates = prefill %v decode %v agg %v, want engine timings 5000/42.4/42.4", r.PrefillTPS, r.DecodeTPS, r.AggTPS)
	}
	if r.TTFTS <= 0 || r.LoadS <= 0 || r.PromptTokens != 2000 || r.OutputTokens != 12 {
		t.Fatalf("ttft %v load %v prompt %d out %d", r.TTFTS, r.LoadS, r.PromptTokens, r.OutputTokens)
	}
	// warmup + 2 runs, all pinned, interactive, authenticated, unique sessions.
	if len(m.pins) != 3 {
		t.Fatalf("requests = %d, want 3 (warmup + 2 runs)", len(m.pins))
	}
	seen := map[string]bool{}
	for i := range m.pins {
		if m.pins[i] != "r-a@n1" || m.priorities[i] != "interactive" || m.auth[i] != "Bearer test-key" {
			t.Fatalf("request %d headers: pin=%q prio=%q auth=%q", i, m.pins[i], m.priorities[i], m.auth[i])
		}
		if m.sessions[i] == "" || seen[m.sessions[i]] {
			t.Fatalf("session %q not unique", m.sessions[i])
		}
		seen[m.sessions[i]] = true
	}
}

func TestBenchDiscoveryMultiTargetUsageOnly(t *testing.T) {
	m := newBenchMock(t)
	m.usageOnly["r-a"], m.usageOnly["r-c"] = true, true
	_, out, err := benchTestRun(t, m, "--model", "qwen4", "--runs", "1", "--warmup=false")
	if err != nil {
		t.Fatalf("runBench: %v\n%s", err, out)
	}
	if m.statusCalls != 1 {
		t.Fatalf("status calls = %d", m.statusCalls)
	}
	// n3 is offline, "other" serves gemma: only n1/r-a and n2/r-c.
	if got := strings.Join(m.pins, ","); got != "r-a@n1,r-c@n2" {
		t.Fatalf("pins = %s", got)
	}
	for _, want := range []string{"NODE", "RECIPE", "TTFT", "PREFILL t/s", "DECODE t/s", "AGG t/s", "STATUS", "n1", "r-a", "n2", "r-c"} {
		if !strings.Contains(out, want) {
			t.Fatalf("table missing %q:\n%s", want, out)
		}
	}
	// usage-only fallback must still produce rates.
	rep, _, err := benchTestRun(t, m, "--model", "qwen4", "--runs", "1", "--warmup=false", "--json")
	if err != nil {
		t.Fatal(err)
	}
	if len(rep.Results) != 2 {
		t.Fatalf("results = %d", len(rep.Results))
	}
	for _, r := range rep.Results {
		if r.Status != "ok" || r.PrefillTPS <= 0 || r.DecodeTPS <= 0 || r.AggTPS <= 0 || r.LoadS != 0 {
			t.Fatalf("usage-only result: %+v", r)
		}
		if r.RunDetails[0].Streams[0].RateSource != "usage" {
			t.Fatalf("rate source = %q", r.RunDetails[0].Streams[0].RateSource)
		}
		// prompt 2000 tokens over a few ms TTFT is far above any timings value.
		if r.PrefillTPS == m.prefill[r.Recipe] {
			t.Fatalf("usage-only run used timings value")
		}
	}
}

func TestBenchNodeFilterAndRecipeDiscovery(t *testing.T) {
	m := newBenchMock(t)
	if _, out, err := benchTestRun(t, m, "--model", "qwen4", "--node", "n2", "--runs", "1", "--warmup=false"); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if got := strings.Join(m.pins, ","); got != "r-c@n2" {
		t.Fatalf("pins = %s", got)
	}
	m2 := newBenchMock(t)
	if _, out, err := benchTestRun(t, m2, "--model", "qwen4", "--recipe", "r-a", "--runs", "1", "--warmup=false"); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if got := strings.Join(m2.pins, ","); got != "r-a@n1" {
		t.Fatalf("pins = %s (offline n3 must be skipped)", got)
	}
	m3 := newBenchMock(t)
	if _, _, err := benchTestRun(t, m3, "--model", "qwen4", "--recipe", "nope"); err == nil {
		t.Fatal("unknown recipe should fail")
	}
}

func TestBenchConcurrency2(t *testing.T) {
	m := newBenchMock(t)
	m.waitFor = 2
	m.tokenDelay = 2 * time.Millisecond
	rep, out, err := benchTestRun(t, m, "--model", "qwen4", "--recipe", "r-c", "--node", "n2", "--concurrency", "2", "--runs", "1", "--json")
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if m.maxInflight != 2 {
		t.Fatalf("max in-flight = %d, want 2", m.maxInflight)
	}
	if m.measured != 2 {
		t.Fatalf("measured streams = %d, want 2", m.measured)
	}
	r := rep.Results[0]
	if r.Concurrency != 2 || len(r.RunDetails) != 1 || len(r.RunDetails[0].Streams) != 2 || r.RunDetails[0].OKStreams != 2 {
		t.Fatalf("result = %+v", r)
	}
	if r.DecodeTPS != 88.6 {
		t.Fatalf("per-slot decode = %v, want 88.6", r.DecodeTPS)
	}
	// Aggregate = both streams' tokens over the shared wall window.
	if r.AggTPS <= 0 {
		t.Fatalf("agg = %v", r.AggTPS)
	}
}

func TestBenchUnpinnedFallbackWithoutAdmin(t *testing.T) {
	m := newBenchMock(t)
	m.statusCode = http.StatusForbidden
	rep, out, err := benchTestRun(t, m, "--model", "qwen4", "--runs", "1", "--json")
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if !strings.Contains(out, "unpinned") {
		t.Fatalf("missing fallback note:\n%s", out)
	}
	for _, p := range m.pins {
		if p != "" {
			t.Fatalf("unpinned run sent pin %q", p)
		}
	}
	if len(rep.Results) != 1 || rep.Results[0].Pin != "" || rep.Results[0].Node != "n1" || rep.Results[0].Recipe != "r-a" {
		t.Fatalf("result = %+v (placement should come from response headers)", rep.Results)
	}
}

func TestBenchFailingTarget(t *testing.T) {
	m := newBenchMock(t)
	m.failRecipe["r-c"] = true
	_, out, err := benchTestRun(t, m, "--model", "qwen4", "--runs", "1")
	if err != nil {
		t.Fatalf("one healthy target should not fail the command: %v", err)
	}
	if !strings.Contains(out, "error: warmup: HTTP 502") {
		t.Fatalf("missing error status:\n%s", out)
	}
	m2 := newBenchMock(t)
	m2.failRecipe["r-a"] = true
	if _, _, err := benchTestRun(t, m2, "--model", "qwen4", "--recipe", "r-a", "--node", "n1", "--warmup=false"); err == nil {
		t.Fatal("all targets failing should return an error")
	}
}

const benchRecipeA = `# Qwen4 on n1 — hand-tuned, keep these comments
recipe: r-a
model: qwen4

capabilities:
  context: 32768   # per slot
  slots: 2
requires:
  devices: ["0000:01:00.0"]
  backend: cuda

# seed values until EWMA calibrates
priors:
  cold_load_s: 18   # measured 12-01
  prefill_tps: 100  # old guess
  decode_tps: 10.5
lifecycle:
  driver: external
telemetry:
  adapter: llamacpp
protocol:
  adapter: llm-api
  upstream: "http://127.0.0.1:8083"
`

const benchRecipeZ = `recipe: r-z
model: qwen4
capabilities: {context: 4096}
requires: {gpu_count: 1}
priors: {prefill_tps: 1, decode_tps: 1}
lifecycle: {driver: external}
telemetry: {adapter: llamacpp}
protocol: {adapter: llm-api}
`

func TestBenchWritePriors(t *testing.T) {
	dir := t.TempDir()
	write := func(rel, s string, mode os.FileMode) string {
		p := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(s), mode); err != nil {
			t.Fatal(err)
		}
		return p
	}
	pa := write("r-a.yaml", benchRecipeA, 0o640)
	pz := write("r-z.yaml", benchRecipeZ, 0o644)
	// r-b is only advertised (not running): discovered through the local recipes dir.
	pb := write("r-b.yml", strings.ReplaceAll(strings.ReplaceAll(benchRecipeA, "r-a", "r-b"), "decode_tps: 10.5", "decode_tps: 3"), 0o644)
	// Per-node layout: only n2's result applies.
	pc := write("n2/r-c.yaml", strings.ReplaceAll(benchRecipeA, "r-a", "r-c"), 0o644)
	write("n9/r-c.yaml", strings.ReplaceAll(strings.ReplaceAll(benchRecipeA, "r-a", "r-c"), "prefill_tps: 100", "prefill_tps: 99"), 0o644)
	write("notes.yaml", "this: is not a recipe\n", 0o644)

	m := newBenchMock(t)
	rep, out, err := benchTestRun(t, m, "--model", "qwen4", "--runs", "1", "--write-priors", dir, "--json")
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if got := strings.Join(m.pins, ","); got != "r-a@n1,r-a@n1,r-b@n1,r-b@n1,r-c@n2,r-c@n2" {
		t.Fatalf("pins = %s", got)
	}

	read := func(p string) string {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	// Byte-exact: only the two numbers change; comments, blank lines, quoting stay.
	wantA := strings.Replace(strings.Replace(benchRecipeA, "prefill_tps: 100  # old guess", "prefill_tps: 5000  # old guess", 1),
		"decode_tps: 10.5", "decode_tps: 42", 1)
	if got := read(pa); got != wantA {
		t.Fatalf("r-a.yaml:\n%s\nwant:\n%s", got, wantA)
	}
	ra, err := config.ParseRecipe([]byte(read(pa)))
	if err != nil || ra.Priors.PrefillTPS != 5000 || ra.Priors.DecodeTPS != 42 || ra.Priors.ColdLoadS != 18 {
		t.Fatalf("parse r-a: %+v %v", ra.Priors, err)
	}
	if st, _ := os.Stat(pa); st.Mode().Perm() != 0o640 {
		t.Fatalf("mode = %v, want 0640", st.Mode().Perm())
	}
	// r-b: prefill 3100.4 -> 3100, decode 0.3 -> floor of 1.
	rb, err := config.ParseRecipe([]byte(read(pb)))
	if err != nil || rb.Priors.PrefillTPS != 3100 || rb.Priors.DecodeTPS != 1 {
		t.Fatalf("parse r-b: %+v %v", rb.Priors, err)
	}
	// n2/r-c from n2's result; n9/r-c untouched (n9 never ran it).
	rc, _ := config.ParseRecipe([]byte(read(pc)))
	if rc.Priors.PrefillTPS != 7777 || rc.Priors.DecodeTPS != 89 {
		t.Fatalf("n2/r-c priors = %+v", rc.Priors)
	}
	if !strings.Contains(read(filepath.Join(dir, "n9/r-c.yaml")), "prefill_tps: 99") {
		t.Fatal("n9/r-c.yaml should be untouched")
	}
	if read(pz) != benchRecipeZ {
		t.Fatal("r-z.yaml (not benchmarked) changed")
	}
	// No temp files left behind.
	_ = filepath.Walk(dir, func(p string, info os.FileInfo, err error) error {
		if err == nil && strings.Contains(filepath.Base(p), ".tmp-") {
			t.Fatalf("leftover temp file %s", p)
		}
		return nil
	})
	if len(rep.PriorUpdates) != 3 {
		t.Fatalf("prior updates = %+v", rep.PriorUpdates)
	}
	for _, u := range rep.PriorUpdates {
		if !u.Changed {
			t.Fatalf("update not applied: %+v", u)
		}
	}

	// Second run: same numbers -> unchanged, and the text summary says so.
	_, out2, err := benchTestRun(t, newBenchMock(t), "--model", "qwen4", "--recipe", "r-a", "--node", "n1", "--runs", "1", "--write-priors", dir)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out2, "unchanged") || read(pa) != wantA {
		t.Fatalf("second run output:\n%s", out2)
	}
}

func TestBenchWritePriorsSummary(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "r-a.yaml")
	if err := os.WriteFile(p, []byte(benchRecipeA), 0o644); err != nil {
		t.Fatal(err)
	}
	_, out, err := benchTestRun(t, newBenchMock(t), "--model", "qwen4", "--recipe", "r-a", "--node", "n1", "--runs", "1", "--write-priors", dir)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "prefill_tps 100 -> 5000 (+4900.0%), decode_tps 10.5 -> 42 (+300.0%)") {
		t.Fatalf("diff summary missing:\n%s", out)
	}
}

func TestBenchSetPriorsYAMLStructural(t *testing.T) {
	// No priors block, flow-style priors, and a missing key all take the AST path.
	noPriors := strings.Replace(benchRecipeA, "priors:\n  cold_load_s: 18   # measured 12-01\n  prefill_tps: 100  # old guess\n  decode_tps: 10.5\n", "", 1)
	cases := map[string]string{
		"missing block": noPriors,
		"flow block":    benchRecipeZ,
		"missing key":   strings.Replace(benchRecipeA, "  decode_tps: 10.5\n", "", 1),
	}
	for name, in := range cases {
		out, err := benchSetPriorsYAML([]byte(in), map[string]int64{"prefill_tps": 1234, "decode_tps": 56})
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		r, err := config.ParseRecipe(out)
		if err != nil {
			t.Fatalf("%s: parse: %v\n%s", name, err, out)
		}
		if r.Priors.PrefillTPS != 1234 || r.Priors.DecodeTPS != 56 {
			t.Fatalf("%s: priors = %+v", name, r.Priors)
		}
		if strings.Contains(in, "hand-tuned") && !strings.Contains(string(out), "# Qwen4 on n1 — hand-tuned, keep these comments") {
			t.Fatalf("%s: head comment lost:\n%s", name, out)
		}
		if strings.Contains(in, "# per slot") && !strings.Contains(string(out), "# per slot") {
			t.Fatalf("%s: inline comment lost:\n%s", name, out)
		}
	}
}

func TestBenchHelpers(t *testing.T) {
	if got := benchMedian([]float64{3, 1, 2}); got != 2 {
		t.Fatalf("median odd = %v", got)
	}
	if got := benchMedian([]float64{4, 1, 2, 3}); got != 2.5 {
		t.Fatalf("median even = %v", got)
	}
	if benchPriorValue(0.2) != 1 || benchPriorValue(41.5) != 42 {
		t.Fatal("benchPriorValue")
	}
	p1, p2 := benchPrompt(2048, "aaaa"), benchPrompt(2048, "bbbb")
	if p1 == p2 || !strings.HasPrefix(p1, "Benchmark run aaaa") {
		t.Fatal("prompts must differ per nonce from the first token")
	}
	if n := len(strings.Fields(p1)); n < 1900 || n > 2100 {
		t.Fatalf("prompt words = %d, want ~2000", n)
	}
	if got := (benchTarget{Node: "n1"}).pin(); got != "@n1" {
		t.Fatalf("node-only pin = %q", got)
	}
	if off := benchOffset([]byte("a: 1\nbé: 22\n"), 2, 5); off != 10 {
		t.Fatalf("offset = %d, want 10 (rune-aware column)", off)
	}
	if _, _, err := benchTestRun(t, newBenchMock(t), "--model", "qwen4", "--runs", "0"); err == nil {
		t.Fatal("--runs 0 should be rejected")
	}
}
