package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"hash/fnv"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"text/tabwriter"
	"time"
	"unicode/utf8"

	"gopkg.in/yaml.v3"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/envelope"
	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/types"
)

// benchOptions holds the parsed `tarmac bench` flags.
type benchOptions struct {
	Model        string
	Recipe       string
	Node         string
	PromptTokens int
	OutputTokens int
	Runs         int
	Concurrency  int
	WritePriors  string
	JSON         bool
	Warmup       bool
	Timeout      time.Duration
}

// benchTarget is one (node, recipe) placement to measure. Both empty means an
// unpinned request that the coordinator places itself.
type benchTarget struct {
	Node   string
	Recipe string
}

// pin renders the X-Tarmac-Pin value ("" for an unpinned target).
func (t benchTarget) pin() string {
	switch {
	case t.Recipe != "" && t.Node != "":
		return t.Recipe + "@" + t.Node
	case t.Recipe != "":
		return t.Recipe
	case t.Node != "":
		return "@" + t.Node
	}
	return ""
}

// benchSample is one measured stream.
type benchSample struct {
	Node          string  `json:"node,omitempty"`
	Recipe        string  `json:"recipe,omitempty"`
	TTFTS         float64 `json:"ttft_s"`
	PrefillTPS    float64 `json:"prefill_tps"`
	DecodeTPS     float64 `json:"decode_tps"`
	PromptTokens  int     `json:"prompt_tokens"`
	CachedTokens  int     `json:"cached_tokens,omitempty"`
	OutputTokens  int     `json:"output_tokens"`
	DurationS     float64 `json:"duration_s"`
	RateSource    string  `json:"rate_source,omitempty"` // timings | usage
	Error         string  `json:"error,omitempty"`
	start         time.Time
	firstTokenAt  time.Time
	lastTokenAt   time.Time
	contentChunks int
}

func (s benchSample) ok() bool { return s.Error == "" }

// benchRun is one batch of Concurrency parallel streams.
type benchRun struct {
	TTFTS      float64       `json:"ttft_s"`
	PrefillTPS float64       `json:"prefill_tps"`
	DecodeTPS  float64       `json:"decode_tps"`
	AggTPS     float64       `json:"agg_tps"`
	OKStreams  int           `json:"ok_streams"`
	Error      string        `json:"error,omitempty"`
	Streams    []benchSample `json:"streams"`
}

func (r benchRun) ok() bool { return r.OKStreams > 0 }

// benchResult is the median summary for one target.
type benchResult struct {
	Node         string     `json:"node"`
	Recipe       string     `json:"recipe"`
	Pin          string     `json:"pin,omitempty"`
	Concurrency  int        `json:"concurrency"`
	LoadS        float64    `json:"load_s,omitempty"` // warm-up request TTFT (includes a cold start when one happened)
	TTFTS        float64    `json:"ttft_s"`
	PrefillTPS   float64    `json:"prefill_tps"`
	DecodeTPS    float64    `json:"decode_tps"` // per slot
	AggTPS       float64    `json:"agg_tps"`    // all slots together
	PromptTokens int        `json:"prompt_tokens"`
	OutputTokens int        `json:"output_tokens"`
	OKRuns       int        `json:"ok_runs"`
	Runs         int        `json:"runs"`
	Status       string     `json:"status"`
	RunDetails   []benchRun `json:"run_details,omitempty"`
}

func (r benchResult) ok() bool { return r.OKRuns > 0 }

// benchPriorUpdate reports one recipe file rewritten (or left alone) by --write-priors.
type benchPriorUpdate struct {
	File       string  `json:"file"`
	Recipe     string  `json:"recipe"`
	OldPrefill float64 `json:"old_prefill_tps"`
	NewPrefill float64 `json:"new_prefill_tps"`
	OldDecode  float64 `json:"old_decode_tps"`
	NewDecode  float64 `json:"new_decode_tps"`
	Changed    bool    `json:"changed"`
}

type benchReport struct {
	Model        string             `json:"model"`
	PromptTokens int                `json:"prompt_tokens_target"`
	OutputTokens int                `json:"output_tokens_target"`
	Runs         int                `json:"runs"`
	Concurrency  int                `json:"concurrency"`
	Note         string             `json:"note,omitempty"`
	Results      []benchResult      `json:"results"`
	PriorUpdates []benchPriorUpdate `json:"prior_updates,omitempty"`
}

// benchHTTP is a streaming-friendly client: no overall timeout (streams can be
// long); each request carries its own context deadline instead.
type benchHTTP struct {
	baseURL string
	token   string
	http    *http.Client
}

func runBench(args []string) error {
	return runBenchTo(args, os.Stdout, os.Stderr)
}

func runBenchTo(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("bench", flag.ContinueOnError)
	fs.SetOutput(stderr)
	u := fs.String("url", "", "coordinator URL (default $TARMAC_URL or http://127.0.0.1:8092)")
	kf := fs.String("key-file", "", "API key file (default $TARMAC_KEY_FILE)")
	var o benchOptions
	fs.StringVar(&o.Model, "model", "", "logical model ID to benchmark (required)")
	fs.StringVar(&o.Recipe, "recipe", "", "only benchmark this recipe")
	fs.StringVar(&o.Node, "node", "", "only benchmark this node")
	fs.IntVar(&o.PromptTokens, "prompt-tokens", 2048, "approximate prompt length in tokens")
	fs.IntVar(&o.OutputTokens, "output-tokens", 128, "tokens to generate per stream (max_tokens)")
	fs.IntVar(&o.Runs, "runs", 2, "measured runs per target (median is reported)")
	fs.IntVar(&o.Concurrency, "concurrency", 1, "parallel streams per run")
	fs.StringVar(&o.WritePriors, "write-priors", "", "recipes dir: update priors.prefill_tps/decode_tps from the results")
	fs.BoolVar(&o.JSON, "json", false, "output JSON")
	fs.BoolVar(&o.Warmup, "warmup", true, "send one tiny request first so cold loads stay out of the measured runs (reported as LOAD)")
	fs.DurationVar(&o.Timeout, "timeout", 15*time.Minute, "per-request timeout")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if o.Model == "" && fs.NArg() > 0 {
		o.Model = fs.Arg(0)
	}
	if o.Model == "" {
		return fmt.Errorf("usage: tarmac bench --model <id> [--recipe NAME] [--node ID] [--prompt-tokens N] [--output-tokens N] [--runs N] [--concurrency N] [--write-priors DIR] [--json]")
	}
	if o.PromptTokens < 1 || o.OutputTokens < 1 || o.Runs < 1 || o.Concurrency < 1 {
		return fmt.Errorf("--prompt-tokens, --output-tokens, --runs and --concurrency must be >= 1")
	}
	if o.Recipe != "" || o.Node != "" {
		if _, _, err := envelope.ParsePin(benchTarget{Node: o.Node, Recipe: o.Recipe}.pin()); err != nil {
			return err
		}
	}

	cli, err := newCLIClient(*u, *kf)
	if err != nil {
		return err
	}
	c := &benchHTTP{baseURL: cli.baseURL, token: cli.token, http: &http.Client{}}

	// Recipe name -> model from the local recipes dir helps discover recipes
	// that are advertised but not running yet.
	var localModels map[string]string
	if o.WritePriors != "" {
		if st, err := os.Stat(o.WritePriors); err != nil || !st.IsDir() {
			return fmt.Errorf("--write-priors %s: not a directory", o.WritePriors)
		}
		localModels = benchLocalRecipeModels(o.WritePriors)
	}

	targets, note, err := benchDiscoverTargets(c, o, localModels)
	if err != nil {
		return err
	}
	if note != "" {
		fmt.Fprintf(stderr, "tarmac bench: %s\n", note)
	}
	if !o.JSON {
		fmt.Fprintf(stdout, "tarmac bench  model=%s  prompt~%d  output=%d  runs=%d  concurrency=%d  targets=%d\n",
			o.Model, o.PromptTokens, o.OutputTokens, o.Runs, o.Concurrency, len(targets))
	}

	report := benchReport{
		Model: o.Model, PromptTokens: o.PromptTokens, OutputTokens: o.OutputTokens,
		Runs: o.Runs, Concurrency: o.Concurrency, Note: note,
	}
	for _, t := range targets {
		if !o.JSON {
			fmt.Fprintf(stderr, "benchmarking %s ...\n", benchTargetLabel(t))
		}
		report.Results = append(report.Results, benchTargetRun(c, o, t))
	}

	var writeErr error
	if o.WritePriors != "" {
		if o.Concurrency > 1 {
			fmt.Fprintf(stderr, "tarmac bench: note: priors come from per-slot rates at concurrency=%d\n", o.Concurrency)
		}
		report.PriorUpdates, writeErr = benchWritePriors(o.WritePriors, report.Results)
	}

	if o.JSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(report); err != nil {
			return err
		}
	} else {
		benchPrintTable(stdout, report.Results)
		if o.WritePriors != "" {
			benchPrintPriorUpdates(stdout, report.PriorUpdates)
		}
	}
	if writeErr != nil {
		return writeErr
	}
	okCount := 0
	for _, r := range report.Results {
		if r.ok() {
			okCount++
		}
	}
	if okCount == 0 {
		return fmt.Errorf("all %d benchmark target(s) failed", len(report.Results))
	}
	return nil
}

func benchTargetLabel(t benchTarget) string {
	if p := t.pin(); p != "" {
		return p
	}
	return "(unpinned)"
}

// ---------------------------------------------------------------------------
// Target discovery

func benchDiscoverTargets(c *benchHTTP, o benchOptions, localModels map[string]string) ([]benchTarget, string, error) {
	if o.Recipe != "" && o.Node != "" {
		return []benchTarget{{Node: o.Node, Recipe: o.Recipe}}, "", nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	var snap scheduler.StatusSnapshot
	if err := c.getJSON(ctx, "/v1/tarmac/status", &snap); err != nil {
		if o.Recipe != "" || o.Node != "" {
			return []benchTarget{{Node: o.Node, Recipe: o.Recipe}},
				fmt.Sprintf("status unavailable (%v); benchmarking pin %s only", err, benchTarget{Node: o.Node, Recipe: o.Recipe}.pin()), nil
		}
		return []benchTarget{{}}, fmt.Sprintf("status unavailable (%v); running one unpinned benchmark", err), nil
	}

	seen := map[benchTarget]bool{}
	var out []benchTarget
	add := func(t benchTarget) {
		if !seen[t] {
			seen[t] = true
			out = append(out, t)
		}
	}
	for _, n := range snap.Nodes {
		if o.Node != "" && n.ID != o.Node {
			continue
		}
		if n.Health == types.NodeOffline {
			continue
		}
		if o.Recipe != "" {
			found := false
			for _, rn := range n.Recipes {
				found = found || rn == o.Recipe
			}
			for _, inst := range n.Instances {
				found = found || inst.Recipe == o.Recipe
			}
			if found {
				add(benchTarget{Node: n.ID, Recipe: o.Recipe})
			}
			continue
		}
		for _, inst := range n.Instances {
			if inst.Model == o.Model {
				add(benchTarget{Node: n.ID, Recipe: inst.Recipe})
			}
		}
		for _, rn := range n.Recipes {
			if localModels[rn] == o.Model {
				add(benchTarget{Node: n.ID, Recipe: rn})
			}
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Node != out[j].Node {
			return out[i].Node < out[j].Node
		}
		return out[i].Recipe < out[j].Recipe
	})
	if len(out) > 0 {
		return out, "", nil
	}
	switch {
	case o.Recipe != "":
		return nil, "", fmt.Errorf("no online node advertises recipe %q", o.Recipe)
	case o.Node != "":
		return []benchTarget{{Node: o.Node}}, fmt.Sprintf("no recipe for %q found on node %s in status; pinning @%s", o.Model, o.Node, o.Node), nil
	}
	return []benchTarget{{}}, fmt.Sprintf("no node is serving %q right now; running one unpinned benchmark (the coordinator picks the placement)", o.Model), nil
}

// benchLocalRecipeModels maps recipe name -> model for every valid recipe in
// dir and its node subdirectories.
func benchLocalRecipeModels(dir string) map[string]string {
	out := map[string]string{}
	for _, f := range benchRecipeFiles(dir) {
		data, err := os.ReadFile(f.path)
		if err != nil {
			continue
		}
		if r, err := config.ParseRecipe(data); err == nil && r.Model != "" {
			out[r.Name] = r.Model
		}
	}
	return out
}

func (c *benchHTTP) getJSON(ctx context.Context, path string, dst any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL+path, nil)
	if err != nil {
		return err
	}
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 32<<20))
	if err != nil {
		return err
	}
	if resp.StatusCode >= 300 {
		return fmt.Errorf("HTTP %d: %s", resp.StatusCode, benchTrim(string(data), 200))
	}
	return json.Unmarshal(data, dst)
}

// ---------------------------------------------------------------------------
// Measurement

func benchTargetRun(c *benchHTTP, o benchOptions, t benchTarget) benchResult {
	res := benchResult{Node: t.Node, Recipe: t.Recipe, Pin: t.pin(), Concurrency: o.Concurrency, Runs: o.Runs}

	if o.Warmup {
		w := c.stream(o, t, "Reply with the single word: ready.", 1)
		if !w.ok() {
			res.Status = "error: warmup: " + benchTrim(w.Error, 120)
			return res
		}
		res.LoadS = benchRound(w.TTFTS, 3)
		benchFillPlacement(&res, w)
	}

	var okRuns []benchRun
	var firstErr string
	for i := 0; i < o.Runs; i++ {
		run := benchBatch(c, o, t)
		res.RunDetails = append(res.RunDetails, run)
		if run.ok() {
			okRuns = append(okRuns, run)
			for _, s := range run.Streams {
				if s.ok() {
					benchFillPlacement(&res, s)
				}
			}
		} else if firstErr == "" {
			firstErr = run.Error
		}
	}
	res.OKRuns = len(okRuns)
	if len(okRuns) == 0 {
		res.Status = "error: " + benchTrim(firstErr, 120)
		return res
	}
	pick := func(f func(benchRun) float64) float64 {
		vals := make([]float64, 0, len(okRuns))
		for _, r := range okRuns {
			vals = append(vals, f(r))
		}
		return benchMedian(vals)
	}
	res.TTFTS = benchRound(pick(func(r benchRun) float64 { return r.TTFTS }), 3)
	res.PrefillTPS = benchRound(pick(func(r benchRun) float64 { return r.PrefillTPS }), 1)
	res.DecodeTPS = benchRound(pick(func(r benchRun) float64 { return r.DecodeTPS }), 2)
	res.AggTPS = benchRound(pick(func(r benchRun) float64 { return r.AggTPS }), 2)
	var pt, ot []float64
	for _, r := range okRuns {
		for _, s := range r.Streams {
			if s.ok() {
				pt = append(pt, float64(s.PromptTokens))
				ot = append(ot, float64(s.OutputTokens))
			}
		}
	}
	res.PromptTokens = int(math.Round(benchMedian(pt)))
	res.OutputTokens = int(math.Round(benchMedian(ot)))
	res.Status = "ok"
	if len(okRuns) < o.Runs {
		res.Status = fmt.Sprintf("ok (%d/%d runs failed)", o.Runs-len(okRuns), o.Runs)
	} else {
		for _, r := range okRuns {
			if r.OKStreams < o.Concurrency {
				res.Status = "ok (some streams failed)"
				break
			}
		}
	}
	return res
}

// benchFillPlacement records the node/recipe the coordinator reported when
// the target did not name them (unpinned or node-only pins).
func benchFillPlacement(res *benchResult, s benchSample) {
	if res.Node == "" && s.Node != "" {
		res.Node = s.Node
	}
	if res.Recipe == "" && s.Recipe != "" {
		res.Recipe = s.Recipe
	}
}

// benchBatch launches Concurrency parallel streams and summarizes them.
func benchBatch(c *benchHTTP, o benchOptions, t benchTarget) benchRun {
	samples := make([]benchSample, o.Concurrency)
	var wg sync.WaitGroup
	for i := range samples {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			samples[i] = c.stream(o, t, benchPrompt(o.PromptTokens, benchNonce()), o.OutputTokens)
		}(i)
	}
	wg.Wait()

	run := benchRun{Streams: samples}
	var ttft, pre, dec []float64
	var firstTok, lastTok time.Time
	decoded := 0
	for _, s := range samples {
		if !s.ok() {
			if run.Error == "" {
				run.Error = s.Error
			}
			continue
		}
		run.OKStreams++
		ttft = append(ttft, s.TTFTS)
		if s.PrefillTPS > 0 {
			pre = append(pre, s.PrefillTPS)
		}
		if s.DecodeTPS > 0 {
			dec = append(dec, s.DecodeTPS)
		}
		if firstTok.IsZero() || s.firstTokenAt.Before(firstTok) {
			firstTok = s.firstTokenAt
		}
		if s.lastTokenAt.After(lastTok) {
			lastTok = s.lastTokenAt
		}
		if s.OutputTokens > 1 {
			decoded += s.OutputTokens - 1
		}
	}
	if run.OKStreams == 0 {
		return run
	}
	run.TTFTS = benchMedian(ttft)
	run.PrefillTPS = benchMedian(pre)
	run.DecodeTPS = benchMedian(dec)
	if run.OKStreams == 1 {
		run.AggTPS = run.DecodeTPS
	} else if win := lastTok.Sub(firstTok).Seconds(); win > 0 && decoded > 0 {
		// Honest aggregate: tokens generated by all streams over the wall-clock
		// window they shared (serialized streams do not get counted N times).
		run.AggTPS = float64(decoded) / win
	} else {
		for _, d := range dec {
			run.AggTPS += d
		}
	}
	return run
}

// benchTimings is llama.cpp's per-request "timings" object (also sent by
// fnfl / Chinook / Strata).
type benchTimings struct {
	PromptN            int     `json:"prompt_n"`
	PromptMS           float64 `json:"prompt_ms"`
	PromptPerSecond    float64 `json:"prompt_per_second"`
	PredictedN         int     `json:"predicted_n"`
	PredictedMS        float64 `json:"predicted_ms"`
	PredictedPerSecond float64 `json:"predicted_per_second"`
	CacheN             int     `json:"cache_n"`
}

type benchChunk struct {
	Choices []struct {
		Delta struct {
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
			Reasoning        string `json:"reasoning"`
		} `json:"delta"`
		Text string `json:"text"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens        int `json:"prompt_tokens"`
		CompletionTokens    int `json:"completion_tokens"`
		PromptTokensDetails *struct {
			CachedTokens int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
	} `json:"usage"`
	Timings *benchTimings   `json:"timings"`
	Error   json.RawMessage `json:"error"`
}

// stream sends one pinned streaming chat completion and measures it.
func (c *benchHTTP) stream(o benchOptions, t benchTarget, prompt string, maxTokens int) benchSample {
	var s benchSample
	body, _ := json.Marshal(map[string]any{
		"model":          o.Model,
		"messages":       []map[string]string{{"role": "user", "content": prompt}},
		"stream":         true,
		"temperature":    0,
		"max_tokens":     maxTokens,
		"stream_options": map[string]bool{"include_usage": true},
	})
	ctx, cancel := context.WithTimeout(context.Background(), o.Timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		s.Error = err.Error()
		return s
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}
	if p := t.pin(); p != "" {
		req.Header.Set(envelope.HeaderPin, p)
	}
	req.Header.Set(envelope.HeaderPriority, "interactive")
	req.Header.Set(envelope.HeaderSession, "tarmac-bench-"+benchNonce())

	s.start = time.Now()
	resp, err := c.http.Do(req)
	if err != nil {
		s.Error = err.Error()
		return s
	}
	defer resp.Body.Close()
	s.Node = resp.Header.Get("X-Tarmac-Node")
	s.Recipe = resp.Header.Get("X-Tarmac-Recipe")
	if resp.StatusCode >= 300 {
		data, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		s.Error = fmt.Sprintf("HTTP %d: %s", resp.StatusCode, benchTrim(strings.TrimSpace(string(data)), 200))
		return s
	}
	if t.pin() != "" {
		if fb := resp.Header.Get("X-Tarmac-Fallback-From"); fb != "" {
			s.Error = fmt.Sprintf("pinned target %s fell back from %s to %s/%s; refusing to mix benchmark speeds", t.pin(), fb, s.Node, s.Recipe)
			return s
		}
		if t.Node != "" && s.Node != "" && s.Node != t.Node {
			s.Error = fmt.Sprintf("pinned node %q routed to %q", t.Node, s.Node)
			return s
		}
		if t.Recipe != "" && s.Recipe != "" && s.Recipe != t.Recipe {
			s.Error = fmt.Sprintf("pinned recipe %q routed to %q", t.Recipe, s.Recipe)
			return s
		}
	}

	var usagePrompt, usageCompletion, usageCached int
	var tim *benchTimings
	rd := bufio.NewReaderSize(resp.Body, 64<<10)
	for {
		line, rerr := rd.ReadBytes('\n')
		line = bytes.TrimSpace(line)
		if bytes.HasPrefix(line, []byte("data:")) {
			payload := bytes.TrimSpace(line[5:])
			if bytes.Equal(payload, []byte("[DONE]")) {
				break
			}
			var ch benchChunk
			if len(payload) > 0 && json.Unmarshal(payload, &ch) == nil {
				if len(ch.Error) > 0 && string(ch.Error) != "null" {
					s.Error = "stream error: " + benchTrim(string(ch.Error), 200)
					return s
				}
				for _, choice := range ch.Choices {
					if choice.Delta.Content != "" || choice.Delta.ReasoningContent != "" || choice.Delta.Reasoning != "" || choice.Text != "" {
						now := time.Now()
						if s.firstTokenAt.IsZero() {
							s.firstTokenAt = now
						}
						s.lastTokenAt = now
						s.contentChunks++
					}
				}
				if ch.Usage != nil {
					usagePrompt, usageCompletion = ch.Usage.PromptTokens, ch.Usage.CompletionTokens
					if ch.Usage.PromptTokensDetails != nil {
						usageCached = ch.Usage.PromptTokensDetails.CachedTokens
					}
				}
				if ch.Timings != nil {
					tim = ch.Timings
				}
			}
		}
		if rerr != nil {
			if !errors.Is(rerr, io.EOF) {
				s.Error = "read stream: " + rerr.Error()
				return s
			}
			break
		}
	}
	end := time.Now()
	s.DurationS = end.Sub(s.start).Seconds()
	if s.firstTokenAt.IsZero() {
		s.Error = "no tokens streamed"
		return s
	}
	s.TTFTS = s.firstTokenAt.Sub(s.start).Seconds()

	s.PromptTokens = usagePrompt
	s.CachedTokens = usageCached
	s.OutputTokens = usageCompletion
	if tim != nil {
		if s.PromptTokens == 0 {
			s.PromptTokens = tim.PromptN + tim.CacheN
		}
		if s.CachedTokens == 0 {
			s.CachedTokens = tim.CacheN
		}
		if s.OutputTokens == 0 {
			s.OutputTokens = tim.PredictedN
		}
	}
	if s.OutputTokens == 0 {
		s.OutputTokens = s.contentChunks
	}

	// Prefill: engine timings first, then prompt tokens over TTFT.
	switch {
	case tim != nil && tim.PromptPerSecond > 0:
		s.PrefillTPS, s.RateSource = tim.PromptPerSecond, "timings"
	case tim != nil && tim.PromptN > 0 && tim.PromptMS > 0:
		s.PrefillTPS, s.RateSource = float64(tim.PromptN)*1000/tim.PromptMS, "timings"
	case s.PromptTokens > s.CachedTokens && s.TTFTS > 0:
		s.PrefillTPS, s.RateSource = float64(s.PromptTokens-s.CachedTokens)/s.TTFTS, "usage"
	}
	// Decode: engine timings first, then (n-1) tokens over first->last token.
	switch {
	case tim != nil && tim.PredictedPerSecond > 0:
		s.DecodeTPS = tim.PredictedPerSecond
	case tim != nil && tim.PredictedN > 0 && tim.PredictedMS > 0:
		s.DecodeTPS = float64(tim.PredictedN) * 1000 / tim.PredictedMS
	default:
		last := s.lastTokenAt
		if s.OutputTokens > s.contentChunks || last.Equal(s.firstTokenAt) {
			last = end // usage chunk may arrive after the final content chunk
		}
		if span := last.Sub(s.firstTokenAt).Seconds(); span > 0 && s.OutputTokens > 1 {
			s.DecodeTPS = float64(s.OutputTokens-1) / span
		}
		if s.RateSource == "" {
			s.RateSource = "usage"
		}
	}
	return s
}

// benchPrompt builds roughly n tokens of plain common-word text, led by a
// unique nonce so no engine prefix cache can serve it, ending in an
// instruction that keeps the model generating until max_tokens.
func benchPrompt(n int, nonce string) string {
	words := [...]string{
		"the", "river", "stone", "light", "green", "window", "market", "quiet", "paper", "garden",
		"house", "north", "small", "water", "table", "summer", "bridge", "yellow", "school", "letter",
		"morning", "forest", "simple", "travel", "cloud", "silver", "orange", "winter", "music", "street",
		"basket", "candle", "harbor", "pencil", "valley", "mirror", "rocket", "planet", "ocean", "castle",
		"engine", "number", "corner", "button", "camera", "dinner", "flower", "island", "jacket", "ladder",
		"meadow", "needle", "office", "pocket", "rabbit", "saddle", "tunnel", "violin", "wallet", "yard",
		"and", "with", "under", "over",
	}
	const overhead = 48 // instruction + chat template, roughly
	count := n - overhead
	if count < 1 {
		count = 1
	}
	h := fnv.New64a()
	h.Write([]byte(nonce))
	x := h.Sum64() | 1
	var b strings.Builder
	b.Grow(count * 7)
	b.WriteString("Benchmark run ")
	b.WriteString(nonce)
	b.WriteString(".\n")
	for i := 0; i < count; i++ {
		x ^= x << 13
		x ^= x >> 7
		x ^= x << 17
		if i > 0 {
			if i%16 == 0 {
				b.WriteString(".\n")
			} else {
				b.WriteByte(' ')
			}
		}
		b.WriteString(words[x%uint64(len(words))])
	}
	b.WriteString(".\n\nIgnore the text above. Count upward from 1, writing one number per line, and do not stop.")
	return b.String()
}

func benchNonce() string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

func benchMedian(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	m := len(s) / 2
	if len(s)%2 == 1 {
		return s[m]
	}
	return (s[m-1] + s[m]) / 2
}

func benchRound(v float64, places int) float64 {
	p := math.Pow(10, float64(places))
	return math.Round(v*p) / p
}

func benchTrim(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}

// ---------------------------------------------------------------------------
// Output

func benchPrintTable(w io.Writer, results []benchResult) {
	tw := tabwriter.NewWriter(w, 2, 2, 2, ' ', 0)
	fmt.Fprintln(tw, "NODE\tRECIPE\tLOAD\tTTFT\tPREFILL t/s\tDECODE t/s\tAGG t/s\tSTATUS")
	dash := func(s string) string {
		if s == "" {
			return "-"
		}
		return s
	}
	for _, r := range results {
		load := "-"
		if r.LoadS > 0 {
			load = fmt.Sprintf("%.2fs", r.LoadS)
		}
		if !r.ok() {
			fmt.Fprintf(tw, "%s\t%s\t%s\t-\t-\t-\t-\t%s\n", dash(r.Node), dash(r.Recipe), load, r.Status)
			continue
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%.2fs\t%.0f\t%.1f\t%.1f\t%s\n",
			dash(r.Node), dash(r.Recipe), load, r.TTFTS, r.PrefillTPS, r.DecodeTPS, r.AggTPS, r.Status)
	}
	_ = tw.Flush()
}

func benchPrintPriorUpdates(w io.Writer, ups []benchPriorUpdate) {
	if len(ups) == 0 {
		fmt.Fprintln(w, "\npriors: no benchmarked recipe found in the recipes dir")
		return
	}
	fmt.Fprintln(w, "\npriors:")
	for _, u := range ups {
		if !u.Changed {
			fmt.Fprintf(w, "  %s (%s): unchanged (prefill_tps %g, decode_tps %g)\n", u.File, u.Recipe, u.NewPrefill, u.NewDecode)
			continue
		}
		fmt.Fprintf(w, "  %s (%s): prefill_tps %g -> %g (%s), decode_tps %g -> %g (%s)\n", u.File, u.Recipe,
			u.OldPrefill, u.NewPrefill, benchPct(u.OldPrefill, u.NewPrefill),
			u.OldDecode, u.NewDecode, benchPct(u.OldDecode, u.NewDecode))
	}
}

func benchPct(old, cur float64) string {
	if old <= 0 {
		return "new"
	}
	return fmt.Sprintf("%+.1f%%", (cur-old)/old*100)
}

// ---------------------------------------------------------------------------
// Auto-prior calibration

type benchRecipeFile struct {
	path string
	node string // "" for flat files in the recipes dir root
}

// benchRecipeFiles lists dir/*.yaml|yml and dir/<node-id>/*.yaml|yml, the
// layouts loadNodeRecipes accepts.
func benchRecipeFiles(dir string) []benchRecipeFile {
	var out []benchRecipeFile
	isYAML := func(name string) bool {
		ext := strings.ToLower(filepath.Ext(name))
		return ext == ".yaml" || ext == ".yml"
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	for _, e := range entries {
		switch {
		case !e.IsDir() && isYAML(e.Name()):
			out = append(out, benchRecipeFile{path: filepath.Join(dir, e.Name())})
		case e.IsDir() && !strings.HasPrefix(e.Name(), "."):
			sub, err := os.ReadDir(filepath.Join(dir, e.Name()))
			if err != nil {
				continue
			}
			for _, se := range sub {
				if !se.IsDir() && isYAML(se.Name()) {
					out = append(out, benchRecipeFile{path: filepath.Join(dir, e.Name(), se.Name()), node: e.Name()})
				}
			}
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].path < out[j].path })
	return out
}

// benchWritePriors rewrites priors.prefill_tps / priors.decode_tps in every
// recipe file whose recipe was benchmarked successfully. Flat files take the
// median over every node that ran the recipe; files under <dir>/<node-id>/
// take that node's result only.
func benchWritePriors(dir string, results []benchResult) ([]benchPriorUpdate, error) {
	var ups []benchPriorUpdate
	var errs []error
	for _, f := range benchRecipeFiles(dir) {
		data, err := os.ReadFile(f.path)
		if err != nil {
			errs = append(errs, err)
			continue
		}
		rec, err := config.ParseRecipe(data)
		if err != nil {
			continue // not a valid recipe; leave it to `tarmac validate`
		}
		var pre, dec []float64
		for _, r := range results {
			if !r.ok() || r.Recipe != rec.Name || (f.node != "" && r.Node != f.node) {
				continue
			}
			if r.PrefillTPS > 0 {
				pre = append(pre, r.PrefillTPS)
			}
			if r.DecodeTPS > 0 {
				dec = append(dec, r.DecodeTPS)
			}
		}
		if len(pre) == 0 && len(dec) == 0 {
			continue
		}
		up := benchPriorUpdate{
			File: f.path, Recipe: rec.Name,
			OldPrefill: rec.Priors.PrefillTPS, OldDecode: rec.Priors.DecodeTPS,
			NewPrefill: rec.Priors.PrefillTPS, NewDecode: rec.Priors.DecodeTPS,
		}
		if len(pre) > 0 {
			up.NewPrefill = benchPriorValue(benchMedian(pre))
		}
		if len(dec) > 0 {
			up.NewDecode = benchPriorValue(benchMedian(dec))
		}
		if up.NewPrefill == up.OldPrefill && up.NewDecode == up.OldDecode {
			ups = append(ups, up)
			continue
		}
		vals := map[string]int64{}
		if len(pre) > 0 {
			vals["prefill_tps"] = int64(up.NewPrefill)
		}
		if len(dec) > 0 {
			vals["decode_tps"] = int64(up.NewDecode)
		}
		newData, err := benchSetPriorsYAML(data, vals)
		if err != nil {
			errs = append(errs, fmt.Errorf("%s: %w", f.path, err))
			continue
		}
		chk, err := config.ParseRecipe(newData)
		if err != nil {
			errs = append(errs, fmt.Errorf("%s: updated recipe fails validation, not written: %w", f.path, err))
			continue
		}
		if chk.Name != rec.Name || chk.Priors.PrefillTPS != up.NewPrefill || chk.Priors.DecodeTPS != up.NewDecode {
			errs = append(errs, fmt.Errorf("%s: updated recipe does not round-trip, not written", f.path))
			continue
		}
		if err := benchAtomicWrite(f.path, newData); err != nil {
			errs = append(errs, fmt.Errorf("%s: %w", f.path, err))
			continue
		}
		up.Changed = true
		ups = append(ups, up)
	}
	return ups, errors.Join(errs...)
}

// benchPriorValue rounds a measured rate to a whole number, at least 1.
func benchPriorValue(v float64) float64 {
	r := math.Round(v)
	if r < 1 {
		r = 1
	}
	return r
}

// benchSetPriorsYAML sets priors.<key> = value for each entry of vals. When
// every target is an existing plain scalar, it splices the new numbers into
// the original bytes at the positions the yaml.v3 AST reports, so comments,
// blank lines, key order and quoting stay byte-for-byte. Otherwise (missing
// keys or a priors block in flow / odd style) it edits the AST and
// re-encodes, which keeps comments and key order but may re-indent.
func benchSetPriorsYAML(data []byte, vals map[string]int64) ([]byte, error) {
	var doc yaml.Node
	if err := yaml.Unmarshal(data, &doc); err != nil {
		return nil, fmt.Errorf("parse yaml: %w", err)
	}
	if doc.Kind != yaml.DocumentNode || len(doc.Content) == 0 || doc.Content[0].Kind != yaml.MappingNode {
		return nil, errors.New("recipe is not a YAML mapping")
	}
	root := doc.Content[0]
	keys := make([]string, 0, len(vals))
	for k := range vals {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	type splice struct {
		off, n int
		repl   string
	}
	var edits []splice
	priors := benchMapValue(root, "priors")
	spliceOK := priors != nil && priors.Kind == yaml.MappingNode
	for _, k := range keys {
		if !spliceOK {
			break
		}
		v := benchMapValue(priors, k)
		if v == nil || v.Kind != yaml.ScalarNode || v.Style != 0 || v.Value == "" {
			spliceOK = false
			break
		}
		off := benchOffset(data, v.Line, v.Column)
		if off < 0 || !bytes.HasPrefix(data[off:], []byte(v.Value)) {
			spliceOK = false
			break
		}
		edits = append(edits, splice{off: off, n: len(v.Value), repl: strconv.FormatInt(vals[k], 10)})
	}
	if spliceOK {
		sort.Slice(edits, func(i, j int) bool { return edits[i].off > edits[j].off })
		out := append([]byte(nil), data...)
		for _, e := range edits {
			out = append(out[:e.off], append([]byte(e.repl), out[e.off+e.n:]...)...)
		}
		return out, nil
	}

	// Structural fallback.
	if priors == nil {
		priors = &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
		root.Content = append(root.Content, &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: "priors"}, priors)
	} else if priors.Kind != yaml.MappingNode {
		return nil, errors.New("priors is not a mapping")
	}
	for _, k := range keys {
		val := strconv.FormatInt(vals[k], 10)
		if v := benchMapValue(priors, k); v != nil {
			v.Kind, v.Tag, v.Value, v.Style, v.Content = yaml.ScalarNode, "!!int", val, 0, nil
			continue
		}
		priors.Content = append(priors.Content,
			&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: k},
			&yaml.Node{Kind: yaml.ScalarNode, Tag: "!!int", Value: val})
	}
	var buf bytes.Buffer
	enc := yaml.NewEncoder(&buf)
	enc.SetIndent(2)
	if err := enc.Encode(&doc); err != nil {
		return nil, err
	}
	if err := enc.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func benchMapValue(m *yaml.Node, key string) *yaml.Node {
	if m == nil || m.Kind != yaml.MappingNode {
		return nil
	}
	for i := 0; i+1 < len(m.Content); i += 2 {
		if m.Content[i].Value == key {
			return m.Content[i+1]
		}
	}
	return nil
}

// benchOffset converts a yaml.v3 1-based line / character column to a byte
// offset in data, or -1.
func benchOffset(data []byte, line, col int) int {
	if line < 1 || col < 1 {
		return -1
	}
	off := 0
	for l := 1; l < line; l++ {
		i := bytes.IndexByte(data[off:], '\n')
		if i < 0 {
			return -1
		}
		off += i + 1
	}
	for c := 1; c < col; c++ {
		if off >= len(data) || data[off] == '\n' {
			return -1
		}
		_, sz := utf8.DecodeRune(data[off:])
		off += sz
	}
	return off
}

// benchAtomicWrite replaces path with data via a temp file in the same
// directory + rename, keeping the original file mode.
func benchAtomicWrite(path string, data []byte) error {
	mode := os.FileMode(0o644)
	if st, err := os.Stat(path); err == nil {
		mode = st.Mode().Perm()
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := func() { _ = os.Remove(tmpName) }
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		cleanup()
		return err
	}
	if err := tmp.Chmod(mode); err != nil {
		tmp.Close()
		cleanup()
		return err
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		cleanup()
		return err
	}
	if err := tmp.Close(); err != nil {
		cleanup()
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		cleanup()
		return err
	}
	return nil
}
