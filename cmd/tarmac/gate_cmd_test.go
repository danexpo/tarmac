package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/gate"
)

// gateTestEnv isolates coordinator/ledger env vars and points the CLI at srvURL.
func gateTestEnv(t *testing.T, srvURL string) string {
	t.Helper()
	t.Setenv("TARMAC_URL", srvURL)
	t.Setenv("TARMAC_KEY", "")
	t.Setenv("TARMAC_KEY_FILE", "")
	ledger := filepath.Join(t.TempDir(), "ledger", "gate.jsonl")
	t.Setenv("TARMAC_GATE_LEDGER", ledger)
	return ledger
}

// fakeGate returns a runner that records its Options and reports the given
// statuses, with decode speed decode.
type fakeGate struct {
	calls    atomic.Int32
	opts     gate.Options
	statuses map[string]gate.Status
	decode   float64
	runID    string
	err      error
}

func (f *fakeGate) run(ctx context.Context, c *gate.Client, opts gate.Options) (gate.Report, error) {
	f.calls.Add(1)
	f.opts = opts
	if c == nil || c.BaseURL == "" {
		return gate.Report{}, context.Canceled
	}
	if f.err != nil {
		return gate.Report{}, f.err
	}
	r := gate.Report{RunID: f.runID, Model: opts.Target.Model, Note: opts.Note}
	verdict := gate.StatusPass
	for _, name := range []string{gate.CheckCoherence, gate.CheckSampler, gate.CheckTools} {
		if opts.OnProgress != nil {
			opts.OnProgress(name, nil)
		}
		st := f.statuses[name]
		if st == "" {
			st = gate.StatusPass
		}
		res := gate.CheckResult{Name: name, Status: st, DurationS: 0.5, Summary: name + " ok"}
		if name == gate.CheckCoherence {
			res.Metrics = map[string]any{"decode_tps": f.decode, "ttft_ms": 120.0}
		}
		if st == gate.StatusFail {
			verdict = gate.StatusFail
		} else if st == gate.StatusWarn && verdict == gate.StatusPass {
			verdict = gate.StatusWarn
		}
		if opts.OnProgress != nil {
			opts.OnProgress(name, &res)
		}
		r.Checks = append(r.Checks, res)
	}
	r.Verdict = verdict
	return r, nil
}

func gateStatusServer(t *testing.T, body string) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/tarmac/status" {
			http.NotFound(w, r)
			return
		}
		hits.Add(1)
		if body == "" {
			http.Error(w, `{"error":"admin key required"}`, http.StatusForbidden)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)
	return srv, &hits
}

const gateTestStatus = `{
  "nodes": [
    {"id": "5900xoma", "health": "online", "available_recipes": ["q4-hip", "ds-q2"],
     "instances": [{"recipe": "q4-hip", "model": "qwen4", "context": 131072}]},
    {"id": "svr6800k", "health": "online", "available_recipes": ["q8-v100"]},
    {"id": "offline-box", "health": "offline", "available_recipes": ["q8-v100", "q4-hip"]}
  ],
  "models": {"qwen4": {"guaranteed": {"context": 65536}}}
}`

func TestGateRunLedgerHistoryDiff(t *testing.T) {
	srv, _ := gateStatusServer(t, gateTestStatus)
	ledger := gateTestEnv(t, srv.URL)

	// Run 1: all PASS, recipe-only pin resolved to its node, context from the running instance.
	f1 := &fakeGate{decode: 40, runID: "run-0001"}
	var out, errb bytes.Buffer
	if err := runGateTo([]string{"--model", "qwen4", "--recipe", "q4-hip", "--note", "base"}, &out, &errb, f1.run); err != nil {
		t.Fatalf("run 1: %v\nstderr:\n%s", err, errb.String())
	}
	if f1.opts.Target != (gate.Target{Model: "qwen4", Recipe: "q4-hip", Node: "5900xoma"}) {
		t.Fatalf("target not resolved from status: %+v", f1.opts.Target)
	}
	if f1.opts.ContextTokens != 131072 || f1.opts.MaxNeedleTokens != 32768 || f1.opts.NeedleCeilingPct != 0.75 {
		t.Fatalf("context discovery: ctx=%d max=%d pct=%g", f1.opts.ContextTokens, f1.opts.MaxNeedleTokens, f1.opts.NeedleCeilingPct)
	}
	if strings.Join(f1.opts.EffortLevels, ",") != "low,high" || f1.opts.Checks != nil || f1.opts.Timeout != 5*time.Minute {
		t.Fatalf("defaults: %+v", f1.opts)
	}
	for _, want := range []string{"coherence  running...", "coherence  PASS", "appended run run-0001"} {
		if !strings.Contains(errb.String(), want) {
			t.Errorf("stderr missing %q:\n%s", want, errb.String())
		}
	}
	if !strings.Contains(out.String(), "verdict=PASS") || !strings.Contains(out.String(), "placement=q4-hip@5900xoma") {
		t.Errorf("report table:\n%s", out.String())
	}

	// Run 2: tools regresses to FAIL -> non-nil error, still appended.
	f2 := &fakeGate{decode: 45.68, runID: "run-0002", statuses: map[string]gate.Status{gate.CheckTools: gate.StatusFail}}
	out.Reset()
	errb.Reset()
	err := runGateTo([]string{"--model", "qwen4", "--recipe", "q4-hip", "--node", "5900xoma", "--context", "8192"}, &out, &errb, f2.run)
	if err == nil || !strings.Contains(err.Error(), "verdict FAIL (tools)") {
		t.Fatalf("FAIL verdict should return an error, got %v", err)
	}

	// Run 3: other model, must be filtered out of history/diff.
	f3 := &fakeGate{decode: 10, runID: "run-0003"}
	if err := runGateTo([]string{"--model", "deepseek", "--node", "svr6800k", "--context", "4096"}, &bytes.Buffer{}, &bytes.Buffer{}, f3.run); err != nil {
		t.Fatalf("run 3: %v", err)
	}

	reports, err := gate.ReadLedger(ledger)
	if err != nil || len(reports) != 3 {
		t.Fatalf("ledger: %d reports, err=%v", len(reports), err)
	}
	if reports[0].Note != "base" || reports[0].Recipe != "q4-hip" || reports[0].Node != "5900xoma" || reports[0].Timestamp.IsZero() || reports[0].ContextTokens != 131072 {
		t.Fatalf("report fields not filled: %+v", reports[0])
	}
	if reports[1].Verdict != gate.StatusFail {
		t.Fatalf("run 2 verdict: %s", reports[1].Verdict)
	}

	// history (table + JSON + filters + --last)
	out.Reset()
	if err := runGateTo([]string{"history", "--model", "qwen4"}, &out, &errb, nil); err != nil {
		t.Fatal(err)
	}
	if s := out.String(); !strings.Contains(s, "run-0001") || !strings.Contains(s, "run-0002") || strings.Contains(s, "run-0003") || !strings.Contains(s, "45.7") {
		t.Fatalf("history table:\n%s", s)
	}
	out.Reset()
	if err := runGateTo([]string{"history", "--last", "1", "--json"}, &out, &errb, nil); err != nil {
		t.Fatal(err)
	}
	var hist []gate.Report
	if err := json.Unmarshal(out.Bytes(), &hist); err != nil || len(hist) != 1 || hist[0].RunID != "run-0003" {
		t.Fatalf("history json: %v %+v\n%s", err, hist, out.String())
	}

	// diff: auto picks last two qwen4 runs.
	out.Reset()
	if err := runGateTo([]string{"diff", "--model", "qwen4"}, &out, &errb, nil); err != nil {
		t.Fatalf("diff without --fail-on-regression should succeed: %v", err)
	}
	for _, want := range []string{"baseline   run-0001", "candidate  run-0002", "REGRESSION", "+14.2%", "1 regression(s)"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("diff missing %q:\n%s", want, out.String())
		}
	}
	out.Reset()
	err = runGateTo([]string{"diff", "--model", "qwen4", "--fail-on-regression"}, &out, &errb, nil)
	if err == nil || !strings.Contains(err.Error(), "1 check regression(s)") || !strings.Contains(err.Error(), "tools PASS->FAIL") {
		t.Fatalf("--fail-on-regression: %v", err)
	}
	// Reverse explicit diff: improvement, no error; prefix IDs resolve.
	out.Reset()
	if err := runGateTo([]string{"diff", "--baseline", "run-0002", "--candidate", "run-0001", "--fail-on-regression", "--json"}, &out, &errb, nil); err != nil {
		t.Fatalf("reverse diff: %v", err)
	}
	var d gate.LedgerDiff
	if err := json.Unmarshal(out.Bytes(), &d); err != nil || d.Improvements != 1 || d.Regressions != 0 {
		t.Fatalf("diff json: %v %+v", err, d)
	}
	if err := runGateTo([]string{"diff", "--baseline", "run-000"}, &out, &errb, nil); err == nil || !strings.Contains(err.Error(), "ambiguous") {
		t.Fatalf("ambiguous prefix: %v", err)
	}
	if err := runGateTo([]string{"diff", "--model", "deepseek"}, &out, &errb, nil); err == nil || !strings.Contains(err.Error(), "at least 2") {
		t.Fatalf("single-run diff: %v", err)
	}
}

func TestGateRefParsing(t *testing.T) {
	srv, _ := gateStatusServer(t, gateTestStatus)
	gateTestEnv(t, srv.URL)

	cases := []struct {
		ref  string
		want gate.Target
	}{
		{"q8-v100@svr6800k", gate.Target{Model: "qwen4", Recipe: "q8-v100", Node: "svr6800k"}},
		{"q8-v100", gate.Target{Model: "qwen4", Recipe: "q8-v100", Node: "svr6800k"}}, // node from status (offline box ignored)
		{"@svr6800k", gate.Target{Model: "qwen4", Node: "svr6800k"}},
	}
	for _, c := range cases {
		f := &fakeGate{decode: 1, runID: "r"}
		if err := runGateTo([]string{"--model", "qwen4", "--node", "5900xoma", "--ref", c.ref, "--context", "4096", "--no-ledger"}, &bytes.Buffer{}, &bytes.Buffer{}, f.run); err != nil {
			t.Fatalf("--ref %s: %v", c.ref, err)
		}
		if f.opts.Ref == nil || *f.opts.Ref != c.want {
			t.Errorf("--ref %s: got %+v want %+v", c.ref, f.opts.Ref, c.want)
		}
	}
	for _, bad := range []string{"q8@", "a@b@c", "q8 v100"} {
		f := &fakeGate{}
		err := runGateTo([]string{"--model", "qwen4", "--ref", bad, "--no-ledger"}, &bytes.Buffer{}, &bytes.Buffer{}, f.run)
		if err == nil || f.calls.Load() != 0 {
			t.Errorf("--ref %q should be rejected before running (err=%v)", bad, err)
		}
	}
}

func TestGateChecksValidation(t *testing.T) {
	srv, hits := gateStatusServer(t, "")
	gateTestEnv(t, srv.URL)

	f := &fakeGate{runID: "r"}
	if err := runGateTo([]string{"--model", "m", "--checks", " Coherence, tools,coherence ", "--context", "4096", "--no-ledger", "--json"}, &bytes.Buffer{}, &bytes.Buffer{}, f.run); err != nil {
		t.Fatal(err)
	}
	if strings.Join(f.opts.Checks, ",") != "coherence,tools" {
		t.Fatalf("checks: %v", f.opts.Checks)
	}
	if hits.Load() != 0 {
		t.Fatalf("status should not be fetched when nothing needs discovery (hits=%d)", hits.Load())
	}
	for _, args := range [][]string{
		{"--model", "m", "--checks", "coherence,bogus"},
		{"--model", "m", "--checks", ","},
		{"--model", "m", "--checks", "parity"}, // parity without --ref
		{"--model", "m", "--needle-ceiling-pct", "1.5"},
		{"--model", "m", "--effort-levels", ""},
		{"--checks", "all"}, // no model
	} {
		f := &fakeGate{}
		if err := runGateTo(append(args, "--no-ledger"), &bytes.Buffer{}, &bytes.Buffer{}, f.run); err == nil || f.calls.Load() != 0 {
			t.Errorf("%v should fail validation (err=%v calls=%d)", args, err, f.calls.Load())
		}
	}
}

func TestGateJSONAndStatusForbidden(t *testing.T) {
	srv, hits := gateStatusServer(t, "") // 403 for non-admin keys
	ledger := gateTestEnv(t, srv.URL)

	f := &fakeGate{decode: 33, runID: "json-run", statuses: map[string]gate.Status{gate.CheckSampler: gate.StatusWarn}}
	var out, errb bytes.Buffer
	if err := runGateTo([]string{"--model", "qwen4", "--recipe", "q4-hip", "--json", "--note", "n1", "--context", "100000"}, &out, &errb, f.run); err != nil {
		t.Fatalf("WARN verdict must not fail: %v", err)
	}
	if hits.Load() != 1 || !strings.Contains(errb.String(), "status unavailable") {
		t.Fatalf("403 status should be skipped cleanly (hits=%d) stderr=%q", hits.Load(), errb.String())
	}
	if f.opts.Target.Node != "" || f.opts.Target.Recipe != "q4-hip" {
		t.Fatalf("target should stay recipe-only: %+v", f.opts.Target)
	}
	if f.opts.ContextTokens != 100000 || f.opts.MaxNeedleTokens != 100000 {
		t.Fatalf("explicit --context should lift the needle cap: ctx=%d max=%d", f.opts.ContextTokens, f.opts.MaxNeedleTokens)
	}
	if f.opts.OnProgress != nil || strings.Contains(errb.String(), "running") {
		t.Fatal("--json must not print progress")
	}
	var r gate.Report
	if err := json.Unmarshal(out.Bytes(), &r); err != nil {
		t.Fatalf("stdout is not one JSON report: %v\n%s", err, out.String())
	}
	if r.RunID != "json-run" || r.Verdict != gate.StatusWarn || r.Note != "n1" || len(r.Checks) != 3 {
		t.Fatalf("json report: %+v", r)
	}
	if rs, _ := gate.ReadLedger(ledger); len(rs) != 1 {
		t.Fatalf("json run should still append to the ledger, got %d", len(rs))
	}

	// --ledger overrides env; --no-ledger writes nothing.
	alt := filepath.Join(t.TempDir(), "alt.jsonl")
	if err := runGateTo([]string{"--model", "qwen4", "--context", "1", "--ledger", alt, "--json"}, &bytes.Buffer{}, &bytes.Buffer{}, (&fakeGate{runID: "x"}).run); err != nil {
		t.Fatal(err)
	}
	if err := runGateTo([]string{"--model", "qwen4", "--context", "1", "--no-ledger", "--json"}, &bytes.Buffer{}, &bytes.Buffer{}, (&fakeGate{runID: "y"}).run); err != nil {
		t.Fatal(err)
	}
	if rs, _ := gate.ReadLedger(alt); len(rs) != 1 || rs[0].RunID != "x" {
		t.Fatalf("--ledger override: %+v", rs)
	}
	if rs, _ := gate.ReadLedger(ledger); len(rs) != 1 {
		t.Fatalf("--no-ledger appended: %d", len(rs))
	}
}

func TestGateFailExitAndRunError(t *testing.T) {
	srv, _ := gateStatusServer(t, "")
	ledger := gateTestEnv(t, srv.URL)

	f := &fakeGate{runID: "", statuses: map[string]gate.Status{gate.CheckCoherence: gate.StatusFail, gate.CheckTools: gate.StatusFail}}
	var out bytes.Buffer
	err := runGateTo([]string{"--model", "m", "--context", "1"}, &out, &bytes.Buffer{}, f.run)
	if err == nil || !strings.Contains(err.Error(), "verdict FAIL (coherence, tools)") {
		t.Fatalf("FAIL exit: %v", err)
	}
	rs, _ := gate.ReadLedger(ledger)
	if len(rs) != 1 || rs[0].RunID == "" || rs[0].Verdict != gate.StatusFail {
		t.Fatalf("failed run should be ledgered with a generated run ID: %+v", rs)
	}

	ferr := &fakeGate{err: context.DeadlineExceeded}
	if err := runGateTo([]string{"--model", "m", "--context", "1"}, &bytes.Buffer{}, &bytes.Buffer{}, ferr.run); err == nil || !strings.Contains(err.Error(), "gate run") {
		t.Fatalf("runner error: %v", err)
	}
	if rs, _ := gate.ReadLedger(ledger); len(rs) != 1 {
		t.Fatalf("an empty errored run must not be ledgered: %d", len(rs))
	}

	var help bytes.Buffer
	if err := runGateTo([]string{"help"}, &help, &bytes.Buffer{}, nil); err != nil || !strings.Contains(help.String(), "tarmac gate history") {
		t.Fatalf("help: %v %q", err, help.String())
	}
}
