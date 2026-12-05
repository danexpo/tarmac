package gate

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func ledgerSample(runID string, verdict Status, decode, kld float64, statuses map[string]Status) Report {
	r := Report{
		RunID:         runID,
		Timestamp:     time.Date(2026, 12, 5, 10, 0, 0, 0, time.UTC),
		Model:         "qwen4",
		Recipe:        "q4-hip",
		Node:          "5900xoma",
		RefRecipe:     "q8-v100",
		RefNode:       "svr6800k",
		Note:          "note-" + runID,
		Verdict:       verdict,
		DurationS:     123.4,
		ContextTokens: 65536,
	}
	for _, name := range AllChecks {
		st, ok := statuses[name]
		if !ok {
			st = StatusPass
		}
		c := CheckResult{Name: name, Status: st, DurationS: 1.5, Summary: name + " summary " + string(st)}
		switch name {
		case CheckCoherence:
			c.Metrics = map[string]any{"ttft_ms": 210, "decode_tps": decode}
		case CheckCache:
			c.Metrics = map[string]any{"cache_hit_pct": 97.5}
		case CheckNeedle:
			c.Metrics = map[string]any{"recall_pct": 100.0, "ttft_ms": 9999.0}
		case CheckParity:
			c.Metrics = map[string]any{"mean_kld": kld, "exact_agree_pct": 91.0}
		}
		if st == StatusWarn {
			c.Warnings = []string{name + " warning\nsecond line"}
		}
		if st == StatusFail {
			c.Errors = []string{name + " error"}
		}
		r.Checks = append(r.Checks, c)
	}
	return r
}

func TestLedgerAppendReadRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "nested", "dir", DefaultLedgerFile)
	a := ledgerSample("run-a", StatusPass, 40, 0.01, nil)
	b := ledgerSample("run-b", StatusWarn, 44, 0.02, map[string]Status{CheckSampler: StatusWarn})
	for _, r := range []Report{a, b} {
		if err := AppendLedger(path, r); err != nil {
			t.Fatalf("AppendLedger: %v", err)
		}
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimRight(string(raw), "\n"), "\n")
	if len(lines) != 2 {
		t.Fatalf("want 2 JSONL lines, got %d: %q", len(lines), raw)
	}
	for i, l := range lines {
		if !json.Valid([]byte(l)) || strings.Contains(l, "\n  ") {
			t.Fatalf("line %d is not compact JSON: %q", i+1, l)
		}
	}
	got, err := ReadLedger(path)
	if err != nil {
		t.Fatalf("ReadLedger: %v", err)
	}
	if len(got) != 2 || got[0].RunID != "run-a" || got[1].RunID != "run-b" {
		t.Fatalf("unexpected reports: %+v", got)
	}
	if got[1].Verdict != StatusWarn || got[1].Checks[1].Status != StatusWarn || !got[1].Timestamp.Equal(b.Timestamp) {
		t.Fatalf("round trip lost data: %+v", got[1])
	}
	k := ExtractKeyMetrics(got[0])
	if k.DecodeTPS == nil || *k.DecodeTPS != 40 || k.TTFTMS == nil || *k.TTFTMS != 210 {
		t.Fatalf("metrics after round trip: %+v", k)
	}
}

func TestLedgerConcurrentAppend(t *testing.T) {
	path := filepath.Join(t.TempDir(), "l.jsonl")
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			if err := AppendLedger(path, ledgerSample("r", StatusPass, float64(i), 0, nil)); err != nil {
				t.Error(err)
			}
		}(i)
	}
	wg.Wait()
	got, err := ReadLedger(path)
	if err != nil || len(got) != 16 {
		t.Fatalf("want 16 reports, got %d err=%v", len(got), err)
	}
}

func TestLedgerMissingFile(t *testing.T) {
	got, err := ReadLedger(filepath.Join(t.TempDir(), "nope.jsonl"))
	if err != nil || got != nil {
		t.Fatalf("missing ledger: got %v, %v; want nil, nil", got, err)
	}
	if err := AppendLedger("", Report{}); err == nil {
		t.Fatal("empty path should error")
	}
}

func TestLedgerMalformedLine(t *testing.T) {
	path := filepath.Join(t.TempDir(), "bad.jsonl")
	good, _ := json.Marshal(ledgerSample("ok", StatusPass, 1, 0, nil))
	content := string(good) + "\n\n   \n{not json\n"
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := ReadLedger(path)
	if err == nil {
		t.Fatal("want malformed JSON error")
	}
	if !strings.Contains(err.Error(), "line 4") || !strings.Contains(err.Error(), "malformed") {
		t.Fatalf("error should name line 4: %v", err)
	}
	if len(got) != 1 {
		t.Fatalf("reports before the bad line should be returned, got %d", len(got))
	}
}

func TestLedgerFilter(t *testing.T) {
	rs := []Report{
		{RunID: "1", Model: "qwen4-27b", Recipe: "q4-hip", Node: "5900xoma"},
		{RunID: "2", Model: "qwen4-27b", Recipe: "q8-v100", Node: "svr6800k"},
		{RunID: "3", Model: "deepseek", Recipe: "ds-q2", Node: "5900xoma"},
	}
	ids := func(in []Report) string {
		var s []string
		for _, r := range in {
			s = append(s, r.RunID)
		}
		return strings.Join(s, ",")
	}
	cases := []struct {
		model, recipe, node, want string
	}{
		{"", "", "", "1,2,3"},
		{"qwen4", "", "", "1,2"},
		{"qwen4-27b", "q8", "", "2"},
		{"", "", "5900xoma", "1,3"},
		{"Qwen4", "", "", ""}, // case-sensitive
		{"deepseek", "", "svr6800k", ""},
	}
	for _, c := range cases {
		if got := ids(FilterLedger(rs, c.model, c.recipe, c.node)); got != c.want {
			t.Errorf("FilterLedger(%q,%q,%q) = %q, want %q", c.model, c.recipe, c.node, got, c.want)
		}
	}
}

func TestExtractKeyMetricsFallbacks(t *testing.T) {
	r := Report{Checks: []CheckResult{
		{Name: CheckCoherence, Metrics: map[string]any{"decode_tps": "n/a"}},
		{Name: CheckNeedle, Metrics: map[string]any{"ttft_ms": float32(500), "recall_pct": json.Number("75")}},
		{Name: CheckParity, Metrics: map[string]any{"decode_tps": int64(33), "mean_kld": 0.5}},
	}}
	k := ExtractKeyMetrics(r)
	if k.TTFTMS == nil || *k.TTFTMS != 500 {
		t.Errorf("TTFT should fall back to needle: %v", k.TTFTMS)
	}
	if k.DecodeTPS == nil || *k.DecodeTPS != 33 {
		t.Errorf("decode should fall back to parity: %v", k.DecodeTPS)
	}
	if k.NeedleRecall == nil || *k.NeedleRecall != 75 {
		t.Errorf("needle recall: %v", k.NeedleRecall)
	}
	if k.ParityKLD == nil || *k.ParityKLD != 0.5 || k.ParityExactPct != nil || k.CacheHitPct != nil {
		t.Errorf("parity/cache: %+v", k)
	}
	if got := ExtractKeyMetrics(Report{}); got != (KeyMetrics{}) {
		t.Errorf("empty report should yield empty metrics: %+v", got)
	}
}

func TestDiffReportsCounting(t *testing.T) {
	base := ledgerSample("b", StatusWarn, 40, 0.020, map[string]Status{
		CheckSampler:  StatusWarn, // -> PASS: improvement
		CheckTools:    StatusPass, // -> FAIL: regression
		CheckThinking: StatusPass, // -> WARN: regression
		CheckCache:    StatusSkip, // -> PASS: not counted
		CheckNeedle:   StatusPass, // -> SKIP: not counted
		CheckParity:   StatusFail, // -> WARN: improvement
	})
	cand := ledgerSample("c", StatusFail, 45.68, 0.016, map[string]Status{
		CheckSampler:  StatusPass,
		CheckTools:    StatusFail,
		CheckThinking: StatusWarn,
		CheckCache:    StatusPass,
		CheckNeedle:   StatusSkip,
		CheckParity:   StatusWarn,
	})
	// Candidate drops coherence entirely; baseline-only checks are kept and never counted.
	cand.Checks = cand.Checks[1:]
	cand.Checks = append(cand.Checks, CheckResult{Name: "extra", Status: StatusFail})

	d := DiffReports(base, cand)
	if d.Regressions != 2 || d.Improvements != 2 {
		t.Fatalf("regressions=%d improvements=%d, want 2/2: %+v", d.Regressions, d.Improvements, d.CheckDiffs)
	}
	byName := map[string]CheckDiff{}
	for _, cd := range d.CheckDiffs {
		byName[cd.Name] = cd
	}
	if len(d.CheckDiffs) != 8 || d.CheckDiffs[len(d.CheckDiffs)-1].Name != CheckCoherence {
		t.Fatalf("baseline-only checks should be appended last: %+v", d.CheckDiffs)
	}
	if cd := byName[CheckCoherence]; cd.CandidateStatus != "" || cd.Regression {
		t.Errorf("missing candidate check: %+v", cd)
	}
	if cd := byName["extra"]; cd.BaselineStatus != "" || cd.Regression {
		t.Errorf("candidate-only check: %+v", cd)
	}
	if !byName[CheckTools].Regression || !byName[CheckThinking].Regression || !byName[CheckSampler].Improvement || !byName[CheckParity].Improvement {
		t.Errorf("unexpected flags: %+v", byName)
	}
	if byName[CheckCache].Improvement || byName[CheckNeedle].Regression {
		t.Errorf("SKIP transitions must not count: %+v %+v", byName[CheckCache], byName[CheckNeedle])
	}

	// Coherence is gone from the candidate, so decode/ttft fall back to needle (ttft) only.
	if _, ok := d.MetricDeltas[MetricDecodeTPS]; ok {
		t.Errorf("decode delta needs both sides: %+v", d.MetricDeltas)
	}
	kld := d.MetricDeltas[MetricParityKLD]
	if math.Abs(kld.Delta-(-0.004)) > 1e-12 || math.Abs(kld.DeltaPct-(-20)) > 1e-9 {
		t.Errorf("kld delta: %+v", kld)
	}
	if md := d.MetricDeltas[MetricCacheHitPct]; md.Delta != 0 || md.DeltaPct != 0 {
		t.Errorf("cache delta: %+v", md)
	}
	if md, ok := d.MetricDeltas[MetricTTFTMS]; !ok || md.Baseline != 210 || md.Candidate != 9999 {
		t.Errorf("ttft delta should compare coherence vs needle fallback: %+v", md)
	}
}

func TestDiffReportsMetricDeltas(t *testing.T) {
	d := DiffReports(ledgerSample("b", StatusPass, 40, 0.02, nil), ledgerSample("c", StatusPass, 45.68, 0.02, nil))
	if d.Regressions != 0 || d.Improvements != 0 {
		t.Fatalf("identical statuses: %+v", d)
	}
	md := d.MetricDeltas[MetricDecodeTPS]
	if math.Abs(md.Delta-5.68) > 1e-9 || math.Abs(md.DeltaPct-14.2) > 1e-9 {
		t.Fatalf("decode delta: %+v", md)
	}
	for _, k := range []string{MetricDecodeTPS, MetricTTFTMS, MetricCacheHitPct, MetricNeedleRecall, MetricParityKLD, MetricParityExactPct} {
		if _, ok := d.MetricDeltas[k]; !ok {
			t.Errorf("missing metric delta %s", k)
		}
	}
	// Zero baseline: no pct.
	zb := ledgerSample("z", StatusPass, 0, 0, nil)
	if got := DiffReports(zb, zb).MetricDeltas[MetricDecodeTPS]; got.DeltaPct != 0 {
		t.Errorf("zero baseline pct: %+v", got)
	}
}

func TestFormatReportTable(t *testing.T) {
	r := ledgerSample("run-x", StatusFail, 41.25, 0.01, map[string]Status{CheckSampler: StatusWarn, CheckTools: StatusFail, CheckNeedle: StatusSkip})
	var buf bytes.Buffer
	FormatReportTable(&buf, r)
	out := buf.String()
	for _, want := range []string{
		"model=qwen4", "placement=q4-hip@5900xoma vs q8-v100@svr6800k", "verdict=FAIL", "duration=2m3s",
		"run=run-x", "note=note-run-x", "context=65536",
		"CHECK", "STATUS", "TIME", "SUMMARY", "tools", "1.5s",
		"warnings:", "sampler: sampler warning second line",
		"errors:", "tools: tools error",
		"(4 pass, 1 warn, 1 fail, 1 skip)",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("report table missing %q:\n%s", want, out)
		}
	}
}

func TestFormatHistoryTable(t *testing.T) {
	var buf bytes.Buffer
	FormatHistoryTable(&buf, nil)
	if !strings.Contains(buf.String(), "no gate runs") {
		t.Fatalf("empty history: %q", buf.String())
	}
	buf.Reset()
	unpinned := Report{RunID: "run-u", Model: "m", Verdict: StatusPass}
	FormatHistoryTable(&buf, []Report{ledgerSample("run-1", StatusPass, 41.25, 0.0123, nil), unpinned})
	out := buf.String()
	lines := strings.Split(strings.TrimSpace(out), "\n")
	if len(lines) != 3 {
		t.Fatalf("want header + 2 rows:\n%s", out)
	}
	for _, want := range []string{"RUN ID", "PLACEMENT", "DECODE", "CACHE%", "NEEDLE", "PARITY", "NOTE",
		"run-1", "q4-hip@5900xoma vs q8-v100@svr6800k", "41.2", "98", "100%", "0.012/91%", "note-run-1", "(unpinned)"} {
		if !strings.Contains(out, want) {
			t.Errorf("history missing %q:\n%s", want, out)
		}
	}
	// Columns align: "VERDICT" header starts at the same offset as the PASS cells.
	col := strings.Index(lines[0], "VERDICT")
	if strings.Index(lines[1], "PASS") != col || strings.Index(lines[2], "PASS") != col {
		t.Errorf("misaligned columns:\n%s", out)
	}
}

func TestFormatDiffTable(t *testing.T) {
	base := ledgerSample("base", StatusPass, 40, 0.05, nil)
	cand := ledgerSample("cand", StatusFail, 45.68, 0.01, map[string]Status{CheckTools: StatusFail})
	var buf bytes.Buffer
	FormatDiffTable(&buf, DiffReports(base, cand))
	out := buf.String()
	for _, want := range []string{
		"baseline   base", "candidate  cand",
		"CHECK", "BASELINE", "CANDIDATE", "REGRESSION",
		"METRIC", "decode_tps", "+14.2%", "better",
		"parity_kld", "-0.0400 KLD",
		"1 regression(s), 0 improvement(s): verdict PASS -> FAIL",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("diff table missing %q:\n%s", want, out)
		}
	}

	buf.Reset()
	FormatDiffTable(&buf, DiffReports(cand, base))
	if !strings.Contains(buf.String(), "no regressions, 1 improvement(s)") || !strings.Contains(buf.String(), "improved") {
		t.Errorf("reverse diff:\n%s", buf.String())
	}
	buf.Reset()
	FormatDiffTable(&buf, DiffReports(base, base))
	if !strings.Contains(buf.String(), "no check status regressions") {
		t.Errorf("self diff:\n%s", buf.String())
	}
}
