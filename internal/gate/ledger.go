package gate

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"text/tabwriter"
	"time"
)

// DefaultLedgerFile is the JSONL ledger path used when neither --ledger nor
// $TARMAC_GATE_LEDGER is set.
const DefaultLedgerFile = "tarmac-gate-ledger.jsonl"

// maxLedgerLine bounds one JSONL ledger line (one Report).
const maxLedgerLine = 4 << 20 // 4 MiB

// ledgerMu serializes appends within this process so concurrent gate runs
// never interleave partial lines.
var ledgerMu sync.Mutex

// Metric keys used in LedgerDiff.MetricDeltas (same names as KeyMetrics JSON tags).
const (
	MetricDecodeTPS      = "decode_tps"
	MetricTTFTMS         = "ttft_ms"
	MetricCacheHitPct    = "cache_hit_pct"
	MetricNeedleRecall   = "needle_recall"
	MetricParityKLD      = "parity_kld"
	MetricParityExactPct = "parity_exact_pct"
)

// metricOrder is the display/diff order of headline metrics.
var metricOrder = []string{
	MetricDecodeTPS,
	MetricTTFTMS,
	MetricCacheHitPct,
	MetricNeedleRecall,
	MetricParityKLD,
	MetricParityExactPct,
}

// metricHigherIsBetter reports the "good" direction of each headline metric.
var metricHigherIsBetter = map[string]bool{
	MetricDecodeTPS:      true,
	MetricTTFTMS:         false,
	MetricCacheHitPct:    true,
	MetricNeedleRecall:   true,
	MetricParityKLD:      false,
	MetricParityExactPct: true,
}

// ---------------------------------------------------------------------------
// Key metrics

// ExtractKeyMetrics pulls the compact headline metrics out of r.Checks.
// TTFT and decode speed come from the coherence check, falling back to the
// needle and then parity checks when coherence did not record them.
func ExtractKeyMetrics(r Report) KeyMetrics {
	byName := make(map[string]map[string]any, len(r.Checks))
	for _, c := range r.Checks {
		if c.Metrics != nil {
			byName[c.Name] = c.Metrics
		}
	}
	first := func(key string, checks ...string) *float64 {
		for _, name := range checks {
			if v, ok := metricFloat(byName[name], key); ok {
				return &v
			}
		}
		return nil
	}
	return KeyMetrics{
		TTFTMS:         first("ttft_ms", CheckCoherence, CheckNeedle, CheckParity),
		DecodeTPS:      first("decode_tps", CheckCoherence, CheckNeedle, CheckParity),
		CacheHitPct:    first("cache_hit_pct", CheckCache),
		NeedleRecall:   first("recall_pct", CheckNeedle),
		ParityKLD:      first("mean_kld", CheckParity),
		ParityExactPct: first("exact_agree_pct", CheckParity),
	}
}

// keyMetricMap flattens KeyMetrics into metric-key -> value for present values.
func keyMetricMap(k KeyMetrics) map[string]float64 {
	out := make(map[string]float64, 6)
	set := func(name string, v *float64) {
		if v != nil {
			out[name] = *v
		}
	}
	set(MetricDecodeTPS, k.DecodeTPS)
	set(MetricTTFTMS, k.TTFTMS)
	set(MetricCacheHitPct, k.CacheHitPct)
	set(MetricNeedleRecall, k.NeedleRecall)
	set(MetricParityKLD, k.ParityKLD)
	set(MetricParityExactPct, k.ParityExactPct)
	return out
}

// metricFloat converts a metrics value (float64 after a JSON round trip, but
// possibly int/float32/json.Number/numeric string in memory) to float64.
func metricFloat(m map[string]any, key string) (float64, bool) {
	if m == nil {
		return 0, false
	}
	raw, ok := m[key]
	if !ok || raw == nil {
		return 0, false
	}
	var f float64
	switch v := raw.(type) {
	case float64:
		f = v
	case float32:
		f = float64(v)
	case int:
		f = float64(v)
	case int64:
		f = float64(v)
	case int32:
		f = float64(v)
	case uint:
		f = float64(v)
	case uint64:
		f = float64(v)
	case uint32:
		f = float64(v)
	case json.Number:
		p, err := v.Float64()
		if err != nil {
			return 0, false
		}
		f = p
	case string:
		p, err := strconv.ParseFloat(strings.TrimSpace(v), 64)
		if err != nil {
			return 0, false
		}
		f = p
	default:
		return 0, false
	}
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, false
	}
	return f, true
}

// ---------------------------------------------------------------------------
// Ledger I/O

// AppendLedger appends r as one compact JSON line to the ledger at path,
// creating the file and its parent directory when missing.
func AppendLedger(path string, r Report) error {
	if path == "" {
		return errors.New("ledger path is empty")
	}
	line, err := json.Marshal(r)
	if err != nil {
		return fmt.Errorf("marshal gate report: %w", err)
	}
	line = append(line, '\n')

	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("create ledger dir: %w", err)
		}
	}

	ledgerMu.Lock()
	defer ledgerMu.Unlock()
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return fmt.Errorf("open ledger: %w", err)
	}
	if _, err := f.Write(line); err != nil {
		_ = f.Close()
		return fmt.Errorf("write ledger: %w", err)
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return fmt.Errorf("sync ledger: %w", err)
	}
	if err := f.Close(); err != nil {
		return fmt.Errorf("close ledger: %w", err)
	}
	return nil
}

// ReadLedger reads every Report from the JSONL ledger at path in file order.
// A missing ledger returns (nil, nil).
func ReadLedger(path string) ([]Report, error) {
	f, err := os.Open(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, fmt.Errorf("open ledger: %w", err)
	}
	defer f.Close()

	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64<<10), maxLedgerLine)
	var out []Report
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var r Report
		if err := json.Unmarshal([]byte(line), &r); err != nil {
			return out, fmt.Errorf("ledger %s line %d: malformed JSON: %w", path, lineNo, err)
		}
		out = append(out, r)
	}
	if err := sc.Err(); err != nil {
		return out, fmt.Errorf("ledger %s after line %d: %w", path, lineNo, err)
	}
	return out, nil
}

// FilterLedger keeps reports whose Model, Recipe and Node contain the given
// (case-sensitive) substrings; an empty filter matches everything. Order is kept.
func FilterLedger(reports []Report, model, recipe, node string) []Report {
	out := make([]Report, 0, len(reports))
	for _, r := range reports {
		if model != "" && !strings.Contains(r.Model, model) {
			continue
		}
		if recipe != "" && !strings.Contains(r.Recipe, recipe) {
			continue
		}
		if node != "" && !strings.Contains(r.Node, node) {
			continue
		}
		out = append(out, r)
	}
	return out
}

// ---------------------------------------------------------------------------
// Diff

// CheckDiff compares one check between two gate runs. A status of "" means the
// check is absent from that run.
type CheckDiff struct {
	Name             string `json:"name"`
	BaselineStatus   Status `json:"baseline_status"`
	CandidateStatus  Status `json:"candidate_status"`
	Regression       bool   `json:"regression,omitempty"`
	Improvement      bool   `json:"improvement,omitempty"`
	BaselineSummary  string `json:"baseline_summary,omitempty"`
	CandidateSummary string `json:"candidate_summary,omitempty"`
}

// MetricDelta compares one headline metric between two gate runs.
// DeltaPct is relative to |Baseline| and is omitted when Baseline is zero.
type MetricDelta struct {
	Baseline  float64 `json:"baseline"`
	Candidate float64 `json:"candidate"`
	Delta     float64 `json:"delta"`
	DeltaPct  float64 `json:"delta_pct,omitempty"`
}

// LedgerDiff is the comparison of a baseline and a candidate gate run.
type LedgerDiff struct {
	Baseline     Report                 `json:"baseline"`
	Candidate    Report                 `json:"candidate"`
	CheckDiffs   []CheckDiff            `json:"check_diffs"`
	MetricDeltas map[string]MetricDelta `json:"metric_deltas,omitempty"`
	Regressions  int                    `json:"regressions"`
	Improvements int                    `json:"improvements"`
}

// StatusRank orders statuses PASS (3) > WARN (2) > SKIP (1) > FAIL (0); unknown is -1.
func StatusRank(s Status) int {
	switch s {
	case StatusPass:
		return 3
	case StatusWarn:
		return 2
	case StatusSkip:
		return 1
	case StatusFail:
		return 0
	default:
		return -1
	}
}

// graded reports whether a status takes part in regression accounting.
// SKIP and absent checks never count as a regression or an improvement.
func graded(s Status) bool {
	return s == StatusPass || s == StatusWarn || s == StatusFail
}

// DiffReports compares candidate against baseline. Check order follows the
// candidate, then checks only present in the baseline. PASS->WARN, PASS->FAIL
// and WARN->FAIL are regressions; the reverse are improvements.
func DiffReports(baseline, candidate Report) LedgerDiff {
	d := LedgerDiff{Baseline: baseline, Candidate: candidate}

	type pair struct{ b, c *CheckResult }
	pairs := map[string]*pair{}
	var order []string
	for i := range candidate.Checks {
		c := &candidate.Checks[i]
		if _, ok := pairs[c.Name]; !ok {
			pairs[c.Name] = &pair{}
			order = append(order, c.Name)
		}
		pairs[c.Name].c = c
	}
	for i := range baseline.Checks {
		b := &baseline.Checks[i]
		if _, ok := pairs[b.Name]; !ok {
			pairs[b.Name] = &pair{}
			order = append(order, b.Name)
		}
		pairs[b.Name].b = b
	}

	d.CheckDiffs = make([]CheckDiff, 0, len(order))
	for _, name := range order {
		p := pairs[name]
		cd := CheckDiff{Name: name}
		if p.b != nil {
			cd.BaselineStatus, cd.BaselineSummary = p.b.Status, p.b.Summary
		}
		if p.c != nil {
			cd.CandidateStatus, cd.CandidateSummary = p.c.Status, p.c.Summary
		}
		if graded(cd.BaselineStatus) && graded(cd.CandidateStatus) {
			br, cr := StatusRank(cd.BaselineStatus), StatusRank(cd.CandidateStatus)
			switch {
			case cr < br:
				cd.Regression = true
				d.Regressions++
			case cr > br:
				cd.Improvement = true
				d.Improvements++
			}
		}
		d.CheckDiffs = append(d.CheckDiffs, cd)
	}

	bm := keyMetricMap(ExtractKeyMetrics(baseline))
	cm := keyMetricMap(ExtractKeyMetrics(candidate))
	for _, name := range metricOrder {
		b, okB := bm[name]
		c, okC := cm[name]
		if !okB || !okC {
			continue
		}
		md := MetricDelta{Baseline: b, Candidate: c, Delta: c - b}
		if b != 0 {
			md.DeltaPct = (c - b) / math.Abs(b) * 100
		}
		if d.MetricDeltas == nil {
			d.MetricDeltas = map[string]MetricDelta{}
		}
		d.MetricDeltas[name] = md
	}
	return d
}

// ---------------------------------------------------------------------------
// Formatters

// ReportPlacement is a compact placement label: "recipe@node", plus
// " vs ref@node" when a parity reference was used.
func ReportPlacement(r Report) string {
	p := Target{Model: r.Model, Recipe: r.Recipe, Node: r.Node}.Pin()
	if p == "" {
		p = "(unpinned)"
	}
	if r.RefRecipe != "" || r.RefNode != "" {
		p += " vs " + Target{Recipe: r.RefRecipe, Node: r.RefNode}.Pin()
	}
	return p
}

// FormatReportTable writes a human-readable summary of one gate run.
func FormatReportTable(w io.Writer, r Report) {
	fmt.Fprintf(w, "tarmac gate  model=%s  placement=%s  verdict=%s  duration=%s\n",
		dash(r.Model), ReportPlacement(r), dash(string(r.Verdict)), fmtDuration(r.DurationS))
	line := fmt.Sprintf("run=%s  time=%s", dash(r.RunID), fmtTime(r.Timestamp, time.RFC3339))
	if r.ContextTokens > 0 {
		line += fmt.Sprintf("  context=%d", r.ContextTokens)
	}
	if r.Note != "" {
		line += "  note=" + r.Note
	}
	fmt.Fprintln(w, line)
	fmt.Fprintln(w)

	tw := tabwriter.NewWriter(w, 2, 2, 2, ' ', 0)
	fmt.Fprintln(tw, "CHECK\tSTATUS\tTIME\tSUMMARY")
	for _, c := range r.Checks {
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\n", c.Name, dash(string(c.Status)), fmtDuration(c.DurationS), oneLine(c.Summary, 120))
	}
	_ = tw.Flush()

	var warns, errs []string
	for _, c := range r.Checks {
		for _, m := range c.Warnings {
			warns = append(warns, c.Name+": "+oneLine(m, 200))
		}
		for _, m := range c.Errors {
			errs = append(errs, c.Name+": "+oneLine(m, 200))
		}
	}
	if len(warns) > 0 {
		fmt.Fprintln(w, "\nwarnings:")
		for _, m := range warns {
			fmt.Fprintln(w, "  - "+m)
		}
	}
	if len(errs) > 0 {
		fmt.Fprintln(w, "\nerrors:")
		for _, m := range errs {
			fmt.Fprintln(w, "  - "+m)
		}
	}

	var pass, warn, fail, skip int
	for _, c := range r.Checks {
		switch c.Status {
		case StatusPass:
			pass++
		case StatusWarn:
			warn++
		case StatusFail:
			fail++
		case StatusSkip:
			skip++
		}
	}
	fmt.Fprintf(w, "\nverdict %s  (%d pass, %d warn, %d fail, %d skip)\n", dash(string(r.Verdict)), pass, warn, fail, skip)
}

// FormatHistoryTable writes one aligned row per gate run in the given order.
func FormatHistoryTable(w io.Writer, reports []Report) {
	if len(reports) == 0 {
		fmt.Fprintln(w, "no gate runs in ledger")
		return
	}
	tw := tabwriter.NewWriter(w, 2, 2, 2, ' ', 0)
	fmt.Fprintln(tw, "RUN ID\tTIME\tMODEL\tPLACEMENT\tVERDICT\tDECODE\tCACHE%\tNEEDLE\tPARITY\tNOTE")
	for _, r := range reports {
		k := ExtractKeyMetrics(r)
		parity := "-"
		switch {
		case k.ParityKLD != nil && k.ParityExactPct != nil:
			parity = fmt.Sprintf("%.3f/%.0f%%", *k.ParityKLD, *k.ParityExactPct)
		case k.ParityKLD != nil:
			parity = fmt.Sprintf("%.3f", *k.ParityKLD)
		case k.ParityExactPct != nil:
			parity = fmt.Sprintf("%.0f%%", *k.ParityExactPct)
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
			dash(r.RunID),
			fmtTime(r.Timestamp, "2006-01-02 15:04"),
			dash(r.Model),
			ReportPlacement(r),
			dash(string(r.Verdict)),
			fmtOpt(k.DecodeTPS, "%.1f"),
			fmtOpt(k.CacheHitPct, "%.0f"),
			fmtOpt(k.NeedleRecall, "%.0f%%"),
			parity,
			oneLine(r.Note, 40),
		)
	}
	_ = tw.Flush()
}

// FormatDiffTable writes check status changes, headline metric deltas and a
// regression summary for a LedgerDiff.
func FormatDiffTable(w io.Writer, d LedgerDiff) {
	fmt.Fprintf(w, "baseline   %s  %s  %s  %s  verdict=%s%s\n",
		dash(d.Baseline.RunID), fmtTime(d.Baseline.Timestamp, "2006-01-02 15:04"),
		dash(d.Baseline.Model), ReportPlacement(d.Baseline), dash(string(d.Baseline.Verdict)), noteSuffix(d.Baseline.Note))
	fmt.Fprintf(w, "candidate  %s  %s  %s  %s  verdict=%s%s\n\n",
		dash(d.Candidate.RunID), fmtTime(d.Candidate.Timestamp, "2006-01-02 15:04"),
		dash(d.Candidate.Model), ReportPlacement(d.Candidate), dash(string(d.Candidate.Verdict)), noteSuffix(d.Candidate.Note))

	tw := tabwriter.NewWriter(w, 2, 2, 2, ' ', 0)
	fmt.Fprintln(tw, "CHECK\tBASELINE\tCANDIDATE\tCHANGE\tCANDIDATE SUMMARY")
	for _, cd := range d.CheckDiffs {
		change := ""
		switch {
		case cd.Regression:
			change = "REGRESSION"
		case cd.Improvement:
			change = "improved"
		case cd.BaselineStatus != cd.CandidateStatus:
			change = "changed"
		}
		summary := cd.CandidateSummary
		if cd.CandidateStatus == "" {
			summary = "(not run in candidate)"
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\n", cd.Name, dash(string(cd.BaselineStatus)), dash(string(cd.CandidateStatus)), dash(change), oneLine(summary, 100))
	}
	_ = tw.Flush()

	if len(d.MetricDeltas) > 0 {
		fmt.Fprintln(w)
		tw = tabwriter.NewWriter(w, 2, 2, 2, ' ', 0)
		fmt.Fprintln(tw, "METRIC\tBASELINE\tCANDIDATE\tDELTA\tTREND")
		names := make([]string, 0, len(d.MetricDeltas))
		for _, n := range metricOrder {
			if _, ok := d.MetricDeltas[n]; ok {
				names = append(names, n)
			}
		}
		var extra []string
		for n := range d.MetricDeltas {
			if _, known := metricHigherIsBetter[n]; !known {
				extra = append(extra, n)
			}
		}
		sort.Strings(extra)
		names = append(names, extra...)
		for _, n := range names {
			md := d.MetricDeltas[n]
			fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\n", n, fmtMetric(n, md.Baseline), fmtMetric(n, md.Candidate), fmtMetricDelta(n, md), metricTrend(n, md))
		}
		_ = tw.Flush()
	}

	fmt.Fprintln(w)
	switch {
	case d.Regressions > 0:
		fmt.Fprintf(w, "%d regression(s), %d improvement(s): verdict %s -> %s\n",
			d.Regressions, d.Improvements, dash(string(d.Baseline.Verdict)), dash(string(d.Candidate.Verdict)))
	case d.Improvements > 0:
		fmt.Fprintf(w, "no regressions, %d improvement(s): verdict %s -> %s\n",
			d.Improvements, dash(string(d.Baseline.Verdict)), dash(string(d.Candidate.Verdict)))
	default:
		fmt.Fprintf(w, "no check status regressions: verdict %s -> %s\n",
			dash(string(d.Baseline.Verdict)), dash(string(d.Candidate.Verdict)))
	}
}

func fmtMetric(name string, v float64) string {
	switch name {
	case MetricParityKLD:
		return fmt.Sprintf("%.4f", v)
	case MetricTTFTMS:
		return fmt.Sprintf("%.0f ms", v)
	case MetricCacheHitPct, MetricNeedleRecall, MetricParityExactPct:
		return fmt.Sprintf("%.1f%%", v)
	case MetricDecodeTPS:
		return fmt.Sprintf("%.1f t/s", v)
	default:
		return strconv.FormatFloat(v, 'g', 4, 64)
	}
}

// fmtMetricDelta renders a delta in the unit that reads best per metric:
// relative % for speeds/latency, absolute points for percentages, absolute KLD.
func fmtMetricDelta(name string, md MetricDelta) string {
	switch name {
	case MetricParityKLD:
		return fmt.Sprintf("%+.4f KLD", md.Delta)
	case MetricCacheHitPct, MetricNeedleRecall, MetricParityExactPct:
		return fmt.Sprintf("%+.1f pts", md.Delta)
	default:
		if md.Baseline != 0 {
			return fmt.Sprintf("%+.1f%%", md.DeltaPct)
		}
		return fmt.Sprintf("%+.4g", md.Delta)
	}
}

func metricTrend(name string, md MetricDelta) string {
	higher, known := metricHigherIsBetter[name]
	if !known || md.Delta == 0 {
		return "="
	}
	// Treat sub-1% relative moves on speed/latency as noise.
	if (name == MetricDecodeTPS || name == MetricTTFTMS) && md.Baseline != 0 && math.Abs(md.DeltaPct) < 1 {
		return "="
	}
	if (md.Delta > 0) == higher {
		return "better"
	}
	return "worse"
}

func fmtOpt(v *float64, format string) string {
	if v == nil {
		return "-"
	}
	return fmt.Sprintf(format, *v)
}

func fmtDuration(s float64) string {
	switch {
	case s <= 0:
		return "-"
	case s < 60:
		return fmt.Sprintf("%.1fs", s)
	default:
		d := time.Duration(s * float64(time.Second)).Round(time.Second)
		return d.String()
	}
}

func fmtTime(t time.Time, layout string) string {
	if t.IsZero() {
		return "-"
	}
	return t.Local().Format(layout)
}

func dash(s string) string {
	if strings.TrimSpace(s) == "" {
		return "-"
	}
	return s
}

func noteSuffix(note string) string {
	if note == "" {
		return ""
	}
	return "  note=" + oneLine(note, 60)
}

// oneLine collapses whitespace/newlines and tabs (which would break tabwriter
// columns) and truncates to maxLen runes.
func oneLine(s string, maxLen int) string {
	s = strings.Join(strings.Fields(s), " ")
	if s == "" {
		return "-"
	}
	r := []rune(s)
	if maxLen > 3 && len(r) > maxLen {
		return string(r[:maxLen-3]) + "..."
	}
	return s
}
