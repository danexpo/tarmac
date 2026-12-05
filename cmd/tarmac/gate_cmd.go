package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/danexpo/tarmac/internal/envelope"
	"github.com/danexpo/tarmac/internal/gate"
	"github.com/danexpo/tarmac/internal/types"
)

// gateRunFunc runs one gate against the coordinator. It is injectable so CLI
// tests do not need a live fleet.
type gateRunFunc func(ctx context.Context, c *gate.Client, opts gate.Options) (gate.Report, error)

// defaultGateRun adapts gate.Run to gateRunFunc.
func defaultGateRun(ctx context.Context, c *gate.Client, opts gate.Options) (gate.Report, error) {
	return gate.Run(ctx, c, opts), nil
}

const gateUsage = `usage:
  tarmac gate --model <id> [--recipe NAME] [--node ID] [--ref RECIPE[@NODE]] [--context TOKENS]
              [--needle-ceiling-pct 0.75] [--max-needle-tokens 32768] [--checks all|coherence,sampler,...]
              [--effort-levels low,high] [--skip-anthropic] [--allow-greedy] [--ledger PATH] [--no-ledger]
              [--note LABEL] [--timeout 5m] [--json] [--url URL] [--key-file PATH]
  tarmac gate history [--ledger PATH] [--model ID] [--recipe NAME] [--node ID] [--last 20] [--json]
  tarmac gate diff    [--ledger PATH] [--model ID] [--recipe NAME] [--node ID] [--baseline RUN_ID] [--candidate RUN_ID]
                      [--fail-on-regression] [--json]`

func runGate(args []string) error {
	return runGateTo(args, os.Stdout, os.Stderr, defaultGateRun)
}

func runGateTo(args []string, stdout, stderr io.Writer, run gateRunFunc) error {
	if len(args) > 0 {
		switch args[0] {
		case "history":
			return runGateHistory(args[1:], stdout, stderr)
		case "diff":
			return runGateDiff(args[1:], stdout, stderr)
		case "help", "-h", "--help":
			fmt.Fprintln(stdout, gateUsage)
			return nil
		}
	}
	if run == nil {
		run = defaultGateRun
	}
	return runGateCheck(args, stdout, stderr, run)
}

// gateLedgerPath resolves --ledger, then $TARMAC_GATE_LEDGER, then the default file.
func gateLedgerPath(flagVal string) string {
	if flagVal != "" {
		return flagVal
	}
	if env := strings.TrimSpace(os.Getenv("TARMAC_GATE_LEDGER")); env != "" {
		return env
	}
	return gate.DefaultLedgerFile
}

// ---------------------------------------------------------------------------
// tarmac gate (run)

func runGateCheck(args []string, stdout, stderr io.Writer, run gateRunFunc) error {
	fs := flag.NewFlagSet("gate", flag.ContinueOnError)
	fs.SetOutput(stderr)
	u := fs.String("url", "", "coordinator URL (default $TARMAC_URL or http://127.0.0.1:8092)")
	kf := fs.String("key-file", "", "API key file (default $TARMAC_KEY_FILE)")
	model := fs.String("model", "", "logical model ID to gate (required)")
	recipe := fs.String("recipe", "", "pin the gate to this recipe (node auto-discovered from status)")
	node := fs.String("node", "", "pin the gate to this node")
	ref := fs.String("ref", "", "reference placement RECIPE[@NODE] for cross-recipe parity")
	ctxTokens := fs.Int("context", 0, "context ceiling in tokens (0 = from status, else runner default)")
	ceilingPct := fs.Float64("needle-ceiling-pct", 0.75, "long needle size as a fraction of --context")
	maxNeedle := fs.Int("max-needle-tokens", 32768, "cap for the auto-sized long needle")
	checks := fs.String("checks", "all", "checks to run: all or a comma list of "+strings.Join(gate.AllChecks, ","))
	effort := fs.String("effort-levels", "low,high", "reasoning_effort values to compare")
	skipAnthropic := fs.Bool("skip-anthropic", false, "skip /v1/messages checks")
	allowGreedy := fs.Bool("allow-greedy", false, "downgrade a greedy default sampler from FAIL to WARN")
	ledgerFlag := fs.String("ledger", "", "JSONL ledger path (default $TARMAC_GATE_LEDGER or "+gate.DefaultLedgerFile+")")
	noLedger := fs.Bool("no-ledger", false, "do not append this run to the ledger")
	note := fs.String("note", "", "label stored with this run (e.g. engine build)")
	timeout := fs.Duration("timeout", 5*time.Minute, "per-request timeout")
	asJSON := fs.Bool("json", false, "print the report as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *model == "" && fs.NArg() > 0 {
		*model = fs.Arg(0)
	}
	if *model == "" {
		return errors.New(gateUsage)
	}
	explicit := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { explicit[f.Name] = true })

	if *ctxTokens < 0 || *maxNeedle < 0 {
		return fmt.Errorf("--context and --max-needle-tokens must be >= 0")
	}
	if *ceilingPct <= 0 || *ceilingPct > 1 {
		return fmt.Errorf("--needle-ceiling-pct must be in (0, 1], got %g", *ceilingPct)
	}
	if *timeout <= 0 {
		return fmt.Errorf("--timeout must be > 0")
	}
	checkList, err := parseGateChecks(*checks)
	if err != nil {
		return err
	}
	efforts := splitList(*effort)
	if len(efforts) == 0 {
		return fmt.Errorf("--effort-levels must name at least one level")
	}

	target := gate.Target{Model: *model, Recipe: *recipe, Node: *node}
	if target.Pin() != "" {
		if _, _, err := envelope.ParsePin(target.Pin()); err != nil {
			return err
		}
	}
	var refTarget *gate.Target
	if strings.TrimSpace(*ref) != "" {
		rn, rr, err := envelope.ParsePin(*ref)
		if err != nil {
			return fmt.Errorf("--ref: %w", err)
		}
		refTarget = &gate.Target{Model: *model, Recipe: rr, Node: rn}
	}
	if refTarget == nil {
		for _, c := range checkList {
			if c == gate.CheckParity {
				return fmt.Errorf("--checks %s requires --ref RECIPE[@NODE]", gate.CheckParity)
			}
		}
	}

	cli, err := newCLIClient(*u, *kf)
	if err != nil {
		return err
	}

	// Best-effort discovery from coordinator status.
	needStatus := (target.Recipe != "" && target.Node == "") ||
		*ctxTokens == 0 ||
		(refTarget != nil && refTarget.Recipe != "" && refTarget.Node == "")
	if needStatus {
		st, err := fetchGateStatus(cli)
		if err != nil {
			fmt.Fprintf(stderr, "tarmac gate: status unavailable (%v); skipping auto-discovery\n", gateTrim(err.Error(), 160))
		} else {
			if target.Recipe != "" && target.Node == "" {
				n, msg := st.nodeForRecipe(target.Recipe)
				target.Node = n
				if msg != "" {
					fmt.Fprintf(stderr, "tarmac gate: %s\n", msg)
				}
			}
			if refTarget != nil && refTarget.Recipe != "" && refTarget.Node == "" {
				n, msg := st.nodeForRecipe(refTarget.Recipe)
				refTarget.Node = n
				if msg != "" {
					fmt.Fprintf(stderr, "tarmac gate: ref: %s\n", msg)
				}
			}
			if *ctxTokens == 0 {
				if c := st.contextFor(*model, target.Recipe); c > 0 {
					*ctxTokens = c
					if !*asJSON {
						fmt.Fprintf(stderr, "tarmac gate: context %d from coordinator status\n", c)
					}
				}
			}
		}
	}
	// An explicit --context above the needle cap means "test near this ceiling".
	if explicit["context"] && !explicit["max-needle-tokens"] && *ctxTokens > *maxNeedle {
		*maxNeedle = *ctxTokens
	}

	opts := gate.Options{
		Target:           target,
		Ref:              refTarget,
		Checks:           checkList,
		ContextTokens:    *ctxTokens,
		NeedleCeilingPct: *ceilingPct,
		MaxNeedleTokens:  *maxNeedle,
		EffortLevels:     efforts,
		SkipAnthropic:    *skipAnthropic,
		AllowGreedy:      *allowGreedy,
		Timeout:          *timeout,
		Note:             *note,
	}
	if !*asJSON {
		refLabel := ""
		if refTarget != nil {
			refLabel = "  ref=" + refTarget.Label()
		}
		fmt.Fprintf(stderr, "tarmac gate  model=%s  target=%s%s  checks=%s\n",
			*model, gateTargetLabel(target), refLabel, strings.Join(gateDisplayChecks(checkList, refTarget != nil), ","))
		opts.OnProgress = func(check string, res *gate.CheckResult) {
			if res == nil {
				fmt.Fprintf(stderr, "  %-10s running...\n", check)
				return
			}
			fmt.Fprintf(stderr, "  %-10s %-4s  %6.1fs  %s\n", check, res.Status, res.DurationS, gateTrim(res.Summary, 100))
		}
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	client := gate.NewClient(cli.baseURL, cli.token, *timeout)
	start := time.Now()
	report, runErr := run(ctx, client, opts)
	if runErr != nil && len(report.Checks) == 0 {
		return fmt.Errorf("gate run: %w", runErr)
	}
	fillGateReport(&report, opts, time.Since(start))

	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(report); err != nil {
			return err
		}
	} else {
		fmt.Fprintln(stderr)
		gate.FormatReportTable(stdout, report)
	}

	var ledgerErr error
	if !*noLedger {
		path := gateLedgerPath(*ledgerFlag)
		if ledgerErr = gate.AppendLedger(path, report); ledgerErr == nil && !*asJSON {
			fmt.Fprintf(stderr, "tarmac gate: appended run %s to %s\n", report.RunID, path)
		}
	}

	switch {
	case runErr != nil:
		return fmt.Errorf("gate run: %w", runErr)
	case ledgerErr != nil:
		return ledgerErr
	case report.Verdict == gate.StatusFail:
		var failed []string
		for _, c := range report.Checks {
			if c.Status == gate.StatusFail {
				failed = append(failed, c.Name)
			}
		}
		return fmt.Errorf("verdict FAIL (%s)", strings.Join(failed, ", "))
	}
	return nil
}

// parseGateChecks validates --checks via gate.ParseCheckList. "all" (or
// empty) returns nil so the runner uses its default set (parity only with a ref).
func parseGateChecks(v string) ([]string, error) {
	v = strings.TrimSpace(v)
	if v == "" || strings.EqualFold(v, "all") {
		return nil, nil
	}
	out, err := gate.ParseCheckList(v)
	if err != nil {
		return nil, fmt.Errorf("--checks: %w", err)
	}
	if len(out) == len(gate.AllChecks) {
		return nil, nil // "all" spelled out or embedded in the list
	}
	return out, nil
}

func gateDisplayChecks(list []string, hasRef bool) []string {
	if len(list) > 0 {
		return list
	}
	var out []string
	for _, c := range gate.AllChecks {
		if c == gate.CheckParity && !hasRef {
			continue
		}
		out = append(out, c)
	}
	return out
}

func splitList(v string) []string {
	var out []string
	for _, p := range strings.Split(v, ",") {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}

func gateTargetLabel(t gate.Target) string {
	if p := t.Pin(); p != "" {
		return p
	}
	return "(unpinned)"
}

// fillGateReport fills identity fields the runner left empty so every ledger
// line is self-describing.
func fillGateReport(r *gate.Report, opts gate.Options, elapsed time.Duration) {
	if r.RunID == "" {
		r.RunID = time.Now().UTC().Format("20060102-150405") + "-" + gate.Nonce()[:6]
	}
	if r.Timestamp.IsZero() {
		r.Timestamp = time.Now().UTC()
	}
	if r.Model == "" {
		r.Model = opts.Target.Model
	}
	if r.Recipe == "" {
		r.Recipe = opts.Target.Recipe
	}
	if r.Node == "" {
		r.Node = opts.Target.Node
	}
	if opts.Ref != nil {
		if r.RefRecipe == "" {
			r.RefRecipe = opts.Ref.Recipe
		}
		if r.RefNode == "" {
			r.RefNode = opts.Ref.Node
		}
	}
	if r.Note == "" {
		r.Note = opts.Note
	}
	if r.ContextTokens == 0 {
		r.ContextTokens = opts.ContextTokens
	}
	if r.DurationS == 0 {
		r.DurationS = elapsed.Seconds()
	}
	if r.Verdict == "" {
		r.Verdict = gate.StatusPass
		for _, c := range r.Checks {
			if c.Status == gate.StatusFail {
				r.Verdict = gate.StatusFail
				break
			}
			if c.Status == gate.StatusWarn {
				r.Verdict = gate.StatusWarn
			}
		}
	}
}

// ---------------------------------------------------------------------------
// Status discovery

type gateStatusNode struct {
	ID        string           `json:"id"`
	Health    types.NodeHealth `json:"health"`
	Recipes   []string         `json:"available_recipes"`
	Instances []struct {
		Recipe string `json:"recipe"`
		Model  string `json:"model"`
	} `json:"instances"`
}

type gateStatus struct {
	nodes []gateStatusNode
	raw   map[string]any
}

func fetchGateStatus(cli *cliClient) (*gateStatus, error) {
	var raw json.RawMessage
	if err := cli.doJSON(http.MethodGet, "/v1/tarmac/status", nil, &raw); err != nil {
		return nil, err
	}
	var typed struct {
		Nodes []gateStatusNode `json:"nodes"`
	}
	if err := json.Unmarshal(raw, &typed); err != nil {
		return nil, fmt.Errorf("decode status: %w", err)
	}
	st := &gateStatus{nodes: typed.Nodes}
	_ = json.Unmarshal(raw, &st.raw)
	return st, nil
}

// nodeForRecipe finds the node hosting recipe: a unique online advertiser,
// else a unique node already running it. Ambiguity or no match leaves the
// node empty (the coordinator picks) and returns an explanatory note.
func (s *gateStatus) nodeForRecipe(recipe string) (string, string) {
	var advertised, running []string
	for _, n := range s.nodes {
		if n.Health == types.NodeOffline {
			continue
		}
		has, live := false, false
		for _, r := range n.Recipes {
			has = has || r == recipe
		}
		for _, inst := range n.Instances {
			live = live || inst.Recipe == recipe
		}
		if has || live {
			advertised = append(advertised, n.ID)
		}
		if live {
			running = append(running, n.ID)
		}
	}
	sort.Strings(advertised)
	sort.Strings(running)
	switch {
	case len(advertised) == 1:
		return advertised[0], ""
	case len(running) == 1:
		return running[0], ""
	case len(advertised) == 0:
		return "", fmt.Sprintf("no online node advertises recipe %q; pinning recipe only", recipe)
	default:
		return "", fmt.Sprintf("recipe %q is on several nodes (%s); pinning recipe only (pass --node to choose)", recipe, strings.Join(advertised, ", "))
	}
}

// contextFor looks for a context size in status, most specific first:
// a running instance of recipe, then the model's guaranteed envelope, then a
// top-level guaranteed block. Field names are matched leniently because the
// status payload grows over time.
func (s *gateStatus) contextFor(model, recipe string) int {
	if s.raw == nil {
		return 0
	}
	if recipe != "" {
		for _, n := range asSlice(s.raw["nodes"]) {
			nm, _ := n.(map[string]any)
			for _, inst := range asSlice(nm["instances"]) {
				im, _ := inst.(map[string]any)
				if im["recipe"] == recipe {
					if c := ctxField(im); c > 0 {
						return c
					}
				}
			}
		}
	}
	if m := modelEntry(s.raw["models"], model); m != nil {
		if g, ok := m["guaranteed"].(map[string]any); ok {
			if c := ctxField(g); c > 0 {
				return c
			}
		}
		if c := ctxField(m); c > 0 {
			return c
		}
	}
	if g, ok := s.raw["guaranteed"].(map[string]any); ok {
		return ctxField(g)
	}
	return 0
}

func modelEntry(v any, model string) map[string]any {
	switch mv := v.(type) {
	case map[string]any:
		if m, ok := mv[model].(map[string]any); ok {
			return m
		}
	case []any:
		for _, e := range mv {
			m, _ := e.(map[string]any)
			if m == nil {
				continue
			}
			for _, k := range []string{"id", "model", "name"} {
				if s, _ := m[k].(string); s == model {
					return m
				}
			}
		}
	}
	return nil
}

func ctxField(m map[string]any) int {
	for _, k := range []string{"context", "context_tokens", "ctx_size", "n_ctx"} {
		switch v := m[k].(type) {
		case float64:
			if v > 0 {
				return int(v)
			}
		case string:
			if n, err := strconv.Atoi(v); err == nil && n > 0 {
				return n
			}
		}
	}
	return 0
}

func asSlice(v any) []any {
	s, _ := v.([]any)
	return s
}

func gateTrim(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) > n {
		return s[:n] + "..."
	}
	return s
}

// ---------------------------------------------------------------------------
// tarmac gate history

func runGateHistory(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("gate history", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ledgerFlag := fs.String("ledger", "", "JSONL ledger path (default $TARMAC_GATE_LEDGER or "+gate.DefaultLedgerFile+")")
	model := fs.String("model", "", "only runs whose model contains this")
	recipe := fs.String("recipe", "", "only runs whose recipe contains this")
	node := fs.String("node", "", "only runs whose node contains this")
	last := fs.Int("last", 20, "show the newest N runs (0 = all)")
	asJSON := fs.Bool("json", false, "print runs as a JSON array")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *last < 0 {
		return fmt.Errorf("--last must be >= 0")
	}
	path := gateLedgerPath(*ledgerFlag)
	all, err := gate.ReadLedger(path)
	if err != nil {
		return err
	}
	rs := gate.FilterLedger(all, *model, *recipe, *node)
	if *last > 0 && len(rs) > *last {
		rs = rs[len(rs)-*last:]
	}
	if *asJSON {
		if rs == nil {
			rs = []gate.Report{}
		}
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(rs)
	}
	if all == nil {
		fmt.Fprintf(stderr, "tarmac gate: no ledger at %s\n", path)
	}
	gate.FormatHistoryTable(stdout, rs)
	return nil
}

// ---------------------------------------------------------------------------
// tarmac gate diff

func runGateDiff(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("gate diff", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ledgerFlag := fs.String("ledger", "", "JSONL ledger path (default $TARMAC_GATE_LEDGER or "+gate.DefaultLedgerFile+")")
	model := fs.String("model", "", "only runs whose model contains this")
	recipe := fs.String("recipe", "", "only runs whose recipe contains this")
	node := fs.String("node", "", "only runs whose node contains this")
	baselineID := fs.String("baseline", "", "baseline run ID or unique prefix (default: run before the candidate)")
	candidateID := fs.String("candidate", "", "candidate run ID or unique prefix (default: latest matching run)")
	failOnReg := fs.Bool("fail-on-regression", false, "exit non-zero when any check regressed")
	asJSON := fs.Bool("json", false, "print the diff as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	path := gateLedgerPath(*ledgerFlag)
	all, err := gate.ReadLedger(path)
	if err != nil {
		return err
	}
	if len(all) == 0 {
		return fmt.Errorf("no gate runs in ledger %s", path)
	}
	matching := gate.FilterLedger(all, *model, *recipe, *node)

	var cand, base gate.Report
	candIdx := -1
	if *candidateID != "" {
		cand, err = findGateRun(all, *candidateID)
		if err != nil {
			return fmt.Errorf("--candidate: %w", err)
		}
		for i := range matching {
			if matching[i].RunID == cand.RunID {
				candIdx = i
			}
		}
	} else {
		if len(matching) == 0 {
			return fmt.Errorf("no gate runs in %s match the filters", path)
		}
		candIdx = len(matching) - 1
		cand = matching[candIdx]
	}
	if *baselineID != "" {
		base, err = findGateRun(all, *baselineID)
		if err != nil {
			return fmt.Errorf("--baseline: %w", err)
		}
	} else {
		if candIdx < 0 {
			candIdx = len(matching)
		}
		if candIdx < 1 {
			return fmt.Errorf("need at least 2 matching gate runs to diff (found %d in %s); pass --baseline", len(matching), path)
		}
		base = matching[candIdx-1]
	}

	d := gate.DiffReports(base, cand)
	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(d); err != nil {
			return err
		}
	} else {
		gate.FormatDiffTable(stdout, d)
	}
	if *failOnReg && d.Regressions > 0 {
		var names []string
		for _, cd := range d.CheckDiffs {
			if cd.Regression {
				names = append(names, fmt.Sprintf("%s %s->%s", cd.Name, cd.BaselineStatus, cd.CandidateStatus))
			}
		}
		return fmt.Errorf("%d check regression(s) from %s to %s: %s", d.Regressions, base.RunID, cand.RunID, strings.Join(names, ", "))
	}
	return nil
}

// findGateRun finds a run by exact ID, else by unique ID prefix. With
// duplicate IDs the newest wins.
func findGateRun(reports []gate.Report, id string) (gate.Report, error) {
	for i := len(reports) - 1; i >= 0; i-- {
		if reports[i].RunID == id {
			return reports[i], nil
		}
	}
	var hits []int
	for i, r := range reports {
		if strings.HasPrefix(r.RunID, id) {
			hits = append(hits, i)
		}
	}
	switch len(hits) {
	case 1:
		return reports[hits[0]], nil
	case 0:
		return gate.Report{}, fmt.Errorf("run %q not found in ledger", id)
	default:
		return gate.Report{}, fmt.Errorf("run prefix %q is ambiguous (%d matches)", id, len(hits))
	}
}
