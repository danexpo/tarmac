package gate

import (
	"context"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/danexpo/tarmac/internal/envelope"
)

// DefaultRegistry returns the built-in check implementations keyed by check name.
func DefaultRegistry() map[string]CheckFunc {
	return map[string]CheckFunc{
		CheckCoherence: RunCoherenceCheck,
		CheckSampler:   RunSamplerCheck,
		CheckTools:     RunToolsCheck,
		CheckThinking:  RunThinkingCheck,
		CheckCache:     RunCacheCheck,
		CheckNeedle:    RunNeedleCheck,
		CheckParity:    RunParityCheck,
	}
}

// ParseCheckList parses a --checks value. "" or "all" selects AllChecks; otherwise a
// comma-separated subset (case-insensitive, duplicates ignored) returned in canonical order.
func ParseCheckList(raw string) ([]string, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" || strings.EqualFold(raw, "all") {
		return slices.Clone(AllChecks), nil
	}
	want := map[string]bool{}
	var unknown []string
	for _, part := range strings.Split(raw, ",") {
		name := strings.ToLower(strings.TrimSpace(part))
		if name == "" {
			continue
		}
		if name == "all" {
			return slices.Clone(AllChecks), nil
		}
		if !slices.Contains(AllChecks, name) {
			unknown = append(unknown, name)
			continue
		}
		want[name] = true
	}
	if len(unknown) > 0 {
		return nil, fmt.Errorf("unknown check(s) %s; valid checks: %s (or \"all\")",
			strings.Join(unknown, ", "), strings.Join(AllChecks, ", "))
	}
	if len(want) == 0 {
		return nil, fmt.Errorf("no checks selected; valid checks: %s (or \"all\")", strings.Join(AllChecks, ", "))
	}
	out := make([]string, 0, len(want))
	for _, name := range AllChecks {
		if want[name] {
			out = append(out, name)
		}
	}
	return out, nil
}

// Run executes the gate with the default 7-check registry.
func Run(ctx context.Context, c *Client, opts Options) Report {
	return RunWithChecks(ctx, c, opts, DefaultRegistry())
}

// RunWithChecks executes the requested checks (opts.Checks, or AllChecks when empty)
// in canonical order using registry, and aggregates the overall verdict.
func RunWithChecks(ctx context.Context, c *Client, opts Options, registry map[string]CheckFunc) Report {
	start := time.Now()
	rep := Report{
		RunID:         fmt.Sprintf("gate_%s_%s", start.UTC().Format("20060102T150405Z"), Nonce()),
		Timestamp:     start.UTC(),
		Model:         opts.Target.Model,
		Recipe:        opts.Target.Recipe,
		Node:          opts.Target.Node,
		Note:          opts.Note,
		ContextTokens: opts.ContextTokens,
	}
	if opts.Ref != nil {
		rep.RefRecipe = opts.Ref.Recipe
		rep.RefNode = opts.Ref.Node
	}

	// Observe placement headers on target requests so unpinned runs record where they ran.
	obs := &placementObserver{pin: opts.Target.Pin()}
	runClient := obs.wrap(c)

	for _, name := range orderedChecks(opts.Checks) {
		if opts.OnProgress != nil {
			opts.OnProgress(name, nil)
		}
		res := runOneCheck(ctx, runClient, opts, name, registry)
		rep.Checks = append(rep.Checks, res)
		if opts.OnProgress != nil {
			r := res
			opts.OnProgress(name, &r)
		}
	}

	rep.Verdict = aggregateVerdict(rep.Checks)
	node, recipe := obs.placement()
	if rep.Node == "" {
		rep.Node = node
	}
	if rep.Recipe == "" {
		rep.Recipe = recipe
	}
	rep.DurationS = ctxRound(time.Since(start).Seconds(), 3)
	return rep
}

// orderedChecks returns requested names in canonical order, followed by any
// non-canonical names in request order (deduplicated).
func orderedChecks(requested []string) []string {
	if len(requested) == 0 {
		return slices.Clone(AllChecks)
	}
	want := map[string]bool{}
	for _, n := range requested {
		want[strings.ToLower(strings.TrimSpace(n))] = true
	}
	var out []string
	for _, n := range AllChecks {
		if want[n] {
			out = append(out, n)
			delete(want, n)
		}
	}
	for _, n := range requested {
		n = strings.ToLower(strings.TrimSpace(n))
		if n != "" && want[n] {
			out = append(out, n)
			delete(want, n)
		}
	}
	return out
}

func runOneCheck(ctx context.Context, c *Client, opts Options, name string, registry map[string]CheckFunc) (res CheckResult) {
	start := time.Now()
	fn, ok := registry[name]
	if !ok || fn == nil {
		return CheckResult{Name: name, Status: StatusFail, Summary: fmt.Sprintf("unknown or unregistered check %q", name)}
	}
	defer func() {
		if p := recover(); p != nil {
			res = CheckResult{Name: name, Status: StatusFail, Summary: "check panicked", Errors: []string{fmt.Sprint(p)}}
		}
		if res.Name == "" {
			res.Name = name
		}
		if res.Status == "" {
			res.Status = StatusFail
			if res.Summary == "" {
				res.Summary = "check returned no status"
			}
		}
		if res.DurationS == 0 {
			res.DurationS = ctxRound(time.Since(start).Seconds(), 3)
		}
	}()
	return fn(ctx, c, opts)
}

// aggregateVerdict: FAIL if any check failed, else WARN if any warned, else PASS.
// A run where every check was skipped (or no checks ran) is SKIP.
func aggregateVerdict(checks []CheckResult) Status {
	anyFail, anyWarn, anyGraded := false, false, false
	for _, c := range checks {
		switch c.Status {
		case StatusFail:
			anyFail, anyGraded = true, true
		case StatusWarn:
			anyWarn, anyGraded = true, true
		case StatusPass:
			anyGraded = true
		}
	}
	switch {
	case anyFail:
		return StatusFail
	case anyWarn:
		return StatusWarn
	case anyGraded:
		return StatusPass
	default:
		return StatusSkip
	}
}

// placementObserver records the first X-Tarmac-Node / X-Tarmac-Recipe response
// headers seen on requests addressed to the target pin (not the parity reference).
type placementObserver struct {
	pin    string
	mu     sync.Mutex
	node   string
	recipe string
	base   http.RoundTripper
}

func (o *placementObserver) wrap(c *Client) *Client {
	if c == nil {
		return nil
	}
	cc := *c
	var hc http.Client
	if c.HTTP != nil {
		hc = *c.HTTP
	} else {
		hc = http.Client{Timeout: defaultRequestTimeout}
	}
	o.base = hc.Transport
	if o.base == nil {
		o.base = http.DefaultTransport
	}
	hc.Transport = o
	cc.HTTP = &hc
	return &cc
}

func (o *placementObserver) RoundTrip(req *http.Request) (*http.Response, error) {
	resp, err := o.base.RoundTrip(req)
	if err != nil || resp == nil {
		return resp, err
	}
	if req.Header.Get(envelope.HeaderPin) == o.pin {
		node, recipe := resp.Header.Get("X-Tarmac-Node"), resp.Header.Get("X-Tarmac-Recipe")
		o.mu.Lock()
		if o.node == "" && node != "" {
			o.node = node
		}
		if o.recipe == "" && recipe != "" {
			o.recipe = recipe
		}
		o.mu.Unlock()
	}
	return resp, nil
}

func (o *placementObserver) placement() (node, recipe string) {
	o.mu.Lock()
	defer o.mu.Unlock()
	return o.node, o.recipe
}
