package telemetry

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sync"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

// Liveness defaults from DESIGN.md §3.
const (
	DefaultPollInterval   = time.Second
	DefaultRequestTimeout = 1500 * time.Millisecond
	DefaultSuspectAfter   = 5 * time.Second
	DefaultOfflineAfter   = 15 * time.Second

	maxBodyBytes = 8 << 20
)

// ErrEndpointUnsupported marks a one-time notice that a backend answered a
// telemetry endpoint with HTTP 404/405/501 (e.g. vLLM, SGLang or Ollama have no
// llama.cpp /slots). The poller stops probing that endpoint until the target
// is redefined via UpdateTargets; the backend's health is unaffected. Callers
// can match it with errors.Is and log it at info level.
var ErrEndpointUnsupported = errors.New("telemetry endpoint not supported by backend; probing disabled")

// HTTPStatusError is returned for a non-2xx answer from a polled endpoint.
type HTTPStatusError struct {
	URL        string
	StatusCode int
}

func (e *HTTPStatusError) Error() string {
	return fmt.Sprintf("GET %s: HTTP %d", e.URL, e.StatusCode)
}

// endpointMissing reports whether err means the endpoint does not exist on
// this backend (as opposed to a transient failure): 404/405 from vLLM, SGLang
// or Ollama, or 501 from llama-server started without --slots.
func endpointMissing(err error) bool {
	var se *HTTPStatusError
	if !errors.As(err, &se) {
		return false
	}
	switch se.StatusCode {
	case http.StatusNotFound, http.StatusMethodNotAllowed, http.StatusNotImplemented:
		return true
	}
	return false
}

// endpointSupport remembers telemetry endpoints a backend has said it lacks.
type endpointSupport struct {
	noSlots   bool // SlotsURL answered 404/405/501
	noMetrics bool // MetricsURL answered 404/405/501 while HealthURL was healthy
}

// ExternalTarget is one backend the coordinator polls directly (no node agent).
type ExternalTarget struct {
	ID          string // stable key reported to OnUpdate
	HealthURL   string // GET, 2xx = alive; empty = liveness comes from MetricsURL
	MetricsURL  string // optional; parsed with Adapter
	SlotsURL    string // optional; llama-server /slots
	Adapter     string // llamacpp | json-metrics | comfyui-queue | proxy-only
	BearerToken string // optional; sent as Authorization: Bearer on every request
}

// PollerConfig configures a Poller. Zero durations take the defaults.
type PollerConfig struct {
	Interval       time.Duration
	RequestTimeout time.Duration
	SuspectAfter   time.Duration
	OfflineAfter   time.Duration
	Client         *http.Client

	// OnUpdate is called after every probe of a target. Calls for one target are
	// serialized; calls for different targets may run concurrently. It is never
	// called with Poller locks held.
	OnUpdate func(targetID string, health types.NodeHealth, snap Snapshot)
	// OnError, if set, receives probe and parse errors (for logging).
	OnError func(targetID string, err error)
}

// HealthFor applies the 2-step heartbeat state machine: healthy while the last
// successful probe is younger than suspectAfter, suspect up to offlineAfter,
// offline beyond it. A target never seen alive (zero lastOK) is offline.
func HealthFor(lastOK, now time.Time, suspectAfter, offlineAfter time.Duration) types.NodeHealth {
	if lastOK.IsZero() {
		return types.NodeOffline
	}
	age := now.Sub(lastOK)
	switch {
	case age < suspectAfter:
		return types.NodeHealthy
	case age <= offlineAfter:
		return types.NodeSuspect
	default:
		return types.NodeOffline
	}
}

type targetState struct {
	target   ExternalTarget
	inFlight bool
	lastOK   time.Time
	health   types.NodeHealth
	snap     Snapshot // last snapshot reported
	good     Snapshot // last snapshot parsed while alive
	hasGood  bool
	jsonPrev JSONDelta
	llamPrev LlamaCppDelta
	support  endpointSupport
}

// Poller polls a hot-reloadable set of ExternalTargets on a fixed interval.
type Poller struct {
	cfg    PollerConfig
	client *http.Client
	now    func() time.Time // coordinator monotonic clock; overridable in tests

	mu      sync.Mutex
	targets map[string]*targetState
	cancel  context.CancelFunc
	ctx     context.Context
	started bool
	stopped bool
	wg      sync.WaitGroup
}

// NewPoller builds a Poller for the given targets. Call Start to begin polling.
func NewPoller(cfg PollerConfig, targets []ExternalTarget) *Poller {
	if cfg.Interval <= 0 {
		cfg.Interval = DefaultPollInterval
	}
	if cfg.RequestTimeout <= 0 {
		cfg.RequestTimeout = DefaultRequestTimeout
	}
	if cfg.SuspectAfter <= 0 {
		cfg.SuspectAfter = DefaultSuspectAfter
	}
	if cfg.OfflineAfter <= 0 {
		cfg.OfflineAfter = DefaultOfflineAfter
	}
	if cfg.OfflineAfter < cfg.SuspectAfter {
		cfg.OfflineAfter = cfg.SuspectAfter
	}
	client := cfg.Client
	if client == nil {
		client = &http.Client{}
	}
	p := &Poller{
		cfg:     cfg,
		client:  client,
		now:     time.Now,
		targets: make(map[string]*targetState),
	}
	p.UpdateTargets(targets)
	return p
}

// UpdateTargets replaces the target set. Targets keep their liveness history when
// their ID survives; delta state is reset when a target's definition changes.
// Removed targets stop being reported, including any probe already in flight.
func (p *Poller) UpdateTargets(targets []ExternalTarget) {
	p.mu.Lock()
	defer p.mu.Unlock()
	next := make(map[string]*targetState, len(targets))
	for _, t := range targets {
		if t.ID == "" {
			continue
		}
		if st, ok := p.targets[t.ID]; ok {
			if st.target != t {
				st.target = t
				st.jsonPrev = JSONDelta{}
				st.llamPrev = LlamaCppDelta{}
				st.support = endpointSupport{} // re-probe endpoints of a redefined target
			}
			next[t.ID] = st
			continue
		}
		next[t.ID] = &targetState{target: t, health: types.NodeOffline}
	}
	p.targets = next
}

// Status returns the last reported health and snapshot for a target.
func (p *Poller) Status(targetID string) (types.NodeHealth, Snapshot, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	st, ok := p.targets[targetID]
	if !ok {
		return "", Snapshot{}, false
	}
	return st.health, cloneSnapshot(st.snap), true
}

// Start begins polling in the background; the first round runs immediately.
// It returns an error if the Poller was already started or stopped.
func (p *Poller) Start(ctx context.Context) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.started || p.stopped {
		return errors.New("telemetry: poller already started or stopped")
	}
	p.started = true
	p.ctx, p.cancel = context.WithCancel(ctx)
	p.wg.Add(1)
	go p.loop(p.ctx)
	return nil
}

// Stop cancels polling and waits for the loop and in-flight probes to finish.
// It is safe to call more than once and before Start.
func (p *Poller) Stop() {
	p.mu.Lock()
	p.stopped = true
	cancel := p.cancel
	p.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	p.wg.Wait()
}

func (p *Poller) loop(ctx context.Context) {
	defer p.wg.Done()
	ticker := time.NewTicker(p.cfg.Interval)
	defer ticker.Stop()
	p.pollRound(ctx)
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			p.pollRound(ctx)
		}
	}
}

// pollRound launches one probe per idle target; a target whose previous probe is
// still running is skipped so slow backends never pile up requests.
func (p *Poller) pollRound(ctx context.Context) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if ctx.Err() != nil {
		return
	}
	for _, st := range p.targets {
		if st.inFlight {
			continue
		}
		st.inFlight = true
		p.wg.Add(1)
		go func(st *targetState) {
			defer p.wg.Done()
			p.probe(ctx, st)
		}(st)
	}
}

// probe runs one health + metrics check for st and reports the result.
func (p *Poller) probe(ctx context.Context, st *targetState) {
	p.mu.Lock()
	t := st.target
	jsonPrev, llamPrev, support := st.jsonPrev, st.llamPrev, st.support
	p.mu.Unlock()

	alive, snap, parsed, errs := p.check(ctx, t, &jsonPrev, &llamPrev, &support)
	now := p.now()

	p.mu.Lock()
	st.inFlight = false
	if p.targets[t.ID] != st || st.target != t || ctx.Err() != nil {
		// Target removed or redefined mid-probe, or poller stopping: drop result.
		p.mu.Unlock()
		return
	}
	st.jsonPrev, st.llamPrev, st.support = jsonPrev, llamPrev, support
	if alive {
		st.lastOK = now
		if parsed {
			st.good = snap
			st.hasGood = true
		}
	}
	health := HealthFor(st.lastOK, now, p.cfg.SuspectAfter, p.cfg.OfflineAfter)
	var out Snapshot
	switch health {
	case types.NodeHealthy:
		if parsed {
			out = snap
		} else if st.hasGood {
			out = st.good // metrics briefly failed while health is fine
		} else {
			out = Snapshot{State: StateIdle}
		}
		out.Healthy = true
	case types.NodeSuspect:
		// Keep the last known picture for in-flight work; no new admissions.
		if st.hasGood {
			out = st.good
		} else {
			out = Snapshot{State: StateDown}
		}
		out.Healthy = false
	default:
		out = Snapshot{State: StateDown}
		st.hasGood = false
		st.good = Snapshot{}
	}
	out = cloneSnapshot(out)
	st.health = health
	st.snap = out
	onUpdate, onError := p.cfg.OnUpdate, p.cfg.OnError
	p.mu.Unlock()

	if onError != nil {
		for _, err := range errs {
			onError(t.ID, err)
		}
	}
	if onUpdate != nil {
		onUpdate(t.ID, health, cloneSnapshot(out))
	}
}

// check performs the HTTP requests for one target. alive reports liveness;
// parsed reports whether snap holds freshly parsed metrics. support records
// endpoints the backend lacks (404/405) so later probes skip them.
func (p *Poller) check(ctx context.Context, t ExternalTarget, jsonPrev *JSONDelta, llamPrev *LlamaCppDelta, support *endpointSupport) (alive bool, snap Snapshot, parsed bool, errs []error) {
	wantMetrics := t.MetricsURL != "" && t.Adapter != AdapterProxyOnly && t.Adapter != ""
	if wantMetrics && t.HealthURL != "" && support.noMetrics {
		// Metrics endpoint known missing: behave like proxy-only on health alone.
		wantMetrics = false
	}

	if t.HealthURL != "" {
		if _, err := p.get(ctx, t, t.HealthURL); err != nil {
			return false, Snapshot{}, false, []error{fmt.Errorf("health: %w", err)}
		}
		alive = true
	} else if !wantMetrics {
		return false, Snapshot{}, false, []error{errors.New("target has neither health_url nor metrics_url")}
	}
	if !wantMetrics {
		return alive, Snapshot{}, false, nil
	}

	body, err := p.get(ctx, t, t.MetricsURL)
	if err != nil {
		if alive && endpointMissing(err) {
			// Healthy OpenAI-compatible engine without this metrics endpoint:
			// note it once and fall back to health-only liveness.
			support.noMetrics = true
			return true, Snapshot{}, false, []error{fmt.Errorf("metrics: %w (%w)", ErrEndpointUnsupported, err)}
		}
		return alive, Snapshot{}, false, []error{fmt.Errorf("metrics: %w", err)}
	}
	switch t.Adapter {
	case AdapterJSONMetrics:
		snap, err = ParseJSONMetrics(body, jsonPrev)
	case AdapterComfyUIQueue:
		snap, err = ParseComfyUIQueue(body)
	case AdapterLlamaCpp:
		var slots []byte
		if t.SlotsURL != "" && !support.noSlots {
			s, serr := p.get(ctx, t, t.SlotsURL)
			switch {
			case serr != nil && endpointMissing(serr):
				// e.g. llama-server without --slots, or a non-llama.cpp engine.
				support.noSlots = true
				errs = append(errs, fmt.Errorf("slots: %w (%w)", ErrEndpointUnsupported, serr))
			case serr != nil:
				errs = append(errs, fmt.Errorf("slots: %w", serr))
			default:
				slots = s
			}
		}
		snap, err = ParseLlamaCppMetrics(string(body), slots, llamPrev, p.now())
		if err != nil && slots != nil {
			// Bad /slots must not hide good counters.
			errs = append(errs, err)
			snap, err = ParseLlamaCppMetrics(string(body), nil, llamPrev, p.now())
		}
	default:
		err = fmt.Errorf("unknown telemetry adapter %q", t.Adapter)
	}
	if err != nil {
		errs = append(errs, err)
		// Without a health URL, a metrics answer still proves the engine is up.
		return alive || t.HealthURL == "", Snapshot{}, false, errs
	}
	return true, snap, true, errs
}

func (p *Poller) get(ctx context.Context, t ExternalTarget, url string) ([]byte, error) {
	rctx, cancel := context.WithTimeout(ctx, p.cfg.RequestTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(rctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	if t.BearerToken != "" {
		req.Header.Set("Authorization", "Bearer "+t.BearerToken)
	}
	resp, err := p.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxBodyBytes))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		return nil, &HTTPStatusError{URL: url, StatusCode: resp.StatusCode}
	}
	return body, nil
}

func cloneSnapshot(s Snapshot) Snapshot {
	if s.GPUs != nil {
		s.GPUs = append([]types.GPUState(nil), s.GPUs...)
	}
	return s
}
