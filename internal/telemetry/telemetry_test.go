package telemetry

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

// Real FNFL (qwen4-v100) /metrics while idle, captured from the V100 box (history trimmed).
const fnflIdle = `{"engine": {"name": "fnfl-v100", "model": "qwen4-v100", "parallel": 4}, "live": {"state": "idle", "running": 0, "queued": 0, "parallel": 4, "tok_s": null, "prefill_tok_s_mean": null, "prompt_read": null, "prompt_total": null, "slots": [{"slot": 0, "state": "idle", "held_tokens": 0}, {"slot": 1, "state": "idle", "held_tokens": 0}, {"slot": 2, "state": "idle", "held_tokens": 0}, {"slot": 3, "state": "idle", "held_tokens": 0}]}, "totals": {"output_tokens": 0, "prompt_tokens": 0, "requests": 0}, "hardware": {"gpus": []}, "history": {"tok_s": [0.0, 0.0]}, "time": 1796438729.8}`

// sFNX/Strata-style: 2 slots decoding, 1 reading, 1 idle, live.running + per-slot speeds, V100 GPUs.
const sfnxBusy = `{
  "engine": {"name": "sfnx", "batch_slots": 6},
  "live": {
    "state": "generating", "running": 3, "queued": 2, "tok_s": 131.4,
    "prefill_tok_s_mean": 950.0,
    "slots": [
      {"slot": 0, "state": "decoding", "tok_s": 66.2},
      {"slot": 1, "state": "generating", "tok_s": 65.2},
      {"slot": 2, "state": "reading", "read_tok_s": 1480.5, "prompt_read": 8192, "prompt_total": 32000},
      {"slot": 3, "state": "idle"}
    ]
  },
  "totals": {"output_tokens": 912345, "requests": 77, "drafts_offered": 1000, "drafts_accepted": 640},
  "requests": [{"prompt_tokens": 41234, "reused": 40000, "prompt_ms": 812.5, "output_tokens": 512}],
  "hardware": {"gpus": [
    {"index": 0, "name": "Tesla PG500-216", "util": 97, "mem_used": 30064771072, "mem_total": 34359738368, "temp": 71.25, "power": 243.71},
    {"index": 1, "name": "Tesla PG500-216", "util": 95, "mem_used": 29527900160, "mem_total": 34359738368, "temp": 68, "power": 231}
  ]}
}`

// Maya-style: live.active, no per-slot list, reading with only prefill_tok_s_mean.
const mayaReading = `{
  "engine": {"name": "maya", "parallel": 2},
  "live": {"state": "reading", "active": 1, "queued": 0, "tok_s": null, "prefill_tok_s_mean": 612.3, "prompt_read": 120000, "prompt_total": 400000},
  "requests": [{"prompt_tokens": 2000, "reused": 0, "prompt_ms": 3100}],
  "hardware": {"gpus": [{"index": 1, "name": "AMD Radeon RX 6900 XT", "util": "88", "mem_used": 16106127360, "mem_total": 17163091968, "temp": null, "power": null}]}
}`

func TestParseJSONMetricsRealFNFLIdle(t *testing.T) {
	snap, err := ParseJSONMetrics([]byte(fnflIdle), nil)
	if err != nil {
		t.Fatal(err)
	}
	if !snap.Healthy || snap.State != StateIdle {
		t.Fatalf("want healthy idle, got %+v", snap)
	}
	if snap.SlotsTotal != 4 || snap.SlotsBusy != 0 || snap.Queued != 0 {
		t.Fatalf("slots: %+v", snap)
	}
	if snap.DecodeTPS != 0 || snap.PrefillTPS != 0 || len(snap.GPUs) != 0 {
		t.Fatalf("idle should report no speed/GPUs: %+v", snap)
	}
}

func TestParseJSONMetricsSFNXBusy(t *testing.T) {
	snap, err := ParseJSONMetrics([]byte(sfnxBusy), nil)
	if err != nil {
		t.Fatal(err)
	}
	if snap.State != StateGenerating {
		t.Fatalf("state = %q", snap.State)
	}
	if snap.SlotsTotal != 6 || snap.SlotsBusy != 3 || snap.Queued != 2 {
		t.Fatalf("slots: total=%d busy=%d queued=%d", snap.SlotsTotal, snap.SlotsBusy, snap.Queued)
	}
	if snap.DecodeTPS != 131.4 {
		t.Fatalf("decode = %v (live.tok_s wins)", snap.DecodeTPS)
	}
	if snap.PrefillTPS != 1480.5 {
		t.Fatalf("prefill = %v (per-slot read_tok_s wins)", snap.PrefillTPS)
	}
	if snap.LastPromptTokens != 41234 || snap.LastReusedTokens != 40000 || snap.LastPrefillMS != 812.5 {
		t.Fatalf("last request: %+v", snap)
	}
	if len(snap.GPUs) != 2 {
		t.Fatalf("gpus = %d", len(snap.GPUs))
	}
	g := snap.GPUs[0]
	if g.Name != "V100 32GB" || g.BackendIndex != 0 || g.UtilPct != 97 {
		t.Fatalf("gpu0 = %+v", g)
	}
	if g.VRAMUsedGB != 28 || g.VRAMTotalGB != 32 || g.TempC != 71.3 || g.PowerW != 243.7 {
		t.Fatalf("gpu0 numbers = %+v", g)
	}
	if snap.GPUs[1].BackendIndex != 1 || snap.GPUs[1].VRAMUsedGB != 27.5 {
		t.Fatalf("gpu1 = %+v", snap.GPUs[1])
	}
}

func TestParseJSONMetricsSlotSumFallbacks(t *testing.T) {
	// No live.tok_s and no live.running: sum per-slot tok_s, count non-idle slots.
	doc := `{"live": {"state": "idle", "slots": [
		{"state": "decoding", "tok_s": 40.04}, {"state": "decoding", "tok_s": "39.5"},
		{"state": "idle"}, {"state": "idle"}]}}`
	snap, err := ParseJSONMetrics([]byte(doc), nil)
	if err != nil {
		t.Fatal(err)
	}
	if snap.State != StateGenerating || snap.DecodeTPS != 79.5 || snap.SlotsBusy != 2 || snap.SlotsTotal != 4 {
		t.Fatalf("got %+v", snap)
	}
}

func TestParseJSONMetricsMayaReading(t *testing.T) {
	snap, err := ParseJSONMetrics([]byte(mayaReading), nil)
	if err != nil {
		t.Fatal(err)
	}
	if snap.State != StateReading || snap.SlotsBusy != 1 || snap.SlotsTotal != 2 {
		t.Fatalf("got %+v", snap)
	}
	if snap.PrefillTPS != 612.3 || snap.DecodeTPS != 0 {
		t.Fatalf("speeds: %+v", snap)
	}
	if snap.LastPrefillMS != 3100 || snap.LastPromptTokens != 2000 {
		t.Fatalf("last: %+v", snap)
	}
	g := snap.GPUs[0]
	if g.Name != "AMD Radeon RX 6900 XT" || g.BackendIndex != 1 || g.UtilPct != 88 || g.TempC != 0 || g.PowerW != 0 {
		t.Fatalf("gpu = %+v", g)
	}
	if g.VRAMTotalGB != 15.98 || g.VRAMUsedGB != 15 {
		t.Fatalf("gpu vram = %+v", g)
	}
}

func TestParseJSONMetricsPromptReadDelta(t *testing.T) {
	// Reading slot with prompt_read but no speed fields: speed comes from progress across polls.
	mk := func(read int) []byte {
		return []byte(`{"live": {"state": "reading", "running": 1, "parallel": 4,
			"slots": [{"state": "prefill", "prompt_read": ` + strconv.Itoa(read) + `, "prompt_total": 100000}]}}`)
	}
	var prev JSONDelta
	t0 := time.Now()
	s1, err := parseJSONMetricsAt(mk(10000), &prev, t0)
	if err != nil {
		t.Fatal(err)
	}
	if s1.PrefillTPS != 0 || !prev.Valid || prev.ReadSum != 10000 {
		t.Fatalf("first poll: snap=%+v prev=%+v", s1, prev)
	}
	s2, _ := parseJSONMetricsAt(mk(12000), &prev, t0.Add(2*time.Second))
	if s2.PrefillTPS != 1000 {
		t.Fatalf("delta prefill = %v, want 1000", s2.PrefillTPS)
	}
	// Too-short window: no estimate, but state advances.
	s3, _ := parseJSONMetricsAt(mk(12100), &prev, t0.Add(2*time.Second+50*time.Millisecond))
	if s3.PrefillTPS != 0 {
		t.Fatalf("short window prefill = %v", s3.PrefillTPS)
	}
	// Going idle clears the delta state.
	if _, err := parseJSONMetricsAt([]byte(fnflIdle), &prev, t0.Add(3*time.Second)); err != nil {
		t.Fatal(err)
	}
	if prev.Valid {
		t.Fatalf("idle should reset delta: %+v", prev)
	}
}

func TestParseJSONMetricsErrorsAndDown(t *testing.T) {
	for _, bad := range []string{``, `{`, `[1,2]`, `null`, `"x"`} {
		if _, err := ParseJSONMetrics([]byte(bad), nil); err == nil {
			t.Errorf("ParseJSONMetrics(%q) want error", bad)
		}
	}
	snap, err := ParseJSONMetrics([]byte(`{"live": {"state": "error"}}`), nil)
	if err != nil || snap.Healthy || snap.State != StateDown {
		t.Fatalf("error state: snap=%+v err=%v", snap, err)
	}
	snap, err = ParseJSONMetrics([]byte(`{}`), nil)
	if err != nil || !snap.Healthy || snap.State != StateIdle {
		t.Fatalf("empty object: snap=%+v err=%v", snap, err)
	}
}

const llamaProm1 = `# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 120000
# HELP llamacpp:prompt_seconds_total Prompt process time
# TYPE llamacpp:prompt_seconds_total counter
llamacpp:prompt_seconds_total 98.5
# HELP llamacpp:tokens_predicted_total Number of generation tokens processed.
# TYPE llamacpp:tokens_predicted_total counter
llamacpp:tokens_predicted_total 50000
# HELP llamacpp:requests_processing Number of requests processing.
# TYPE llamacpp:requests_processing gauge
llamacpp:requests_processing 2
# HELP llamacpp:requests_deferred Number of requests deferred.
# TYPE llamacpp:requests_deferred gauge
llamacpp:requests_deferred 1
`

func llamaProm(prompt, predicted, processing, deferred string) string {
	return strings.NewReplacer(
		"llamacpp:prompt_tokens_total 120000", "llamacpp:prompt_tokens_total "+prompt,
		"llamacpp:tokens_predicted_total 50000", "llamacpp:tokens_predicted_total "+predicted,
		"llamacpp:requests_processing 2", "llamacpp:requests_processing "+processing,
		"llamacpp:requests_deferred 1", "llamacpp:requests_deferred "+deferred,
	).Replace(llamaProm1)
}

const llamaSlots = `[
 {"id": 0, "n_ctx": 98304, "is_processing": true, "params": {"temperature": 0.6}},
 {"id": 1, "n_ctx": 98304, "is_processing": true},
 {"id": 2, "n_ctx": 98304, "is_processing": false},
 {"id": 3, "n_ctx": 98304, "is_processing": false}
]`

func TestParseLlamaCppMetricsDeltas(t *testing.T) {
	var prev LlamaCppDelta
	t0 := time.Now()
	s1, err := ParseLlamaCppMetrics(llamaProm1, nil, &prev, t0)
	if err != nil {
		t.Fatal(err)
	}
	// First poll: no rate yet, processing>0 => reading.
	if s1.DecodeTPS != 0 || s1.State != StateReading || s1.SlotsBusy != 2 || s1.Queued != 1 || s1.SlotsTotal != 0 {
		t.Fatalf("first: %+v", s1)
	}
	s2, err := ParseLlamaCppMetrics(llamaProm("124000", "50180", "2", "0"), []byte(llamaSlots), &prev, t0.Add(2*time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if s2.DecodeTPS != 90 || s2.PrefillTPS != 2000 || s2.State != StateGenerating {
		t.Fatalf("second: %+v", s2)
	}
	if s2.SlotsTotal != 4 || s2.SlotsBusy != 2 || s2.Queued != 0 {
		t.Fatalf("slots: %+v", s2)
	}
	// Idle: counters flat, no processing.
	s3, _ := ParseLlamaCppMetrics(llamaProm("124000", "50180", "0", "0"), nil, &prev, t0.Add(3*time.Second))
	if s3.State != StateIdle || s3.DecodeTPS != 0 || s3.PrefillTPS != 0 {
		t.Fatalf("idle: %+v", s3)
	}
	// Counter reset (server restart) never yields negative speed.
	s4, _ := ParseLlamaCppMetrics(llamaProm("10", "5", "1", "0"), nil, &prev, t0.Add(4*time.Second))
	if s4.DecodeTPS != 0 || s4.PrefillTPS != 0 {
		t.Fatalf("reset: %+v", s4)
	}
}

func TestParseLlamaCppMetricsSlotsVariants(t *testing.T) {
	// Old llama-server: numeric state field.
	old := `[{"id":0,"state":1,"n_ctx":8192},{"id":1,"state":0,"n_ctx":8192}]`
	s, err := ParseLlamaCppMetrics(llamaProm1, []byte(old), nil, time.Now())
	if err != nil || s.SlotsTotal != 2 || s.SlotsBusy != 1 {
		t.Fatalf("old slots: %+v err=%v", s, err)
	}
	// /slots disabled returns an error object: ignored.
	s, err = ParseLlamaCppMetrics(llamaProm1, []byte(`{"error":{"code":501,"message":"This server does not support slots endpoint."}}`), nil, time.Now())
	if err != nil || s.SlotsTotal != 0 || s.SlotsBusy != 2 {
		t.Fatalf("disabled slots: %+v err=%v", s, err)
	}
	if _, err := ParseLlamaCppMetrics(llamaProm1, []byte(`[{`), nil, time.Now()); err == nil {
		t.Fatal("malformed slots JSON should error")
	}
	if _, err := ParseLlamaCppMetrics("# nothing here\nfoo 1\n", nil, nil, time.Now()); err == nil {
		t.Fatal("text without llamacpp metrics should error")
	}
	// Labelled samples are summed.
	s, err = ParseLlamaCppMetrics("llamacpp:requests_processing{slot=\"0\"} 1\nllamacpp:requests_processing{slot=\"1\"} 1 1700000000\n", nil, nil, time.Now())
	if err != nil || s.SlotsBusy != 2 {
		t.Fatalf("labels: %+v err=%v", s, err)
	}
}

func TestParseComfyUIQueue(t *testing.T) {
	idle := `{"queue_running": [], "queue_pending": []}`
	s, err := ParseComfyUIQueue([]byte(idle))
	if err != nil || s.State != StateIdle || s.SlotsTotal != 1 || s.SlotsBusy != 0 || s.Queued != 0 || !s.Healthy {
		t.Fatalf("idle: %+v err=%v", s, err)
	}
	busy := `{"queue_running": [[12, "3f1c-uuid", {"3": {"class_type": "KSampler", "inputs": {}}}, {"client_id": "x"}, ["9"]]],
	          "queue_pending": [[13, "a", {}, {}, []], [14, "b", {}, {}, []]]}`
	s, err = ParseComfyUIQueue([]byte(busy))
	if err != nil || s.State != StateBusy || s.SlotsBusy != 1 || s.Queued != 2 {
		t.Fatalf("busy: %+v err=%v", s, err)
	}
	if _, err := ParseComfyUIQueue([]byte(`not json`)); err == nil {
		t.Fatal("want error")
	}
}

func TestHealthFor(t *testing.T) {
	now := time.Now()
	s, o := DefaultSuspectAfter, DefaultOfflineAfter
	cases := []struct {
		age  time.Duration
		want types.NodeHealth
	}{
		{0, types.NodeHealthy},
		{4999 * time.Millisecond, types.NodeHealthy},
		{5 * time.Second, types.NodeSuspect},
		{15 * time.Second, types.NodeSuspect},
		{15*time.Second + time.Millisecond, types.NodeOffline},
	}
	for _, c := range cases {
		if got := HealthFor(now.Add(-c.age), now, s, o); got != c.want {
			t.Errorf("age %v: got %s want %s", c.age, got, c.want)
		}
	}
	if HealthFor(time.Time{}, now, s, o) != types.NodeOffline {
		t.Error("never-seen target should be offline")
	}
}

// --- Poller ---

type fakeBackend struct {
	srv       *httptest.Server
	down      atomic.Bool
	authSeen  atomic.Value
	metricHit atomic.Int64
}

func newFakeBackend(t *testing.T, metrics string) *fakeBackend {
	fb := &fakeBackend{}
	fb.authSeen.Store("")
	fb.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fb.authSeen.Store(r.Header.Get("Authorization"))
		if fb.down.Load() {
			http.Error(w, "loading", http.StatusServiceUnavailable)
			return
		}
		switch r.URL.Path {
		case "/health":
			w.Write([]byte(`{"status":"ok"}`))
		case "/metrics":
			fb.metricHit.Add(1)
			w.Write([]byte(metrics))
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(fb.srv.Close)
	return fb
}

// Deterministic state machine walk with a fake clock: healthy -> suspect -> offline -> healthy.
func TestPollerStateMachineFakeClock(t *testing.T) {
	fb := newFakeBackend(t, sfnxBusy)
	var mu sync.Mutex
	var got []types.NodeHealth
	var snaps []Snapshot
	p := NewPoller(PollerConfig{
		OnUpdate: func(id string, h types.NodeHealth, s Snapshot) {
			mu.Lock()
			got = append(got, h)
			snaps = append(snaps, s)
			mu.Unlock()
		},
	}, []ExternalTarget{{
		ID: "box/sfnx", HealthURL: fb.srv.URL + "/health", MetricsURL: fb.srv.URL + "/metrics",
		Adapter: AdapterJSONMetrics, BearerToken: "s3cret",
	}})
	clock := time.Now()
	p.now = func() time.Time { return clock }
	st := p.targets["box/sfnx"]
	step := func(advance time.Duration) {
		clock = clock.Add(advance)
		p.probe(context.Background(), st)
	}

	step(0) // OK
	fb.down.Store(true)
	step(4 * time.Second) // 4s since OK: still healthy
	step(2 * time.Second) // 6s: suspect
	step(9 * time.Second) // 15s: suspect
	step(1 * time.Second) // 16s: offline
	fb.down.Store(false)
	step(1 * time.Second) // recovered

	want := []types.NodeHealth{types.NodeHealthy, types.NodeHealthy, types.NodeSuspect, types.NodeSuspect, types.NodeOffline, types.NodeHealthy}
	mu.Lock()
	defer mu.Unlock()
	if len(got) != len(want) {
		t.Fatalf("got %v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("step %d: got %v want %v", i, got, want)
		}
	}
	if !snaps[0].Healthy || snaps[0].State != StateGenerating || snaps[0].SlotsTotal != 6 || len(snaps[0].GPUs) != 2 {
		t.Fatalf("healthy snap = %+v", snaps[0])
	}
	// Healthy-but-probe-failed keeps last good picture.
	if !snaps[1].Healthy || snaps[1].SlotsTotal != 6 {
		t.Fatalf("grace snap = %+v", snaps[1])
	}
	// Suspect: last known picture, not admitting.
	if snaps[2].Healthy || snaps[2].State != StateGenerating || snaps[2].SlotsBusy != 3 {
		t.Fatalf("suspect snap = %+v", snaps[2])
	}
	if snaps[4].Healthy || snaps[4].State != StateDown || snaps[4].SlotsTotal != 0 || snaps[4].GPUs != nil {
		t.Fatalf("offline snap = %+v", snaps[4])
	}
	if !snaps[5].Healthy || snaps[5].State != StateGenerating {
		t.Fatalf("recovered snap = %+v", snaps[5])
	}
	if a, _ := fb.authSeen.Load().(string); a != "Bearer s3cret" {
		t.Fatalf("auth header = %q", a)
	}
	h, s, ok := p.Status("box/sfnx")
	if !ok || h != types.NodeHealthy || s.SlotsTotal != 6 {
		t.Fatalf("Status = %v %+v %v", h, s, ok)
	}
}

// Real-time run with shortened thresholds and the background loop.
func TestPollerLiveRecovery(t *testing.T) {
	fb := newFakeBackend(t, llamaProm1)
	type upd struct {
		h types.NodeHealth
		s Snapshot
	}
	updates := make(chan upd, 1024)
	p := NewPoller(PollerConfig{
		Interval:       10 * time.Millisecond,
		RequestTimeout: 200 * time.Millisecond,
		SuspectAfter:   60 * time.Millisecond,
		OfflineAfter:   150 * time.Millisecond,
		OnUpdate: func(id string, h types.NodeHealth, s Snapshot) {
			if id != "pc/swift" {
				t.Errorf("unexpected id %q", id)
			}
			select {
			case updates <- upd{h, s}:
			default:
			}
		},
	}, []ExternalTarget{{
		ID: "pc/swift", HealthURL: fb.srv.URL + "/health", MetricsURL: fb.srv.URL + "/metrics", Adapter: AdapterLlamaCpp,
	}})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := p.Start(ctx); err != nil {
		t.Fatal(err)
	}
	if err := p.Start(ctx); err == nil {
		t.Fatal("second Start should fail")
	}
	defer p.Stop()

	waitFor := func(want types.NodeHealth) Snapshot {
		t.Helper()
		deadline := time.After(3 * time.Second)
		for {
			select {
			case u := <-updates:
				if u.h == want {
					return u.s
				}
			case <-deadline:
				t.Fatalf("timed out waiting for %s", want)
			}
		}
	}
	s := waitFor(types.NodeHealthy)
	if !s.Healthy || s.SlotsBusy != 2 || s.Queued != 1 {
		t.Fatalf("healthy snap = %+v", s)
	}
	fb.down.Store(true)
	if s := waitFor(types.NodeSuspect); s.Healthy {
		t.Fatalf("suspect snap healthy: %+v", s)
	}
	if s := waitFor(types.NodeOffline); s.State != StateDown {
		t.Fatalf("offline snap = %+v", s)
	}
	fb.down.Store(false)
	if s := waitFor(types.NodeHealthy); !s.Healthy {
		t.Fatalf("recovered snap = %+v", s)
	}
	p.Stop()
	p.Stop() // idempotent
}

func TestPollerUpdateTargetsHotReload(t *testing.T) {
	a := newFakeBackend(t, `{"queue_running": [], "queue_pending": [[1]]}`)
	b := newFakeBackend(t, fnflIdle)
	var mu sync.Mutex
	seen := map[string]int{}
	p := NewPoller(PollerConfig{
		Interval: 5 * time.Millisecond,
		OnUpdate: func(id string, h types.NodeHealth, s Snapshot) {
			mu.Lock()
			seen[id]++
			mu.Unlock()
		},
	}, []ExternalTarget{{ID: "comfy", HealthURL: a.srv.URL + "/health", MetricsURL: a.srv.URL + "/metrics", Adapter: AdapterComfyUIQueue}})
	if err := p.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer p.Stop()

	count := func(id string) int { mu.Lock(); defer mu.Unlock(); return seen[id] }
	eventually(t, func() bool { return count("comfy") > 2 })

	// Hammer UpdateTargets concurrently with polling (race detector).
	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			ts := []ExternalTarget{{ID: "comfy", HealthURL: a.srv.URL + "/health", MetricsURL: a.srv.URL + "/metrics", Adapter: AdapterComfyUIQueue}}
			if i%2 == 0 {
				ts = append(ts, ExternalTarget{ID: "fnfl", MetricsURL: b.srv.URL + "/metrics", Adapter: AdapterJSONMetrics})
			}
			p.UpdateTargets(ts)
		}(i)
	}
	wg.Wait()

	// Final set: only fnfl (liveness from metrics, no health URL).
	p.UpdateTargets([]ExternalTarget{{ID: "fnfl", MetricsURL: b.srv.URL + "/metrics", Adapter: AdapterJSONMetrics}})
	eventually(t, func() bool {
		h, s, ok := p.Status("fnfl")
		return ok && h == types.NodeHealthy && s.SlotsTotal == 4
	})
	if _, _, ok := p.Status("comfy"); ok {
		t.Fatal("removed target still tracked")
	}
	before := count("comfy")
	time.Sleep(50 * time.Millisecond)
	if after := count("comfy"); after > before+1 { // at most one in-flight probe may land... and is dropped
		t.Fatalf("removed target still polled: %d -> %d", before, after)
	}
}

func TestPollerProxyOnlyAndMetricsFailure(t *testing.T) {
	fb := newFakeBackend(t, `garbage`)
	var errs atomic.Int64
	p := NewPoller(PollerConfig{OnError: func(string, error) { errs.Add(1) }}, []ExternalTarget{
		{ID: "proxy", HealthURL: fb.srv.URL + "/health", Adapter: AdapterProxyOnly},
		{ID: "bad-metrics", HealthURL: fb.srv.URL + "/health", MetricsURL: fb.srv.URL + "/metrics", Adapter: AdapterJSONMetrics},
		{ID: "no-urls", Adapter: AdapterJSONMetrics},
	})
	for _, id := range []string{"proxy", "bad-metrics", "no-urls"} {
		p.probe(context.Background(), p.targets[id])
	}
	if h, s, _ := p.Status("proxy"); h != types.NodeHealthy || !s.Healthy || s.State != StateIdle {
		t.Fatalf("proxy-only: %s %+v", h, s)
	}
	// Health endpoint fine, metrics unparseable: still alive, error reported.
	if h, s, _ := p.Status("bad-metrics"); h != types.NodeHealthy || !s.Healthy {
		t.Fatalf("bad-metrics: %s %+v", h, s)
	}
	if h, _, _ := p.Status("no-urls"); h != types.NodeOffline {
		t.Fatalf("no-urls: %s", h)
	}
	if errs.Load() < 2 {
		t.Fatalf("errors reported = %d", errs.Load())
	}
}

func eventually(t *testing.T, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("condition not met in time")
}

// openAIBackend mimics vLLM / SGLang / Ollama: /health works, llama.cpp-only
// endpoints are missing. slotsCode/metricsCode set the answer for those paths.
type openAIBackend struct {
	srv         *httptest.Server
	slotsCode   atomic.Int64
	metricsCode atomic.Int64
	slotsHit    atomic.Int64
	metricsHit  atomic.Int64
}

func newOpenAIBackend(t *testing.T, metrics string) *openAIBackend {
	b := &openAIBackend{}
	b.slotsCode.Store(http.StatusNotFound)
	b.metricsCode.Store(http.StatusOK)
	b.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			w.Write([]byte(`{"status":"ok"}`))
		case "/slots":
			b.slotsHit.Add(1)
			code := int(b.slotsCode.Load())
			if code == http.StatusOK {
				w.Write([]byte(llamaSlots))
				return
			}
			http.Error(w, `{"detail":"Not Found"}`, code)
		case "/metrics":
			b.metricsHit.Add(1)
			code := int(b.metricsCode.Load())
			if code == http.StatusOK {
				w.Write([]byte(metrics))
				return
			}
			http.Error(w, `{"detail":"Method Not Allowed"}`, code)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(b.srv.Close)
	return b
}

type errLog struct {
	mu   sync.Mutex
	errs []error
}

func (l *errLog) add(_ string, err error) { l.mu.Lock(); l.errs = append(l.errs, err); l.mu.Unlock() }
func (l *errLog) snapshot() []error {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]error(nil), l.errs...)
}

func TestSlotsNotFoundStaysHealthyAndBacksOff(t *testing.T) {
	b := newOpenAIBackend(t, llamaProm1)
	var log errLog
	target := ExternalTarget{
		ID: "pc/sglang", HealthURL: b.srv.URL + "/health", MetricsURL: b.srv.URL + "/metrics",
		SlotsURL: b.srv.URL + "/slots", Adapter: AdapterLlamaCpp,
	}
	p := NewPoller(PollerConfig{OnError: log.add}, []ExternalTarget{target})
	clock := time.Now()
	p.now = func() time.Time { return clock }
	probe := func() {
		clock = clock.Add(time.Second)
		p.probe(context.Background(), p.targets[target.ID])
	}

	for i := 0; i < 6; i++ {
		probe()
		h, s, _ := p.Status(target.ID)
		if h != types.NodeHealthy || !s.Healthy || s.SlotsBusy != 2 {
			t.Fatalf("tick %d: %s %+v", i, h, s)
		}
	}
	if n := b.slotsHit.Load(); n != 1 {
		t.Fatalf("/slots hit %d times, want 1 then backed off", n)
	}
	if n := b.metricsHit.Load(); n != 6 {
		t.Fatalf("/metrics hit %d times, want every tick", n)
	}
	errs := log.snapshot()
	if len(errs) != 1 || !errors.Is(errs[0], ErrEndpointUnsupported) {
		t.Fatalf("errors = %v, want one ErrEndpointUnsupported notice", errs)
	}
	var se *HTTPStatusError
	if !errors.As(errs[0], &se) || se.StatusCode != http.StatusNotFound {
		t.Fatalf("notice should wrap the HTTP 404: %v", errs[0])
	}

	// Same definition re-applied: still backed off.
	p.UpdateTargets([]ExternalTarget{target})
	probe()
	if n := b.slotsHit.Load(); n != 1 {
		t.Fatalf("unchanged target re-probed /slots (%d hits)", n)
	}

	// Redefined target (e.g. engine restarted with --slots): probe again.
	b.slotsCode.Store(http.StatusOK)
	target.BearerToken = "rotated"
	p.UpdateTargets([]ExternalTarget{target})
	probe()
	probe()
	if n := b.slotsHit.Load(); n != 3 {
		t.Fatalf("/slots hits after redefinition = %d, want 3", n)
	}
	if len(log.snapshot()) != 1 {
		t.Fatalf("new errors after redefinition: %v", log.snapshot())
	}
}

func TestSlotsMissingVariants(t *testing.T) {
	for _, code := range []int{http.StatusMethodNotAllowed, http.StatusNotImplemented} {
		b := newOpenAIBackend(t, llamaProm1)
		b.slotsCode.Store(int64(code))
		var log errLog
		p := NewPoller(PollerConfig{OnError: log.add}, []ExternalTarget{{
			ID: "x", HealthURL: b.srv.URL + "/health", MetricsURL: b.srv.URL + "/metrics",
			SlotsURL: b.srv.URL + "/slots", Adapter: AdapterLlamaCpp,
		}})
		for i := 0; i < 3; i++ {
			p.probe(context.Background(), p.targets["x"])
		}
		if h, _, _ := p.Status("x"); h != types.NodeHealthy {
			t.Fatalf("HTTP %d: health %s", code, h)
		}
		if n := b.slotsHit.Load(); n != 1 {
			t.Fatalf("HTTP %d: /slots hit %d times", code, n)
		}
		if errs := log.snapshot(); len(errs) != 1 || !errors.Is(errs[0], ErrEndpointUnsupported) {
			t.Fatalf("HTTP %d: errors %v", code, errs)
		}
	}
}

// A transient server error is not "unsupported": keep probing and reporting.
func TestSlotsTransientErrorKeepsProbing(t *testing.T) {
	b := newOpenAIBackend(t, llamaProm1)
	b.slotsCode.Store(http.StatusServiceUnavailable)
	var log errLog
	p := NewPoller(PollerConfig{OnError: log.add}, []ExternalTarget{{
		ID: "x", HealthURL: b.srv.URL + "/health", MetricsURL: b.srv.URL + "/metrics",
		SlotsURL: b.srv.URL + "/slots", Adapter: AdapterLlamaCpp,
	}})
	for i := 0; i < 3; i++ {
		p.probe(context.Background(), p.targets["x"])
	}
	if h, _, _ := p.Status("x"); h != types.NodeHealthy {
		t.Fatalf("health %s", h)
	}
	if n := b.slotsHit.Load(); n != 3 {
		t.Fatalf("/slots hit %d times, want 3", n)
	}
	errs := log.snapshot()
	if len(errs) != 3 || errors.Is(errs[0], ErrEndpointUnsupported) {
		t.Fatalf("errors = %v", errs)
	}
}

// vLLM-style: /health fine, metrics endpoint answers 405 -> healthy, one
// notice, then health-only polling. Without a health URL a 404 on metrics is
// still a liveness failure.
func TestPollerMetricsUnsupportedWithHealthyBackend(t *testing.T) {
	b := newOpenAIBackend(t, fnflIdle)
	b.metricsCode.Store(http.StatusMethodNotAllowed)
	var log errLog
	p := NewPoller(PollerConfig{OnError: log.add}, []ExternalTarget{
		{ID: "vllm", HealthURL: b.srv.URL + "/health", MetricsURL: b.srv.URL + "/metrics", Adapter: AdapterJSONMetrics},
	})
	for i := 0; i < 5; i++ {
		p.probe(context.Background(), p.targets["vllm"])
		if h, s, _ := p.Status("vllm"); h != types.NodeHealthy || !s.Healthy || s.State != StateIdle {
			t.Fatalf("tick %d: %s %+v", i, h, s)
		}
	}
	if n := b.metricsHit.Load(); n != 1 {
		t.Fatalf("/metrics hit %d times, want 1", n)
	}
	if errs := log.snapshot(); len(errs) != 1 || !errors.Is(errs[0], ErrEndpointUnsupported) {
		t.Fatalf("errors = %v", errs)
	}

	b2 := newOpenAIBackend(t, fnflIdle)
	b2.metricsCode.Store(http.StatusNotFound)
	p2 := NewPoller(PollerConfig{}, []ExternalTarget{
		{ID: "no-health", MetricsURL: b2.srv.URL + "/metrics", Adapter: AdapterJSONMetrics},
	})
	for i := 0; i < 3; i++ {
		p2.probe(context.Background(), p2.targets["no-health"])
	}
	if h, _, _ := p2.Status("no-health"); h != types.NodeOffline {
		t.Fatalf("metrics-only 404 target: %s", h)
	}
	if n := b2.metricsHit.Load(); n != 3 {
		t.Fatalf("metrics-only target must keep probing for liveness: %d hits", n)
	}
}

// Background loop: a 404 /slots backend never accumulates /slots traffic.
func TestPollerSlotsBackoffLiveLoop(t *testing.T) {
	b := newOpenAIBackend(t, llamaProm1)
	var log errLog
	p := NewPoller(PollerConfig{Interval: 5 * time.Millisecond, OnError: log.add}, []ExternalTarget{{
		ID: "ollama", HealthURL: b.srv.URL + "/health", MetricsURL: b.srv.URL + "/metrics",
		SlotsURL: b.srv.URL + "/slots", Adapter: AdapterLlamaCpp,
	}})
	if err := p.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer p.Stop()
	eventually(t, func() bool { return b.metricsHit.Load() >= 10 })
	p.Stop()
	if n := b.slotsHit.Load(); n != 1 {
		t.Fatalf("/slots hit %d times over %d ticks", n, b.metricsHit.Load())
	}
	if h, _, _ := p.Status("ollama"); h != types.NodeHealthy {
		t.Fatalf("health %s", h)
	}
	if errs := log.snapshot(); len(errs) != 1 {
		t.Fatalf("errors = %v", errs)
	}
}
