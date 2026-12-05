package persist

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func sampleState() StickyState {
	ts := time.Date(2026, 12, 4, 20, 30, 0, 0, time.UTC)
	return StickyState{
		Version:   CurrentVersion,
		UpdatedAt: ts,
		Sticky: map[string]StickyEntry{
			"sess:9f2c1e7a": {NodeID: "pc", InstanceID: "pc/swift-4slot", Recipe: "swift-4slot", LastUsed: ts.Add(-30 * time.Second)},
			"sess:41aa08bd": {NodeID: "box", InstanceID: "box/sfnx-flash", Recipe: "sfnx-flash", LastUsed: ts},
		},
		SessionOutEWMA: map[string]float64{"sess:9f2c1e7a": 812.5, "sess:41aa08bd": 96},
	}
}

func TestSaveLoadRoundtrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "state", "nested", "sticky.json")
	var s StickyStore
	want := sampleState()
	if err := s.Save(path, want); err != nil {
		t.Fatal(err)
	}
	got, err := s.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if got.Version != CurrentVersion || !got.UpdatedAt.Equal(want.UpdatedAt) {
		t.Fatalf("header: %+v", got)
	}
	if len(got.Sticky) != 2 || len(got.SessionOutEWMA) != 2 {
		t.Fatalf("maps: %+v", got)
	}
	for k, w := range want.Sticky {
		g := got.Sticky[k]
		if g.NodeID != w.NodeID || g.InstanceID != w.InstanceID || g.Recipe != w.Recipe || !g.LastUsed.Equal(w.LastUsed) {
			t.Fatalf("entry %s: got %+v want %+v", k, g, w)
		}
	}
	if got.SessionOutEWMA["sess:9f2c1e7a"] != 812.5 {
		t.Fatalf("ewma: %+v", got.SessionOutEWMA)
	}

	fi, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm() != 0o600 {
		t.Fatalf("file mode %v, want 0600", fi.Mode().Perm())
	}
	di, err := os.Stat(filepath.Dir(path))
	if err != nil {
		t.Fatal(err)
	}
	if di.Mode().Perm() != 0o700 {
		t.Fatalf("dir mode %v, want 0700", di.Mode().Perm())
	}
	// No temp files left behind.
	entries, _ := os.ReadDir(filepath.Dir(path))
	if len(entries) != 1 || entries[0].Name() != "sticky.json" {
		names := []string{}
		for _, e := range entries {
			names = append(names, e.Name())
		}
		t.Fatalf("dir contents: %v", names)
	}
}

func TestSaveOverwritesAtomicallyAndFillsDefaults(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sticky.json")
	var s StickyStore
	if err := s.Save(path, sampleState()); err != nil {
		t.Fatal(err)
	}
	// Zero-value state: Version/UpdatedAt filled, nil maps written as {}.
	before := time.Now()
	if err := s.Save(path, StickyState{}); err != nil {
		t.Fatal(err)
	}
	raw, _ := os.ReadFile(path)
	if !strings.Contains(string(raw), `"sticky": {}`) || !strings.Contains(string(raw), `"session_out_ewma": {}`) {
		t.Fatalf("raw = %s", raw)
	}
	got, err := s.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if got.Version != CurrentVersion || got.UpdatedAt.Before(before.Add(-time.Second)) || len(got.Sticky) != 0 {
		t.Fatalf("got %+v", got)
	}
}

func TestStateHasNoTextFields(t *testing.T) {
	// Guard against someone adding prompt/message text to the persisted shape.
	raw, err := json.Marshal(sampleState())
	if err != nil {
		t.Fatal(err)
	}
	var generic map[string]any
	_ = json.Unmarshal(raw, &generic)
	allowed := map[string]bool{"version": true, "updated_at": true, "sticky": true, "session_out_ewma": true}
	for k := range generic {
		if !allowed[k] {
			t.Fatalf("unexpected persisted field %q", k)
		}
	}
	var e map[string]any
	b, _ := json.Marshal(StickyEntry{})
	_ = json.Unmarshal(b, &e)
	if len(e) != 4 {
		t.Fatalf("StickyEntry fields changed: %v", e)
	}
}

func TestLoadMissingFile(t *testing.T) {
	var s StickyStore
	st, err := s.Load(filepath.Join(t.TempDir(), "nope", "sticky.json"))
	if err != nil {
		t.Fatalf("missing file should not error: %v", err)
	}
	if st.Version != CurrentVersion || st.Sticky == nil || st.SessionOutEWMA == nil || len(st.Sticky) != 0 {
		t.Fatalf("got %+v", st)
	}
}

func TestLoadCorruptAndFutureVersion(t *testing.T) {
	dir := t.TempDir()
	var s StickyStore
	cases := map[string]string{
		"truncated.json": `{"version": 1, "sticky": {"a": {"node_id": "pc"`,
		"garbage.json":   "\x00\x01not json",
		"wrongtype.json": `{"sticky": [1,2,3]}`,
		"future.json":    `{"version": 99, "sticky": {}}`,
	}
	for name, body := range cases {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		st, err := s.Load(p)
		if err == nil {
			t.Errorf("%s: want error", name)
			continue
		}
		if !strings.Contains(err.Error(), p) {
			t.Errorf("%s: error should name the file: %v", name, err)
		}
		// Caller can still start fresh with the returned state.
		if st.Sticky == nil || st.SessionOutEWMA == nil || len(st.Sticky) != 0 {
			t.Errorf("%s: returned state not empty: %+v", name, st)
		}
	}
	// Version 0 (absent) and null maps load as current/empty.
	p := filepath.Join(dir, "old.json")
	os.WriteFile(p, []byte(`{"sticky": null, "session_out_ewma": {"k": 3.5}}`), 0o600)
	st, err := s.Load(p)
	if err != nil || st.Version != CurrentVersion || st.Sticky == nil || st.SessionOutEWMA["k"] != 3.5 {
		t.Fatalf("old: %+v err=%v", st, err)
	}
}

func TestSaveFailsWhenParentIsFile(t *testing.T) {
	dir := t.TempDir()
	blocker := filepath.Join(dir, "blocker")
	os.WriteFile(blocker, []byte("x"), 0o600)
	var s StickyStore
	if err := s.Save(filepath.Join(blocker, "sticky.json"), sampleState()); err == nil {
		t.Fatal("want error")
	}
}

// --- DebouncedSaver ---

type liveState struct {
	mu    sync.Mutex
	st    StickyState
	calls atomic.Int64
}

func (l *liveState) set(k string, v float64) {
	l.mu.Lock()
	l.st.SessionOutEWMA[k] = v
	l.mu.Unlock()
}

func (l *liveState) snapshot() StickyState {
	l.calls.Add(1)
	l.mu.Lock()
	defer l.mu.Unlock()
	out := Empty()
	for k, v := range l.st.SessionOutEWMA {
		out.SessionOutEWMA[k] = v
	}
	for k, v := range l.st.Sticky {
		out.Sticky[k] = v
	}
	return out
}

func TestDebouncedSaverCoalesces(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sticky.json")
	live := &liveState{st: Empty()}
	interval := 100 * time.Millisecond
	d := NewDebouncedSaver(path, interval, live.snapshot, func(err error) { t.Errorf("save error: %v", err) })

	start := time.Now()
	// 60 changes over ~300 ms from several goroutines.
	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 15; i++ {
				live.set("sess:"+string(rune('a'+g)), float64(i))
				d.MarkDirty()
				time.Sleep(20 * time.Millisecond)
			}
		}(g)
	}
	wg.Wait()
	if err := d.Close(); err != nil {
		t.Fatal(err)
	}
	elapsed := time.Since(start)
	saves := live.calls.Load()
	maxSaves := int64(elapsed/interval) + 3 // one immediate + one per interval + final flush + timing slack
	if saves < 2 || saves > maxSaves {
		t.Fatalf("saves = %d over %v (max %d)", saves, elapsed, maxSaves)
	}
	var s StickyStore
	got, err := s.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	for g := 0; g < 4; g++ {
		if v := got.SessionOutEWMA["sess:"+string(rune('a'+g))]; v != 14 {
			t.Fatalf("final value for %d = %v, want 14 (Flush must persist latest)", g, v)
		}
	}

	// After Close, MarkDirty is a no-op.
	before := live.calls.Load()
	d.MarkDirty()
	time.Sleep(3 * interval)
	if live.calls.Load() != before {
		t.Fatal("MarkDirty after Close triggered a save")
	}
}

func TestDebouncedSaverIntervalSpacing(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sticky.json")
	var mu sync.Mutex
	var times []time.Time
	interval := 80 * time.Millisecond
	d := NewDebouncedSaver(path, interval, func() StickyState {
		mu.Lock()
		times = append(times, time.Now())
		mu.Unlock()
		return Empty()
	}, nil)
	defer d.Close()

	d.MarkDirty() // first save fires immediately
	deadline := time.Now().Add(500 * time.Millisecond)
	for time.Now().Before(deadline) {
		d.MarkDirty()
		time.Sleep(5 * time.Millisecond)
	}
	time.Sleep(2 * interval)
	mu.Lock()
	defer mu.Unlock()
	if len(times) < 3 {
		t.Fatalf("only %d saves", len(times))
	}
	for i := 1; i < len(times); i++ {
		if gap := times[i].Sub(times[i-1]); gap < interval-10*time.Millisecond {
			t.Fatalf("saves %d and %d only %v apart (interval %v)", i-1, i, gap, interval)
		}
	}
}

func TestDebouncedSaverFlushWithoutChanges(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sticky.json")
	calls := 0
	d := NewDebouncedSaver(path, time.Hour, func() StickyState { calls++; return Empty() }, nil)
	if err := d.Flush(); err != nil || calls != 0 {
		t.Fatalf("flush clean: err=%v calls=%d", err, calls)
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatal("clean flush should not write a file")
	}
}

func TestDebouncedSaverFlushBeforeTimer(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sticky.json")
	var calls atomic.Int64
	d := NewDebouncedSaver(path, time.Hour, func() StickyState {
		calls.Add(1)
		st := Empty()
		st.SessionOutEWMA["k"] = 7
		return st
	}, nil)
	// Force a long wait: first save happens immediately, the second must wait an hour.
	d.MarkDirty()
	eventually(t, func() bool { return calls.Load() == 1 })
	d.MarkDirty()
	time.Sleep(20 * time.Millisecond)
	if calls.Load() != 1 {
		t.Fatal("second save should be debounced")
	}
	if err := d.Flush(); err != nil {
		t.Fatal(err)
	}
	if calls.Load() != 2 {
		t.Fatalf("Flush should save pending change; calls=%d", calls.Load())
	}
	var s StickyStore
	if st, err := s.Load(path); err != nil || st.SessionOutEWMA["k"] != 7 {
		t.Fatalf("load after flush: %+v %v", st, err)
	}
}

func TestDebouncedSaverErrorRetries(t *testing.T) {
	dir := t.TempDir()
	blocker := filepath.Join(dir, "blocker")
	os.WriteFile(blocker, []byte("x"), 0o600)
	var errs atomic.Int64
	d := NewDebouncedSaver(filepath.Join(blocker, "sticky.json"), 20*time.Millisecond, Empty, func(error) { errs.Add(1) })
	d.MarkDirty()
	eventually(t, func() bool { return errs.Load() >= 2 }) // retried after a failure
	if err := d.Close(); err == nil {
		t.Fatal("Close should surface the save error")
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
