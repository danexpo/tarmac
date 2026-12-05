package server

import (
	"bufio"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/types"
)

// withFastSSE shortens the stream cadence for one test. Register it before starting any server so its cleanup
// (restoring the package vars) runs after the server has closed and every handler has returned.
func withFastSSE(t *testing.T, interval, keepalive time.Duration) {
	t.Helper()
	prevI, prevK := defaultSSEInterval, defaultSSEKeepalive
	defaultSSEInterval, defaultSSEKeepalive = interval, keepalive
	t.Cleanup(func() { defaultSSEInterval, defaultSSEKeepalive = prevI, prevK })
}

type sseFrame struct {
	event   string
	data    string
	comment string
	retry   string
}

// readFrames parses an SSE stream into frames until the body errors (closed or context cancelled).
func readFrames(body *bufio.Reader, out chan<- sseFrame) {
	defer close(out)
	var f sseFrame
	for {
		line, err := body.ReadString('\n')
		if err != nil {
			return
		}
		line = strings.TrimRight(line, "\r\n")
		switch {
		case line == "":
			if f != (sseFrame{}) {
				out <- f
			}
			f = sseFrame{}
		case strings.HasPrefix(line, ":"):
			f.comment = strings.TrimSpace(strings.TrimPrefix(line, ":"))
		case strings.HasPrefix(line, "event: "):
			f.event = strings.TrimPrefix(line, "event: ")
		case strings.HasPrefix(line, "data: "):
			f.data += strings.TrimPrefix(line, "data: ")
		case strings.HasPrefix(line, "retry: "):
			f.retry = strings.TrimPrefix(line, "retry: ")
		}
	}
}

func nextFrame(t *testing.T, frames <-chan sseFrame, what string) sseFrame {
	t.Helper()
	select {
	case f, ok := <-frames:
		if !ok {
			t.Fatalf("stream ended while waiting for %s", what)
		}
		return f
	case <-time.After(3 * time.Second):
		t.Fatalf("timed out waiting for %s", what)
	}
	return sseFrame{}
}

func decodeSnapshot(t *testing.T, f sseFrame) scheduler.DashboardSnapshot {
	t.Helper()
	if f.event != "snapshot" {
		t.Fatalf("want event: snapshot, got %+v", f)
	}
	var snap scheduler.DashboardSnapshot
	if err := json.Unmarshal([]byte(f.data), &snap); err != nil {
		t.Fatalf("snapshot data is not valid JSON: %v (%q)", err, f.data)
	}
	return snap
}

func TestDashboardEventsStream(t *testing.T) {
	withFastSSE(t, 20*time.Millisecond, 35*time.Millisecond)
	srv, eng := newMetricsServer(t)

	handlerDone := make(chan struct{})
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer close(handlerDone)
		srv.handleDashboardEvents(w, r)
	}))
	t.Cleanup(ts.Close)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, ts.URL+"/api/events", nil)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := ts.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("want 200, got %d", resp.StatusCode)
	}
	for k, want := range map[string]string{
		"Content-Type":      "text/event-stream",
		"Cache-Control":     "no-cache",
		"Connection":        "keep-alive",
		"X-Accel-Buffering": "no",
	} {
		if got := resp.Header.Get(k); got != want {
			t.Errorf("header %s: want %q, got %q", k, want, got)
		}
	}

	frames := make(chan sseFrame, 64)
	go readFrames(bufio.NewReader(resp.Body), frames)

	if f := nextFrame(t, frames, "retry frame"); f.retry != "2000" {
		t.Fatalf("first frame should advertise retry: 2000, got %+v", f)
	}
	first := decodeSnapshot(t, nextFrame(t, frames, "initial snapshot"))
	if len(first.Nodes) != 3 {
		t.Fatalf("initial snapshot: want 3 nodes, got %+v", first.Nodes)
	}
	if first.Summary.ActiveRequests != 0 {
		t.Fatalf("initial snapshot: want 0 active, got %d", first.Summary.ActiveRequests)
	}

	// A routed turn must show up on a later tick without the client asking again.
	if plan := submitReq(eng, "sse-req-1"); plan.Action != types.ActionRoute {
		t.Fatalf("setup: want route, got %s (%s)", plan.Action, plan.Explain.Reason)
	}
	sawActive, sawKeepalive := false, false
	deadline := time.After(3 * time.Second)
	for !sawActive || !sawKeepalive {
		select {
		case f, ok := <-frames:
			if !ok {
				t.Fatal("stream ended early")
			}
			if f.comment == "keepalive" {
				sawKeepalive = true
				continue
			}
			snap := decodeSnapshot(t, f)
			for _, a := range snap.Active {
				if a.RequestID == "sse-req-1" {
					sawActive = true
				}
			}
		case <-deadline:
			t.Fatalf("timed out: sawActive=%v sawKeepalive=%v", sawActive, sawKeepalive)
		}
	}

	// Client goes away: the handler must return promptly.
	cancel()
	select {
	case <-handlerDone:
	case <-time.After(2 * time.Second):
		t.Fatal("handler did not exit after client context cancel")
	}
}

func TestDashboardEventsExitsOnCancel(t *testing.T) {
	withFastSSE(t, 10*time.Millisecond, time.Hour)
	srv, _ := newAdminTestServer(t, nil)

	ctx, cancel := context.WithCancel(context.Background())
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/api/events", nil).WithContext(ctx)
	done := make(chan struct{})
	go func() {
		defer close(done)
		srv.handleDashboardEvents(rec, req)
	}()
	time.Sleep(60 * time.Millisecond)
	cancel()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("handler did not exit after context cancel")
	}

	// Safe to inspect the recorder only after the handler returned.
	if ct := rec.Header().Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("Content-Type: want text/event-stream, got %q", ct)
	}
	if !rec.Flushed {
		t.Fatal("handler never flushed")
	}
	body := rec.Body.String()
	if n := strings.Count(body, "event: snapshot\ndata: {"); n < 2 {
		t.Fatalf("want initial snapshot plus at least one tick, got %d frames:\n%s", n, body)
	}
	if !strings.HasSuffix(body, "\n\n") {
		t.Fatal("stream must end on a frame boundary")
	}
}

func TestDashboardEventsAlreadyCancelled(t *testing.T) {
	srv, _ := newAdminTestServer(t, nil)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	rec := httptest.NewRecorder()
	done := make(chan struct{})
	go func() {
		defer close(done)
		srv.handleDashboardEvents(rec, httptest.NewRequest(http.MethodGet, "/api/events", nil).WithContext(ctx))
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("handler with a cancelled context did not return")
	}
	if n := strings.Count(rec.Body.String(), "event: snapshot"); n != 1 {
		t.Fatalf("want exactly the initial snapshot, got %d", n)
	}
}

func TestDashboardEventsMethodNotAllowed(t *testing.T) {
	srv, _ := newAdminTestServer(t, nil)
	h := http.HandlerFunc(srv.handleDashboardEvents)
	for _, m := range []string{http.MethodPost, http.MethodPut, http.MethodDelete} {
		rec := doReq(t, h, m, "/api/events", "", "")
		if rec.Code != http.StatusMethodNotAllowed {
			t.Fatalf("%s: want 405, got %d", m, rec.Code)
		}
		if rec.Header().Get("Allow") != http.MethodGet {
			t.Fatalf("%s: want Allow: GET, got %q", m, rec.Header().Get("Allow"))
		}
		if strings.HasPrefix(rec.Header().Get("Content-Type"), "text/event-stream") {
			t.Fatalf("%s: must not start a stream", m)
		}
	}
}

func TestDashboardExplain(t *testing.T) {
	srv, eng := newMetricsServer(t)
	h := http.HandlerFunc(srv.handleDashboardExplain)

	plan := submitReq(eng, "xp-req-1")
	if plan.Action != types.ActionRoute {
		t.Fatalf("setup: want route, got %s (%s)", plan.Action, plan.Explain.Reason)
	}

	rec := doReq(t, h, http.MethodGet, "/api/explain/xp-req-1", "", "")
	if rec.Code != http.StatusOK {
		t.Fatalf("known id: want 200, got %d %s", rec.Code, rec.Body.String())
	}
	if cc := rec.Header().Get("Cache-Control"); cc != "no-store" {
		t.Errorf("Cache-Control: want no-store, got %q", cc)
	}
	if ct := rec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
		t.Errorf("Content-Type: want application/json, got %q", ct)
	}
	var trace types.ExplainRecord
	if err := json.Unmarshal(rec.Body.Bytes(), &trace); err != nil {
		t.Fatalf("decode trace: %v", err)
	}
	if trace.RequestID != "xp-req-1" || trace.Action != types.ActionRoute {
		t.Fatalf("trace: got id=%q action=%q", trace.RequestID, trace.Action)
	}
	if trace.ChosenNode != "cuda-box" || trace.ChosenRecipe == "" || trace.Reason == "" {
		t.Fatalf("trace decision incomplete: %+v", trace)
	}
	if len(trace.Candidates) == 0 {
		t.Fatal("trace has no candidates")
	}
	winner, rejected := false, false
	for _, c := range trace.Candidates {
		if c.Eligible && c.NodeID == trace.ChosenNode && c.Recipe == trace.ChosenRecipe {
			winner = true
		}
		if !c.Eligible && c.RejectReason != "" {
			rejected = true
		}
	}
	if !winner {
		t.Fatalf("no eligible candidate matches the chosen placement: %+v", trace.Candidates)
	}
	if !rejected {
		t.Fatalf("draining/suspect nodes should appear as rejected candidates with a reason: %+v", trace.Candidates)
	}
	// Zero-PII: the trace carries no session key or prompt material.
	if strings.Contains(rec.Body.String(), "sess-xp-req-1") {
		t.Fatal("explain trace leaked the session key")
	}

	// Same trace with a trailing slash; the open read-only listener needs no key.
	if rec := doReq(t, h, http.MethodGet, "/api/explain/xp-req-1/", "", ""); rec.Code != http.StatusOK {
		t.Fatalf("trailing slash: want 200, got %d", rec.Code)
	}

	rec = doReq(t, h, http.MethodGet, "/api/explain/no-such-req", "", "")
	if rec.Code != http.StatusNotFound {
		t.Fatalf("unknown id: want 404, got %d", rec.Code)
	}
	if body := decodeBody(t, rec); !strings.Contains(body["error"].(string), "no-such-req") {
		t.Fatalf("404 body: %v", body)
	}

	if rec := doReq(t, h, http.MethodGet, "/api/explain/", "", ""); rec.Code != http.StatusBadRequest {
		t.Fatalf("empty id: want 400, got %d", rec.Code)
	}

	for _, m := range []string{http.MethodPost, http.MethodDelete} {
		rec := doReq(t, h, m, "/api/explain/xp-req-1", "", "")
		if rec.Code != http.StatusMethodNotAllowed {
			t.Fatalf("%s: want 405, got %d", m, rec.Code)
		}
	}
}

func dashboardScript(t *testing.T) string {
	t.Helper()
	html := string(dashboardHTML)
	start := strings.Index(html, "<script>")
	end := strings.Index(html, "</script>")
	if start < 0 || end < start {
		t.Fatal("dashboard script tag malformed")
	}
	return html[start+len("<script>") : end]
}

func TestDashboardHTMLLiveFeatures(t *testing.T) {
	html := string(dashboardHTML)
	for _, want := range []string{
		"new EventSource('/api/events')",
		"addEventListener('snapshot'",
		"fetch('/api/dashboard'",
		"'/api/explain/' + encodeURIComponent(",
		`id="explainDrawer"`,
		`id="xpClose"`,
		"const SPARK_N = 45;",
		"linearGradient",
		"data-explain=",
		"Explain",
	} {
		if !strings.Contains(html, want) {
			t.Errorf("dashboard HTML missing %q", want)
		}
	}
	if !strings.Contains(html, `<div class="xp-backdrop" id="explainDrawer" hidden>`) {
		t.Error("explain drawer must render hidden")
	}
	if strings.Contains(html, "localStorage") {
		t.Error("dashboard must not use localStorage")
	}
}

func TestDashboardScriptParses(t *testing.T) {
	node, err := exec.LookPath("node")
	if err != nil {
		t.Skip("node not installed; skipping JS syntax check")
	}
	path := filepath.Join(t.TempDir(), "dashboard.js")
	if err := os.WriteFile(path, []byte(dashboardScript(t)), 0o600); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, node, "--check", path).CombinedOutput()
	if err != nil {
		t.Fatalf("node --check failed: %v\n%s", err, out)
	}
}
