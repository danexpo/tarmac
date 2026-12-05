package server

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

//go:embed dashboard.html
var dashboardHTML []byte

// defaultSSEInterval is how often /api/events pushes a fresh dashboard snapshot. Pushing on every tick (rather
// than only on change) keeps elapsed/wait timers live in the browser; tests shorten it.
var defaultSSEInterval = 1 * time.Second

// defaultSSEKeepalive is how often /api/events writes a ": keepalive" comment so idle proxies and load balancers
// never time the stream out, independent of the snapshot cadence.
var defaultSSEKeepalive = 15 * time.Second

// sseRetryMS is the reconnect delay advertised to EventSource clients via the SSE "retry:" field.
const sseRetryMS = 2000

func (s *Server) handleDashboardUI(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" && r.URL.Path != "/ui" && r.URL.Path != "/ui/" {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(dashboardHTML)
}

func (s *Server) handleDashboardAPI(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	writeJSON(w, http.StatusOK, s.Engine.DashboardSnapshot())
}

func (s *Server) handleAdminDashboardAPI(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.requireAuth(w, r, true); !ok {
		return
	}
	s.handleDashboardAPI(w, r)
}

// handleDashboardEvents serves GET /api/events: a Server-Sent Events stream of zero-PII dashboard snapshots
// (the same payload as GET /api/dashboard). It pushes one snapshot immediately, then one per
// defaultSSEInterval, plus periodic keepalive comments, until the client disconnects or the server shuts down
// (the request context is cancelled).
func (s *Server) handleDashboardEvents(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", http.MethodGet)
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	rc := http.NewResponseController(w)
	// Streams outlive any server-wide WriteTimeout; clear the deadline where the writer supports it.
	_ = rc.SetWriteDeadline(time.Time{})

	h := w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	h.Set("Connection", "keep-alive")
	h.Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)

	// Advertise the reconnect delay, then send the first snapshot without waiting for a tick.
	if _, err := fmt.Fprintf(w, "retry: %d\n\n", sseRetryMS); err != nil {
		return
	}
	if err := s.writeSnapshotEvent(w); err != nil {
		return
	}
	if err := rc.Flush(); err != nil {
		// No streaming support on this writer: the initial frame is all the client gets.
		return
	}

	interval := defaultSSEInterval
	if interval <= 0 {
		interval = time.Second
	}
	keepalive := defaultSSEKeepalive
	if keepalive <= 0 {
		keepalive = 15 * time.Second
	}
	tick := time.NewTicker(interval)
	defer tick.Stop()
	ka := time.NewTicker(keepalive)
	defer ka.Stop()

	ctx := r.Context()
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
			if err := s.writeSnapshotEvent(w); err != nil {
				return
			}
		case <-ka.C:
			if _, err := io.WriteString(w, ": keepalive\n\n"); err != nil {
				return
			}
		}
		if err := rc.Flush(); err != nil {
			return
		}
	}
}

// writeSnapshotEvent writes one "event: snapshot" frame. json.Marshal never emits raw newlines, so the payload
// always fits a single SSE data line.
func (s *Server) writeSnapshotEvent(w http.ResponseWriter) error {
	payload, err := json.Marshal(s.Engine.DashboardSnapshot())
	if err != nil {
		return err
	}
	buf := make([]byte, 0, len(payload)+32)
	buf = append(buf, "event: snapshot\ndata: "...)
	buf = append(buf, payload...)
	buf = append(buf, '\n', '\n')
	_, err = w.Write(buf)
	return err
}

// handleDashboardExplain serves GET /api/explain/<req-id> on the read-only stats listener: the scheduler's routing
// decision trace (action, chosen placement, reason, and every scored candidate). The trace holds only node,
// recipe, token-count and timing data, never prompt text or session/API keys, so it is as safe to expose as
// /api/dashboard, which already lists the same request IDs.
func (s *Server) handleDashboardExplain(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", http.MethodGet)
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}
	reqID := strings.Trim(strings.TrimPrefix(r.URL.Path, "/api/explain/"), "/")
	if reqID == "" || strings.Contains(reqID, "/") {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "request id required"})
		return
	}
	rec, ok := s.Engine.Explain(reqID)
	if !ok {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": fmt.Sprintf("no explain record for %q", reqID)})
		return
	}
	writeJSON(w, http.StatusOK, rec)
}
