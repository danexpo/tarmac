package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/proxy"
	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/types"
)

// Server wires the Tarmac data plane, llama-swap compatibility shim, control plane, and stats endpoints.
type Server struct {
	Store    *config.Store
	Engine   *scheduler.Engine
	Proxy    *proxy.Handler
	OnReload func() error
}

// New creates a coordinator HTTP Server.
func New(store *config.Store, eng *scheduler.Engine, prx *proxy.Handler, onReload func() error) *Server {
	return &Server{
		Store:    store,
		Engine:   eng,
		Proxy:    prx,
		OnReload: onReload,
	}
}

// Handler returns the main coordinator HTTP mux (data plane + compat shim + control plane).
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()

	// Health
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"ok"}`))
	})

	// Data Plane (OpenAI + Anthropic native passthrough)
	mux.HandleFunc("/v1/chat/completions", s.Proxy.HandleLLM(types.ProtocolOpenAIChat))
	mux.HandleFunc("/v1/responses", s.Proxy.HandleLLM(types.ProtocolOpenAIResponses))
	mux.HandleFunc("/v1/messages", s.Proxy.HandleLLM(types.ProtocolAnthropicMessages))
	mux.HandleFunc("/v1/messages/count_tokens", s.Proxy.HandleLLM(types.ProtocolAnthropicCountTokens))
	mux.HandleFunc("/v1/models", s.Proxy.HandleModels)

	// llama-swap Compatibility Shim (so claude-router, swarm-wave, eval/run.sh, monitor.py keep working)
	mux.HandleFunc("/running", s.handleRunningCompat)
	mux.HandleFunc("/api/models/pause", s.handlePauseCompat)
	mux.HandleFunc("/api/models/resume", s.handleResumeCompat)
	mux.HandleFunc("/api/models/unload", s.handleUnloadCompat)
	mux.HandleFunc("/upstream/", s.handleUpstreamCompat)

	// Tarmac Control & Observability Plane
	mux.HandleFunc("/v1/tarmac/status", s.handleStatus)
	mux.HandleFunc("/v1/tarmac/budget", s.handleBudget)
	mux.HandleFunc("/v1/tarmac/explain/", s.handleExplain)
	mux.HandleFunc("/v1/tarmac/pins", s.handlePins)
	mux.HandleFunc("/v1/tarmac/pins/", s.handlePinByModel)
	mux.HandleFunc("/v1/tarmac/nodes/", s.handleNodes)
	mux.HandleFunc("/v1/tarmac/leases", s.handleLeases)
	mux.HandleFunc("/v1/tarmac/leases/", s.handleLeaseByID)
	mux.HandleFunc("/v1/tarmac/reload", s.handleReload)

	// Coordinator <-> Node Agent Desired-State Protocol (authenticated by cluster secret)
	mux.HandleFunc("/v1/tarmac/agent/heartbeat", s.handleAgentHeartbeat)
	mux.HandleFunc("/v1/tarmac/agent/watch", s.handleAgentWatch)

	// Aggregate stats endpoint (also served separately on StatsHandler for stats_listen)
	mux.HandleFunc("/api/stats", s.handleStats)

	return mux
}

// StatsHandler serves only aggregate read-only stats (/api/stats and /health) for stats_listen (e.g. :8099).
func (s *Server) StatsHandler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok\n"))
	})
	mux.HandleFunc("/api/stats", s.handleStats)
	return mux
}

func (s *Server) requireAuth(w http.ResponseWriter, r *http.Request, adminOnly bool) (*config.APIKeySpec, bool) {
	cfg := s.Store.Get()
	if cfg == nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "config unavailable"})
		return nil, false
	}
	key, ok := proxy.AuthenticateRequest(cfg, r)
	if !ok {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "invalid or missing API key"})
		return nil, false
	}
	if adminOnly && !config.IsAdmin(key) {
		writeJSON(w, http.StatusForbidden, map[string]string{"error": "admin scope required"})
		return nil, false
	}
	return key, true
}

func (s *Server) handleRunningCompat(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.requireAuth(w, r, false); !ok {
		return
	}
	snap := s.Engine.StatusSnapshot()
	type runningItem struct {
		Model  string `json:"model"`
		State  string `json:"state"`
		Proxy  string `json:"proxy"`
		TTL    int    `json:"ttl"`
		Node   string `json:"node"`
		Recipe string `json:"recipe"`
	}
	items := make([]runningItem, 0)
	for _, n := range snap.Nodes {
		for _, inst := range n.Instances {
			if inst.Status == types.InstanceFailed {
				continue
			}
			modelID := inst.Model
			if modelID == "" {
				modelID = inst.Recipe
			}
			items = append(items, runningItem{
				Model:  modelID,
				State:  string(inst.Status),
				Proxy:  inst.Upstream,
				TTL:    0,
				Node:   n.ID,
				Recipe: inst.Recipe,
			})
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"running": items})
}

func (s *Server) handlePauseCompat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method must be POST"})
		return
	}
	if _, ok := s.requireAuth(w, r, true); !ok {
		return
	}
	nodeID := strings.TrimSpace(r.URL.Query().Get("node"))
	snap := s.Engine.StatusSnapshot()
	drained := make([]string, 0)
	for _, n := range snap.Nodes {
		if nodeID != "" && n.ID != nodeID {
			continue
		}
		if err := s.Engine.DrainNode(n.ID); err == nil {
			drained = append(drained, n.ID)
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"status": "paused", "drained_nodes": drained})
}

func (s *Server) handleResumeCompat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method must be POST"})
		return
	}
	if _, ok := s.requireAuth(w, r, true); !ok {
		return
	}
	nodeID := strings.TrimSpace(r.URL.Query().Get("node"))
	snap := s.Engine.StatusSnapshot()
	resumed := make([]string, 0)
	for _, n := range snap.Nodes {
		if nodeID != "" && n.ID != nodeID {
			continue
		}
		if _, err := s.Engine.UndrainNode(n.ID); err == nil {
			resumed = append(resumed, n.ID)
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"status": "resumed", "nodes": resumed})
}

func (s *Server) handleUnloadCompat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method must be POST"})
		return
	}
	if _, ok := s.requireAuth(w, r, true); !ok {
		return
	}
	// Milestone 1 operates over external backends; managed lifecycle unloading lands in Milestone 2.
	writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "note": "external backends are not unloaded by coordinator in M1"})
}

func (s *Server) handleUpstreamCompat(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.requireAuth(w, r, false); !ok {
		return
	}
	// Pattern: /upstream/<model-or-recipe>/health
	rest := strings.TrimPrefix(r.URL.Path, "/upstream/")
	parts := strings.Split(strings.Trim(rest, "/"), "/")
	if len(parts) < 2 || parts[1] != "health" {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "only /upstream/<model>/health is supported in M1"})
		return
	}
	modelID := parts[0]
	snap := s.Engine.StatusSnapshot()
	for _, n := range snap.Nodes {
		if n.Health != types.NodeHealthy {
			continue
		}
		for _, inst := range n.Instances {
			if (inst.Model == modelID || inst.Recipe == modelID) && inst.Status == types.InstanceReady && !inst.Quarantined {
				writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "node": n.ID, "recipe": inst.Recipe})
				return
			}
		}
	}
	writeJSON(w, http.StatusServiceUnavailable, map[string]any{"status": "unavailable", "model": modelID})
}

func (s *Server) handleStatus(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.requireAuth(w, r, true); !ok {
		return
	}
	writeJSON(w, http.StatusOK, s.Engine.StatusSnapshot())
}

func (s *Server) handleBudget(w http.ResponseWriter, r *http.Request) {
	key, ok := s.requireAuth(w, r, false)
	if !ok {
		return
	}
	model := strings.TrimSpace(r.URL.Query().Get("model"))
	if model == "" {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "query parameter 'model' is required"})
		return
	}
	cfg := s.Store.Get()
	rm, found := config.ResolveModel(cfg, model)
	if !found {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": fmt.Sprintf("unknown model %q", model)})
		return
	}
	if !config.AllowResolved(key, rm) {
		writeJSON(w, http.StatusForbidden, map[string]string{"error": "model not permitted for this key"})
		return
	}
	prio := key.DefaultPriority
	if pStr := strings.TrimSpace(r.URL.Query().Get("priority")); pStr != "" {
		parsed, err := types.ParsePriority(pStr)
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
			return
		}
		prio = config.CapPriority(key, parsed)
	}
	report, err := s.Engine.Budget(model, prio)
	if err != nil {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, report)
}

func (s *Server) handleExplain(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.requireAuth(w, r, true); !ok {
		return
	}
	reqID := strings.TrimPrefix(r.URL.Path, "/v1/tarmac/explain/")
	reqID = strings.Trim(reqID, "/")
	if reqID == "" {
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

func (s *Server) handlePins(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.requireAuth(w, r, true); !ok {
		return
	}
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, http.StatusOK, map[string]any{"pins": s.Engine.StatusSnapshot().Pins})
	case http.MethodPost:
		var body struct {
			Model  string `json:"model"`
			Node   string `json:"node"`
			Recipe string `json:"recipe"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid JSON body"})
			return
		}
		if body.Model == "" || (body.Node == "" && body.Recipe == "") {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "model and at least one of node or recipe are required"})
			return
		}
		if err := s.Engine.SetPin(body.Model, scheduler.PinOverride{NodeID: body.Node, Recipe: body.Recipe}); err != nil {
			writeJSON(w, http.StatusNotFound, map[string]string{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"status": "pinned", "model": body.Model, "node": body.Node, "recipe": body.Recipe})
	default:
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
	}
}

func (s *Server) handlePinByModel(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.requireAuth(w, r, true); !ok {
		return
	}
	if r.Method != http.MethodDelete {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method must be DELETE"})
		return
	}
	modelID := strings.Trim(strings.TrimPrefix(r.URL.Path, "/v1/tarmac/pins/"), "/")
	if err := s.Engine.ClearPin(modelID); err != nil {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"status": "unpinned", "model": modelID})
}

func (s *Server) handleNodes(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.requireAuth(w, r, true); !ok {
		return
	}
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method must be POST"})
		return
	}
	rest := strings.Trim(strings.TrimPrefix(r.URL.Path, "/v1/tarmac/nodes/"), "/")
	parts := strings.Split(rest, "/")
	if len(parts) != 2 {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "expected /v1/tarmac/nodes/<id>/(drain|undrain)"})
		return
	}
	nodeID, action := parts[0], parts[1]
	switch action {
	case "drain":
		if err := s.Engine.DrainNode(nodeID); err != nil {
			writeJSON(w, http.StatusNotFound, map[string]string{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"status": "draining", "node": nodeID})
	case "undrain":
		if _, err := s.Engine.UndrainNode(nodeID); err != nil {
			writeJSON(w, http.StatusNotFound, map[string]string{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"status": "healthy", "node": nodeID})
	default:
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "unknown node action"})
	}
}

func (s *Server) handleReload(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method must be POST"})
		return
	}
	if _, ok := s.requireAuth(w, r, true); !ok {
		return
	}
	if s.OnReload == nil {
		writeJSON(w, http.StatusNotImplemented, map[string]string{"error": "hot reload not configured"})
		return
	}
	if err := s.OnReload(); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "reloaded"})
}

// handleStats emits aggregate, zero-PII fleet metrics compatible with monitor.py / Omarchy bar.
func (s *Server) handleStats(w http.ResponseWriter, r *http.Request) {
	snap := s.Engine.StatusSnapshot()
	totalTPS := 0.0
	totalReadTPS := 0.0
	totalPowerW := 0.0
	hasPower := false
	activeStreams := snap.Active
	activeModel := "Idle"

	for _, n := range snap.Nodes {
		for _, g := range n.GPUs {
			if g.PowerW > 0 {
				totalPowerW += g.PowerW
				hasPower = true
			}
		}
		for _, inst := range n.Instances {
			if inst.InFlight > 0 {
				totalTPS += inst.DecodeTPS
				totalReadTPS += inst.PrefillTPS
				activeModel = inst.Model
			}
		}
	}

	state := "idle"
	if activeStreams > 0 {
		state = "generating"
	}

	var powerVal any
	if hasPower {
		powerVal = totalPowerW
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"ts":                float64(time.Now().UnixMilli()) / 1000.0,
		"state":             state,
		"active_streams":    activeStreams,
		"queue_len":         snap.QueueLen,
		"active_model_name": activeModel,
		"total_tps":         totalTPS,
		"total_read_tps":    totalReadTPS,
		"total_power_w":     powerVal,
		"machines":          snap.Nodes,
	})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
