package server

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/discovery"
	"github.com/danexpo/tarmac/internal/export"
	"github.com/danexpo/tarmac/internal/proxy"
	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/types"
)

// Server wires the Tarmac data plane, llama-swap compatibility shim, control plane, and stats endpoints.
type Server struct {
	Store         *config.Store
	Engine        *scheduler.Engine
	Proxy         *proxy.Handler
	OnReload      func() error
	JoinAPI       *discovery.JoinAPI
	KnownRecipes  func() map[string]map[string]types.RecipeSpec
	OnNodeRecipes func(nodeID string, recipes map[string]types.RecipeSpec)
}

// New creates a coordinator HTTP Server.
func New(store *config.Store, eng *scheduler.Engine, prx *proxy.Handler, onReload func() error) *Server {
	s := &Server{
		Store:    store,
		Engine:   eng,
		Proxy:    prx,
		OnReload: onReload,
	}
	s.JoinAPI = &discovery.JoinAPI{
		Store: discovery.NewJoinStore(),
		ClusterSecret: func() string {
			if store == nil {
				return ""
			}
			cfg := store.Get()
			if cfg == nil {
				return ""
			}
			return string(cfg.ClusterSecret)
		},
		Authorize: func(w http.ResponseWriter, r *http.Request) bool {
			_, ok := s.requireAuth(w, r, true)
			return ok
		},
	}
	return s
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
	mux.HandleFunc("/v1/completions", s.Proxy.HandleLLM(types.ProtocolOpenAICompletions))
	mux.HandleFunc("/v1/embeddings", s.Proxy.HandleLLM(types.ProtocolOpenAIEmbeddings))
	mux.HandleFunc("/v1/responses", s.Proxy.HandleLLM(types.ProtocolOpenAIResponses))
	mux.HandleFunc("/v1/messages", s.Proxy.HandleLLM(types.ProtocolAnthropicMessages))
	mux.HandleFunc("/v1/messages/count_tokens", s.Proxy.HandleLLM(types.ProtocolAnthropicCountTokens))
	mux.HandleFunc("/v1/models", s.Proxy.HandleModels)

	// llama-swap Compatibility Shim
	mux.HandleFunc("/running", s.handleRunningCompat)
	mux.HandleFunc("/api/models/pause", s.handlePauseCompat)
	mux.HandleFunc("/api/models/resume", s.handleResumeCompat)
	mux.HandleFunc("/api/models/unload", s.handleUnloadCompat)
	mux.HandleFunc("/upstream/", s.handleUpstreamCompat)

	// Tarmac Control & Observability Plane
	mux.HandleFunc("/v1/tarmac/status", s.handleStatus)
	mux.HandleFunc("/v1/tarmac/catalog", s.handleCatalog)
	mux.HandleFunc("/v1/tarmac/dashboard", s.handleAdminDashboardAPI)
	mux.HandleFunc("/v1/tarmac/metrics", s.handleAdminMetrics)
	mux.HandleFunc("/v1/tarmac/budget", s.handleBudget)
	mux.HandleFunc("/v1/tarmac/explain/", s.handleExplain)
	mux.HandleFunc("/v1/tarmac/pins", s.handlePins)
	mux.HandleFunc("/v1/tarmac/pins/", s.handlePinByModel)
	mux.HandleFunc("/v1/tarmac/nodes/", s.handleNodes)
	mux.HandleFunc("/v1/tarmac/leases", s.handleLeases)
	mux.HandleFunc("/v1/tarmac/leases/", s.handleLeaseByID)
	mux.HandleFunc("/v1/tarmac/reload", s.handleReload)
	if s.JoinAPI != nil {
		mux.HandleFunc("/v1/tarmac/join-token", s.JoinAPI.HandleToken)
		mux.HandleFunc("/v1/tarmac/join-token/", s.JoinAPI.HandleToken)
		mux.HandleFunc("/v1/tarmac/join", s.JoinAPI.HandleJoin)
	}

	// Coordinator <-> Node Agent Desired-State Protocol (authenticated by cluster secret)
	mux.HandleFunc("/v1/tarmac/agent/heartbeat", s.handleAgentHeartbeat)
	mux.HandleFunc("/v1/tarmac/agent/watch", s.handleAgentWatch)

	// Aggregate stats endpoint (also served separately on StatsHandler for stats_listen)
	mux.HandleFunc("/api/stats", s.handleStats)

	return mux
}

// StatsHandler serves read-only stats (/api/stats, /api/dashboard, /health) and the embedded web UI (/, /ui)
// on stats_listen (e.g. :8099).
//
// It also mounts same-origin admin controls under /api/admin/ for the dashboard. Every admin route requires
// an admin-scope API key in the Authorization header (401 missing/invalid, 403 data scope), so the
// unauthenticated LAN view stays read-only. The routes delegate to the same control-plane handlers as
// /v1/tarmac/* on the main listener.
func (s *Server) StatsHandler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok\n"))
	})
	mux.HandleFunc("/api/stats", s.handleStats)
	mux.HandleFunc("/api/dashboard", s.handleDashboardAPI)
	mux.HandleFunc("/api/events", s.handleDashboardEvents)
	mux.HandleFunc("/api/explain/", s.handleDashboardExplain)
	mux.HandleFunc("/metrics", s.handleMetrics)
	mux.HandleFunc("/ui", s.handleDashboardUI)
	mux.HandleFunc("/ui/", s.handleDashboardUI)
	mux.HandleFunc("/", s.handleDashboardUI)

	// Admin-authenticated dashboard controls (same origin, Bearer admin key only).
	mux.HandleFunc("/api/admin/auth", s.handleAdminAuth)
	mux.HandleFunc("/api/admin/nodes/", withPathPrefix("/api/admin/nodes/", "/v1/tarmac/nodes/", s.handleNodes))
	mux.HandleFunc("/api/admin/leases", s.handleLeases)
	mux.HandleFunc("/api/admin/leases/", withPathPrefix("/api/admin/leases/", "/v1/tarmac/leases/", s.handleLeaseByID))
	mux.HandleFunc("/api/admin/unload", s.handleAdminUnload)
	mux.HandleFunc("/api/admin/reload", s.handleReload)
	mux.HandleFunc("/api/admin/", func(w http.ResponseWriter, r *http.Request) {
		if _, ok := s.requireAuth(w, r, true); !ok {
			return
		}
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "unknown admin route"})
	})
	return mux
}

// withPathPrefix rewrites a request path from one prefix to another before delegating, so the dashboard's
// /api/admin/* routes reuse the /v1/tarmac/* control-plane handlers (and their auth checks) unchanged.
func withPathPrefix(from, to string, h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		r2 := r.Clone(r.Context())
		r2.URL.Path = to + strings.TrimPrefix(r.URL.Path, from)
		r2.URL.RawPath = ""
		h(w, r2)
	}
}

// handleAdminAuth lets the dashboard verify an admin key before revealing controls.
func (s *Server) handleAdminAuth(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method must be GET"})
		return
	}
	key, ok := s.requireAuth(w, r, true)
	if !ok {
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "key": key.Name})
}

type adminUnloadRequest struct {
	NodeID     string `json:"node_id"`
	InstanceID string `json:"instance_id"`
	Recipe     string `json:"recipe"`
	Model      string `json:"model"`
}

type adminUnloadSkip struct {
	Node     string `json:"node"`
	Instance string `json:"instance"`
	Recipe   string `json:"recipe"`
	Reason   string `json:"reason"`
}

// instanceUnloader is satisfied by a scheduler that exposes a first-class unload primitive; when present it is
// preferred over the lease-based eviction below.
type instanceUnloader interface {
	UnloadInstance(nodeID, instID string) error
}

// handleAdminUnload unloads managed instances selected by instance_id, node_id + recipe, or model.
//
// The scheduler has no public unload call today, so each idle target is evicted through the lease path: a
// transient lease over exactly the instance's GPUs removes it from desired state (the node agent stops it),
// and the lease is released at once without restore. Busy instances, instances without GPU bindings, and
// instances that share a GPU with something not being unloaded are skipped and reported, never evicted.
func (s *Server) handleAdminUnload(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method must be POST"})
		return
	}
	if _, ok := s.requireAuth(w, r, true); !ok {
		return
	}
	var body adminUnloadRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 64<<10)).Decode(&body); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid JSON body"})
		return
	}
	body.NodeID = strings.TrimSpace(body.NodeID)
	body.InstanceID = strings.TrimSpace(body.InstanceID)
	body.Recipe = strings.TrimSpace(body.Recipe)
	body.Model = strings.TrimSpace(body.Model)
	if body.InstanceID == "" && body.Recipe == "" && body.Model == "" {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "one of instance_id, recipe, or model is required"})
		return
	}

	snap := s.Engine.StatusSnapshot()
	type target struct {
		node string
		inst scheduler.InstanceStatusSummary
	}
	var targets []target
	selected := make(map[string]bool)
	for _, n := range snap.Nodes {
		if body.NodeID != "" && n.ID != body.NodeID {
			continue
		}
		for _, inst := range n.Instances {
			if inst.Status == types.InstanceFailed {
				continue
			}
			if body.InstanceID != "" && inst.ID != body.InstanceID {
				continue
			}
			if body.Recipe != "" && inst.Recipe != body.Recipe {
				continue
			}
			if body.Model != "" && inst.Model != body.Model {
				continue
			}
			targets = append(targets, target{node: n.ID, inst: inst})
			if inst.InFlight == 0 {
				// Only idle targets may share a card with each other; a busy co-tenant blocks eviction.
				selected[n.ID+"/"+inst.ID] = true
			}
		}
	}
	if len(targets) == 0 {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "no matching instance is loaded"})
		return
	}

	nodeInstances := make(map[string][]scheduler.InstanceStatusSummary, len(snap.Nodes))
	for _, n := range snap.Nodes {
		nodeInstances[n.ID] = n.Instances
	}

	unloaded := make([]string, 0, len(targets))
	skipped := make([]adminUnloadSkip, 0)
	skip := func(t target, reason string) {
		skipped = append(skipped, adminUnloadSkip{Node: t.node, Instance: t.inst.ID, Recipe: t.inst.Recipe, Reason: reason})
	}

	for _, t := range targets {
		if t.inst.InFlight > 0 {
			skip(t, fmt.Sprintf("busy (%d in flight)", t.inst.InFlight))
			continue
		}
		if u, ok := any(s.Engine).(instanceUnloader); ok {
			if err := u.UnloadInstance(t.node, t.inst.ID); err != nil {
				skip(t, err.Error())
				continue
			}
			unloaded = append(unloaded, t.node+"/"+t.inst.ID)
			continue
		}
		if len(t.inst.AllocatedGPUs) == 0 {
			skip(t, "no GPU binding (external backend; stop it on the node)")
			continue
		}
		if other := sharedGPUTenant(t.inst, nodeInstances[t.node], func(id string) bool { return selected[t.node+"/"+id] }); other != "" {
			skip(t, fmt.Sprintf("shares a GPU with %s", other))
			continue
		}
		grant, err := s.Engine.RequestLease(scheduler.LeaseRequest{
			LeaseID: fmt.Sprintf("unload_%s_%d", t.inst.ID, time.Now().UnixNano()),
			NodeID:  t.node,
			Owner:   "dashboard",
			Purpose: "unload",
			GPUs:    append([]string(nil), t.inst.AllocatedGPUs...),
		})
		if err != nil {
			skip(t, err.Error())
			continue
		}
		if _, err := s.Engine.ReleaseLeaseByID(grant.LeaseID); err != nil {
			skip(t, "evicted but transient lease release failed: "+err.Error())
			continue
		}
		if len(grant.DrainingInstances) > 0 {
			skip(t, "became busy; marked draining")
			continue
		}
		unloaded = append(unloaded, t.node+"/"+t.inst.ID)
	}

	status := http.StatusOK
	if len(unloaded) == 0 {
		status = http.StatusConflict
	}
	writeJSON(w, status, map[string]any{"status": "unloaded", "unloaded": unloaded, "skipped": skipped})
}

// sharedGPUTenant returns the ID of a non-failed instance (other than inst and anything isSelected reports)
// that holds one of inst's GPUs, or "" when inst has its cards to itself.
func sharedGPUTenant(inst scheduler.InstanceStatusSummary, all []scheduler.InstanceStatusSummary, isSelected func(string) bool) string {
	mine := make(map[string]bool, len(inst.AllocatedGPUs))
	for _, p := range inst.AllocatedGPUs {
		mine[p] = true
	}
	for _, o := range all {
		if o.ID == inst.ID || o.Status == types.InstanceFailed || isSelected(o.ID) {
			continue
		}
		for _, p := range o.AllocatedGPUs {
			if mine[p] {
				return o.ID
			}
		}
	}
	return ""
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
	minContext := 0
	if mcStr := strings.TrimSpace(r.URL.Query().Get("min_context")); mcStr != "" {
		mc, err := strconv.Atoi(mcStr)
		if err != nil || mc < 0 {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "min_context must be a non-negative integer"})
			return
		}
		minContext = mc
	}
	report, err := s.Engine.BudgetWithContext(model, prio, minContext)
	if err != nil {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, report)
}

func (s *Server) handleCatalog(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method must be GET"})
		return
	}
	key, ok := s.requireAuth(w, r, false)
	if !ok {
		return
	}
	cfg := s.Store.Get()
	allEntries := export.BuildCatalog(cfg)
	filteredEntries := make([]export.CatalogEntry, 0, len(allEntries))
	allowedModels := make(map[string]bool, len(allEntries))
	for _, e := range allEntries {
		rm, found := config.ResolveModel(cfg, e.ID)
		if !found || !config.AllowResolved(key, rm) {
			continue
		}
		filteredEntries = append(filteredEntries, e)
		allowedModels[e.ID] = true
		allowedModels[e.PrimaryModel] = true
	}

	var filteredRecipes map[string]map[string]types.RecipeSpec
	if s.KnownRecipes != nil {
		raw := s.KnownRecipes()
		if len(raw) > 0 {
			filteredRecipes = make(map[string]map[string]types.RecipeSpec, len(raw))
			for nodeID, recs := range raw {
				for rName, rec := range recs {
					allowed := false
					if rec.Model != "" {
						allowed = allowedModels[rec.Model]
					} else if rec.Service != "" {
						allowed = config.AllowService(key, rec.Service)
					}
					if !allowed {
						continue
					}
					if filteredRecipes[nodeID] == nil {
						filteredRecipes[nodeID] = make(map[string]types.RecipeSpec)
					}
					filteredRecipes[nodeID][rName] = rec
				}
			}
		}
	}

	var defaults *types.ClientConfig
	if cfg.Client != nil {
		var piDefaults *types.PiClientDefaults
		if cfg.Client.Pi != nil {
			dm := cfg.Client.Pi.DefaultModel
			if dm == "" || allowedModels[dm] {
				piDefaults = &types.PiClientDefaults{DefaultModel: dm}
			}
		}
		if piDefaults != nil {
			defaults = &types.ClientConfig{Pi: piDefaults}
		}
	}

	payload := export.BuildClientCatalog(filteredEntries, defaults, filteredRecipes)
	body, err := json.Marshal(payload)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "encode catalog failed"})
		return
	}
	body = append(body, '\n')
	sum := sha256.Sum256(body)
	etag := `"` + hex.EncodeToString(sum[:16]) + `"`

	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("ETag", etag)
	if inm := strings.TrimSpace(r.Header.Get("If-None-Match")); inm == etag || inm == "W/"+etag {
		w.WriteHeader(http.StatusNotModified)
		return
	}
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(body)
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
	totalTPS := snap.TotalDecodeTPS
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
