package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/envelope"
	"github.com/danexpo/tarmac/internal/proxy"
	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/types"
)

func newTestServer(t *testing.T, upstreamURL string) (*Server, *scheduler.Engine) {
	t.Helper()
	cfg := &config.CoordinatorConfig{
		ClusterSecret: []byte("test-server-secret-32-bytes-long"),
		APIKeys: []config.APIKeySpec{
			{
				Name:            "swarm",
				Key:             "sk-swarm",
				Scope:           config.ScopeData,
				DefaultPriority: types.PriorityBatch,
				MaxPriority:     types.PriorityBatch,
				AllowedModels:   []string{"qwen4"},
			},
			{
				Name:            "admin",
				Key:             "sk-admin",
				Scope:           config.ScopeAdmin,
				DefaultPriority: types.PriorityInteractive,
				MaxPriority:     types.PriorityInteractive,
				AllowPin:        true,
				AllowedModels:   []string{"*"},
			},
		},
		Models: map[string]types.ModelSpec{
			"qwen4": {
				ID:           "qwen4",
				DisplayName:  "Qwen4 35B-A3B",
				Listed:       true,
				Guaranteed:   types.Envelope{Context: 131072, Vision: true, Tools: true},
				QualityOrder: []string{"qwen4-v100"},
			},
		},
	}
	store := config.NewStore(cfg)
	now := time.Now()
	st := scheduler.NewFleetState(now)
	st.Models = cfg.Models
	st.Nodes["node-cuda"] = &types.NodeState{
		ID: "node-cuda", Health: types.NodeHealthy, LastHeartbeat: now,
		AvailableRecipes: map[string]types.RecipeSpec{
			"qwen4-v100": {
				Name:         "qwen4-v100",
				Model:        "qwen4",
				Capabilities: types.RecipeCapabilities{Context: 262144, Vision: true, Tools: true, Slots: 4, InteractiveReservedSlots: 1},
				Priors:       types.RecipePriors{ColdLoadS: 18, PrefillTPS: 6000, DecodeTPS: 280},
				Protocol:     types.ProtocolSpec{Adapter: "llm-api", Upstream: upstreamURL},
			},
		},
		Instances: map[string]*types.InstanceState{
			"inst_v100": {
				ID: "inst_v100", NodeID: "node-cuda", Recipe: "qwen4-v100", Model: "qwen4",
				Status: types.InstanceReady, SlotsTotal: 4, InteractiveReservedSlots: 1, LastUsed: now,
			},
		},
	}
	eng := scheduler.NewEngine(st, scheduler.DefaultPolicy())
	eng.UseRealClock(true)
	prx := proxy.NewHandler(store, eng, envelope.NewRatioCalibrator())
	return New(store, eng, prx, func() error { return nil }), eng
}

func TestControlPlaneAuthCompatAndBudget(t *testing.T) {
	srv, _ := newTestServer(t, "http://127.0.0.1:1")
	h := srv.Handler()

	// 1) Swarm key (data scope) denied on /v1/tarmac/status (admin only).
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/v1/tarmac/status", nil)
	req.Header.Set("Authorization", "Bearer sk-swarm")
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("expected 403 for data key on /v1/tarmac/status, got %d", rec.Code)
	}

	// 2) Swarm key allowed on /v1/tarmac/budget and sees 3 batch slots (4 - 1 interactive reserved).
	rec2 := httptest.NewRecorder()
	req2 := httptest.NewRequest(http.MethodGet, "/v1/tarmac/budget?model=qwen4", nil)
	req2.Header.Set("Authorization", "Bearer sk-swarm")
	h.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("expected 200 on budget, got %d: %s", rec2.Code, rec2.Body.String())
	}
	var bud scheduler.BudgetReport
	if err := json.Unmarshal(rec2.Body.Bytes(), &bud); err != nil {
		t.Fatal(err)
	}
	if bud.RecommendedConcurrency != 3 {
		t.Fatalf("expected 3 batch slots (4 - 1 reserved), got %d", bud.RecommendedConcurrency)
	}

	// 3) llama-swap compat /running returns loaded model.
	rec3 := httptest.NewRecorder()
	req3 := httptest.NewRequest(http.MethodGet, "/running", nil)
	req3.Header.Set("Authorization", "Bearer sk-swarm")
	h.ServeHTTP(rec3, req3)
	if rec3.Code != http.StatusOK || !strings.Contains(rec3.Body.String(), `"qwen4"`) {
		t.Fatalf("expected /running to list qwen4, got %d: %s", rec3.Code, rec3.Body.String())
	}

	// 4) Admin drain + undrain works cleanly.
	rec4 := httptest.NewRecorder()
	req4 := httptest.NewRequest(http.MethodPost, "/v1/tarmac/nodes/node-cuda/drain", nil)
	req4.Header.Set("Authorization", "Bearer sk-admin")
	h.ServeHTTP(rec4, req4)
	if rec4.Code != http.StatusOK {
		t.Fatalf("expected 200 draining node, got %d: %s", rec4.Code, rec4.Body.String())
	}

	rec5 := httptest.NewRecorder()
	req5 := httptest.NewRequest(http.MethodGet, "/upstream/qwen4/health", nil)
	req5.Header.Set("Authorization", "Bearer sk-swarm")
	h.ServeHTTP(rec5, req5)
	if rec5.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 for /upstream/qwen4/health while drained, got %d", rec5.Code)
	}

	rec6 := httptest.NewRecorder()
	req6 := httptest.NewRequest(http.MethodPost, "/v1/tarmac/nodes/node-cuda/undrain", nil)
	req6.Header.Set("Authorization", "Bearer sk-admin")
	h.ServeHTTP(rec6, req6)
	if rec6.Code != http.StatusOK {
		t.Fatalf("expected 200 undraining node, got %d", rec6.Code)
	}
}

func TestDashboardEndpointsAndSessionTracking(t *testing.T) {
	srv, eng := newTestServer(t, "http://127.0.0.1:1")
	statsH := srv.StatsHandler()
	mainH := srv.Handler()

	// Submit one completed request and one still in-flight request across two distinct sessions.
	now := time.Now()
	p1 := eng.Submit(types.Request{
		ID: "req_done", Arrival: now, RequestedModel: "qwen4", APIKeyName: "claude-code",
		Priority: types.PriorityAgent, SessionKey: "delegate_alpha_9999", EstPromptTokens: 12000,
	})
	if p1.Action != types.ActionRoute {
		t.Fatalf("expected route for req_done, got %s", p1.Action)
	}
	eng.Complete("req_done", scheduler.CompletionObs{
		ActualPromptTokens: 12000, ReusedTokens: 9000, ActualOutputTokens: 450, PrefillMS: 600, DecodeMS: 1800,
	})

	p2 := eng.Submit(types.Request{
		ID: "req_live", Arrival: now.Add(2 * time.Second), RequestedModel: "qwen4", APIKeyName: "claude-code",
		Priority: types.PriorityAgent, SessionKey: "delegate_beta_1234", EstPromptTokens: 24000,
	})
	if p2.Action != types.ActionRoute {
		t.Fatalf("expected route for req_live, got %s", p2.Action)
	}

	// 1) Embedded HTML served at / on stats listener.
	uiRec := httptest.NewRecorder()
	statsH.ServeHTTP(uiRec, httptest.NewRequest(http.MethodGet, "/", nil))
	if uiRec.Code != http.StatusOK || !strings.Contains(uiRec.Body.String(), "<title>Tarmac</title>") {
		t.Fatalf("expected dashboard HTML at /, got %d", uiRec.Code)
	}

	// 2) JSON snapshot served at /api/dashboard on stats listener.
	apiRec := httptest.NewRecorder()
	statsH.ServeHTTP(apiRec, httptest.NewRequest(http.MethodGet, "/api/dashboard", nil))
	if apiRec.Code != http.StatusOK {
		t.Fatalf("expected 200 on /api/dashboard, got %d: %s", apiRec.Code, apiRec.Body.String())
	}
	var snap scheduler.DashboardSnapshot
	if err := json.Unmarshal(apiRec.Body.Bytes(), &snap); err != nil {
		t.Fatalf("decode dashboard snapshot: %v", err)
	}
	if snap.Summary.ActiveRequests != 1 || len(snap.Active) != 1 {
		t.Fatalf("expected 1 active request, got %+v", snap.Summary)
	}
	if len(snap.Recent) != 1 || snap.Recent[0].RequestID != "req_done" {
		t.Fatalf("expected 1 recent completion (req_done), got %+v", snap.Recent)
	}
	if len(snap.Sessions) != 2 || snap.Sessions[0].Status != "generating" || snap.Sessions[1].Status != "between_turns" {
		t.Fatalf("expected 2 sessions (generating + between_turns), got %+v", snap.Sessions)
	}

	// 3) Admin-gated /v1/tarmac/dashboard rejects non-admin key and accepts admin key.
	forbRec := httptest.NewRecorder()
	forbReq := httptest.NewRequest(http.MethodGet, "/v1/tarmac/dashboard", nil)
	forbReq.Header.Set("Authorization", "Bearer sk-swarm")
	mainH.ServeHTTP(forbRec, forbReq)
	if forbRec.Code != http.StatusForbidden {
		t.Fatalf("expected 403 for non-admin on /v1/tarmac/dashboard, got %d", forbRec.Code)
	}
	okRec := httptest.NewRecorder()
	okReq := httptest.NewRequest(http.MethodGet, "/v1/tarmac/dashboard", nil)
	okReq.Header.Set("Authorization", "Bearer sk-admin")
	mainH.ServeHTTP(okRec, okReq)
	if okRec.Code != http.StatusOK {
		t.Fatalf("expected 200 for admin on /v1/tarmac/dashboard, got %d", okRec.Code)
	}
}

func TestCatalogEndpointAuthAndPayload(t *testing.T) {
	srv, _ := newTestServer(t, "http://127.0.0.1:1")
	h := srv.Handler()

	// Missing auth -> 401
	unauth := httptest.NewRecorder()
	h.ServeHTTP(unauth, httptest.NewRequest(http.MethodGet, "/v1/tarmac/catalog", nil))
	if unauth.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without auth, got %d", unauth.Code)
	}

	// Data key -> 200 with allowed_models & models
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/v1/tarmac/catalog", nil)
	req.Header.Set("Authorization", "Bearer sk-swarm")
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 for data key on /v1/tarmac/catalog, got %d: %s", rec.Code, rec.Body.String())
	}
	var body struct {
		AllowedModels []string               `json:"allowed_models"`
		Models        map[string]interface{} `json:"models"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("invalid catalog json: %v", err)
	}
	if len(body.AllowedModels) == 0 || body.Models["qwen4"] == nil {
		t.Fatalf("expected qwen4 in catalog, got %+v", body)
	}
}

func TestBudgetEndpointMinContextQueryParam(t *testing.T) {
	srv, _ := newTestServer(t, "http://127.0.0.1:1")
	h := srv.Handler()

	// Valid min_context
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/v1/tarmac/budget?model=qwen4&priority=agent&min_context=65536", nil)
	req.Header.Set("Authorization", "Bearer sk-swarm")
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 on budget with min_context, got %d: %s", rec.Code, rec.Body.String())
	}
	var rep scheduler.BudgetReport
	if err := json.Unmarshal(rec.Body.Bytes(), &rep); err != nil {
		t.Fatalf("decode budget: %v", err)
	}
	if rep.MinContext != 65536 {
		t.Fatalf("MinContext = %d, want 65536", rep.MinContext)
	}

	// Invalid min_context -> 400
	badRec := httptest.NewRecorder()
	badReq := httptest.NewRequest(http.MethodGet, "/v1/tarmac/budget?model=qwen4&min_context=-10", nil)
	badReq.Header.Set("Authorization", "Bearer sk-swarm")
	h.ServeHTTP(badRec, badReq)
	if badRec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for negative min_context, got %d", badRec.Code)
	}
}
