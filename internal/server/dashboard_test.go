package server

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/envelope"
	"github.com/danexpo/tarmac/internal/proxy"
	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/types"
)

const (
	gpuA   = "0000:01:00.0"
	gpuB   = "0000:02:00.0"
	gpuEmb = "0000:03:00.0"
)

// newAdminTestServer builds a coordinator with one node holding three GPUs and five instances:
//
//	inst_a   qwen4 on gpuA, idle
//	inst_b   qwen4 on gpuB, busy (1 in flight)
//	inst_ext external backend, no GPU binding
//	inst_e1  embed on gpuEmb, idle (shares the card with inst_e2)
//	inst_e2  embed on gpuEmb, idle
func newAdminTestServer(t *testing.T, onReload func() error) (*Server, *scheduler.Engine) {
	t.Helper()
	cfg := &config.CoordinatorConfig{
		ClusterSecret: []byte("test-server-secret-32-bytes-long"),
		APIKeys: []config.APIKeySpec{
			{
				Name: "swarm", Key: "sk-swarm", Scope: config.ScopeData,
				DefaultPriority: types.PriorityBatch, MaxPriority: types.PriorityBatch,
				AllowedModels: []string{"qwen4"},
			},
			{
				Name: "ops", Key: "sk-admin", Scope: config.ScopeAdmin,
				DefaultPriority: types.PriorityInteractive, MaxPriority: types.PriorityInteractive,
				AllowPin: true, AllowedModels: []string{"*"},
			},
		},
		Models: map[string]types.ModelSpec{
			"qwen4": {ID: "qwen4", Listed: true, QualityOrder: []string{"qwen4-a"}},
		},
	}
	store := config.NewStore(cfg)
	now := time.Now()
	st := scheduler.NewFleetState(now)
	st.Models = cfg.Models
	inst := func(id, recipe, model string, inFlight int, gpus ...string) *types.InstanceState {
		return &types.InstanceState{
			ID: id, NodeID: "node-cuda", Recipe: recipe, Model: model, Status: types.InstanceReady,
			SlotsTotal: 4, InFlight: inFlight, AllocatedGPUs: gpus, LastUsed: now,
		}
	}
	st.Nodes["node-cuda"] = &types.NodeState{
		ID: "node-cuda", Health: types.NodeHealthy, LastHeartbeat: now,
		GPUs: []types.GPUState{
			{PCIAddr: gpuA, BackendIndex: 0, Name: "V100", Backend: "cuda", VRAMTotalGB: 32},
			{PCIAddr: gpuB, BackendIndex: 1, Name: "V100", Backend: "cuda", VRAMTotalGB: 32},
			{PCIAddr: gpuEmb, BackendIndex: 2, Name: "V100", Backend: "cuda", VRAMTotalGB: 32},
		},
		Instances: map[string]*types.InstanceState{
			"inst_a":   inst("inst_a", "qwen4-a", "qwen4", 0, gpuA),
			"inst_b":   inst("inst_b", "qwen4-b", "qwen4", 1, gpuB),
			"inst_ext": inst("inst_ext", "ext", "ext-model", 0),
			"inst_e1":  inst("inst_e1", "embed-a", "embed", 0, gpuEmb),
			"inst_e2":  inst("inst_e2", "embed-b", "embed", 0, gpuEmb),
		},
	}
	eng := scheduler.NewEngine(st, scheduler.DefaultPolicy())
	eng.UseRealClock(true)
	prx := proxy.NewHandler(store, eng, envelope.NewRatioCalibrator())
	return New(store, eng, prx, onReload), eng
}

func doReq(t *testing.T, h http.Handler, method, path, key, body string) *httptest.ResponseRecorder {
	t.Helper()
	var rd io.Reader
	if body != "" {
		rd = strings.NewReader(body)
	}
	req := httptest.NewRequest(method, path, rd)
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func decodeBody(t *testing.T, rec *httptest.ResponseRecorder) map[string]any {
	t.Helper()
	var out map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		t.Fatalf("decode %q: %v", rec.Body.String(), err)
	}
	return out
}

func findNode(t *testing.T, eng *scheduler.Engine, id string) scheduler.NodeStatusSummary {
	t.Helper()
	for _, n := range eng.StatusSnapshot().Nodes {
		if n.ID == id {
			return n
		}
	}
	t.Fatalf("node %q not in snapshot", id)
	return scheduler.NodeStatusSummary{}
}

func instanceIDs(n scheduler.NodeStatusSummary) map[string]scheduler.InstanceStatusSummary {
	out := make(map[string]scheduler.InstanceStatusSummary, len(n.Instances))
	for _, i := range n.Instances {
		out[i.ID] = i
	}
	return out
}

func TestAdminAuthEndpoint(t *testing.T) {
	srv, _ := newAdminTestServer(t, nil)
	h := srv.StatsHandler()

	if rec := doReq(t, h, http.MethodGet, "/api/admin/auth", "", ""); rec.Code != http.StatusUnauthorized {
		t.Fatalf("no key: want 401, got %d", rec.Code)
	}
	if rec := doReq(t, h, http.MethodGet, "/api/admin/auth", "sk-wrong", ""); rec.Code != http.StatusUnauthorized {
		t.Fatalf("bad key: want 401, got %d", rec.Code)
	}
	if rec := doReq(t, h, http.MethodGet, "/api/admin/auth", "sk-swarm", ""); rec.Code != http.StatusForbidden {
		t.Fatalf("data key: want 403, got %d", rec.Code)
	}
	rec := doReq(t, h, http.MethodGet, "/api/admin/auth", "sk-admin", "")
	if rec.Code != http.StatusOK {
		t.Fatalf("admin key: want 200, got %d: %s", rec.Code, rec.Body.String())
	}
	body := decodeBody(t, rec)
	if body["ok"] != true || body["key"] != "ops" {
		t.Fatalf("unexpected auth body: %v", body)
	}
	if cc := rec.Header().Get("Cache-Control"); cc != "no-store" {
		t.Fatalf("auth response must not be cached, got Cache-Control %q", cc)
	}
	if rec := doReq(t, h, http.MethodPost, "/api/admin/auth", "sk-admin", ""); rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST auth: want 405, got %d", rec.Code)
	}
}

func TestAdminRoutesRejectMissingAndDataKeys(t *testing.T) {
	var reloads atomic.Int32
	srv, eng := newAdminTestServer(t, func() error { reloads.Add(1); return nil })
	h := srv.StatsHandler()

	routes := []struct{ method, path, body string }{
		{http.MethodPost, "/api/admin/nodes/node-cuda/drain", ""},
		{http.MethodPost, "/api/admin/nodes/node-cuda/undrain", ""},
		{http.MethodGet, "/api/admin/leases", ""},
		{http.MethodPost, "/api/admin/leases", `{"node":"node-cuda","all_gpus":true}`},
		{http.MethodDelete, "/api/admin/leases/lease_x", ""},
		{http.MethodPost, "/api/admin/unload", `{"instance_id":"inst_a"}`},
		{http.MethodPost, "/api/admin/reload", ""},
		{http.MethodGet, "/api/admin/does-not-exist", ""},
	}
	for _, rt := range routes {
		if rec := doReq(t, h, rt.method, rt.path, "", rt.body); rec.Code != http.StatusUnauthorized {
			t.Errorf("%s %s without key: want 401, got %d", rt.method, rt.path, rec.Code)
		}
		if rec := doReq(t, h, rt.method, rt.path, "sk-swarm", rt.body); rec.Code != http.StatusForbidden {
			t.Errorf("%s %s with data key: want 403, got %d", rt.method, rt.path, rec.Code)
		}
	}

	// Nothing may have changed.
	n := findNode(t, eng, "node-cuda")
	if n.Health != types.NodeHealthy {
		t.Fatalf("rejected drain changed health to %s", n.Health)
	}
	if len(n.Leases) != 0 || len(eng.ListLeases()) != 0 {
		t.Fatalf("rejected lease created a lease: %+v", n.Leases)
	}
	if _, ok := instanceIDs(n)["inst_a"]; !ok {
		t.Fatal("rejected unload removed inst_a")
	}
	if reloads.Load() != 0 {
		t.Fatalf("rejected reload ran OnReload %d times", reloads.Load())
	}
}

func TestAdminDrainUndrain(t *testing.T) {
	srv, eng := newAdminTestServer(t, nil)
	h := srv.StatsHandler()

	rec := doReq(t, h, http.MethodPost, "/api/admin/nodes/node-cuda/drain", "sk-admin", "")
	if rec.Code != http.StatusOK {
		t.Fatalf("drain: want 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if got := findNode(t, eng, "node-cuda").Health; got != types.NodeDraining {
		t.Fatalf("after drain: want draining, got %s", got)
	}
	// The read-only dashboard snapshot reflects it too.
	var snap scheduler.DashboardSnapshot
	apiRec := doReq(t, h, http.MethodGet, "/api/dashboard", "", "")
	if err := json.Unmarshal(apiRec.Body.Bytes(), &snap); err != nil || len(snap.Nodes) != 1 || snap.Nodes[0].Health != types.NodeDraining {
		t.Fatalf("dashboard snapshot did not show draining node: %v %+v", err, snap.Nodes)
	}

	rec = doReq(t, h, http.MethodPost, "/api/admin/nodes/node-cuda/undrain", "sk-admin", "")
	if rec.Code != http.StatusOK {
		t.Fatalf("undrain: want 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if got := findNode(t, eng, "node-cuda").Health; got != types.NodeHealthy {
		t.Fatalf("after undrain: want healthy, got %s", got)
	}

	if rec := doReq(t, h, http.MethodPost, "/api/admin/nodes/ghost/drain", "sk-admin", ""); rec.Code != http.StatusNotFound {
		t.Fatalf("unknown node: want 404, got %d", rec.Code)
	}
	if rec := doReq(t, h, http.MethodPost, "/api/admin/nodes/node-cuda/explode", "sk-admin", ""); rec.Code != http.StatusNotFound {
		t.Fatalf("unknown action: want 404, got %d", rec.Code)
	}
	if rec := doReq(t, h, http.MethodGet, "/api/admin/nodes/node-cuda/drain", "sk-admin", ""); rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("GET drain: want 405, got %d", rec.Code)
	}
}

func TestAdminLeaseLifecycle(t *testing.T) {
	srv, eng := newAdminTestServer(t, nil)
	h := srv.StatsHandler()

	rec := doReq(t, h, http.MethodPost, "/api/admin/leases", "sk-admin",
		`{"node":"node-cuda","owner":"dashboard:ops","purpose":"gaming","all_gpus":true,"ttl_seconds":900}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("lease: want 200, got %d: %s", rec.Code, rec.Body.String())
	}
	var grant scheduler.LeaseGrant
	if err := json.Unmarshal(rec.Body.Bytes(), &grant); err != nil {
		t.Fatal(err)
	}
	if len(grant.AllocatedGPUs) != 3 || grant.LeaseID == "" {
		t.Fatalf("want all 3 GPUs leased, got %+v", grant)
	}
	if strings.Join(grant.DrainingInstances, ",") != "inst_b" || grant.Ready {
		t.Fatalf("busy inst_b should be draining and lease not ready: %+v", grant)
	}

	n := findNode(t, eng, "node-cuda")
	if len(n.Leases) != 1 || n.Leases[0].Purpose != "gaming" || n.Leases[0].ExpiresAt.IsZero() {
		t.Fatalf("lease not visible in snapshot with purpose + expiry: %+v", n.Leases)
	}
	if _, still := instanceIDs(n)["inst_a"]; still {
		t.Fatal("idle inst_a should have been evicted by the lease")
	}

	// A second all-GPU lease conflicts.
	if rec := doReq(t, h, http.MethodPost, "/api/admin/leases", "sk-admin", `{"node":"node-cuda","all_gpus":true}`); rec.Code != http.StatusConflict {
		t.Fatalf("overlapping lease: want 409, got %d", rec.Code)
	}

	// Listing works over the admin route.
	list := doReq(t, h, http.MethodGet, "/api/admin/leases", "sk-admin", "")
	if list.Code != http.StatusOK || !strings.Contains(list.Body.String(), grant.LeaseID) {
		t.Fatalf("list leases: got %d %s", list.Code, list.Body.String())
	}

	rec = doReq(t, h, http.MethodDelete, "/api/admin/leases/"+grant.LeaseID, "sk-admin", "")
	if rec.Code != http.StatusOK {
		t.Fatalf("release: want 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if len(eng.ListLeases()) != 0 || len(findNode(t, eng, "node-cuda").Leases) != 0 {
		t.Fatal("lease still present after release")
	}
	if rec := doReq(t, h, http.MethodDelete, "/api/admin/leases/"+grant.LeaseID, "sk-admin", ""); rec.Code != http.StatusNotFound {
		t.Fatalf("double release: want 404, got %d", rec.Code)
	}
	if rec := doReq(t, h, http.MethodPost, "/api/admin/leases", "sk-admin", `{not json`); rec.Code != http.StatusBadRequest {
		t.Fatalf("bad lease JSON: want 400, got %d", rec.Code)
	}
}

func TestAdminUnload(t *testing.T) {
	srv, eng := newAdminTestServer(t, nil)
	h := srv.StatsHandler()
	revBefore := eng.DesiredState("node-cuda").Revision

	// Validation.
	if rec := doReq(t, h, http.MethodPost, "/api/admin/unload", "sk-admin", `{}`); rec.Code != http.StatusBadRequest {
		t.Fatalf("empty selector: want 400, got %d", rec.Code)
	}
	if rec := doReq(t, h, http.MethodPost, "/api/admin/unload", "sk-admin", `{"model":"nope"}`); rec.Code != http.StatusNotFound {
		t.Fatalf("unknown model: want 404, got %d", rec.Code)
	}
	if rec := doReq(t, h, http.MethodGet, "/api/admin/unload", "sk-admin", ""); rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("GET unload: want 405, got %d", rec.Code)
	}

	// Happy path: idle inst_a by node + recipe.
	rec := doReq(t, h, http.MethodPost, "/api/admin/unload", "sk-admin", `{"node_id":"node-cuda","recipe":"qwen4-a"}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("unload inst_a: want 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"node-cuda/inst_a"`) {
		t.Fatalf("unload response should list inst_a: %s", rec.Body.String())
	}
	n := findNode(t, eng, "node-cuda")
	ids := instanceIDs(n)
	if _, still := ids["inst_a"]; still {
		t.Fatal("inst_a still loaded after unload")
	}
	if _, ok := ids["inst_b"]; !ok {
		t.Fatal("unload of inst_a must not touch inst_b")
	}
	if len(n.Leases) != 0 || len(eng.ListLeases()) != 0 {
		t.Fatalf("transient unload lease leaked: %+v", n.Leases)
	}
	if rev := eng.DesiredState("node-cuda").Revision; rev <= revBefore {
		t.Fatalf("desired revision should advance so the agent stops the instance (before %d, after %d)", revBefore, rev)
	}

	// Busy instance is refused, not drained.
	rec = doReq(t, h, http.MethodPost, "/api/admin/unload", "sk-admin", `{"node_id":"node-cuda","instance_id":"inst_b"}`)
	if rec.Code != http.StatusConflict || !strings.Contains(rec.Body.String(), "busy") {
		t.Fatalf("busy inst_b: want 409 busy, got %d: %s", rec.Code, rec.Body.String())
	}
	if b := instanceIDs(findNode(t, eng, "node-cuda"))["inst_b"]; b.Status != types.InstanceReady {
		t.Fatalf("busy inst_b must stay ready, got %q", b.Status)
	}

	// No GPU binding (external backend) is refused.
	rec = doReq(t, h, http.MethodPost, "/api/admin/unload", "sk-admin", `{"instance_id":"inst_ext"}`)
	if rec.Code != http.StatusConflict || !strings.Contains(rec.Body.String(), "no GPU binding") {
		t.Fatalf("external inst: want 409 no GPU binding, got %d: %s", rec.Code, rec.Body.String())
	}

	// Card shared with another instance: first-class Engine.UnloadInstance removes only inst_e1 and leaves inst_e2 running.
	rec = doReq(t, h, http.MethodPost, "/api/admin/unload", "sk-admin", `{"instance_id":"inst_e1"}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("shared card single unload: want 200, got %d: %s", rec.Code, rec.Body.String())
	}
	ids = instanceIDs(findNode(t, eng, "node-cuda"))
	if _, ok := ids["inst_e1"]; ok {
		t.Fatal("inst_e1 should be unloaded")
	}
	if _, ok := ids["inst_e2"]; !ok {
		t.Fatal("inst_e2 must survive unloading its co-tenant inst_e1")
	}

	// Unloading the remaining model instance works cleanly too.
	rec = doReq(t, h, http.MethodPost, "/api/admin/unload", "sk-admin", `{"model":"embed"}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("model-wide unload: want 200, got %d: %s", rec.Code, rec.Body.String())
	}
	ids = instanceIDs(findNode(t, eng, "node-cuda"))
	if _, ok := ids["inst_e2"]; ok {
		t.Fatal("inst_e2 still loaded after model-wide unload")
	}
	if len(eng.ListLeases()) != 0 {
		t.Fatal("no leases should be created during first-class unload")
	}
}

func TestAdminReload(t *testing.T) {
	var calls atomic.Int32
	var fail atomic.Bool
	srv, _ := newAdminTestServer(t, func() error {
		calls.Add(1)
		if fail.Load() {
			return errors.New("bad yaml")
		}
		return nil
	})
	h := srv.StatsHandler()

	rec := doReq(t, h, http.MethodPost, "/api/admin/reload", "sk-admin", "")
	if rec.Code != http.StatusOK || calls.Load() != 1 {
		t.Fatalf("reload: want 200 + 1 call, got %d + %d: %s", rec.Code, calls.Load(), rec.Body.String())
	}
	fail.Store(true)
	rec = doReq(t, h, http.MethodPost, "/api/admin/reload", "sk-admin", "")
	if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "bad yaml") {
		t.Fatalf("failing reload: want 400 with error, got %d: %s", rec.Code, rec.Body.String())
	}
	if rec := doReq(t, h, http.MethodGet, "/api/admin/reload", "sk-admin", ""); rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("GET reload: want 405, got %d", rec.Code)
	}

	noHook, _ := newAdminTestServer(t, nil)
	if rec := doReq(t, noHook.StatsHandler(), http.MethodPost, "/api/admin/reload", "sk-admin", ""); rec.Code != http.StatusNotImplemented {
		t.Fatalf("reload without hook: want 501, got %d", rec.Code)
	}
}

func TestStatsHandlerReadOnlyRoutesUnchanged(t *testing.T) {
	srv, _ := newAdminTestServer(t, nil)
	h := srv.StatsHandler()

	if rec := doReq(t, h, http.MethodGet, "/health", "", ""); rec.Code != http.StatusOK || rec.Body.String() != "ok\n" {
		t.Fatalf("/health: got %d %q", rec.Code, rec.Body.String())
	}
	if rec := doReq(t, h, http.MethodGet, "/api/dashboard", "", ""); rec.Code != http.StatusOK {
		t.Fatalf("/api/dashboard must stay open without a key, got %d", rec.Code)
	}
	if rec := doReq(t, h, http.MethodGet, "/api/stats", "", ""); rec.Code != http.StatusOK {
		t.Fatalf("/api/stats must stay open without a key, got %d", rec.Code)
	}
	for _, p := range []string{"/", "/ui", "/ui/"} {
		if rec := doReq(t, h, http.MethodGet, p, "", ""); rec.Code != http.StatusOK {
			t.Fatalf("%s: want 200, got %d", p, rec.Code)
		}
	}
	if rec := doReq(t, h, http.MethodGet, "/nope", "", ""); rec.Code != http.StatusNotFound {
		t.Fatalf("/nope: want 404, got %d", rec.Code)
	}
}

func TestStatsAndDashboardAggregateDecodeTPS(t *testing.T) {
	srv, _ := newAdminTestServer(t, nil)
	now := time.Now()
	st := scheduler.NewFleetState(now)
	st.Models = map[string]types.ModelSpec{
		"qwen4": {ID: "qwen4", Listed: true, QualityOrder: []string{"qwen4-v100-fnfl"}},
	}
	st.Nodes["node-cuda"] = &types.NodeState{
		ID:            "node-cuda",
		Health:        types.NodeHealthy,
		LastHeartbeat: now,
		GPUs: []types.GPUState{
			{PCIAddr: gpuA, BackendIndex: 0, Name: "V100", Backend: "cuda", VRAMTotalGB: 32},
		},
		Instances: map[string]*types.InstanceState{
			"inst_v100": {
				ID:            "inst_v100",
				NodeID:        "node-cuda",
				Recipe:        "qwen4-v100-fnfl",
				Model:         "qwen4",
				Status:        types.InstanceReady,
				AllocatedGPUs: []string{gpuA},
				SlotsTotal:    4,
				InFlight:      4,
				Rates: types.RateEWMA{
					DecodeTPS: map[int]float64{3: 100.0},
				},
			},
		},
	}
	aggEng := scheduler.NewEngine(st, scheduler.DefaultPolicy())
	aggSrv := New(srv.Store, aggEng, srv.Proxy, nil)
	h := aggSrv.StatsHandler()

	// 1) /api/stats reports aggregate total_tps (400) and per-machine total_decode_tps (400) while preserving per-slot decode_tps (100).
	statsRec := doReq(t, h, http.MethodGet, "/api/stats", "", "")
	if statsRec.Code != http.StatusOK {
		t.Fatalf("/api/stats: want 200, got %d", statsRec.Code)
	}
	var statsBody struct {
		TotalTPS float64                       `json:"total_tps"`
		Machines []scheduler.NodeStatusSummary `json:"machines"`
	}
	if err := json.Unmarshal(statsRec.Body.Bytes(), &statsBody); err != nil {
		t.Fatalf("unmarshal /api/stats: %v", err)
	}
	if statsBody.TotalTPS != 400.0 {
		t.Fatalf("/api/stats total_tps = %v, want 400", statsBody.TotalTPS)
	}
	if len(statsBody.Machines) != 1 || statsBody.Machines[0].TotalDecodeTPS != 400.0 {
		t.Fatalf("/api/stats machines[0].total_decode_tps = %+v, want 400", statsBody.Machines)
	}
	inst := statsBody.Machines[0].Instances[0]
	if inst.DecodeTPS != 100.0 || inst.AggregateDecodeTPS != 400.0 {
		t.Fatalf("/api/stats instance decode_tps=%v aggregate_decode_tps=%v, want 100 / 400", inst.DecodeTPS, inst.AggregateDecodeTPS)
	}

	// 2) /api/dashboard exposes matching fleet, node, and instance decode throughput fields.
	dashRec := doReq(t, h, http.MethodGet, "/api/dashboard", "", "")
	if dashRec.Code != http.StatusOK {
		t.Fatalf("/api/dashboard: want 200, got %d", dashRec.Code)
	}
	var dash scheduler.DashboardSnapshot
	if err := json.Unmarshal(dashRec.Body.Bytes(), &dash); err != nil {
		t.Fatalf("unmarshal /api/dashboard: %v", err)
	}
	if dash.Summary.TotalDecodeTPS != 400.0 || dash.Nodes[0].TotalDecodeTPS != 400.0 {
		t.Fatalf("dashboard summary=%v node=%v, want 400 / 400", dash.Summary.TotalDecodeTPS, dash.Nodes[0].TotalDecodeTPS)
	}
	if dash.Nodes[0].Instances[0].DecodeTPS != 100.0 || dash.Nodes[0].Instances[0].AggregateDecodeTPS != 400.0 {
		t.Fatalf("dashboard instance decode=%v agg=%v, want 100 / 400", dash.Nodes[0].Instances[0].DecodeTPS, dash.Nodes[0].Instances[0].AggregateDecodeTPS)
	}
}

func TestDashboardHTMLAdminHooks(t *testing.T) {
	srv, _ := newAdminTestServer(t, nil)
	rec := doReq(t, srv.StatsHandler(), http.MethodGet, "/", "", "")
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /: want 200, got %d", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "text/html") {
		t.Fatalf("GET /: want text/html, got %q", ct)
	}
	html := rec.Body.String()

	for _, want := range []string{
		"<title>Tarmac</title>",
		`id="adminBtn"`,
		`id="reloadBtn"`,
		`id="adminModal"`,
		`id="adminKeyInput"`,
		`type="password"`,
		`id="leasePop"`,
		`id="toasts"`,
		"/api/admin/auth",
		"/api/admin/reload",
		"/api/admin/leases",
		"/api/admin/unload",
		"/api/admin/nodes/",
		"sessionStorage",
		"'Authorization': 'Bearer '",
		`data-act="reload"`,
		"instAggDecodeTPS",
		"nodeAggDecodeTPS",
		"/slot)",
		"#13171F", "#181D26", "#EDE7DA", "#D95B32", "#7FA3C4", "#5FA8A0", "#6EA887", "#D9A04A", "#D96464",
	} {
		if !strings.Contains(html, want) {
			t.Errorf("dashboard HTML missing %q", want)
		}
	}

	// The key must never be persisted beyond the tab or put in a URL.
	if strings.Contains(html, "localStorage") {
		t.Error("dashboard HTML must not use localStorage for the admin key")
	}
	if regexp.MustCompile(`[?&](key|api_key|token)=`).MatchString(html) {
		t.Error("dashboard HTML must not put keys in URLs")
	}

	// Admin controls are hidden in the default locked state.
	if !regexp.MustCompile(`<button id="reloadBtn"[^>]*\bhidden\b`).MatchString(html) {
		t.Error("Reload Config button must render hidden until unlocked")
	}
	if !regexp.MustCompile(`<div class="modal-backdrop" id="adminModal" hidden>`).MatchString(html) {
		t.Error("unlock modal must render hidden")
	}

	// Exactly one inline script, properly closed, with no external sources.
	opens := strings.Count(html, "<script")
	closes := strings.Count(html, "</script>")
	if opens != 1 || closes != 1 {
		t.Fatalf("want exactly 1 <script> and 1 </script>, got %d/%d", opens, closes)
	}
	if strings.Contains(html, "<script src") {
		t.Error("dashboard must not load external scripts")
	}
	start := strings.Index(html, "<script>")
	end := strings.Index(html, "</script>")
	if start < 0 || end < start {
		t.Fatal("script tag malformed")
	}
	script := html[start+len("<script>") : end]
	if strings.Count(script, "{") != strings.Count(script, "}") {
		t.Errorf("script braces unbalanced: %d { vs %d }", strings.Count(script, "{"), strings.Count(script, "}"))
	}
	if strings.Count(script, "(") != strings.Count(script, ")") {
		t.Errorf("script parens unbalanced: %d ( vs %d )", strings.Count(script, "("), strings.Count(script, ")"))
	}
	if !strings.HasSuffix(strings.TrimSpace(html), "</html>") {
		t.Error("document not terminated with </html>")
	}
}
