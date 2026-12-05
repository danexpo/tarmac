package server

import (
	"bufio"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/envelope"
	"github.com/danexpo/tarmac/internal/proxy"
	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/types"
)

const gib = float64(1 << 30)

// Node with a quote, backslash and newline in its ID to exercise label escaping.
const evilNode = "arc\"pc\\lab\nB"

// newMetricsServer builds a fixed-clock fleet: a healthy CUDA box with a busy
// ready instance, a draining ROCm PC with a starting instance and a foreign-busy
// card, and a suspect Intel Arc box holding an active lease.
func newMetricsServer(t *testing.T) (*Server, *scheduler.Engine) {
	t.Helper()
	cfg := &config.CoordinatorConfig{
		ClusterSecret: []byte("test-server-secret-32-bytes-long"),
		APIKeys: []config.APIKeySpec{
			{Name: "swarm", Key: "sk-swarm", Scope: config.ScopeData, DefaultPriority: types.PriorityBatch, MaxPriority: types.PriorityBatch, AllowedModels: []string{"qwen4"}},
			{Name: "admin", Key: "sk-admin", Scope: config.ScopeAdmin, DefaultPriority: types.PriorityInteractive, MaxPriority: types.PriorityInteractive, AllowPin: true, AllowedModels: []string{"*"}},
		},
		Models: map[string]types.ModelSpec{
			"qwen4": {ID: "qwen4", Listed: true, Guaranteed: types.Envelope{Context: 32768}, QualityOrder: []string{"qwen4-cuda", "qwen4-rocm", "qwen4-arc"}},
		},
	}
	store := config.NewStore(cfg)
	now := time.Date(2026, 12, 5, 12, 0, 0, 0, time.UTC)
	st := scheduler.NewFleetState(now)
	st.Models = cfg.Models

	recipe := func(name string, slots int) types.RecipeSpec {
		return types.RecipeSpec{
			Name: name, Model: "qwen4",
			Capabilities: types.RecipeCapabilities{Context: 65536, Slots: slots},
			Priors:       types.RecipePriors{ColdLoadS: 20, PrefillTPS: 1000, DecodeTPS: 50},
			Protocol:     types.ProtocolSpec{Adapter: "llm-api", Upstream: "http://127.0.0.1:1"},
		}
	}
	rates := func(prefill, decode float64) types.RateEWMA {
		return types.RateEWMA{PrefillTPS: map[int]float64{1: prefill}, DecodeTPS: map[int]float64{1: decode}}
	}

	st.Nodes["cuda-box"] = &types.NodeState{
		ID: "cuda-box", Health: types.NodeHealthy, LastHeartbeat: now,
		Host: types.HostState{RAMTotalGB: 64, RAMAvailGB: 40.5, Load1m: 1.25, CPUCores: 16},
		GPUs: []types.GPUState{
			{PCIAddr: "0000:02:00.0", Name: "V100 32GB", Backend: "cuda", VRAMTotalGB: 32, VRAMUsedGB: 30, UtilPct: 50, TempC: 71.5, PowerW: 243.5},
			{PCIAddr: "0000:01:00.0", Name: "V100 32GB", Backend: "cuda", VRAMTotalGB: 32, VRAMUsedGB: 29.5, UtilPct: 97, TempC: 68, PowerW: 231},
		},
		AvailableRecipes: map[string]types.RecipeSpec{"qwen4-cuda": recipe("qwen4-cuda", 1)},
		Instances: map[string]*types.InstanceState{
			"inst_cuda": {
				ID: "inst_cuda", NodeID: "cuda-box", Recipe: "qwen4-cuda", Model: "qwen4", Status: types.InstanceReady,
				SlotsTotal: 1, AllocatedGPUs: []string{"0000:01:00.0", "0000:02:00.0"}, Rates: rates(6300, 286), LastUsed: now,
			},
		},
		Leases: map[string]*types.LeaseState{},
	}
	st.Nodes["rocm-pc"] = &types.NodeState{
		ID: "rocm-pc", Health: types.NodeDraining, LastHeartbeat: now,
		Host: types.HostState{RAMTotalGB: 128, RAMAvailGB: 100, Load1m: 0.5},
		GPUs: []types.GPUState{
			{PCIAddr: "0000:0b:00.0", Name: "AMD Radeon RX 6900 XT", Backend: "rocm", VRAMTotalGB: 16, VRAMUsedGB: 4, ForeignBusy: true, UtilPct: 12},
		},
		AvailableRecipes: map[string]types.RecipeSpec{"qwen4-rocm": recipe("qwen4-rocm", 2)},
		Instances: map[string]*types.InstanceState{
			"inst_rocm": {
				ID: "inst_rocm", NodeID: "rocm-pc", Recipe: "qwen4-rocm", Model: "qwen4", Status: types.InstanceStarting,
				SlotsTotal: 2, AllocatedGPUs: []string{"0000:0b:00.0"}, Rates: rates(900, 40),
			},
		},
		Leases: map[string]*types.LeaseState{},
	}
	st.Nodes[evilNode] = &types.NodeState{
		ID: evilNode, Health: types.NodeSuspect, LastHeartbeat: now,
		Host: types.HostState{RAMTotalGB: 32, RAMAvailGB: 8},
		GPUs: []types.GPUState{
			{PCIAddr: "0000:08:00.0", Name: "Intel Arc A770", Backend: "vulkan", VRAMTotalGB: 16, VRAMUsedGB: 15, UtilPct: 150},
		},
		AvailableRecipes: map[string]types.RecipeSpec{"qwen4-arc": recipe("qwen4-arc", 1)},
		Instances:        map[string]*types.InstanceState{},
		Leases: map[string]*types.LeaseState{
			"lease-steam": {ID: "lease-steam", NodeID: evilNode, Owner: "steam", Purpose: "gaming", AllocatedGPUs: []string{"0000:08:00.0"}, Active: true},
		},
	}
	eng := scheduler.NewEngine(st, scheduler.DefaultPolicy())
	prx := proxy.NewHandler(store, eng, envelope.NewRatioCalibrator())
	return New(store, eng, prx, func() error { return nil }), eng
}

func submitReq(eng *scheduler.Engine, id string) types.Plan {
	return eng.Submit(types.Request{
		ID: id, Arrival: time.Date(2026, 12, 5, 12, 0, 0, 0, time.UTC), Protocol: types.ProtocolOpenAIChat,
		RequestedModel: "qwen4", APIKeyName: "admin", Priority: types.PriorityInteractive,
		SessionKey: "sess-" + id, EstPromptTokens: 1000,
	})
}

func scrape(t *testing.T, h http.HandlerFunc, method, key string) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(method, "/metrics", nil)
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	h(rec, req)
	return rec
}

var (
	sampleRe = regexp.MustCompile(`^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{(?:[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\\n]|\\[\\"n])*",?)*\})? (\S+)$`)
	helpRe   = regexp.MustCompile(`^# HELP ([a-zA-Z_:][a-zA-Z0-9_:]*) .+$`)
	typeRe   = regexp.MustCompile(`^# TYPE ([a-zA-Z_:][a-zA-Z0-9_:]*) (gauge|counter|untyped)$`)
)

// parseExposition validates the text format line by line and returns
// "name{labels}" -> value plus the families in output order.
func parseExposition(t *testing.T, body string) (map[string]float64, []string) {
	t.Helper()
	samples := map[string]float64{}
	var families []string
	helped := map[string]bool{}
	typed := map[string]bool{}
	sc := bufio.NewScanner(strings.NewReader(body))
	for sc.Scan() {
		line := sc.Text()
		switch {
		case strings.HasPrefix(line, "# HELP "):
			m := helpRe.FindStringSubmatch(line)
			if m == nil {
				t.Fatalf("bad HELP line %q", line)
			}
			if helped[m[1]] {
				t.Fatalf("duplicate HELP for %s", m[1])
			}
			helped[m[1]] = true
			families = append(families, m[1])
		case strings.HasPrefix(line, "# TYPE "):
			m := typeRe.FindStringSubmatch(line)
			if m == nil {
				t.Fatalf("bad TYPE line %q", line)
			}
			if !helped[m[1]] || typed[m[1]] {
				t.Fatalf("TYPE for %s out of order", m[1])
			}
			typed[m[1]] = true
		default:
			m := sampleRe.FindStringSubmatch(line)
			if m == nil {
				t.Fatalf("bad sample line %q", line)
			}
			if !typed[m[1]] || families[len(families)-1] != m[1] {
				t.Fatalf("sample %q is not under its own HELP/TYPE block", line)
			}
			v, err := strconv.ParseFloat(m[3], 64)
			if err != nil {
				t.Fatalf("bad value in %q: %v", line, err)
			}
			key := m[1] + m[2]
			if _, dup := samples[key]; dup {
				t.Fatalf("duplicate series %s", key)
			}
			samples[key] = v
		}
	}
	return samples, families
}

func TestMetricsExpositionValues(t *testing.T) {
	srv, eng := newMetricsServer(t)
	if p := submitReq(eng, "r1"); p.Action != types.ActionRoute || p.TargetNodeID != "cuda-box" {
		t.Fatalf("r1 plan = %s on %q (%s)", p.Action, p.TargetNodeID, p.Explain.Reason)
	}
	if p := submitReq(eng, "r2"); p.Action != types.ActionQueue {
		t.Fatalf("r2 plan = %s on %q (%s)", p.Action, p.TargetNodeID, p.Explain.Reason)
	}

	rec := scrape(t, srv.handleMetrics, http.MethodGet, "")
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); ct != "text/plain; version=0.0.4; charset=utf-8" {
		t.Fatalf("content-type %q", ct)
	}
	if cc := rec.Header().Get("Cache-Control"); cc != "no-store" {
		t.Fatalf("cache-control %q", cc)
	}
	body := rec.Body.String()
	samples, families := parseExposition(t, body)

	wantFamilies := []string{
		"tarmac_nodes_total", "tarmac_node_healthy", "tarmac_node_draining",
		"tarmac_host_ram_total_bytes", "tarmac_host_ram_available_bytes", "tarmac_host_load1m",
		"tarmac_gpu_vram_used_bytes", "tarmac_gpu_vram_total_bytes", "tarmac_gpu_temp_celsius",
		"tarmac_gpu_power_watts", "tarmac_gpu_utilization_ratio", "tarmac_gpu_foreign_busy",
		"tarmac_instance_up", "tarmac_instance_slots_busy", "tarmac_instance_slots_total",
		"tarmac_instance_prefill_tps", "tarmac_instance_decode_tps",
		"tarmac_requests_active", "tarmac_queue_depth", "tarmac_leases_active",
	}
	if strings.Join(families, ",") != strings.Join(wantFamilies, ",") {
		t.Fatalf("families = %v", families)
	}

	esc := `arc\"pc\\lab\nB`
	want := map[string]float64{
		`tarmac_nodes_total{health="healthy"}`:  1,
		`tarmac_nodes_total{health="suspect"}`:  1,
		`tarmac_nodes_total{health="offline"}`:  0,
		`tarmac_nodes_total{health="draining"}`: 1,

		`tarmac_node_healthy{node="cuda-box"}`:                1,
		`tarmac_node_healthy{node="rocm-pc"}`:                 0,
		`tarmac_node_healthy{node="` + esc + `"}`:             0,
		`tarmac_node_draining{node="cuda-box"}`:               0,
		`tarmac_node_draining{node="rocm-pc"}`:                1,
		`tarmac_node_draining{node="` + esc + `"}`:            0,
		`tarmac_host_ram_total_bytes{node="cuda-box"}`:        64 * gib,
		`tarmac_host_ram_available_bytes{node="cuda-box"}`:    40.5 * gib,
		`tarmac_host_ram_available_bytes{node="` + esc + `"}`: 8 * gib,
		`tarmac_host_load1m{node="cuda-box"}`:                 1.25,
		`tarmac_host_load1m{node="rocm-pc"}`:                  0.5,

		`tarmac_gpu_vram_used_bytes{node="cuda-box",pci="0000:01:00.0",vendor="nvidia",backend="cuda",model="V100 32GB"}`:          29.5 * gib,
		`tarmac_gpu_vram_total_bytes{node="cuda-box",pci="0000:02:00.0",vendor="nvidia",backend="cuda",model="V100 32GB"}`:         32 * gib,
		`tarmac_gpu_vram_used_bytes{node="rocm-pc",pci="0000:0b:00.0",vendor="amd",backend="rocm",model="AMD Radeon RX 6900 XT"}`:  4 * gib,
		`tarmac_gpu_vram_used_bytes{node="` + esc + `",pci="0000:08:00.0",vendor="intel",backend="vulkan",model="Intel Arc A770"}`: 15 * gib,
		`tarmac_gpu_temp_celsius{node="cuda-box",pci="0000:02:00.0",vendor="nvidia"}`:                                              71.5,
		`tarmac_gpu_power_watts{node="cuda-box",pci="0000:01:00.0",vendor="nvidia"}`:                                               231,
		`tarmac_gpu_utilization_ratio{node="cuda-box",pci="0000:01:00.0",vendor="nvidia"}`:                                         0.97,
		`tarmac_gpu_utilization_ratio{node="rocm-pc",pci="0000:0b:00.0",vendor="amd"}`:                                             0.12,
		`tarmac_gpu_utilization_ratio{node="` + esc + `",pci="0000:08:00.0",vendor="intel"}`:                                       1, // clamped from 150%
		`tarmac_gpu_foreign_busy{node="rocm-pc",pci="0000:0b:00.0",vendor="amd"}`:                                                  1,
		`tarmac_gpu_foreign_busy{node="cuda-box",pci="0000:01:00.0",vendor="nvidia"}`:                                              0,

		`tarmac_instance_up{node="cuda-box",recipe="qwen4-cuda",model="qwen4",status="ready"}`:   1,
		`tarmac_instance_up{node="rocm-pc",recipe="qwen4-rocm",model="qwen4",status="starting"}`: 0,
		`tarmac_instance_slots_busy{node="cuda-box",recipe="qwen4-cuda",model="qwen4"}`:          1,
		`tarmac_instance_slots_total{node="cuda-box",recipe="qwen4-cuda",model="qwen4"}`:         1,
		`tarmac_instance_slots_busy{node="rocm-pc",recipe="qwen4-rocm",model="qwen4"}`:           0,
		`tarmac_instance_slots_total{node="rocm-pc",recipe="qwen4-rocm",model="qwen4"}`:          2,
		`tarmac_instance_prefill_tps{node="cuda-box",recipe="qwen4-cuda",model="qwen4"}`:         6300,
		`tarmac_instance_decode_tps{node="cuda-box",recipe="qwen4-cuda",model="qwen4"}`:          286,
		`tarmac_instance_decode_tps{node="rocm-pc",recipe="qwen4-rocm",model="qwen4"}`:           40,

		`tarmac_requests_active`: 1,
		`tarmac_queue_depth`:     1,
		`tarmac_leases_active`:   1,
	}
	for k, v := range want {
		got, ok := samples[k]
		if !ok {
			t.Errorf("missing series %s", k)
			continue
		}
		if got != v {
			t.Errorf("%s = %v, want %v", k, got, v)
		}
	}
	// No temperature/power reported -> series omitted rather than a fake 0.
	for k := range samples {
		if strings.HasPrefix(k, "tarmac_gpu_temp_celsius{node=\"rocm-pc\"") || strings.HasPrefix(k, "tarmac_gpu_power_watts{node=\""+esc) {
			t.Errorf("unexpected series for unreported sensor: %s", k)
		}
	}
	if n := len(samples); n != 52 { // 19 node + 20 GPU (temp/power only on CUDA) + 10 instance + 3 fleet
		t.Errorf("series count = %d, want 52\n%s", n, body)
	}
	// Raw newline must never reach the output inside a label value.
	if strings.Contains(body, "lab\nB") {
		t.Fatal("unescaped newline in label value")
	}

	// Deterministic output: a second scrape is byte-identical.
	if again := scrape(t, srv.handleMetrics, http.MethodGet, "").Body.String(); again != body {
		t.Fatalf("output not deterministic:\n%s\n---\n%s", body, again)
	}
	// Series inside a family are sorted by label values (01 before 02).
	if i, j := strings.Index(body, `tarmac_gpu_temp_celsius{node="cuda-box",pci="0000:01:00.0"`), strings.Index(body, `tarmac_gpu_temp_celsius{node="cuda-box",pci="0000:02:00.0"`); i < 0 || j < 0 || i > j {
		t.Fatalf("gpu series not sorted (%d, %d)", i, j)
	}
}

func TestMetricsDuplicateRecipeInstancesAggregate(t *testing.T) {
	srv, _ := newMetricsServer(t)
	// Two instances of the same recipe on one node must not produce duplicate series.
	st := scheduler.NewFleetState(time.Now())
	st.Nodes["n"] = &types.NodeState{
		ID: "n", Health: types.NodeHealthy,
		Instances: map[string]*types.InstanceState{
			"a": {ID: "a", Recipe: "r", Model: "m", Status: types.InstanceReady, SlotsTotal: 2, InFlight: 1},
			"b": {ID: "b", Recipe: "r", Model: "m", Status: types.InstanceReady, SlotsTotal: 2},
		},
	}
	srv.Engine = scheduler.NewEngine(st, scheduler.DefaultPolicy())
	samples, _ := parseExposition(t, scrape(t, srv.handleMetrics, http.MethodGet, "").Body.String())
	if v := samples[`tarmac_instance_up{node="n",recipe="r",model="m",status="ready"}`]; v != 1 {
		t.Fatalf("instance_up = %v", v)
	}
	if v := samples[`tarmac_instance_slots_total{node="n",recipe="r",model="m"}`]; v != 4 {
		t.Fatalf("slots_total = %v", v)
	}
	if v := samples[`tarmac_instance_slots_busy{node="n",recipe="r",model="m"}`]; v != 1 {
		t.Fatalf("slots_busy = %v", v)
	}
}

func TestMetricsEmptyFleet(t *testing.T) {
	srv, _ := newMetricsServer(t)
	srv.Engine = scheduler.NewEngine(scheduler.NewFleetState(time.Now()), scheduler.DefaultPolicy())
	samples, families := parseExposition(t, scrape(t, srv.handleMetrics, http.MethodGet, "").Body.String())
	if len(families) != 20 {
		t.Fatalf("families = %d, want all 20 HELP/TYPE blocks even when empty", len(families))
	}
	for _, k := range []string{`tarmac_nodes_total{health="healthy"}`, `tarmac_requests_active`, `tarmac_queue_depth`, `tarmac_leases_active`} {
		if v, ok := samples[k]; !ok || v != 0 {
			t.Fatalf("%s = %v (present %v)", k, v, ok)
		}
	}
}

func TestMetricsMethodsAndHead(t *testing.T) {
	srv, _ := newMetricsServer(t)
	for _, m := range []string{http.MethodPost, http.MethodPut, http.MethodDelete} {
		rec := scrape(t, srv.handleMetrics, m, "")
		if rec.Code != http.StatusMethodNotAllowed {
			t.Fatalf("%s: status %d", m, rec.Code)
		}
		if a := rec.Header().Get("Allow"); a != "GET, HEAD" {
			t.Fatalf("%s: Allow %q", m, a)
		}
	}
	rec := scrape(t, srv.handleMetrics, http.MethodHead, "")
	if rec.Code != http.StatusOK || rec.Body.Len() != 0 {
		t.Fatalf("HEAD: %d body %d bytes", rec.Code, rec.Body.Len())
	}
	if rec.Header().Get("Content-Type") != metricsContentType {
		t.Fatalf("HEAD content-type %q", rec.Header().Get("Content-Type"))
	}
	if cl, _ := strconv.Atoi(rec.Header().Get("Content-Length")); cl == 0 {
		t.Fatal("HEAD should advertise the GET body length")
	}
}

func TestMetricsAdminAuth(t *testing.T) {
	srv, _ := newMetricsServer(t)
	cases := []struct {
		key  string
		want int
	}{
		{"", http.StatusUnauthorized},
		{"sk-wrong", http.StatusUnauthorized},
		{"sk-swarm", http.StatusForbidden},
		{"sk-admin", http.StatusOK},
	}
	for _, c := range cases {
		rec := scrape(t, srv.handleAdminMetrics, http.MethodGet, c.key)
		if rec.Code != c.want {
			t.Fatalf("key %q: status %d, want %d", c.key, rec.Code, c.want)
		}
		if c.want == http.StatusOK {
			if rec.Header().Get("Content-Type") != metricsContentType || !strings.Contains(rec.Body.String(), "# TYPE tarmac_nodes_total gauge") {
				t.Fatalf("admin scrape: %q %q", rec.Header().Get("Content-Type"), rec.Body.String())
			}
		} else if strings.Contains(rec.Body.String(), "tarmac_") {
			t.Fatalf("key %q leaked metrics: %s", c.key, rec.Body.String())
		}
	}
	// Admin wrapper still enforces methods after auth.
	if rec := scrape(t, srv.handleAdminMetrics, http.MethodPost, "sk-admin"); rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("admin POST: %d", rec.Code)
	}
}

func TestMetricsEscaping(t *testing.T) {
	cases := map[string]string{
		`plain`:      `plain`,
		`q"uote`:     `q\"uote`,
		`back\slash`: `back\\slash`,
		"new\nline":  `new\nline`,
		"all\\\"\n":  `all\\\"\n`,
		`already\n`:  `already\\n`,
	}
	for in, want := range cases {
		if got := escapeLabelValue(in); got != want {
			t.Errorf("escapeLabelValue(%q) = %q, want %q", in, got, want)
		}
	}
	if got := escapeHelp("a\\b\n\"c\""); got != `a\\b\n"c"` {
		t.Errorf("escapeHelp = %q", got)
	}
}

func TestMetricsGPUVendor(t *testing.T) {
	cases := []struct {
		g    types.GPUState
		want string
	}{
		{types.GPUState{Backend: "cuda", Name: "V100 32GB"}, "nvidia"},
		{types.GPUState{Backend: "rocm", Name: "AMD GPU"}, "amd"},
		{types.GPUState{Backend: "vulkan", Name: "Intel Arc B580"}, "intel"},
		{types.GPUState{Backend: "vulkan", Name: "AMD Radeon RX 7900 XTX"}, "amd"},
		{types.GPUState{Backend: "vulkan", Name: "NVIDIA GeForce RTX 4090"}, "nvidia"},
		{types.GPUState{Backend: "metal", Name: "M2 Ultra"}, "apple"},
		{types.GPUState{Backend: "vulkan", Name: "llvmpipe"}, "unknown"},
	}
	for _, c := range cases {
		if got := gpuVendor(c.g); got != c.want {
			t.Errorf("gpuVendor(%+v) = %q, want %q", c.g, got, c.want)
		}
	}
}
