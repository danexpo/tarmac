package agent

import (
	"context"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/envelope"
	"github.com/danexpo/tarmac/internal/hwprobe"
	"github.com/danexpo/tarmac/internal/lifecycle"
	"github.com/danexpo/tarmac/internal/proxy"
	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/server"
	"github.com/danexpo/tarmac/internal/types"
)

// TestEndToEndCoordinatorAgentReconcileAndProxy proves the full Milestone 2 loop:
// client -> coordinator -> DesiredState watch -> agent starts recipe via lifecycle ->
// agent heartbeat reports ready -> coordinator wakes queued client & proxies through agent /proxy/<inst> -> mock engine!
func TestEndToEndCoordinatorAgentReconcileAndProxy(t *testing.T) {
	// 1. Mock local inference engine that answers /health and /v1/chat/completions.
	mockEngine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"m2_ok","choices":[{"message":{"content":"agent-proxied-ok"}}],"usage":{"prompt_tokens":32,"completion_tokens":8}}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer mockEngine.Close()

	// 2. Build fake sysfs/proc with 1 AMD GPU + 64 GB RAM so hwprobe works deterministically.
	tmp := t.TempDir()
	recipesDir := filepath.Join(tmp, "recipes")
	if err := os.MkdirAll(recipesDir, 0o755); err != nil {
		t.Fatal(err)
	}
	recipeYAML := fmt.Sprintf(`
recipe: qwen35-9b-pc
model: qwen3.5-9b
capabilities: { context: 131072, vision: true, tools: true, slots: 2 }
requires: { gpu_count: 1, backend: rocm, min_free_vram_gb: 8, ram_gb: 4 }
priors: { cold_load_s: 1, prefill_tps: 1500, decode_tps: 110 }
lifecycle:
  driver: systemd-scope
  command: ["/bin/fake-llama", "--port", "${PORT}"]
  health_url: "%s/health"
  health_timeout_s: 5
telemetry: { adapter: proxy-only }
protocol: { adapter: llm-api, upstream: "%s" }
`, mockEngine.URL, mockEngine.URL)
	if err := os.WriteFile(filepath.Join(recipesDir, "qwen35-9b-pc.yaml"), []byte(recipeYAML), 0o644); err != nil {
		t.Fatal(err)
	}

	sysfs := filepath.Join(tmp, "sys")
	proc := filepath.Join(tmp, "proc")
	pciDev := filepath.Join(sysfs, "devices", "pci0000:00", "0000:0f:00.0")
	drmCard := filepath.Join(sysfs, "class", "drm", "card0")
	for _, p := range []string{pciDev, drmCard, proc} {
		if err := os.MkdirAll(p, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	_ = os.Symlink(pciDev, filepath.Join(drmCard, "device"))
	_ = os.WriteFile(filepath.Join(pciDev, "mem_info_vram_total"), []byte("17179869184\n"), 0o644)
	_ = os.WriteFile(filepath.Join(pciDev, "mem_info_vram_used"), []byte("104857600\n"), 0o644)
	_ = os.WriteFile(filepath.Join(proc, "meminfo"), []byte("MemTotal:       67108864 kB\nMemAvailable:   50331648 kB\n"), 0o644)
	_ = os.WriteFile(filepath.Join(proc, "loadavg"), []byte("0.25 0.20 0.15 1/100 123\n"), 0o644)

	// 3. Start Coordinator server.
	clusterSecret := []byte("milestone2-cluster-secret-key")
	cfg := &config.CoordinatorConfig{
		ClusterSecret: clusterSecret,
		APIKeys: []config.APIKeySpec{
			{
				Name: "client", Key: "sk-m2", Scope: config.ScopeData,
				DefaultPriority: types.PriorityAgent, MaxPriority: types.PriorityAgent,
				AllowedModels: []string{"*"},
			},
		},
		Models: map[string]types.ModelSpec{
			"qwen3.5-9b": {
				ID: "qwen3.5-9b", DisplayName: "Qwen3.5 9B", Listed: true,
				Guaranteed:   types.Envelope{Context: 131072, Vision: true, Tools: true},
				QualityOrder: []string{"qwen35-9b-pc"},
			},
		},
	}
	store := config.NewStore(cfg)
	st := scheduler.NewFleetState(time.Now())
	st.Models = cfg.Models
	eng := scheduler.NewEngine(st, scheduler.DefaultPolicy())
	eng.UseRealClock(true)
	prx := proxy.NewHandler(store, eng, envelope.NewRatioCalibrator())
	coordSrv := httptest.NewServer(server.New(store, eng, prx, nil).Handler())
	defer coordSrv.Close()

	// 4. Start Agent with FakeSystemd + local /proxy server!
	fakeSD := lifecycle.NewFakeSystemd()
	mgr := lifecycle.NewManager(fakeSD)
	mgr.PollInterval = 10 * time.Millisecond
	mgr.RetryDelay = 10 * time.Millisecond

	var ag *Agent
	agentSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ag.Handler().ServeHTTP(w, r)
	}))
	defer agentSrv.Close()

	var err error
	ag, err = New(Config{
		NodeID:            "node-rocm",
		CoordinatorURL:    coordSrv.URL,
		ClusterSecret:     clusterSecret,
		DataAddr:          agentSrv.URL,
		RecipesDir:        recipesDir,
		StatePath:         filepath.Join(tmp, "agent-state.json"),
		HeartbeatInterval: 100 * time.Millisecond,
		ProbeConfig: hwprobe.ProbeConfig{
			SysfsRoot: sysfs,
			ProcRoot:  proc,
		},
		Manager: mgr,
		Logger:  log.New(io.Discard, "", 0),
	})
	if err != nil {
		t.Fatalf("agent.New: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go ag.Run(ctx)

	// Wait for agent to register node-rocm as healthy with 1 GPU.
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		snap := eng.StatusSnapshot()
		if len(snap.Nodes) == 1 && snap.Nodes[0].Health == types.NodeHealthy && len(snap.Nodes[0].GPUs) == 1 {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}

	// 5. Send cold request for qwen3.5-9b!
	// Coordinator puts qwen35-9b-pc into DesiredState -> watch wakes Agent -> Agent starts it via FakeSystemd ->
	// Agent heartbeats InstanceReady with UpstreamURL=agentSrv/proxy/inst_qwen35-9b-pc ->
	// Coordinator wakes queued client & proxies request through Agent -> mockEngine returns "agent-proxied-ok"!
	req, _ := http.NewRequest(http.MethodPost, coordSrv.URL+"/v1/chat/completions",
		strings.NewReader(`{"model":"qwen3.5-9b","messages":[{"role":"user","content":"hello cold start"}]}`))
	req.Header.Set("Authorization", "Bearer sk-m2")
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("cold-start request failed: %v", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)

	if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), "agent-proxied-ok") {
		t.Fatalf("expected 200 agent-proxied-ok after cold start via agent, got %d: %s", resp.StatusCode, string(body))
	}
	if resp.Header.Get("X-Tarmac-Node") != "node-rocm" || resp.Header.Get("X-Tarmac-Recipe") != "qwen35-9b-pc" {
		t.Fatalf("unexpected headers: node=%q recipe=%q", resp.Header.Get("X-Tarmac-Node"), resp.Header.Get("X-Tarmac-Recipe"))
	}
}
