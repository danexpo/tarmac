package main

import (
	"context"
	"encoding/json"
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

	"github.com/danexpo/tarmac/internal/scheduler"
)

func TestMilestone1_CoordinatorLivePollerProxyPersistAndReload(t *testing.T) {
	// Fake V100 FNFL engine (/health, /metrics JSON, /v1/chat/completions SSE).
	v100Engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case "/metrics":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"live":{"state":"idle","tok_s":0,"running":0,"queued":0,"parallel":4,"prefill_tok_s_mean":6100},
				"engine":{"batch_slots":4},
				"hardware":{"gpus":[
					{"index":0,"name":"Tesla PG500-216","util":5,"mem_used":25000000000,"mem_total":34359738368,"temp":48,"power":65}
				]}
			}`))
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			flusher := w.(http.Flusher)
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"v100-ok\"}}]}\n\n")
			flusher.Flush()
			fmt.Fprint(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":16}}\n\n")
			fmt.Fprint(w, "data: [DONE]\n\n")
			flusher.Flush()
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer v100Engine.Close()

	// Fake PC FNFL HIP engine.
	pcEngine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case "/metrics":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"live":{"state":"idle","running":0,"parallel":2,"prefill_tok_s_mean":1884}}`))
		case "/v1/chat/completions":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"pc_1","choices":[{"message":{"content":"pc-ok"}}],"usage":{"prompt_tokens":64,"completion_tokens":16}}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer pcEngine.Close()

	dir := t.TempDir()
	secretsDir := filepath.Join(dir, "secrets")
	v100Dir := filepath.Join(dir, "recipes", "node-cuda")
	pcDir := filepath.Join(dir, "recipes", "node-rocm")
	for _, p := range []string{secretsDir, v100Dir, pcDir} {
		if err := os.MkdirAll(p, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	write := func(p, s string) {
		t.Helper()
		if err := os.WriteFile(p, []byte(s), 0o600); err != nil {
			t.Fatal(err)
		}
	}

	write(filepath.Join(secretsDir, "cluster.key"), "milestone1-test-cluster-secret-key\n")
	write(filepath.Join(secretsDir, "admin.key"), "sk-m1-admin\n")
	write(filepath.Join(secretsDir, "client.key"), "sk-m1-client\n")

	cfgPath := filepath.Join(dir, "coordinator.yaml")
	baseCfg := `
listen: "127.0.0.1:0"
state_dir: "./state"
cluster_secret_file: "./secrets/cluster.key"
api_keys:
  - name: admin
    key_file: "./secrets/admin.key"
    scope: admin
    default_priority: interactive
    max_priority: interactive
    allow_pin: true
    allowed_models: ["*"]
  - name: client
    key_file: "./secrets/client.key"
    scope: data
    default_priority: agent
    max_priority: agent
    allowed_models: ["*"]
models:
  qwen4:
    display_name: "Qwen4 35B-A3B"
    listed: true
    guaranteed: { context: 131072, vision: true, tools: true }
    quality_order: ["qwen4-v100-fnfl", "qwen4-pc-fnfl"]
`
	write(cfgPath, baseCfg)

	write(filepath.Join(v100Dir, "qwen4-v100-fnfl.yaml"), fmt.Sprintf(`
recipe: qwen4-v100-fnfl
model: qwen4
capabilities: { context: 262144, max_pool_context: 524288, vision: true, tools: true, slots: 4, interactive_reserved_slots: 1 }
requires: { devices: ["0000:01:00.0", "0000:02:00.0"], backend: cuda, min_free_vram_gb: 28, ram_gb: 16 }
priors: { cold_load_s: 18, prefill_tps: 6300, decode_tps: 286 }
lifecycle: { driver: external, health_url: "%s/health" }
telemetry: { adapter: json-metrics, url: "%s/metrics" }
protocol: { adapter: llm-api, upstream: "%s" }
`, v100Engine.URL, v100Engine.URL, v100Engine.URL))

	write(filepath.Join(pcDir, "qwen4-pc-fnfl.yaml"), fmt.Sprintf(`
recipe: qwen4-pc-fnfl
model: qwen4
capabilities: { context: 32768, max_pool_context: 32768, vision: false, tools: true, slots: 2 }
requires: { devices: ["0000:0f:00.0", "0000:0c:00.0"], backend: rocm, min_free_vram_gb: 14, ram_gb: 4 }
priors: { cold_load_s: 8, prefill_tps: 1884, decode_tps: 202 }
lifecycle: { driver: external, health_url: "%s/health" }
telemetry: { adapter: json-metrics, url: "%s/metrics" }
protocol: { adapter: llm-api, upstream: "%s" }
`, pcEngine.URL, pcEngine.URL, pcEngine.URL))

	logger := log.New(io.Discard, "", 0)
	app, err := newCoordinatorApp(cfgPath, filepath.Join(dir, "recipes"), 30*time.Millisecond, logger)
	if err != nil {
		t.Fatalf("newCoordinatorApp: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	app.Start(ctx)

	// Wait for poller to discover both healthy external engines.
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		snap := app.engine.StatusSnapshot()
		readyCount := 0
		for _, n := range snap.Nodes {
			if n.Health == "healthy" && len(n.Instances) > 0 {
				readyCount++
			}
		}
		if readyCount == 2 {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}

	coordSrv := httptest.NewServer(app.server.Handler())
	defer coordSrv.Close()

	// Send real streaming OpenAI request with secret prompt text (verify ZERO text persists!).
	secretPrompt := "SUPER_SECRET_USER_PROMPT_NEVER_PERSIST"
	req, _ := http.NewRequest(http.MethodPost, coordSrv.URL+"/v1/chat/completions",
		strings.NewReader(fmt.Sprintf(`{"model":"qwen4","stream":true,"messages":[{"role":"user","content":"%s"}]}`, secretPrompt)))
	req.Header.Set("Authorization", "Bearer sk-m1-client")
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("chat request failed: %v", err)
	}
	bodyBytes, _ := io.ReadAll(resp.Body)
	resp.Body.Close()

	if resp.StatusCode != http.StatusOK || !strings.Contains(string(bodyBytes), "v100-ok") {
		t.Fatalf("expected 200 v100-ok, got %d: %s", resp.StatusCode, string(bodyBytes))
	}
	reqID := resp.Header.Get("X-Tarmac-Request-Id")
	if resp.Header.Get("X-Tarmac-Node") != "node-cuda" || reqID == "" {
		t.Fatalf("unexpected headers: node=%q reqID=%q", resp.Header.Get("X-Tarmac-Node"), reqID)
	}

	// Verify /v1/tarmac/explain/<reqID> returns the decision trace.
	expReq, _ := http.NewRequest(http.MethodGet, coordSrv.URL+"/v1/tarmac/explain/"+reqID, nil)
	expReq.Header.Set("Authorization", "Bearer sk-m1-admin")
	expResp, err := http.DefaultClient.Do(expReq)
	if err != nil || expResp.StatusCode != http.StatusOK {
		t.Fatalf("explain failed: err=%v status=%v", err, expResp)
	}
	expResp.Body.Close()

	// Verify /v1/tarmac/budget sees 3 batch slots on V100 + 2 on PC = 5 total.
	budReq, _ := http.NewRequest(http.MethodGet, coordSrv.URL+"/v1/tarmac/budget?model=qwen4&priority=batch", nil)
	budReq.Header.Set("Authorization", "Bearer sk-m1-client")
	budResp, err := http.DefaultClient.Do(budReq)
	if err != nil || budResp.StatusCode != http.StatusOK {
		t.Fatalf("budget failed: err=%v status=%v", err, budResp)
	}
	var bud scheduler.BudgetReport
	_ = json.NewDecoder(budResp.Body).Decode(&bud)
	budResp.Body.Close()
	if bud.RecommendedConcurrency != 5 {
		t.Fatalf("expected 5 batch slots (3 V100 + 2 PC), got %d (%+v)", bud.RecommendedConcurrency, bud)
	}

	// Verify hot-reload adds a new alias live without dropping the server.
	write(cfgPath, baseCfg+`    aliases:
      qwen4-fast: { pin_recipe: "qwen4-pc-fnfl", context_override: 32768 }
`)
	relReq, _ := http.NewRequest(http.MethodPost, coordSrv.URL+"/v1/tarmac/reload", nil)
	relReq.Header.Set("Authorization", "Bearer sk-m1-admin")
	relResp, err := http.DefaultClient.Do(relReq)
	if err != nil || relResp.StatusCode != http.StatusOK {
		t.Fatalf("reload failed: err=%v status=%v", err, relResp)
	}
	relResp.Body.Close()

	// Route via newly reloaded alias qwen4-fast -> hits pcEngine!
	fastReq, _ := http.NewRequest(http.MethodPost, coordSrv.URL+"/v1/chat/completions",
		strings.NewReader(`{"model":"qwen4-fast","messages":[{"role":"user","content":"ping"}]}`))
	fastReq.Header.Set("Authorization", "Bearer sk-m1-client")
	fastResp, err := http.DefaultClient.Do(fastReq)
	if err != nil {
		t.Fatalf("qwen4-fast request failed: %v", err)
	}
	fastBody, _ := io.ReadAll(fastResp.Body)
	fastResp.Body.Close()
	if fastResp.StatusCode != http.StatusOK || !strings.Contains(string(fastBody), "pc-ok") {
		t.Fatalf("expected qwen4-fast routed to PC, got %d: %s", fastResp.StatusCode, string(fastBody))
	}

	// Graceful close flushes sticky state to disk with ZERO prompt text!
	cancel()
	app.Close()

	stickyBytes, err := os.ReadFile(filepath.Join(dir, "state", "sticky.json"))
	if err != nil {
		t.Fatalf("expected sticky.json flushed on close: %v", err)
	}
	if strings.Contains(string(stickyBytes), secretPrompt) {
		t.Fatal("PRIVACY VIOLATION: sticky.json contains raw prompt text!")
	}

	// Restart coordinator from same state_dir -> sticky table restored!
	app2, err := newCoordinatorApp(cfgPath, filepath.Join(dir, "recipes"), 30*time.Millisecond, logger)
	if err != nil {
		t.Fatalf("restart newCoordinatorApp: %v", err)
	}
	stickyRestored, _ := app2.engine.ExportSticky()
	if len(stickyRestored) == 0 {
		t.Fatal("expected sticky bindings restored after restart")
	}
	app2.Close()
}
