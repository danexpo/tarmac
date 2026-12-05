package main

import (
	"encoding/base64"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/envelope"
	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/types"
)

// TestMilestone0_EndToEndPipeline exercises config + envelope + scheduler together
// using real YAML configs and Anthropic/OpenAI payloads.
func TestMilestone0_EndToEndPipeline(t *testing.T) {
	dir := t.TempDir()
	secretsDir := filepath.Join(dir, "secrets")
	recipesDir := filepath.Join(dir, "recipes")
	if err := os.MkdirAll(secretsDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(recipesDir, 0o755); err != nil {
		t.Fatal(err)
	}

	write := func(path, content string) {
		t.Helper()
		if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}

	write(filepath.Join(secretsDir, "cluster.key"), "test-cluster-secret-32-bytes-minimum\n")
	write(filepath.Join(secretsDir, "claude.key"), "sk-claude-test-key\n")
	write(filepath.Join(secretsDir, "swarm.key"), "sk-swarm-test-key\n")

	cfgYAML := `
listen: "127.0.0.1:8090"
cluster_secret_file: "./secrets/cluster.key"
api_keys:
  - name: claude-code
    key_file: "./secrets/claude.key"
    scope: data
    default_priority: agent
    max_priority: agent
    allow_pin: true
    allowed_models: ["*"]
  - name: swarm-workers
    key_file: "./secrets/swarm.key"
    scope: data
    default_priority: batch
    max_priority: batch
    allowed_models: ["qwen4"]
models:
  qwen4:
    display_name: "Qwen4 35B-A3B"
    listed: true
    guaranteed: { context: 131072, vision: true, tools: true }
    quality_order: ["qwen4-v100-fnfl", "qwen4-pc-fnfl", "qwen4-pc-q4"]
`
	cfgPath := filepath.Join(dir, "coordinator.yaml")
	write(cfgPath, cfgYAML)

	write(filepath.Join(recipesDir, "qwen4-pc-fnfl.yaml"), `
recipe: qwen4-pc-fnfl
model: qwen4
capabilities: { context: 32768, max_pool_context: 32768, vision: false, tools: true, slots: 2 }
requires: { devices: ["0000:0f:00.0", "0000:0c:00.0"], backend: rocm, min_free_vram_gb: 14, ram_gb: 4 }
priors: { cold_load_s: 8, prefill_tps: 1884, decode_tps: 202 }
lifecycle: { driver: systemd-scope, command: ["/bin/true"] }
telemetry: { adapter: json-metrics }
protocol: { adapter: llm-api }
`)
	write(filepath.Join(recipesDir, "qwen4-pc-q4.yaml"), `
recipe: qwen4-pc-q4
model: qwen4
capabilities: { context: 131072, max_pool_context: 131072, vision: true, tools: true, slots: 1 }
requires: { devices: ["0000:0f:00.0", "0000:0c:00.0"], backend: rocm, min_free_vram_gb: 14, ram_gb: 24 }
priors: { cold_load_s: 6, prefill_tps: 2200, decode_tps: 75 }
lifecycle: { driver: systemd-scope, command: ["/bin/true"] }
telemetry: { adapter: llamacpp }
protocol: { adapter: llm-api }
`)

	cfg, err := config.LoadCoordinatorConfig(cfgPath)
	if err != nil {
		t.Fatalf("LoadCoordinatorConfig: %v", err)
	}
	recipes, err := config.LoadRecipesDir(recipesDir)
	if err != nil {
		t.Fatalf("LoadRecipesDir: %v", err)
	}
	if _, err := config.VerifyGuaranteedEnvelopes(cfg, recipes); err != nil {
		t.Fatalf("VerifyGuaranteedEnvelopes: %v", err)
	}

	// Authenticate swarm key trying to spoof interactive priority -> must be capped to batch.
	swarmKey, ok := cfg.Authenticate("Bearer sk-swarm-test-key")
	if !ok {
		t.Fatal("expected swarm key to authenticate")
	}
	if got := config.CapPriority(swarmKey, types.PriorityInteractive); got != types.PriorityBatch {
		t.Fatalf("expected swarm priority capped to batch, got %s", got)
	}

	// Build FleetState from loaded config + recipes.
	now := time.Date(2026, 12, 4, 21, 0, 0, 0, time.UTC)
	st := scheduler.NewFleetState(now)
	st.Models = cfg.Models
	st.Nodes["node-rocm"] = &types.NodeState{
		ID:            "node-rocm",
		Health:        types.NodeHealthy,
		LastHeartbeat: now,
		Host:          types.HostState{RAMTotalGB: 128, RAMAvailGB: 96, RAMHeadroomGB: 8},
		GPUs: []types.GPUState{
			{PCIAddr: "0000:0f:00.0", Backend: "rocm", VRAMTotalGB: 16, VRAMUsedGB: 0.2},
			{PCIAddr: "0000:0c:00.0", Backend: "rocm", VRAMTotalGB: 16, VRAMUsedGB: 0.2},
		},
		AvailableRecipes:    recipes,
		Instances:           make(map[string]*types.InstanceState),
		Leases:              make(map[string]*types.LeaseState),
		PendingReservations: make(map[string]*types.Reservation),
	}
	eng := scheduler.NewEngine(st, scheduler.DefaultPolicy())
	cal := envelope.NewRatioCalibrator()

	// Build an Anthropic /v1/messages request with a 1 MiB base64 image nested inside tool_result.
	bigImg := base64.StdEncoding.EncodeToString([]byte(strings.Repeat("A", 1024*1024)))
	anthBody, err := json.Marshal(map[string]any{
		"model":      "qwen4",
		"max_tokens": 4096,
		"system":     "You are a coding assistant.",
		"messages": []any{
			map[string]any{"role": "user", "content": "Inspect this screenshot from the browser tool."},
			map[string]any{
				"role": "user",
				"content": []any{
					map[string]any{
						"type":        "tool_result",
						"tool_use_id": "tu_1",
						"content": []any{
							map[string]any{
								"type": "image",
								"source": map[string]any{
									"type":       "base64",
									"media_type": "image/png",
									"data":       bigImg,
								},
							},
						},
					},
				},
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	claudeKey, ok := cfg.Authenticate("Bearer sk-claude-test-key")
	if !ok {
		t.Fatal("expected claude key to authenticate")
	}

	req, _, err := envelope.ExtractWithMeasurement(
		types.ProtocolAnthropicMessages,
		http.Header{},
		anthBody,
		claudeKey.Name,
		cfg.ClusterSecret,
		now,
		cal,
	)
	if err != nil {
		t.Fatalf("ExtractWithMeasurement: %v", err)
	}
	req.ID = "req_e2e_1"
	req.Priority = config.CapPriority(claudeKey, req.Priority)

	if !req.HasImage {
		t.Fatal("expected nested tool_result image to set HasImage=true")
	}
	if req.EstPromptTokens > 3000 {
		t.Fatalf("expected 1 MiB base64 image stripped to ~1024 tokens, got %d", req.EstPromptTokens)
	}

	// Scheduler must skip text-only qwen4-pc-fnfl and pick vision-capable qwen4-pc-q4!
	plan := eng.Submit(*req)
	if plan.Action != types.ActionStartAndRoute || plan.TargetRecipe != "qwen4-pc-q4" {
		t.Fatalf("expected start_and_route on vision-capable qwen4-pc-q4, got %s %s (%s)",
			plan.Action, plan.TargetRecipe, plan.Explain.Reason)
	}
}
