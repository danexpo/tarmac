package export

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/types"
)

func strPtr(s string) *string { return &s }
func boolPtr(b bool) *bool    { return &b }
func intPtr(n int) *int       { return &n }

func sampleConfig(t *testing.T) *config.CoordinatorConfig {
	t.Helper()
	raw := `
listen: "0.0.0.0:8092"
cluster_secret_file: "./missing-cluster.key"
api_keys:
  - name: admin
    key_file: "./missing-admin.key"
    scope: admin
    default_priority: interactive
    max_priority: interactive
    allowed_models: ["*"]
models:
  qwen4:
    display_name: "Qwen4 35B-A3B"
    listed: true
    guaranteed: { context: 131072, vision: true, tools: true }
    quality_order: ["qwen4-v100-fnfl", "qwen4-pc-fnfl", "qwen4-arc-iq3"]
    client:
      order: 10
      auto_compact_window: 125000
      thinking_format: openai
      thinking_level_map:
        off: "none"
        minimal: "low"
        low: "low"
        medium: "high"
        high: "high"
        xhigh: "xhigh"
      note: "Default auto-routed pool"
    aliases:
      qwen4-v100:
        display_name: "Qwen4 35B-A3B Q8 (V100)"
        pin_recipe: "qwen4-v100-fnfl"
        context_override: 262144
        client:
          order: 80
          auto_compact_window: 240000
          surfaces: ["pi", "t3", "claude"]
      qwen4-pc-fnfl:
        display_name: "Qwen4 35B-A3B (PC HIP)"
        pin_recipe: "qwen4-pc-fnfl"
        context_override: 49152
        client:
          order: 90
          surfaces: ["pi", "t3", "claude"]
      qwen4-arc:
        display_name: "Qwen4 35B-A3B (Arc)"
        pin_recipe: "qwen4-arc-iq3"
        context_override: 65536
        client:
          order: 100
          surfaces: ["pi", "t3", "claude"]
  deepseek-v4:
    display_name: "DeepSeek V4"
    listed: true
    guaranteed: { context: 524288, vision: true, tools: true }
    quality_order: ["deepseek-pc"]
    client:
      order: 20
      auto_compact_window: 495000
      haiku_model: "flash-next"
    aliases:
      deepseek: {}
      xs-agents:
        priority_override: batch
        client:
          surfaces: []
  flash-next:
    display_name: "Flash Next"
    listed: true
    guaranteed: { context: 262144, vision: false, tools: true }
    quality_order: ["flash-v100"]
    client:
      order: 30
      thinking_format: openai
      thinking_level_map:
        off: "none"
        minimal: null
        low: "low"
        medium: "medium"
        high: null
        xhigh: "xhigh"
`
	cfg, err := config.ParseCoordinatorConfigWithOptions([]byte(raw), t.TempDir(), config.LoadOptions{
		AllowMissingSecrets: true,
	})
	if err != nil {
		t.Fatalf("ParseCoordinatorConfigWithOptions failed: %v", err)
	}
	return cfg
}

func TestBuildCatalogOrderingAndInheritance(t *testing.T) {
	cfg := sampleConfig(t)
	cat := BuildCatalog(cfg)
	if len(cat) != 8 {
		t.Fatalf("expected 8 catalog entries, got %d", len(cat))
	}
	// Ordered entries come first: qwen4(10), deepseek-v4(20), flash-next(30), qwen4-v100(80), qwen4-pc-fnfl(90), qwen4-arc(100)
	wantPrefix := []string{"qwen4", "deepseek-v4", "flash-next", "qwen4-v100", "qwen4-pc-fnfl", "qwen4-arc"}
	for i, w := range wantPrefix {
		if cat[i].ID != w {
			t.Errorf("cat[%d].ID = %q, want %q", i, cat[i].ID, w)
		}
	}

	byID := make(map[string]CatalogEntry)
	for _, e := range cat {
		byID[e.ID] = e
	}

	// qwen4-pc-fnfl overrode context to 49152 -> must re-derive maxOut=16384 and autoCompact=0 (not inherit 125000!)
	pc := byID["qwen4-pc-fnfl"]
	if pc.ContextWindow != 49152 || pc.MaxOutputTokens != 16384 || pc.AutoCompactWindow != 0 {
		t.Errorf("qwen4-pc-fnfl window mismatch: ctx=%d maxOut=%d compact=%d", pc.ContextWindow, pc.MaxOutputTokens, pc.AutoCompactWindow)
	}
	if pc.ThinkingFormat != "openai" || len(pc.ThinkingLevelMap) != 6 {
		t.Errorf("qwen4-pc-fnfl should inherit parent thinking format & level map, got %q len=%d", pc.ThinkingFormat, len(pc.ThinkingLevelMap))
	}

	// deepseek alias inherits haiku_model and chat-template kwargs
	ds := byID["deepseek"]
	if ds.HaikuModel != "flash-next" {
		t.Errorf("deepseek alias haiku_model = %q, want flash-next", ds.HaikuModel)
	}
	if ds.ThinkingFormat != "chat-template" || ds.ChatTemplateKwargs["enable_thinking"] != true {
		t.Errorf("deepseek alias chat_template_kwargs mismatch: %+v", ds.ChatTemplateKwargs)
	}
	if ds.HasSurface(SurfacePi) || ds.HasSurface(SurfaceT3) || !ds.HasSurface(SurfaceClaude) {
		t.Errorf("default alias surfaces should be [claude], got %v", ds.Surfaces)
	}

	// xs-agents explicitly set surfaces: []
	xs := byID["xs-agents"]
	if len(xs.Surfaces) != 0 {
		t.Errorf("xs-agents surfaces = %v, want empty", xs.Surfaces)
	}
}

func TestBuildPiModelsJSONPreservesOtherProvidersAndNulls(t *testing.T) {
	cfg := sampleConfig(t)
	existing := `{
  "providers": {
    "other": {"baseUrl": "https://example.invalid/v1", "apiKey": "keep-other"},
    "localai": {"baseUrl": "http://old:8090/v1", "apiKey": "existing-pi-secret", "models": []}
  }
}`
	out, err := BuildPiModelsJSON(cfg, PiOptions{
		BaseURL:  "http://192.0.2.10:8092",
		Existing: []byte(existing),
	})
	if err != nil {
		t.Fatalf("BuildPiModelsJSON failed: %v", err)
	}

	var parsed map[string]any
	if err := json.Unmarshal(out, &parsed); err != nil {
		t.Fatalf("invalid json: %v", err)
	}
	provs := parsed["providers"].(map[string]any)
	if _, ok := provs["other"]; !ok {
		t.Fatalf("existing unrelated provider 'other' was dropped")
	}
	loc := provs["localai"].(map[string]any)
	if loc["apiKey"] != "existing-pi-secret" {
		t.Errorf("apiKey = %v, want preserved existing-pi-secret", loc["apiKey"])
	}
	if loc["baseUrl"] != "http://192.0.2.10:8092/v1" {
		t.Errorf("baseUrl = %v, want http://192.0.2.10:8092/v1", loc["baseUrl"])
	}
	models := loc["models"].([]any)
	if len(models) != 6 {
		t.Fatalf("expected 6 Pi models, got %d", len(models))
	}

	// Verify flash-next preserves explicit null values in thinkingLevelMap and text-only input
	fn := models[2].(map[string]any)
	if fn["id"] != "flash-next" {
		t.Fatalf("models[2].id = %v, want flash-next", fn["id"])
	}
	inputs := fn["input"].([]any)
	if len(inputs) != 1 || inputs[0] != "text" {
		t.Errorf("flash-next inputs = %v, want [text]", inputs)
	}
	tlm := fn["thinkingLevelMap"].(map[string]any)
	if val, exists := tlm["minimal"]; !exists || val != nil {
		t.Errorf("flash-next thinkingLevelMap.minimal = %v (exists=%v), want explicit null", val, exists)
	}
}

func TestMergeT3SettingsPreservesUnrelatedKeys(t *testing.T) {
	cfg := sampleConfig(t)
	models := BuildT3CustomModels(cfg)
	existing := `{
  "defaultTheme": "midnight",
  "providerInstances": {
    "localClaude": {
      "driver": "claudeAgent",
      "displayName": "Local Claude",
      "enabled": true,
      "config": {
        "binaryPath": "/usr/local/bin/local-claude",
        "customModels": ["old-model"]
      }
    },
    "otherProvider": {"enabled": false}
  }
}`
	merged, err := MergeT3Settings([]byte(existing), "localClaude", models)
	if err != nil {
		t.Fatalf("MergeT3Settings failed: %v", err)
	}
	var root map[string]any
	if err := json.Unmarshal(merged, &root); err != nil {
		t.Fatalf("invalid json: %v", err)
	}
	if root["defaultTheme"] != "midnight" {
		t.Errorf("defaultTheme lost: %v", root["defaultTheme"])
	}
	provs := root["providerInstances"].(map[string]any)
	if _, ok := provs["otherProvider"]; !ok {
		t.Errorf("otherProvider lost")
	}
	lcCfg := provs["localClaude"].(map[string]any)["config"].(map[string]any)
	if lcCfg["binaryPath"] != "/usr/local/bin/local-claude" {
		t.Errorf("binaryPath lost: %v", lcCfg["binaryPath"])
	}
	got := lcCfg["customModels"].([]any)
	if len(got) != 6 || got[5] != "qwen4-arc" {
		t.Errorf("customModels = %v, want 6 entries ending with qwen4-arc", got)
	}
}

func TestClaudeManifestAndEnvFormatting(t *testing.T) {
	cfg := sampleConfig(t)
	manifest := BuildClaudeManifest(cfg)
	// xs-agents excluded (surfaces: []); deepseek included; total 7
	if len(manifest.AllowedModels) != 7 {
		t.Fatalf("expected 7 claude allowed models, got %d: %v", len(manifest.AllowedModels), manifest.AllowedModels)
	}
	dsEnv := FormatClaudeEnv(manifest.Models["deepseek-v4"])
	for _, want := range []string{
		`export ANTHROPIC_MODEL="deepseek-v4"`,
		`export ANTHROPIC_DEFAULT_HAIKU_MODEL="flash-next"`,
		`export TARMAC_HAIKU_MODEL="flash-next"`,
		`export CLAUDE_CODE_MAX_CONTEXT_TOKENS=524288`,
		`export CLAUDE_CODE_MAX_OUTPUT_TOKENS=32768`,
		`export CLAUDE_CODE_AUTO_COMPACT_WINDOW=495000`,
	} {
		if !strings.Contains(dsEnv, want) {
			t.Errorf("FormatClaudeEnv missing %q in:\n%s", want, dsEnv)
		}
	}

	pcEnv := FormatClaudeEnv(manifest.Models["qwen4-pc-fnfl"])
	if !strings.Contains(pcEnv, "unset CLAUDE_CODE_AUTO_COMPACT_WINDOW") {
		t.Errorf("qwen4-pc-fnfl should unset auto compact window:\n%s", pcEnv)
	}
	if !strings.Contains(pcEnv, "unset TARMAC_HAIKU_MODEL") {
		t.Errorf("qwen4-pc-fnfl should unset TARMAC_HAIKU_MODEL:\n%s", pcEnv)
	}
}

func TestBuildInventoryAndMarkdown(t *testing.T) {
	cfg := sampleConfig(t)
	byNode := map[string]map[string]types.RecipeSpec{
		"node-a": {
			"qwen4-pc-fnfl": {
				Name:  "qwen4-pc-fnfl",
				Model: "qwen4",
				Capabilities: types.RecipeCapabilities{
					Context:        49152,
					MaxPoolContext: 49152,
					Vision:         true,
					Tools:          true,
					Slots:          2,
				},
				Requires: types.RecipeRequires{
					Devices: []string{"0000:01:00.0", "0000:02:00.0"},
					Backend: "rocm",
				},
				Priors:    types.RecipePriors{ColdLoadS: 8, PrefillTPS: 2900, DecodeTPS: 220},
				Lifecycle: types.LifecycleSpec{Driver: "systemd-scope", TTLS: intPtr(300)},
				Telemetry: types.TelemetrySpec{Adapter: "llamacpp"},
				Protocol:  types.ProtocolSpec{Adapter: "llm-api"},
			},
			"comfyui-a": {
				Name:      "comfyui-a",
				Service:   "comfyui",
				Lifecycle: types.LifecycleSpec{Driver: "systemd-scope"},
				Telemetry: types.TelemetrySpec{Adapter: "comfyui-queue"},
				Protocol:  types.ProtocolSpec{Adapter: "http-passthrough"},
			},
		},
	}

	inv := BuildInventory(cfg, byNode)
	if inv.TelemetryByID["qwen4-pc-fnfl"] != "llamacpp" {
		t.Errorf("telemetry_by_id[qwen4-pc-fnfl] = %q, want llamacpp", inv.TelemetryByID["qwen4-pc-fnfl"])
	}
	if inv.SlotsByID["qwen4-pc-fnfl"] != 2 {
		t.Errorf("slots_by_id[qwen4-pc-fnfl] = %d, want 2", inv.SlotsByID["qwen4-pc-fnfl"])
	}
	if inv.FriendlyNames["qwen4-pc-fnfl"] != "Qwen4 35B-A3B (PC HIP)" {
		t.Errorf("friendly_names[qwen4-pc-fnfl] = %q", inv.FriendlyNames["qwen4-pc-fnfl"])
	}
	if inv.TelemetryByID["comfyui"] != "comfyui-queue" {
		t.Errorf("telemetry_by_id[comfyui] = %q, want comfyui-queue", inv.TelemetryByID["comfyui"])
	}

	md := FormatInventoryMarkdown(inv)
	for _, want := range []string{"| Model / Alias |", "`qwen4-pc-fnfl`", "2× rocm", "ttl 300s", "service:comfyui"} {
		if !strings.Contains(md, want) {
			t.Errorf("FormatInventoryMarkdown missing %q in:\n%s", want, md)
		}
	}
}
