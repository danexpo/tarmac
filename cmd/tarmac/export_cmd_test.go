package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeTestCoordinatorAndRecipes(t *testing.T) (cfgPath, recipesDir string) {
	t.Helper()
	dir := t.TempDir()
	cfgPath = filepath.Join(dir, "coordinator.yaml")
	cfgYAML := `listen: "0.0.0.0:8092"
cluster_secret_file: "./secrets/cluster.key"
api_keys:
  - name: admin
    key_file: "./secrets/admin.key"
    scope: admin
    default_priority: interactive
    max_priority: interactive
    allowed_models: ["*"]
models:
  qwen4:
    display_name: "Qwen4 35B-A3B"
    listed: true
    guaranteed: { context: 131072, vision: true, tools: true }
    quality_order: ["qwen4-gpu"]
    client:
      order: 10
      thinking_format: openai
      thinking_level_map:
        off: "none"
        low: "low"
        high: "high"
    aliases:
      qwen4-fast:
        display_name: "Qwen4 Fast"
        pin_recipe: "qwen4-gpu"
        context_override: 65536
        client:
          order: 20
          surfaces: ["pi", "t3", "claude"]
`
	if err := os.WriteFile(cfgPath, []byte(cfgYAML), 0o644); err != nil {
		t.Fatal(err)
	}

	recipesDir = filepath.Join(dir, "recipes")
	nodeDir := filepath.Join(recipesDir, "node1")
	if err := os.MkdirAll(nodeDir, 0o755); err != nil {
		t.Fatal(err)
	}
	recYAML := `recipe: qwen4-gpu
model: qwen4
capabilities:
  context: 131072
  vision: true
  tools: true
  slots: 2
requires:
  gpu_count: 1
  backend: rocm
priors:
  cold_load_s: 5
  prefill_tps: 2000
  decode_tps: 150
lifecycle:
  driver: process
  command: ["echo", "hi"]
telemetry:
  adapter: llamacpp
protocol:
  adapter: llm-api
`
	if err := os.WriteFile(filepath.Join(nodeDir, "qwen4-gpu.yaml"), []byte(recYAML), 0o644); err != nil {
		t.Fatal(err)
	}
	return cfgPath, recipesDir
}

func TestRunValidateAllowMissingSecrets(t *testing.T) {
	cfgPath, recipesDir := writeTestCoordinatorAndRecipes(t)
	if err := runValidate([]string{"--config", cfgPath, "--recipes", recipesDir}); err == nil {
		t.Fatal("expected validate without --allow-missing-secrets to fail when secret files are absent")
	}
	if err := runValidate([]string{"--allow-missing-secrets", "--config", cfgPath, "--recipes", recipesDir}); err != nil {
		t.Fatalf("expected validate with --allow-missing-secrets to succeed, got: %v", err)
	}
}

func TestRunExportAllTargets(t *testing.T) {
	cfgPath, recipesDir := writeTestCoordinatorAndRecipes(t)
	outDir := t.TempDir()

	// 1. Pi export with --key-file and --out
	keyFile := filepath.Join(outDir, "pi.key")
	if err := os.WriteFile(keyFile, []byte("test-pi-key-123\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	piOut := filepath.Join(outDir, "models.json")
	var buf bytes.Buffer
	if err := runExportTo([]string{"pi", "--config", cfgPath, "--url", "http://192.0.2.5:8092", "--key-file", keyFile, "--out", piOut}, &buf); err != nil {
		t.Fatalf("export pi failed: %v", err)
	}
	piData, err := os.ReadFile(piOut)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(piData), `"apiKey": "test-pi-key-123"`) || !strings.Contains(string(piData), `"id": "qwen4-fast"`) {
		t.Fatalf("unexpected pi output:\n%s", piData)
	}

	// 2. T3 export merging into existing settings.json
	t3File := filepath.Join(outDir, "settings.json")
	if err := os.WriteFile(t3File, []byte(`{"keepMe": true, "providerInstances": {"localClaude": {"config": {"binaryPath": "/bin/lc", "customModels": ["stale"]}}}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := runExportTo([]string{"t3", "--config", cfgPath, "--merge-settings", t3File, "--out", t3File}, &buf); err != nil {
		t.Fatalf("export t3 failed: %v", err)
	}
	t3Raw, err := os.ReadFile(t3File)
	if err != nil {
		t.Fatal(err)
	}
	var t3Map map[string]any
	if err := json.Unmarshal(t3Raw, &t3Map); err != nil {
		t.Fatal(err)
	}
	if t3Map["keepMe"] != true {
		t.Errorf("keepMe dropped from merged settings.json")
	}
	cm := t3Map["providerInstances"].(map[string]any)["localClaude"].(map[string]any)["config"].(map[string]any)["customModels"].([]any)
	if len(cm) != 2 || cm[0] != "qwen4" || cm[1] != "qwen4-fast" {
		t.Errorf("unexpected customModels: %v", cm)
	}

	// 3. Claude manifest
	buf.Reset()
	if err := runExportTo([]string{"claude", "--config", cfgPath}, &buf); err != nil {
		t.Fatalf("export claude failed: %v", err)
	}
	if !strings.Contains(buf.String(), `"allowed_models"`) || !strings.Contains(buf.String(), `"qwen4-fast"`) {
		t.Fatalf("unexpected claude manifest:\n%s", buf.String())
	}

	// 4. Inventory JSON & Markdown
	buf.Reset()
	if err := runExportTo([]string{"inventory", "--config", cfgPath, "--recipes", recipesDir, "--format", "json"}, &buf); err != nil {
		t.Fatalf("export inventory json failed: %v", err)
	}
	if !strings.Contains(buf.String(), `"telemetry_by_id"`) || !strings.Contains(buf.String(), `"llamacpp"`) {
		t.Fatalf("unexpected inventory json:\n%s", buf.String())
	}

	buf.Reset()
	if err := runExportTo([]string{"inventory", "--config", cfgPath, "--recipes", recipesDir, "--format", "markdown"}, &buf); err != nil {
		t.Fatalf("export inventory markdown failed: %v", err)
	}
	if !strings.Contains(buf.String(), "| Node | Recipe |") || !strings.Contains(buf.String(), "`node1`") {
		t.Fatalf("unexpected inventory markdown:\n%s", buf.String())
	}
}
