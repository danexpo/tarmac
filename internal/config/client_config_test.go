package config

import (
	"strings"
	"testing"
)

func TestClientConfigAndHintsValidation(t *testing.T) {
	base := `
listen: "127.0.0.1:8092"
cluster_secret_file: "./cluster.key"
api_keys:
  - name: pi
    key_file: "./pi.key"
    scope: data
    default_priority: agent
    max_priority: agent
    allowed_models: ["*"]
client:
  pi:
    default_model: "model-a"
models:
  model-a:
    display_name: "Model A"
    listed: true
    guaranteed: { context: 262144, vision: true, tools: true }
    quality_order: ["rec-a"]
    client:
      default_thinking_level: "medium"
      compaction_reserve_tokens: 24000
`
	cfg, err := ParseCoordinatorConfigWithOptions([]byte(base), "", LoadOptions{AllowMissingSecrets: true})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if cfg.Client == nil || cfg.Client.Pi == nil || cfg.Client.Pi.DefaultModel != "model-a" {
		t.Fatalf("unexpected client config: %+v", cfg.Client)
	}
	if got := cfg.Models["model-a"].Client.DefaultThinkingLevel; got != "medium" {
		t.Fatalf("default_thinking_level = %q, want medium", got)
	}
	if got := cfg.Models["model-a"].Client.CompactionReserveTokens; got != 24000 {
		t.Fatalf("compaction_reserve_tokens = %d, want 24000", got)
	}

	// Invalid default_thinking_level
	badLevel := strings.Replace(base, `default_thinking_level: "medium"`, `default_thinking_level: "turbo"`, 1)
	if _, err := ParseCoordinatorConfigWithOptions([]byte(badLevel), "", LoadOptions{AllowMissingSecrets: true}); err == nil || !strings.Contains(err.Error(), "default_thinking_level") {
		t.Fatalf("expected default_thinking_level error, got %v", err)
	}

	// Negative compaction_reserve_tokens
	badComp := strings.Replace(base, `compaction_reserve_tokens: 24000`, `compaction_reserve_tokens: -1`, 1)
	if _, err := ParseCoordinatorConfigWithOptions([]byte(badComp), "", LoadOptions{AllowMissingSecrets: true}); err == nil || !strings.Contains(err.Error(), "compaction_reserve_tokens") {
		t.Fatalf("expected compaction_reserve_tokens error, got %v", err)
	}

	// Unknown client.pi.default_model
	badDef := strings.Replace(base, `default_model: "model-a"`, `default_model: "no-such-model"`, 1)
	if _, err := ParseCoordinatorConfigWithOptions([]byte(badDef), "", LoadOptions{AllowMissingSecrets: true}); err == nil || !strings.Contains(err.Error(), "client.pi.default_model") {
		t.Fatalf("expected default_model error, got %v", err)
	}
}
