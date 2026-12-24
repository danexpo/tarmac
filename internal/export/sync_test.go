package export

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/types"
)

func TestCompactionReserveInheritance(t *testing.T) {
	cfg := &config.CoordinatorConfig{
		Models: map[string]types.ModelSpec{
			"alpha": {
				DisplayName:  "Alpha",
				Listed:       true,
				Guaranteed:   types.Envelope{Context: 262144, Vision: true, Tools: true},
				QualityOrder: []string{"rec-big", "rec-small"},
				Client: &types.ClientHints{
					DefaultThinkingLevel:    "medium",
					CompactionReserveTokens: 65536,
				},
				Aliases: map[string]types.AliasSpec{
					"alpha-same-ctx": {
						PinRecipe:       "rec-big",
						ContextOverride: 262144,
						Client:          &types.ClientHints{Surfaces: []string{SurfacePi}},
					},
					"alpha-small-ctx": {
						PinRecipe:       "rec-small",
						ContextOverride: 65536,
						Client:          &types.ClientHints{Surfaces: []string{SurfacePi}},
					},
				},
			},
		},
	}

	cat := BuildCatalog(cfg)
	byID := map[string]CatalogEntry{}
	for _, e := range cat {
		byID[e.ID] = e
	}
	if byID["alpha"].CompactionReserveTokens != 65536 {
		t.Fatalf("alpha reserve = %d, want 65536", byID["alpha"].CompactionReserveTokens)
	}
	if byID["alpha-same-ctx"].CompactionReserveTokens != 65536 {
		t.Fatalf("alpha-same-ctx should inherit reserve=65536, got %d", byID["alpha-same-ctx"].CompactionReserveTokens)
	}
	if byID["alpha-small-ctx"].CompactionReserveTokens != 0 {
		t.Fatalf("alpha-small-ctx has smaller context and should not inherit 65536, got %d", byID["alpha-small-ctx"].CompactionReserveTokens)
	}
	if byID["alpha-small-ctx"].DefaultThinkingLevel != "medium" {
		t.Fatalf("alpha-small-ctx should inherit default_thinking_level=medium, got %q", byID["alpha-small-ctx"].DefaultThinkingLevel)
	}
}

func TestMergePiSettingsRepairOnlyAndPruning(t *testing.T) {
	catalog := []CatalogEntry{
		{
			ID:                      "muse",
			Surfaces:                []string{SurfacePi},
			DefaultThinkingLevel:    "medium",
			CompactionReserveTokens: 24000,
		},
		{
			ID:                      "qwen",
			Surfaces:                []string{SurfacePi},
			CompactionReserveTokens: 65536,
		},
	}
	defaults := &types.PiClientDefaults{DefaultModel: "muse"}

	// Case 1: active user defaultModel is preserved (repair-only), retired keys pruned, unrelated keys preserved.
	existing := []byte(`{
  "enableInstallTelemetry": false,
  "packages": ["npm:keep-me"],
  "defaultProvider": "localai",
  "defaultModel": "qwen",
  "modelThinkingLevels": {
    "anthropic/claude": "high",
    "localai/retired-model": "medium",
    "localai/qwen": "low"
  },
  "compaction": {
    "modelOverrides": {
      "anthropic/claude": {"reserveTokens": 10000},
      "localai/retired-model": {"reserveTokens": 12000}
    }
  }
}`)
	out, managed, err := MergePiSettings(existing, catalog, defaults, PiSettingsOptions{
		Provider:          "localai",
		AllowDefaultModel: true,
		ForceDefaultModel: false,
	})
	if err != nil {
		t.Fatalf("MergePiSettings: %v", err)
	}
	var parsed map[string]any
	if err := json.Unmarshal(out, &parsed); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if parsed["defaultModel"] != "qwen" {
		t.Fatalf("expected active defaultModel 'qwen' to be preserved, got %v", parsed["defaultModel"])
	}
	mtl := parsed["modelThinkingLevels"].(map[string]any)
	if mtl["anthropic/claude"] != "high" {
		t.Fatalf("lost unrelated provider thinking level: %+v", mtl)
	}
	if _, ok := mtl["localai/retired-model"]; ok {
		t.Fatalf("retired model was not pruned from modelThinkingLevels: %+v", mtl)
	}
	if mtl["localai/qwen"] != "low" {
		t.Fatalf("manual override for unmanaged active model should be preserved: %+v", mtl)
	}
	if mtl["localai/muse"] != "medium" {
		t.Fatalf("expected localai/muse=medium, got %+v", mtl)
	}
	overrides := parsed["compaction"].(map[string]any)["modelOverrides"].(map[string]any)
	if _, ok := overrides["localai/retired-model"]; ok {
		t.Fatalf("retired model not pruned from compaction overrides: %+v", overrides)
	}
	if overrides["localai/muse"].(map[string]any)["reserveTokens"].(float64) != 24000 {
		t.Fatalf("expected muse reserveTokens=24000, got %+v", overrides["localai/muse"])
	}
	if overrides["localai/qwen"].(map[string]any)["reserveTokens"].(float64) != 65536 {
		t.Fatalf("expected qwen reserveTokens=65536, got %+v", overrides["localai/qwen"])
	}

	// Case 2: retired defaultModel is repaired automatically in dedicated local dir.
	retiredExisting := []byte(`{"defaultProvider":"localai","defaultModel":"retired-model"}`)
	out2, _, err := MergePiSettings(retiredExisting, catalog, defaults, PiSettingsOptions{
		Provider:          "localai",
		AllowDefaultModel: true,
		PreviouslyManaged: managed,
	})
	if err != nil {
		t.Fatalf("MergePiSettings retired: %v", err)
	}
	var parsed2 map[string]any
	_ = json.Unmarshal(out2, &parsed2)
	if parsed2["defaultModel"] != "muse" {
		t.Fatalf("expected retired defaultModel repaired to muse, got %v", parsed2["defaultModel"])
	}

	// Case 3: personal ~/.pi/agent/settings.json (AllowDefaultModel=false) never gets defaultModel set.
	personal := []byte(`{"theme":"system"}`)
	out3, _, err := MergePiSettings(personal, catalog, defaults, PiSettingsOptions{
		Provider:          "localai",
		AllowDefaultModel: false,
	})
	if err != nil {
		t.Fatalf("MergePiSettings personal: %v", err)
	}
	var parsed3 map[string]any
	_ = json.Unmarshal(out3, &parsed3)
	if _, has := parsed3["defaultModel"]; has {
		t.Fatalf("personal settings should not receive defaultModel: %+v", parsed3)
	}
	if parsed3["theme"] != "system" {
		t.Fatalf("personal theme lost: %+v", parsed3)
	}

	// Case 4: removing a fleet default cleans previously-managed key on next sync.
	catalogNoMuseThinking := []CatalogEntry{
		{ID: "muse", Surfaces: []string{SurfacePi}},
		{ID: "qwen", Surfaces: []string{SurfacePi}, CompactionReserveTokens: 65536},
	}
	out4, _, err := MergePiSettings(out, catalogNoMuseThinking, defaults, PiSettingsOptions{
		Provider:          "localai",
		AllowDefaultModel: true,
		PreviouslyManaged: managed,
	})
	if err != nil {
		t.Fatalf("MergePiSettings remove managed: %v", err)
	}
	var parsed4 map[string]any
	_ = json.Unmarshal(out4, &parsed4)
	mtl4 := parsed4["modelThinkingLevels"].(map[string]any)
	if _, ok := mtl4["localai/muse"]; ok {
		t.Fatalf("previously managed thinking key should have been removed: %+v", mtl4)
	}
	if mtl4["localai/qwen"] != "low" {
		t.Fatalf("unmanaged manual override should still survive: %+v", mtl4)
	}
}

func TestMergeAgentsMarkdownPreservesKBManaged(t *testing.T) {
	orig := "# Rules\n\nKeep local.\n\n" +
		AgentsInventoryBegin + "\nold table\n" + AgentsInventoryEnd + "\n\n" +
		"<!-- BEGIN KB-MANAGED -->\nkb block\n<!-- END KB-MANAGED -->\n"

	merged, changed, skipped := MergeAgentsMarkdown(orig, "| Model |\n|---|\n| `muse` |", false)
	if skipped || !changed {
		t.Fatalf("expected changed=true skipped=false, got changed=%v skipped=%v", changed, skipped)
	}
	if !strings.Contains(merged, "Keep local.") || !strings.Contains(merged, "<!-- BEGIN KB-MANAGED -->\nkb block\n<!-- END KB-MANAGED -->") {
		t.Fatalf("surrounding blocks corrupted:\n%s", merged)
	}
	if strings.Contains(merged, "old table") || !strings.Contains(merged, "`muse`") {
		t.Fatalf("inventory block not replaced:\n%s", merged)
	}

	// Without markers and createIfNoMarkers=false -> skip
	noMarkers := "# Custom AGENTS\n"
	out, ch, sk := MergeAgentsMarkdown(noMarkers, "| Model |", false)
	if !sk || ch || out != noMarkers {
		t.Fatalf("expected skip when no markers, got ch=%v sk=%v", ch, sk)
	}

	if got := EstimateTokens(strings.Repeat("a", 36)); got != 10 {
		t.Fatalf("EstimateTokens(36 chars) = %d, want 10", got)
	}
}
