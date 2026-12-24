package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/envelope"
	"github.com/danexpo/tarmac/internal/export"
	"github.com/danexpo/tarmac/internal/proxy"
	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/server"
	"github.com/danexpo/tarmac/internal/types"
)

func newTestCatalogServer(t *testing.T, apiKey string, cfg *config.CoordinatorConfig, recipes map[string]map[string]types.RecipeSpec) (*httptest.Server, *atomic.Int32, *atomic.Int32) {
	t.Helper()
	store := config.NewStore(cfg)
	st := scheduler.NewFleetState(time.Now())
	st.Models = cfg.Models
	eng := scheduler.NewEngine(st, scheduler.DefaultPolicy())
	prx := proxy.NewHandler(store, eng, envelope.NewRatioCalibrator())
	srv := server.New(store, eng, prx, nil)
	srv.KnownRecipes = func() map[string]map[string]types.RecipeSpec { return recipes }

	var okCount, notModCount atomic.Int32
	h := srv.Handler()
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, r)
		for k, vals := range rec.Header() {
			for _, v := range vals {
				w.Header().Add(k, v)
			}
		}
		if rec.Code == http.StatusNotModified {
			notModCount.Add(1)
		} else if rec.Code == http.StatusOK {
			okCount.Add(1)
		}
		w.WriteHeader(rec.Code)
		_, _ = w.Write(rec.Body.Bytes())
	}))
	t.Cleanup(ts.Close)
	return ts, &okCount, &notModCount
}

func makeSyncTestConfig(apiKey string) *config.CoordinatorConfig {
	return &config.CoordinatorConfig{
		Listen:        "127.0.0.1:8092",
		ClusterSecret: []byte("cluster-secret"),
		APIKeys: []config.APIKeySpec{
			{
				Name:            "pi",
				Key:             apiKey,
				Scope:           config.ScopeData,
				DefaultPriority: types.PriorityAgent,
				MaxPriority:     types.PriorityAgent,
				AllowedModels:   []string{"*"},
			},
		},
		Client: &types.ClientConfig{
			Pi: &types.PiClientDefaults{DefaultModel: "muse"},
		},
		Models: map[string]types.ModelSpec{
			"qwen": {
				ID:           "qwen",
				DisplayName:  "Qwen Auto",
				Listed:       true,
				Guaranteed:   types.Envelope{Context: 262144, Vision: true, Tools: true},
				QualityOrder: []string{"qwen-rec"},
				Client: &types.ClientHints{
					Order:                   10,
					ThinkingFormat:          "openai",
					CompactionReserveTokens: 65536,
					Note:                    "Auto pool",
				},
			},
			"muse": {
				ID:           "muse",
				DisplayName:  "Muse 1.5",
				Listed:       true,
				Guaranteed:   types.Envelope{Context: 262144, Vision: true, Tools: true},
				QualityOrder: []string{"muse-rec"},
				Client: &types.ClientHints{
					Order:                   20,
					ThinkingFormat:          "openai",
					DefaultThinkingLevel:    "medium",
					CompactionReserveTokens: 24000,
					Note:                    "Fast coder",
				},
			},
		},
	}
}

func TestSyncClientEndToEndAndRollback(t *testing.T) {
	const secretKey = "test-pi-secret-key-999"
	cfg := makeSyncTestConfig(secretKey)
	recipes := map[string]map[string]types.RecipeSpec{
		"node-a": {
			"muse-rec": {
				Name:         "muse-rec",
				Model:        "muse",
				Capabilities: types.RecipeCapabilities{Context: 262144, Slots: 1, Vision: true, Tools: true},
				Requires:     types.RecipeRequires{Backend: "rocm", GPUCount: 2},
				Lifecycle:    types.LifecycleSpec{Driver: "systemd-scope"},
				Priors:       types.RecipePriors{DecodeTPS: 155, PrefillTPS: 575, ColdLoadS: 12},
			},
		},
	}
	ts, okCount, notModCount := newTestCatalogServer(t, secretKey, cfg, recipes)

	home := t.TempDir()
	piLocalDir := filepath.Join(home, ".pi-local")
	piAgentDir := filepath.Join(home, ".pi", "agent")
	t3Dir := filepath.Join(home, ".t3", "userdata")
	for _, d := range []string{piLocalDir, piAgentDir, t3Dir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	// Seed drifted ~/.pi-local/models.json (with unrelated provider & existing apiKey)
	oldModels := `{
  "providers": {
    "anthropic": {"apiKey": "keep-other-key", "models": []},
    "localai": {
      "baseUrl": "` + ts.URL + `/v1",
      "apiKey": "` + secretKey + `",
      "models": [{"id": "retired-model"}]
    }
  }
}`
	if err := os.WriteFile(filepath.Join(piLocalDir, "models.json"), []byte(oldModels), 0o600); err != nil {
		t.Fatal(err)
	}
	// Seed drifted ~/.pi/agent/models.json (also has localai)
	if err := os.WriteFile(filepath.Join(piAgentDir, "models.json"), []byte(oldModels), 0o600); err != nil {
		t.Fatal(err)
	}
	// Seed drifted ~/.pi-local/settings.json (retired defaultModel + retired thinking key)
	oldSettings := `{
  "packages": ["npm:keep-pkg"],
  "defaultProvider": "localai",
  "defaultModel": "retired-model",
  "modelThinkingLevels": {
    "localai/retired-model": "medium"
  }
}`
	if err := os.WriteFile(filepath.Join(piLocalDir, "settings.json"), []byte(oldSettings), 0o644); err != nil {
		t.Fatal(err)
	}
	// Seed personal ~/.pi/agent/settings.json (must never receive defaultModel)
	if err := os.WriteFile(filepath.Join(piAgentDir, "settings.json"), []byte(`{"theme":"dark"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	// Seed ~/.pi-local/AGENTS.md with BOTH TARMAC-FLEET-INVENTORY and KB-MANAGED blocks
	oldAgents := "# Rules\n\nRule 1.\n\n" +
		export.AgentsInventoryBegin + "\nold\n" + export.AgentsInventoryEnd + "\n\n" +
		"<!-- BEGIN KB-MANAGED -->\nkb stays intact\n<!-- END KB-MANAGED -->\n"
	if err := os.WriteFile(filepath.Join(piLocalDir, "AGENTS.md"), []byte(oldAgents), 0o644); err != nil {
		t.Fatal(err)
	}
	// Seed ~/.t3/userdata/settings.json with localClaude
	oldT3 := `{"keepMe": true, "providerInstances": {"localClaude": {"config": {"binaryPath": "/bin/x", "customModels": ["retired-model"]}}}}`
	if err := os.WriteFile(filepath.Join(t3Dir, "settings.json"), []byte(oldT3), 0o644); err != nil {
		t.Fatal(err)
	}

	stateDir := filepath.Join(home, ".local", "state", "tarmac")

	// 1. Dry-run: must not write files and must redact secretKey from output.
	var dryOut, dryErr bytes.Buffer
	err := executeSyncClient(syncClientOptions{
		HomeDir:  home,
		StateDir: stateDir,
		DryRun:   true,
	}, &dryOut, &dryErr)
	if err != nil {
		t.Fatalf("dry-run failed: %v (stderr=%s)", err, dryErr.String())
	}
	if strings.Contains(dryOut.String(), secretKey) {
		t.Fatalf("dry-run leaked apiKey in stdout:\n%s", dryOut.String())
	}
	afterDry, _ := os.ReadFile(filepath.Join(piLocalDir, "models.json"))
	if !strings.Contains(string(afterDry), "retired-model") {
		t.Fatalf("dry-run modified models.json")
	}

	// 2. Real sync (resolves URL + API key automatically from existing models.json!)
	var out, errBuf bytes.Buffer
	err = executeSyncClient(syncClientOptions{
		HomeDir:  home,
		StateDir: stateDir,
	}, &out, &errBuf)
	if err != nil {
		t.Fatalf("sync failed: %v (stderr=%s)", err, errBuf.String())
	}

	// Verify ~/.pi-local/models.json
	rawModels, _ := os.ReadFile(filepath.Join(piLocalDir, "models.json"))
	var mDoc map[string]any
	if err := json.Unmarshal(rawModels, &mDoc); err != nil {
		t.Fatalf("invalid models.json: %v", err)
	}
	provs := mDoc["providers"].(map[string]any)
	if provs["anthropic"].(map[string]any)["apiKey"] != "keep-other-key" {
		t.Fatalf("unrelated provider clobbered")
	}
	localai := provs["localai"].(map[string]any)
	if localai["apiKey"] != secretKey {
		t.Fatalf("apiKey not preserved")
	}
	if strings.Contains(string(rawModels), "retired-model") || !strings.Contains(string(rawModels), `"muse"`) {
		t.Fatalf("models.json not updated: %s", string(rawModels))
	}
	info, _ := os.Stat(filepath.Join(piLocalDir, "models.json"))
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("models.json perm = %o, want 0600", info.Mode().Perm())
	}

	// Verify ~/.pi/agent/models.json also updated
	rawAgentModels, _ := os.ReadFile(filepath.Join(piAgentDir, "models.json"))
	if !strings.Contains(string(rawAgentModels), `"muse"`) {
		t.Fatalf("~/.pi/agent/models.json not updated")
	}

	// Verify ~/.pi-local/settings.json repaired retired defaultModel and pruned retired key
	rawSettings, _ := os.ReadFile(filepath.Join(piLocalDir, "settings.json"))
	var sDoc map[string]any
	_ = json.Unmarshal(rawSettings, &sDoc)
	if sDoc["defaultModel"] != "muse" {
		t.Fatalf("expected repaired defaultModel=muse, got %v", sDoc["defaultModel"])
	}
	if mtl := sDoc["modelThinkingLevels"].(map[string]any); mtl["localai/muse"] != "medium" || mtl["localai/retired-model"] != nil {
		t.Fatalf("unexpected modelThinkingLevels: %+v", mtl)
	}

	// Verify ~/.pi/agent/settings.json did NOT get defaultModel
	rawAgentSettings, _ := os.ReadFile(filepath.Join(piAgentDir, "settings.json"))
	var asDoc map[string]any
	_ = json.Unmarshal(rawAgentSettings, &asDoc)
	if _, has := asDoc["defaultModel"]; has {
		t.Fatalf("~/.pi/agent/settings.json should not receive defaultModel: %+v", asDoc)
	}
	if asDoc["theme"] != "dark" {
		t.Fatalf("~/.pi/agent/settings.json theme lost")
	}

	// Verify ~/.pi-local/AGENTS.md updated inventory & preserved KB-MANAGED
	rawAgents, _ := os.ReadFile(filepath.Join(piLocalDir, "AGENTS.md"))
	if !strings.Contains(string(rawAgents), "muse-rec") || !strings.Contains(string(rawAgents), "kb stays intact") {
		t.Fatalf("AGENTS.md mismatch:\n%s", string(rawAgents))
	}

	// Verify T3 settings.json updated localClaude.customModels & preserved other keys
	rawT3, _ := os.ReadFile(filepath.Join(t3Dir, "settings.json"))
	var t3Doc map[string]any
	_ = json.Unmarshal(rawT3, &t3Doc)
	if t3Doc["keepMe"] != true {
		t.Fatalf("T3 unrelated key lost")
	}
	if !strings.Contains(string(rawT3), `"muse"`) || strings.Contains(string(rawT3), `"retired-model"`) {
		t.Fatalf("T3 customModels not synced: %s", string(rawT3))
	}

	// 3. Second run must hit 304 Not Modified fast-path!
	before304 := notModCount.Load()
	var out2 bytes.Buffer
	if err := executeSyncClient(syncClientOptions{HomeDir: home, StateDir: stateDir}, &out2, &errBuf); err != nil {
		t.Fatalf("second sync failed: %v", err)
	}
	if notModCount.Load() != before304+1 {
		t.Fatalf("expected 304 Not Modified on steady-state second run (ok=%d, 304=%d, out=%s)", okCount.Load(), notModCount.Load(), out2.String())
	}

	// 4. Local drift invalidates conditional ETag and repairs automatically
	if err := os.WriteFile(filepath.Join(piLocalDir, "models.json"), []byte(oldModels), 0o600); err != nil {
		t.Fatal(err)
	}
	beforeOK := okCount.Load()
	if err := executeSyncClient(syncClientOptions{HomeDir: home, StateDir: stateDir, Quiet: true}, &out2, &errBuf); err != nil {
		t.Fatalf("repair sync failed: %v", err)
	}
	if okCount.Load() != beforeOK+1 {
		t.Fatalf("expected full fetch after local drift")
	}
	repaired, _ := os.ReadFile(filepath.Join(piLocalDir, "models.json"))
	if !strings.Contains(string(repaired), `"muse"`) {
		t.Fatalf("drifted models.json was not repaired")
	}

	// 5. Rollback restores previous snapshot
	bm := newSyncBackupManager(stateDir)
	snaps, err := bm.list()
	if err != nil || len(snaps) == 0 {
		t.Fatalf("expected backups, got %d (err=%v)", len(snaps), err)
	}
	var rbOut bytes.Buffer
	if err := executeSyncClient(syncClientOptions{HomeDir: home, StateDir: stateDir, RollbackID: snaps[0].ID}, &rbOut, &errBuf); err != nil {
		t.Fatalf("rollback failed: %v", err)
	}
	rolledBack, _ := os.ReadFile(filepath.Join(piLocalDir, "models.json"))
	if !strings.Contains(string(rolledBack), "retired-model") {
		t.Fatalf("rollback did not restore original models.json")
	}
}

func TestSyncClientSkipsMissingTargetsAndRespectsAgentsTokenBudget(t *testing.T) {
	const secretKey = "test-key-2"
	cfg := makeSyncTestConfig(secretKey)
	ts, _, _ := newTestCatalogServer(t, secretKey, cfg, nil)

	home := t.TempDir()
	piLocalDir := filepath.Join(home, ".pi-local")
	t3Dir := filepath.Join(home, ".t3", "userdata")
	_ = os.MkdirAll(piLocalDir, 0o755)
	_ = os.MkdirAll(t3Dir, 0o755)

	// Only ~/.pi-local/models.json exists; NO ~/.pi/agent/models.json, NO localClaude in T3
	_ = os.WriteFile(filepath.Join(piLocalDir, "models.json"), []byte(`{"providers":{"localai":{"baseUrl":"`+ts.URL+`/v1","apiKey":"`+secretKey+`","models":[]}}}`), 0o600)
	_ = os.WriteFile(filepath.Join(t3Dir, "settings.json"), []byte(`{"providerInstances":{"localPi":{"config":{"binaryPath":"/usr/bin/pi"}}}}`), 0o644)
	// AGENTS.md that exceeds a tiny max-agents-tokens budget
	bigAgents := strings.Repeat("x", 400) + "\n" + export.AgentsInventoryBegin + "\nold\n" + export.AgentsInventoryEnd + "\n"
	_ = os.WriteFile(filepath.Join(piLocalDir, "AGENTS.md"), []byte(bigAgents), 0o644)

	var out, errBuf bytes.Buffer
	err := executeSyncClient(syncClientOptions{
		HomeDir:         home,
		StateDir:        filepath.Join(home, ".state"),
		MaxAgentsTokens: 50,
	}, &out, &errBuf)
	if err != nil {
		t.Fatalf("sync failed: %v", err)
	}

	// ~/.pi/agent/models.json must NOT have been created
	if _, err := os.Stat(filepath.Join(home, ".pi", "agent", "models.json")); !os.IsNotExist(err) {
		t.Fatalf("should not create ~/.pi/agent/models.json when absent")
	}
	// T3 settings must NOT gain localClaude
	rawT3, _ := os.ReadFile(filepath.Join(t3Dir, "settings.json"))
	if strings.Contains(string(rawT3), "localClaude") {
		t.Fatalf("should not inject localClaude when absent: %s", string(rawT3))
	}
	// AGENTS.md must have been skipped with warning because of token budget
	if !strings.Contains(errBuf.String(), "tokens (budget 50)") {
		t.Fatalf("expected token budget warning on stderr, got: %s", errBuf.String())
	}
	rawAgents, _ := os.ReadFile(filepath.Join(piLocalDir, "AGENTS.md"))
	if string(rawAgents) != bigAgents {
		t.Fatalf("AGENTS.md should remain untouched when over budget")
	}
}
