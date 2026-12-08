package config

import (
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/danexpo/tarmac/internal/types"
)

// designConfig is the coordinator.yaml example from DESIGN.md §4.2.
const designConfig = `
listen: "0.0.0.0:8090"
stats_listen: "127.0.0.1:8099"
cluster_secret_file: "./secrets/cluster.key"
state_dir: "./state"

api_keys:
  - name: open-webui
    key_file: "./secrets/webui.key"
    scope: data
    default_priority: interactive
    max_priority: interactive
    allowed_models: ["*"]
    allowed_services: ["comfyui", "clipbox"]
  - name: claude-code
    key_file: "./secrets/claude.key"
    scope: data
    default_priority: agent
    max_priority: agent
    allow_pin: true
    allowed_models: ["*"]
    allowed_services: []
  - name: swarm-workers
    key_file: "./secrets/swarm.key"
    scope: data
    default_priority: batch
    max_priority: batch
    allowed_models: ["qwen4", "inkling-2-mini", "deepseek-v4.1-flash-1017"]
    allowed_services: []
  - name: admin
    key_file: "./secrets/admin.key"
    scope: admin
    default_priority: interactive
    max_priority: interactive
    allow_pin: true
    allowed_models: ["*"]
    allowed_services: ["*"]

scheduler:
  global_idle_ttl_s: 1800
  speculative_warmup: true
  warmup_cooldown_s: 180
  warmup_unused_ttl_s: 300
  sticky_hysteresis_pct: 20
  sticky_hysteresis_s: 5.0
  send_loading_state: true

models:
  qwen4:
    display_name: "Qwen4 35B-A3B"
    listed: true
    guaranteed:
      context: 131072
      vision: true
      tools: true
    quality_order: ["qwen4-v100-fnfl", "qwen4-pc-fnfl", "qwen4-pc-q4"]
    aliases:
      qwen4-v100:    { pin_recipe: "qwen4-v100-fnfl", context_override: 262144 }
      qwen4-pc-fnfl: { pin_recipe: "qwen4-pc-fnfl",   context_override: 32768 }
      qwen4-35b-a3b: { pin_recipe: "qwen4-pc-q4" }

  deepseek-v4.1-flash-1017:
    display_name: "DeepSeek V4.1 Flash 1017"
    listed: true
    guaranteed:
      context: 524288
      vision: true
      tools: true
    quality_order: ["deepseek-pc-xs"]
    aliases:
      deepseek:  {}
      xs-agents:
        priority_override: batch
        extra_recipes: ["deepseek-v100-xs"]
      xs-box:
        pin_recipe: "deepseek-v100-xs"

  qwen3.8-flash-next:
    display_name: "Qwen3.8 Flash Next"
    listed: true
    guaranteed: { context: 262144, vision: true, tools: true }
    quality_order: ["flash-next-v100"]
    aliases:
      flash-next: {}
`

var secrets = map[string]string{
	"cluster.key": "cluster-secret-0123456789",
	"webui.key":   "sk-webui-aaaa\n",
	"claude.key":  "  sk-claude-bbbb  \n",
	"swarm.key":   "sk-swarm-cccc",
	"admin.key":   "sk-admin-dddd",
}

func writeSecrets(t *testing.T, dir string, files map[string]string) {
	t.Helper()
	sd := filepath.Join(dir, "secrets")
	if err := os.MkdirAll(sd, 0o700); err != nil {
		t.Fatal(err)
	}
	for name, v := range files {
		if err := os.WriteFile(filepath.Join(sd, name), []byte(v), 0o600); err != nil {
			t.Fatal(err)
		}
	}
}

func setup(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	writeSecrets(t, dir, secrets)
	return dir
}

func mustParse(t *testing.T, yml string) *CoordinatorConfig {
	t.Helper()
	cfg, err := ParseCoordinatorConfig([]byte(yml), setup(t))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	return cfg
}

func TestParseDesignExample(t *testing.T) {
	dir := setup(t)
	cfg, err := ParseCoordinatorConfig([]byte(designConfig), dir)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if got := string(cfg.ClusterSecret); got != "cluster-secret-0123456789" {
		t.Errorf("cluster secret = %q", got)
	}
	if cfg.StateDir != filepath.Join(dir, "state") {
		t.Errorf("state_dir = %q", cfg.StateDir)
	}
	if len(cfg.APIKeys) != 4 {
		t.Fatalf("keys = %d", len(cfg.APIKeys))
	}
	if cfg.APIKeys[1].Key != "sk-claude-bbbb" {
		t.Errorf("key not trimmed: %q", cfg.APIKeys[1].Key)
	}
	if cfg.APIKeys[1].DefaultPriority != types.PriorityAgent || !cfg.APIKeys[1].AllowPin {
		t.Errorf("claude-code key = %+v", cfg.APIKeys[1])
	}
	q := cfg.Models["qwen4"]
	if q.ID != "qwen4" || q.Guaranteed.Context != 131072 || len(q.QualityOrder) != 3 {
		t.Errorf("qwen4 = %+v", q)
	}
	if cfg.Models["deepseek-v4.1-flash-1017"].Aliases["xs-agents"].PriorityOverride != types.PriorityBatch {
		t.Error("xs-agents priority_override not parsed")
	}
	if cfg.Scheduler != DefaultSchedulerConfig() {
		t.Errorf("scheduler = %+v", cfg.Scheduler)
	}
}

func TestLoadCoordinatorConfigResolvesRelativeToFile(t *testing.T) {
	dir := setup(t)
	path := filepath.Join(dir, "coordinator.yaml")
	if err := os.WriteFile(path, []byte(designConfig), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg, err := LoadCoordinatorConfig(path)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if cfg.APIKeys[0].Key != "sk-webui-aaaa" {
		t.Errorf("webui key = %q", cfg.APIKeys[0].Key)
	}
	if _, err := LoadCoordinatorConfig(filepath.Join(dir, "missing.yaml")); err == nil {
		t.Error("expected error for missing file")
	}
}

func TestSchedulerDefaultsWhenOmitted(t *testing.T) {
	yml := strings.Replace(designConfig, `scheduler:
  global_idle_ttl_s: 1800`, `scheduler:
  global_idle_ttl_s: 600`, 1)
	yml = strings.Replace(yml, "  speculative_warmup: true\n", "", 1)
	cfg := mustParse(t, yml)
	if cfg.Scheduler.GlobalIdleTTLS != 600 {
		t.Errorf("ttl = %d", cfg.Scheduler.GlobalIdleTTLS)
	}
	if !cfg.Scheduler.SpeculativeWarmup {
		t.Error("omitted speculative_warmup should keep default true")
	}
}

func TestParseCoordinatorConfigErrors(t *testing.T) {
	cases := []struct {
		name    string
		mutate  func(string) string
		secrets map[string]string
		wantErr string
	}{
		{"duplicate key name", func(s string) string {
			return strings.Replace(s, "name: swarm-workers", "name: claude-code", 1)
		}, nil, `duplicate key name "claude-code"`},
		{"missing key file", func(s string) string {
			return strings.Replace(s, "./secrets/swarm.key", "./secrets/nope.key", 1)
		}, nil, "does not exist"},
		{"empty key file", nil, map[string]string{"swarm.key": " \n\t"}, "is empty"},
		{"identical key values", nil, map[string]string{"swarm.key": "sk-admin-dddd"}, "identical"},
		{"missing key_file", func(s string) string {
			return strings.Replace(s, `    key_file: "./secrets/swarm.key"`+"\n", "", 1)
		}, nil, "key_file is required"},
		{"bad scope", func(s string) string {
			return strings.Replace(s, "scope: admin", "scope: control", 1)
		}, nil, `scope "control" is invalid`},
		{"default above max", func(s string) string {
			return strings.Replace(s, "default_priority: batch", "default_priority: interactive", 1)
		}, nil, "exceeds max_priority"},
		{"unknown priority", func(s string) string {
			return strings.Replace(s, "max_priority: batch", "max_priority: urgent", 1)
		}, nil, "unknown priority"},
		{"missing max priority", func(s string) string {
			return strings.Replace(s, "    max_priority: batch\n", "", 1)
		}, nil, "max_priority is required"},
		{"alias collides with model", func(s string) string {
			return strings.Replace(s, "flash-next: {}", "qwen4: {}", 1)
		}, nil, `collides with model ID "qwen4"`},
		{"alias collides with alias", func(s string) string {
			return strings.Replace(s, "flash-next: {}", "deepseek: {}", 1)
		}, nil, `already an alias of model "deepseek-v4.1-flash-1017"`},
		{"duplicate model id", func(s string) string {
			return s + `
  qwen4:
    guaranteed: { context: 1 }
    quality_order: ["x"]
`
		}, nil, "already defined"},
		{"zero guaranteed context", func(s string) string {
			return strings.Replace(s, "context: 131072", "context: 0", 1)
		}, nil, "guaranteed.context must be > 0"},
		{"empty quality order", func(s string) string {
			return strings.Replace(s, `quality_order: ["flash-next-v100"]`, `quality_order: []`, 1)
		}, nil, "quality_order must list"},
		{"unknown field", func(s string) string {
			return strings.Replace(s, "listen: \"0.0.0.0:8090\"", "listen: \"0.0.0.0:8090\"\nlisten_addr: x", 1)
		}, nil, "listen_addr"},
		{"missing cluster secret", func(s string) string {
			return strings.Replace(s, `cluster_secret_file: "./secrets/cluster.key"`, "", 1)
		}, nil, "cluster_secret_file is required"},
		{"bad hysteresis", func(s string) string {
			return strings.Replace(s, "sticky_hysteresis_pct: 20", "sticky_hysteresis_pct: 120", 1)
		}, nil, "sticky_hysteresis_pct"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := setup(t)
			if tc.secrets != nil {
				writeSecrets(t, dir, tc.secrets)
			}
			yml := designConfig
			if tc.mutate != nil {
				yml = tc.mutate(yml)
				if yml == designConfig {
					t.Fatal("mutation did not change the config")
				}
			}
			_, err := ParseCoordinatorConfig([]byte(yml), dir)
			if err == nil {
				t.Fatalf("expected error containing %q", tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error %q does not contain %q", err, tc.wantErr)
			}
		})
	}
}

func TestAuthenticate(t *testing.T) {
	cfg := mustParse(t, designConfig)
	for _, tc := range []struct {
		in   string
		want string
	}{
		{"sk-claude-bbbb", "claude-code"},
		{"Bearer sk-admin-dddd", "admin"},
		{"bearer   sk-swarm-cccc ", "swarm-workers"},
		{"sk-claude-bbb", ""},
		{"sk-claude-bbbbb", ""},
		{"", ""},
		{"Bearer ", ""},
	} {
		k, ok := cfg.Authenticate(tc.in)
		if tc.want == "" {
			if ok || k != nil {
				t.Errorf("Authenticate(%q) = %v, want no match", tc.in, k.Name)
			}
			continue
		}
		if !ok || k.Name != tc.want {
			t.Errorf("Authenticate(%q) = %v %v, want %s", tc.in, k, ok, tc.want)
		}
	}
	var nilCfg *CoordinatorConfig
	if _, ok := nilCfg.Authenticate("x"); ok {
		t.Error("nil config authenticated")
	}
}

func TestPermissionHelpers(t *testing.T) {
	cfg := mustParse(t, designConfig)
	key := func(name string) *APIKeySpec {
		for i := range cfg.APIKeys {
			if cfg.APIKeys[i].Name == name {
				return &cfg.APIKeys[i]
			}
		}
		t.Fatalf("no key %s", name)
		return nil
	}
	webui, claude, swarm, admin := key("open-webui"), key("claude-code"), key("swarm-workers"), key("admin")

	if got := CapPriority(claude, types.PriorityUnset); got != types.PriorityAgent {
		t.Errorf("claude default = %v", got)
	}
	if got := CapPriority(claude, types.PriorityInteractive); got != types.PriorityAgent {
		t.Errorf("claude capped = %v", got)
	}
	if got := CapPriority(claude, types.PriorityBatch); got != types.PriorityBatch {
		t.Errorf("claude lowered = %v", got)
	}
	if got := CapPriority(swarm, types.PriorityInteractive); got != types.PriorityBatch {
		t.Errorf("swarm capped = %v", got)
	}
	if got := CapPriority(nil, types.PriorityInteractive); got != types.PriorityBatch {
		t.Errorf("nil key = %v", got)
	}

	if !AllowModel(webui, "anything") || !AllowModel(swarm, "qwen4") || AllowModel(swarm, "qwen3.8-flash-next") || AllowModel(nil, "qwen4") {
		t.Error("AllowModel mismatch")
	}
	if !AllowService(webui, "comfyui") || AllowService(webui, "secret-svc") || !AllowService(admin, "secret-svc") || AllowService(claude, "comfyui") {
		t.Error("AllowService mismatch")
	}
	if !AllowPin(claude) || AllowPin(webui) || AllowPin(nil) {
		t.Error("AllowPin mismatch")
	}
	if !IsAdmin(admin) || IsAdmin(webui) {
		t.Error("IsAdmin mismatch")
	}

	rm, ok := ResolveModel(cfg, "xs-agents")
	if !ok {
		t.Fatal("resolve xs-agents")
	}
	if !AllowResolved(swarm, rm) {
		t.Error("swarm should reach deepseek via alias of allowed primary ID")
	}
	rm, _ = ResolveModel(cfg, "flash-next")
	if AllowResolved(swarm, rm) {
		t.Error("swarm should not reach flash-next")
	}
}

func TestResolveModel(t *testing.T) {
	cfg := mustParse(t, designConfig)

	rm, ok := ResolveModel(cfg, "qwen4")
	if !ok || rm.ModelID != "qwen4" || rm.Alias != "" || rm.PinRecipe != "" || rm.Envelope.Context != 131072 {
		t.Fatalf("qwen4 = %+v", rm)
	}
	if got := rm.CandidateRecipes(); strings.Join(got, ",") != "qwen4-v100-fnfl,qwen4-pc-fnfl,qwen4-pc-q4" {
		t.Errorf("candidates = %v", got)
	}

	rm, ok = ResolveModel(cfg, "qwen4-v100")
	if !ok || rm.ModelID != "qwen4" || rm.Alias != "qwen4-v100" || rm.PinRecipe != "qwen4-v100-fnfl" ||
		rm.ContextOverride != 262144 || rm.Envelope.Context != 262144 || !rm.Envelope.Vision {
		t.Fatalf("qwen4-v100 = %+v", rm)
	}
	if got := rm.CandidateRecipes(); len(got) != 1 || got[0] != "qwen4-v100-fnfl" {
		t.Errorf("pinned candidates = %v", got)
	}

	rm, ok = ResolveModel(cfg, "xs-agents")
	if !ok || rm.ModelID != "deepseek-v4.1-flash-1017" || rm.PriorityOverride != types.PriorityBatch {
		t.Fatalf("xs-agents = %+v", rm)
	}
	if got := rm.CandidateRecipes(); strings.Join(got, ",") != "deepseek-pc-xs,deepseek-v100-xs" {
		t.Errorf("xs-agents candidates = %v", got)
	}
	if rm.ApplyPriority(types.PriorityInteractive) != types.PriorityBatch {
		t.Error("priority override should lower")
	}
	rm2, _ := ResolveModel(cfg, "deepseek")
	if rm2.ApplyPriority(types.PriorityAgent) != types.PriorityAgent {
		t.Error("no override should keep priority")
	}

	// Returned slices are copies: mutating them must not leak into the config.
	rm.QualityOrder[0] = "mutated"
	if cfg.Models["deepseek-v4.1-flash-1017"].QualityOrder[0] != "deepseek-pc-xs" {
		t.Error("ResolveModel leaked a shared slice")
	}

	if _, ok := ResolveModel(cfg, "nope"); ok {
		t.Error("resolved unknown model")
	}
	if _, ok := ResolveModel(cfg, "QWEN4"); ok {
		t.Error("model IDs are case-sensitive")
	}
	if _, ok := ResolveModel(nil, "qwen4"); ok {
		t.Error("nil config resolved")
	}
}

func TestStoreReload(t *testing.T) {
	dir := setup(t)
	path := filepath.Join(dir, "coordinator.yaml")
	if err := os.WriteFile(path, []byte(designConfig), 0o600); err != nil {
		t.Fatal(err)
	}
	var s Store
	if s.Get() != nil {
		t.Fatal("zero Store should be empty")
	}
	first, err := s.ReloadFromFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if s.Get() != first {
		t.Fatal("Get after reload")
	}

	// A broken file must leave the current config in place.
	if err := os.WriteFile(path, []byte("listen: [broken"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := s.ReloadFromFile(path); err == nil {
		t.Fatal("expected reload error")
	}
	if s.Get() != first {
		t.Fatal("failed reload replaced config")
	}

	// Concurrent readers during swaps (run under -race).
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 200; j++ {
				if c := s.Get(); c == nil || len(c.Models) == 0 {
					t.Error("reader saw empty config")
					return
				}
			}
		}()
	}
	for j := 0; j < 50; j++ {
		if old := s.Swap(mustParse(t, designConfig)); old == nil {
			t.Fatal("swap returned nil previous")
		}
	}
	wg.Wait()

	s2 := NewStore(first)
	if s2.Get() != first {
		t.Fatal("NewStore")
	}
}

const pcFnflRecipe = `
recipe: qwen4-pc-fnfl
model: qwen4
capabilities:
  context: 32768
  max_pool_context: 32768
  vision: false
  tools: true
  slots: 2
  interactive_reserved_slots: 1
  template_fingerprint: "qwen4-fnfl"
requires:
  devices: ["0000:0f:00.0", "0000:0c:00.0"]
  min_free_vram_gb: 15
  ram_gb: 4
  files:
    - "/models/a.gguf"
priors:
  cold_load_s: 8
  prefill_tps: 1884
  decode_tps: 202
lifecycle:
  driver: systemd-scope
  command: ["/bin/llama-server", "--port", "${PORT}"]
  env:
    HSA_ENABLE_SDMA: "0"
  systemd_props: ["MemoryMax=12G"]
  startup_retries: 1
  health_url: "http://127.0.0.1:${PORT}/health"
  health_timeout_s: 60
telemetry:
  adapter: json-metrics
  url: "http://127.0.0.1:${PORT}/metrics"
protocol:
  adapter: llm-api
  upstream: "http://127.0.0.1:${PORT}"
`

func TestParseRecipeDesignExample(t *testing.T) {
	r, err := ParseRecipe([]byte(pcFnflRecipe))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if r.Name != "qwen4-pc-fnfl" || r.Model != "qwen4" || len(r.Requires.Devices) != 2 ||
		r.Capabilities.InteractiveReservedSlots != 1 || r.Priors.DecodeTPS != 202 ||
		r.Lifecycle.Env["HSA_ENABLE_SDMA"] != "0" {
		t.Errorf("recipe = %+v", r)
	}
}

func TestParseRecipeErrors(t *testing.T) {
	repl := func(old, new string) func(string) string {
		return func(s string) string { return strings.Replace(s, old, new, 1) }
	}
	cases := []struct {
		name    string
		mutate  func(string) string
		wantErr string
	}{
		{"missing name", repl("recipe: qwen4-pc-fnfl", "recipe: \"\""), "name is required"},
		{"model and service", repl("model: qwen4", "model: qwen4\nservice: comfyui"), "exactly one of model or service"},
		{"neither model nor service", repl("model: qwen4", ""), "exactly one of model or service"},
		{"devices and gpu_count", repl("  min_free_vram_gb: 15", "  gpu_count: 1\n  min_free_vram_gb: 15"), "mutually exclusive"},
		{"no devices no count", repl(`  devices: ["0000:0f:00.0", "0000:0c:00.0"]`, ""), "requires.devices or requires.gpu_count"},
		{"duplicate device", repl(`"0000:0c:00.0"]`, `"0000:0f:00.0"]`), "twice"},
		{"bad driver", repl("driver: systemd-scope", "driver: docker"), `lifecycle.driver "docker"`},
		{"scope without command", repl(`  command: ["/bin/llama-server", "--port", "${PORT}"]`, ""), "lifecycle.command is required"},
		{"unit without unit", repl("driver: systemd-scope", "driver: systemd-unit"), "lifecycle.unit is required"},
		{"bad telemetry", repl("adapter: json-metrics", "adapter: prometheus"), `telemetry.adapter "prometheus"`},
		{"bad protocol", repl("adapter: llm-api", "adapter: grpc"), `protocol.adapter "grpc"`},
		{"zero context model", repl("  context: 32768", "  context: 0"), "capabilities.context must be > 0"},
		{"reserved >= slots", repl("interactive_reserved_slots: 1", "interactive_reserved_slots: 2"), "must be below slots"},
		{"unknown key", repl("  vision: false", "  vision: false\n  visoin: true"), "visoin"},
		{"working directory in systemd_props", repl(`systemd_props: ["MemoryMax=12G"]`, `systemd_props: ["MemoryMax=12G", "WorkingDirectory=/srv/engine"]`), "use lifecycle.working_dir instead"},
		{"restart in systemd_props", repl(`systemd_props: ["MemoryMax=12G"]`, `systemd_props: ["Restart=always"]`), "not a valid systemd scope property"},
		{"malformed systemd_props", repl(`systemd_props: ["MemoryMax=12G"]`, `systemd_props: ["MemoryMax"]`), "Key=Value"},
		{"working_dir on external", repl("driver: systemd-scope", "driver: external\n  working_dir: /srv/engine"), "lifecycle.working_dir is not supported"},
		{"working_dir on systemd-unit", repl("driver: systemd-scope", "driver: systemd-unit\n  unit: foo.service\n  working_dir: /srv/engine"), "lifecycle.working_dir is not supported"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			yml := tc.mutate(pcFnflRecipe)
			if yml == pcFnflRecipe {
				t.Fatal("mutation did not change the recipe")
			}
			_, err := ParseRecipe([]byte(yml))
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error = %v, want containing %q", err, tc.wantErr)
			}
		})
	}
}

func TestParseRecipeCPUAndExternal(t *testing.T) {
	external := `
recipe: comfyui-ext
service: comfyui
capabilities: {}
lifecycle: { driver: external }
telemetry: { adapter: comfyui-queue, url: "http://127.0.0.1:8188/queue" }
protocol: { adapter: http-passthrough, upstream: "http://127.0.0.1:8188" }
`
	if _, err := ParseRecipe([]byte(external)); err != nil {
		t.Errorf("external service recipe: %v", err)
	}
	cpu := `
recipe: tiny-cpu
model: tiny
capabilities: { context: 4096, tools: true }
requires: { backend: cpu, ram_gb: 8 }
lifecycle: { driver: systemd-unit, unit: tiny.service }
telemetry: { adapter: llamacpp }
protocol: { adapter: llm-api }
`
	if _, err := ParseRecipe([]byte(cpu)); err != nil {
		t.Errorf("cpu recipe: %v", err)
	}
	gpuCount := strings.Replace(cpu, "backend: cpu", "gpu_count: 1", 1)
	if _, err := ParseRecipe([]byte(gpuCount)); err != nil {
		t.Errorf("gpu_count recipe: %v", err)
	}
}

func TestParseRecipeProcessDriver(t *testing.T) {
	proc := `
recipe: mlx-mac
model: qwen4
capabilities: { context: 8192, slots: 1 }
requires: { gpu_count: 1, backend: apple, ram_gb: 4 }
lifecycle:
  driver: process
  command: ["/opt/homebrew/bin/llama-server", "--port", "${PORT}"]
  health_url: "http://127.0.0.1:${PORT}/health"
telemetry: { adapter: llamacpp, url: "http://127.0.0.1:${PORT}/metrics" }
protocol: { adapter: llm-api, upstream: "http://127.0.0.1:${PORT}" }
`
	r, err := ParseRecipe([]byte(proc))
	if err != nil {
		t.Fatalf("process recipe: %v", err)
	}
	if r.Lifecycle.Driver != DriverProcess || r.Lifecycle.Unit != "" {
		t.Errorf("lifecycle = %+v", r.Lifecycle)
	}
	if r.Requires.Backend != BackendMetal {
		t.Errorf("backend = %q, want %q (apple normalized)", r.Requires.Backend, BackendMetal)
	}

	metal := strings.Replace(proc, "backend: apple", "backend: Metal", 1)
	if r, err := ParseRecipe([]byte(metal)); err != nil || r.Requires.Backend != BackendMetal {
		t.Errorf("metal recipe: backend %q err %v", r.Requires.Backend, err)
	}
	rocm := strings.Replace(proc, "backend: apple", "backend: rocm", 1)
	if r, err := ParseRecipe([]byte(rocm)); err != nil || r.Requires.Backend != "rocm" {
		t.Errorf("rocm recipe: backend %q err %v", r.Requires.Backend, err)
	}

	noCmd := strings.Replace(proc, `  command: ["/opt/homebrew/bin/llama-server", "--port", "${PORT}"]`+"\n", "", 1)
	if _, err := ParseRecipe([]byte(noCmd)); err == nil || !strings.Contains(err.Error(), "lifecycle.command is required for driver process") {
		t.Errorf("process without command: err = %v", err)
	}
	// process does not need a unit; a stray unit is tolerated (ignored).
	withUnit := strings.Replace(proc, "  driver: process", "  driver: process\n  unit: ignored.service", 1)
	if _, err := ParseRecipe([]byte(withUnit)); err != nil {
		t.Errorf("process with unit: %v", err)
	}
	cpuProc := strings.Replace(proc, "gpu_count: 1, backend: apple", "backend: cpu", 1)
	if _, err := ParseRecipe([]byte(cpuProc)); err != nil {
		t.Errorf("cpu process recipe: %v", err)
	}
	bad := strings.Replace(proc, "driver: process", "driver: proc", 1)
	if _, err := ParseRecipe([]byte(bad)); err == nil || !strings.Contains(err.Error(), "process") {
		t.Errorf("bad driver error should list process: %v", err)
	}
}

func TestNormalizeBackend(t *testing.T) {
	for in, want := range map[string]string{
		"apple": "metal", "APPLE": "metal", "metal": "metal", "Metal": "metal",
		"rocm": "rocm", "cuda": "cuda", "": "", "cpu": "cpu",
	} {
		if got := NormalizeBackend(in); got != want {
			t.Errorf("NormalizeBackend(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestLoadRecipesDir(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string) {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write("a.yaml", pcFnflRecipe)
	write("b.yml", strings.Replace(pcFnflRecipe, "recipe: qwen4-pc-fnfl", "recipe: qwen4-pc-q4", 1))
	write("README.md", "not a recipe")
	if err := os.Mkdir(filepath.Join(dir, "sub.yaml"), 0o700); err != nil {
		t.Fatal(err)
	}

	got, err := LoadRecipesDir(dir)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if len(got) != 2 || got["qwen4-pc-fnfl"].Model != "qwen4" || got["qwen4-pc-q4"].Name != "qwen4-pc-q4" {
		t.Errorf("recipes = %v", got)
	}

	write("c.yaml", pcFnflRecipe)
	if _, err := LoadRecipesDir(dir); err == nil || !strings.Contains(err.Error(), "already defined") {
		t.Errorf("duplicate recipe error = %v", err)
	}
	if err := os.Remove(filepath.Join(dir, "c.yaml")); err != nil {
		t.Fatal(err)
	}
	write("d.yaml", "recipe: broken\n")
	if _, err := LoadRecipesDir(dir); err == nil || !strings.Contains(err.Error(), "d.yaml") {
		t.Errorf("invalid recipe error should name the file: %v", err)
	}
	if _, err := LoadRecipesDir(filepath.Join(dir, "missing")); err == nil {
		t.Error("missing dir should error")
	}
}

func recipe(name, model string, ctx int, vision, tools bool) types.RecipeSpec {
	return types.RecipeSpec{Name: name, Model: model, Capabilities: types.RecipeCapabilities{Context: ctx, Vision: vision, Tools: tools}}
}

func TestVerifyGuaranteedEnvelopes(t *testing.T) {
	cfg := mustParse(t, designConfig)
	full := map[string]types.RecipeSpec{
		"qwen4-v100-fnfl":  recipe("qwen4-v100-fnfl", "qwen4", 262144, true, true),
		"qwen4-pc-fnfl":    recipe("qwen4-pc-fnfl", "qwen4", 32768, false, true),
		"qwen4-pc-q4":      recipe("qwen4-pc-q4", "qwen4", 131072, true, true),
		"deepseek-pc-xs":   recipe("deepseek-pc-xs", "deepseek-v4.1-flash-1017", 524288, true, true),
		"deepseek-v100-xs": recipe("deepseek-v100-xs", "deepseek-v4.1-flash-1017", 81920, false, true),
		"flash-next-v100":  recipe("flash-next-v100", "qwen3.8-flash-next", 262144, true, true),
	}

	warnings, err := VerifyGuaranteedEnvelopes(cfg, full)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	// Pinned aliases inherit the guaranteed envelope: qwen4-pc-fnfl's recipe has no
	// vision, and xs-box pins an 80K text-only recipe without context_override.
	if len(warnings) != 2 || !strings.Contains(warnings[0], "alias xs-box") || !strings.Contains(warnings[1], "alias qwen4-pc-fnfl") ||
		strings.Contains(warnings[1], "context_override") {
		t.Errorf("warnings = %q", warnings)
	}

	t.Run("no implicit recipe satisfies", func(t *testing.T) {
		weak := clone(full)
		weak["qwen4-v100-fnfl"] = recipe("qwen4-v100-fnfl", "qwen4", 262144, false, true)
		weak["qwen4-pc-q4"] = recipe("qwen4-pc-q4", "qwen4", 65536, true, true)
		_, err := VerifyGuaranteedEnvelopes(cfg, weak)
		if err == nil || !strings.Contains(err.Error(), "model qwen4: guaranteed envelope") {
			t.Errorf("err = %v", err)
		}
	})

	t.Run("unknown recipe only warns", func(t *testing.T) {
		partial := clone(full)
		delete(partial, "qwen4-v100-fnfl")
		delete(partial, "qwen4-pc-q4")
		warnings, err := VerifyGuaranteedEnvelopes(cfg, partial)
		if err != nil {
			t.Fatalf("err = %v", err)
		}
		joined := strings.Join(warnings, "\n")
		for _, want := range []string{`"qwen4-v100-fnfl" is not defined`, "known so far (unknown: qwen4-v100-fnfl, qwen4-pc-q4)"} {
			if !strings.Contains(joined, want) {
				t.Errorf("warnings missing %q:\n%s", want, joined)
			}
		}
	})

	t.Run("recipe of another model", func(t *testing.T) {
		wrong := clone(full)
		wrong["flash-next-v100"] = recipe("flash-next-v100", "qwen4", 262144, true, true)
		svc := types.RecipeSpec{Name: "deepseek-v100-xs", Service: "comfyui"}
		wrong["deepseek-v100-xs"] = svc
		_, err := VerifyGuaranteedEnvelopes(cfg, wrong)
		if err == nil {
			t.Fatal("expected error")
		}
		for _, want := range []string{`quality_order recipe "flash-next-v100" serves model qwen4`, `serves service comfyui`} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error missing %q: %v", want, err)
			}
		}
	})

	t.Run("pinned alias context override exceeds recipe", func(t *testing.T) {
		small := clone(full)
		small["qwen4-pc-fnfl"] = recipe("qwen4-pc-fnfl", "qwen4", 16384, true, true)
		warnings, err := VerifyGuaranteedEnvelopes(cfg, small)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(strings.Join(warnings, "\n"), "alias qwen4-pc-fnfl advertises context 32768") {
			t.Errorf("warnings = %q", warnings)
		}
	})
}

func clone(m map[string]types.RecipeSpec) map[string]types.RecipeSpec {
	out := make(map[string]types.RecipeSpec, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}

func TestFallbackModelsValid(t *testing.T) {
	yml := strings.Replace(designConfig, `    quality_order: ["deepseek-pc-xs"]`,
		`    quality_order: ["deepseek-pc-xs"]
    fallback_models: ["qwen4", "flash-next"]`, 1)
	yml = strings.Replace(yml, `    quality_order: ["flash-next-v100"]`,
		`    quality_order: ["flash-next-v100"]
    fallback_models: ["qwen4-35b-a3b"]`, 1)
	cfg := mustParse(t, yml)
	got := cfg.Models["deepseek-v4.1-flash-1017"].FallbackModels
	if len(got) != 2 || got[0] != "qwen4" || got[1] != "flash-next" {
		t.Fatalf("deepseek fallback_models = %v", got)
	}
	if fb := cfg.Models["qwen3.8-flash-next"].FallbackModels; len(fb) != 1 || fb[0] != "qwen4-35b-a3b" {
		t.Fatalf("flash-next fallback_models = %v", fb)
	}
	if len(cfg.Models["qwen4"].FallbackModels) != 0 {
		t.Fatal("qwen4 should have no fallbacks")
	}
}

func TestFallbackModelsErrors(t *testing.T) {
	addFallback := func(s, quality, fallbacks string) string {
		return strings.Replace(s, "    quality_order: "+quality,
			"    quality_order: "+quality+"\n    fallback_models: "+fallbacks, 1)
	}
	const qwenQ = `["qwen4-v100-fnfl", "qwen4-pc-fnfl", "qwen4-pc-q4"]`
	const dsQ = `["deepseek-pc-xs"]`
	const flashQ = `["flash-next-v100"]`
	cases := []struct {
		name    string
		yml     string
		wantErr string
	}{
		{"unknown fallback", addFallback(designConfig, qwenQ, `["nope"]`), `fallback_models entry "nope" is not a defined model or alias`},
		{"self reference", addFallback(designConfig, qwenQ, `["qwen4"]`), "refers to the model itself"},
		{"self alias reference", addFallback(designConfig, qwenQ, `["qwen4-v100"]`), "refers to the model itself"},
		{"duplicate entry", addFallback(designConfig, qwenQ, `["deepseek", "deepseek"]`), `lists "deepseek" twice`},
		{"empty entry", addFallback(designConfig, qwenQ, `[""]`), "invalid entry"},
		{"direct cycle", addFallback(addFallback(designConfig, qwenQ, `["deepseek"]`), dsQ, `["qwen4-v100"]`),
			"cycle detected: deepseek-v4.1-flash-1017 -> qwen4 -> deepseek-v4.1-flash-1017"},
		{"transitive cycle", addFallback(addFallback(addFallback(designConfig, qwenQ, `["xs-box"]`), dsQ, `["flash-next"]`), flashQ, `["qwen4"]`),
			"cycle detected"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.yml == designConfig {
				t.Fatal("mutation did not change the config")
			}
			_, err := ParseCoordinatorConfig([]byte(tc.yml), setup(t))
			if err == nil {
				t.Fatalf("expected error containing %q", tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error %q does not contain %q", err, tc.wantErr)
			}
		})
	}
}

func TestRateLimitParsing(t *testing.T) {
	yml := strings.Replace(designConfig, `    allowed_models: ["qwen4", "inkling-2-mini", "deepseek-v4.1-flash-1017"]`,
		`    allowed_models: ["qwen4", "inkling-2-mini", "deepseek-v4.1-flash-1017"]
    rate_limit:
      requests_per_minute: 30
      tokens_per_minute: 50000
      daily_tokens: 2000000`, 1)
	cfg := mustParse(t, yml)
	var swarm *APIKeySpec
	for i := range cfg.APIKeys {
		if cfg.APIKeys[i].Name == "swarm-workers" {
			swarm = &cfg.APIKeys[i]
		} else if cfg.APIKeys[i].RateLimit != nil {
			t.Errorf("key %s should have no rate_limit", cfg.APIKeys[i].Name)
		}
	}
	want := RateLimitSpec{RequestsPerMinute: 30, TokensPerMinute: 50000, DailyTokens: 2000000}
	if swarm == nil || swarm.RateLimit == nil || *swarm.RateLimit != want {
		t.Fatalf("swarm rate_limit = %+v", swarm)
	}
	if !swarm.RateLimit.Enabled() {
		t.Error("expected Enabled")
	}
	if (&RateLimitSpec{}).Enabled() || (*RateLimitSpec)(nil).Enabled() {
		t.Error("zero/nil spec must be disabled")
	}

	// Partial block: omitted fields stay zero (unlimited).
	partial := strings.Replace(designConfig, `    allowed_services: ["comfyui", "clipbox"]`,
		`    allowed_services: ["comfyui", "clipbox"]
    rate_limit: { daily_tokens: 1000 }`, 1)
	cfg = mustParse(t, partial)
	if rl := cfg.APIKeys[0].RateLimit; rl == nil || rl.DailyTokens != 1000 || rl.RequestsPerMinute != 0 || rl.TokensPerMinute != 0 {
		t.Fatalf("partial rate_limit = %+v", rl)
	}
}

func TestRateLimitRejectsNegative(t *testing.T) {
	for _, field := range []string{"requests_per_minute", "tokens_per_minute", "daily_tokens"} {
		t.Run(field, func(t *testing.T) {
			yml := strings.Replace(designConfig, `    allowed_services: ["comfyui", "clipbox"]`,
				`    allowed_services: ["comfyui", "clipbox"]
    rate_limit: { `+field+`: -1 }`, 1)
			_, err := ParseCoordinatorConfig([]byte(yml), setup(t))
			if err == nil || !strings.Contains(err.Error(), "api_keys[open-webui]: rate_limit."+field+" must be >= 0") {
				t.Fatalf("err = %v", err)
			}
		})
	}
	// Unknown rate_limit keys fail loudly like the rest of the file.
	yml := strings.Replace(designConfig, `    allowed_services: ["comfyui", "clipbox"]`,
		`    allowed_services: ["comfyui", "clipbox"]
    rate_limit: { rpm: 5 }`, 1)
	if _, err := ParseCoordinatorConfig([]byte(yml), setup(t)); err == nil || !strings.Contains(err.Error(), "rpm") {
		t.Fatalf("expected unknown-field error, got %v", err)
	}
}

func TestClientHintsValidation(t *testing.T) {
	base := func(extra string) string {
		return strings.Replace(designConfig,
			`    quality_order: ["qwen4-v100-fnfl", "qwen4-pc-fnfl", "qwen4-pc-q4"]`,
			`    quality_order: ["qwen4-v100-fnfl", "qwen4-pc-fnfl", "qwen4-pc-q4"]
    client:
`+extra, 1)
	}
	cases := []struct {
		name    string
		extra   string
		wantErr string
	}{
		{"bad_thinking_format", "      thinking_format: magic\n", "thinking_format"},
		{"unknown_haiku", "      haiku_model: no-such-model\n", "haiku_model"},
		{"bad_surface", "      surfaces: [vscode]\n", "unknown surface"},
		{"dup_surface", "      surfaces: [pi, pi]\n", "duplicate surface"},
		{"neg_max_out", "      max_output_tokens: -1\n", "max_output_tokens"},
		{"neg_compact", "      auto_compact_window: -5\n", "auto_compact_window"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseCoordinatorConfigWithOptions([]byte(base(tc.extra)), t.TempDir(), LoadOptions{AllowMissingSecrets: true})
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("err = %v, want substring %q", err, tc.wantErr)
			}
		})
	}
	// Valid client block with AllowMissingSecrets succeeds without secret files on disk.
	valid := base("      thinking_format: openai\n      haiku_model: deepseek-v4.1-flash-1017\n      surfaces: [pi, t3, claude]\n")
	if _, err := ParseCoordinatorConfigWithOptions([]byte(valid), t.TempDir(), LoadOptions{AllowMissingSecrets: true}); err != nil {
		t.Fatalf("expected valid client hints to parse, got %v", err)
	}
}

func TestRoutingModeConfigParsing(t *testing.T) {
	yml := strings.Replace(designConfig,
		"  send_loading_state: true",
		"  send_loading_state: true\n  routing_mode: throughput", 1)
	yml = strings.Replace(yml,
		`    quality_order: ["qwen4-v100-fnfl", "qwen4-pc-fnfl", "qwen4-pc-q4"]`,
		"    quality_order: [\"qwen4-v100-fnfl\", \"qwen4-pc-fnfl\", \"qwen4-pc-q4\"]\n    routing_mode: balanced", 1)
	yml = strings.Replace(yml,
		`      qwen4-35b-a3b: { pin_recipe: "qwen4-pc-q4" }`,
		"      qwen4-35b-a3b: { pin_recipe: \"qwen4-pc-q4\" }\n      qwen4-max-tps: { routing_mode: max-tps }", 1)

	cfg, err := ParseCoordinatorConfigWithOptions([]byte(yml), t.TempDir(), LoadOptions{AllowMissingSecrets: true})
	if err != nil {
		t.Fatalf("expected valid routing_mode config, got %v", err)
	}
	if cfg.Scheduler.RoutingMode != types.RoutingModeThroughput {
		t.Fatalf("scheduler routing_mode = %q, want throughput", cfg.Scheduler.RoutingMode)
	}
	rmBase, ok := ResolveModel(cfg, "qwen4")
	if !ok || rmBase.RoutingMode != types.RoutingModeBalanced {
		t.Fatalf("qwen4 routing_mode = %q, want balanced", rmBase.RoutingMode)
	}
	rmAlias, ok := ResolveModel(cfg, "qwen4-max-tps")
	if !ok || rmAlias.RoutingMode != types.RoutingModeThroughput {
		t.Fatalf("qwen4-max-tps routing_mode = %q, want throughput", rmAlias.RoutingMode)
	}

	bad := strings.Replace(designConfig,
		"  send_loading_state: true",
		"  send_loading_state: true\n  routing_mode: turbo", 1)
	if _, err := ParseCoordinatorConfigWithOptions([]byte(bad), t.TempDir(), LoadOptions{AllowMissingSecrets: true}); err == nil || !strings.Contains(err.Error(), "routing_mode") {
		t.Fatalf("expected invalid routing_mode error, got %v", err)
	}
}
