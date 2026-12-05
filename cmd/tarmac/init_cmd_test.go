package main

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/types"
)

var hexKeyRE = regexp.MustCompile(`^[0-9a-f]{48}$`)

func fakeProbe(gpus []types.GPUState, err error) gpuProber {
	return func(context.Context) ([]types.GPUState, error) { return gpus, err }
}

var (
	testNvidia = types.GPUState{PCIAddr: "0000:01:00.0", Name: "Tesla V100-PCIE-32GB", Backend: "cuda", VRAMTotalGB: 32}
	testAMD    = types.GPUState{PCIAddr: "0000:03:00.0", Name: "AMD Radeon RX 6900 XT", Backend: "rocm", VRAMTotalGB: 16}
	testIntel  = types.GPUState{PCIAddr: "0000:08:00.0", Name: "Intel Arc A770", Backend: "vulkan", VRAMTotalGB: 16}
)

func initOpts(dir, mode string) initOptions {
	return initOptions{Dir: dir, Mode: mode, Node: "test-node", CoordinatorURL: initDefaultCoordinatorURL}
}

func readKey(t *testing.T, path string) string {
	t.Helper()
	st, err := os.Stat(path)
	if err != nil {
		t.Fatalf("stat %s: %v", path, err)
	}
	if perm := st.Mode().Perm(); perm != 0o600 {
		t.Errorf("%s: perm %o, want 0600", path, perm)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	key := strings.TrimSpace(string(raw))
	if !hexKeyRE.MatchString(key) {
		t.Errorf("%s: key %q is not 48 lowercase hex chars", path, key)
	}
	return key
}

func assertDirPerm(t *testing.T, path string, want os.FileMode) {
	t.Helper()
	st, err := os.Stat(path)
	if err != nil {
		t.Fatalf("stat %s: %v", path, err)
	}
	if !st.IsDir() || st.Mode().Perm() != want {
		t.Errorf("%s: mode %v, want dir %o", path, st.Mode(), want)
	}
}

func assertMissing(t *testing.T, path string) {
	t.Helper()
	if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("%s should not exist (err=%v)", path, err)
	}
}

func TestInitSingleMode(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "cfg")
	var out bytes.Buffer
	res, err := runInitWith(context.Background(), initOpts(dir, initModeSingle), &out, fakeProbe([]types.GPUState{testAMD}, nil))
	if err != nil {
		t.Fatalf("init: %v\n%s", err, out.String())
	}
	if res.Profile != "amd-rocm" {
		t.Errorf("profile = %q, want amd-rocm", res.Profile)
	}

	cfg, err := config.LoadCoordinatorConfig(filepath.Join(dir, "coordinator.yaml"))
	if err != nil {
		t.Fatalf("LoadCoordinatorConfig: %v", err)
	}
	if cfg.Listen != "0.0.0.0:8092" || cfg.StatsListen != "0.0.0.0:8099" {
		t.Errorf("listen = %q / %q", cfg.Listen, cfg.StatsListen)
	}
	if cfg.StateDir != filepath.Join(dir, "state") {
		t.Errorf("state_dir = %q", cfg.StateDir)
	}
	names := map[string]string{}
	for _, k := range cfg.APIKeys {
		names[k.Name] = k.Scope
	}
	if len(names) != 3 || names["admin"] != config.ScopeAdmin || names["webui"] != config.ScopeData || names["agents"] != config.ScopeData {
		t.Errorf("api keys = %v", names)
	}
	m, ok := cfg.Models[initStarterModel]
	if !ok || len(m.QualityOrder) != 1 || m.QualityOrder[0] != initStarterRecipe {
		t.Fatalf("models = %+v", cfg.Models)
	}

	recipes, err := config.LoadRecipesDir(filepath.Join(dir, "recipes"))
	if err != nil {
		t.Fatalf("LoadRecipesDir: %v", err)
	}
	r, ok := recipes[initStarterRecipe]
	if !ok || r.Model != initStarterModel || r.Requires.Backend != "rocm" || r.Requires.GPUCount != 1 {
		t.Fatalf("starter recipe = %+v", r)
	}
	warnings, err := config.VerifyGuaranteedEnvelopes(cfg, recipes)
	if err != nil || len(warnings) != 0 {
		t.Errorf("VerifyGuaranteedEnvelopes: warnings=%v err=%v", warnings, err)
	}

	keys := map[string]bool{}
	for _, n := range []string{"cluster", "admin", "webui", "agents"} {
		keys[readKey(t, filepath.Join(dir, "secrets", n+".key"))] = true
	}
	if len(keys) != 4 {
		t.Errorf("expected 4 distinct keys, got %d", len(keys))
	}
	assertDirPerm(t, filepath.Join(dir, "secrets"), 0o700)
	assertDirPerm(t, filepath.Join(dir, "state"), 0o700)

	s := out.String()
	for _, want := range []string{
		"0000:03:00.0", "AMD Radeon RX 6900 XT", "16.0 GB",
		"tarmac up --config " + filepath.Join(dir, "coordinator.yaml"),
		"--node test-node",
		"http://localhost:8099/",
		filepath.Join(dir, "secrets", "admin.key"),
		filepath.Join(dir, "secrets", "webui.key"),
		filepath.Join(dir, "secrets", "agents.key"),
	} {
		if !strings.Contains(s, want) {
			t.Errorf("output missing %q\n%s", want, s)
		}
	}
	for k := range keys {
		if strings.Contains(s, k) {
			t.Error("output leaks a secret key value")
		}
	}
}

func TestInitCoordinatorMode(t *testing.T) {
	dir := t.TempDir()
	var out bytes.Buffer
	res, err := runInitWith(context.Background(), initOpts(dir, initModeCoordinator), &out, fakeProbe(nil, nil))
	if err != nil {
		t.Fatalf("init: %v\n%s", err, out.String())
	}
	if res.Profile != "" {
		t.Errorf("coordinator mode should not write a recipe, profile=%q", res.Profile)
	}
	if _, err := config.LoadCoordinatorConfig(filepath.Join(dir, "coordinator.yaml")); err != nil {
		t.Fatalf("LoadCoordinatorConfig: %v", err)
	}
	for _, n := range []string{"cluster", "admin", "webui", "agents"} {
		readKey(t, filepath.Join(dir, "secrets", n+".key"))
	}
	assertMissing(t, filepath.Join(dir, "recipes"))
	s := out.String()
	for _, want := range []string{"tarmac coordinator --config", "tarmac init --mode agent", "http://localhost:8099/", "no GPUs detected"} {
		if !strings.Contains(s, want) {
			t.Errorf("output missing %q\n%s", want, s)
		}
	}
}

func TestInitAgentMode(t *testing.T) {
	dir := t.TempDir()
	opts := initOpts(dir, initModeAgent)
	opts.CoordinatorURL = "http://coord.lan:8092"
	var out bytes.Buffer
	res, err := runInitWith(context.Background(), opts, &out, fakeProbe([]types.GPUState{testNvidia}, nil))
	if err != nil {
		t.Fatalf("init: %v\n%s", err, out.String())
	}
	if res.Profile != "nvidia-cuda" {
		t.Errorf("profile = %q", res.Profile)
	}
	readKey(t, filepath.Join(dir, "secrets", "cluster.key"))
	for _, n := range []string{"admin", "webui", "agents"} {
		assertMissing(t, filepath.Join(dir, "secrets", n+".key"))
	}
	assertMissing(t, filepath.Join(dir, "coordinator.yaml"))
	assertDirPerm(t, filepath.Join(dir, "state"), 0o700)

	recipes, err := config.LoadRecipesDir(filepath.Join(dir, "recipes"))
	if err != nil {
		t.Fatalf("LoadRecipesDir: %v", err)
	}
	if r := recipes[initStarterRecipe]; r.Requires.Backend != "cuda" || r.Requires.GPUCount != 1 {
		t.Errorf("starter recipe requires = %+v", r.Requires)
	}
	s := out.String()
	for _, want := range []string{
		"tarmac agent --node test-node --coordinator http://coord.lan:8092",
		"--cluster-key " + filepath.Join(dir, "secrets", "cluster.key"),
		"coordinator's secrets/cluster.key",
		"http://coord.lan:8099/",
	} {
		if !strings.Contains(s, want) {
			t.Errorf("output missing %q\n%s", want, s)
		}
	}
}

func TestInitOverwriteProtection(t *testing.T) {
	dir := t.TempDir()
	probe := fakeProbe(nil, nil)
	var out bytes.Buffer
	if _, err := runInitWith(context.Background(), initOpts(dir, initModeSingle), &out, probe); err != nil {
		t.Fatalf("first init: %v", err)
	}
	adminPath := filepath.Join(dir, "secrets", "admin.key")
	before := readKey(t, adminPath)
	cfgBefore, _ := os.ReadFile(filepath.Join(dir, "coordinator.yaml"))

	_, err := runInitWith(context.Background(), initOpts(dir, initModeSingle), &out, probe)
	if err == nil {
		t.Fatal("second init without --force should fail")
	}
	for _, want := range []string{"refusing to overwrite", "--force", "coordinator.yaml", filepath.Join("secrets", "admin.key")} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error missing %q: %v", want, err)
		}
	}
	if got := readKey(t, adminPath); got != before {
		t.Error("failed init must not change existing keys")
	}

	// One pre-existing secret is enough to block (agent mode only writes cluster.key + recipe).
	agentDir := t.TempDir()
	os.MkdirAll(filepath.Join(agentDir, "secrets"), 0o700)
	os.WriteFile(filepath.Join(agentDir, "secrets", "cluster.key"), []byte("copied-from-coordinator\n"), 0o600)
	if _, err := runInitWith(context.Background(), initOpts(agentDir, initModeAgent), &out, probe); err == nil || !strings.Contains(err.Error(), "cluster.key") {
		t.Errorf("agent init over existing cluster.key: err=%v", err)
	}
	assertMissing(t, filepath.Join(agentDir, "recipes", initStarterRecipe+".yaml"))

	// --force regenerates cleanly, with fresh keys and correct permissions even
	// if a key file was loosened in the meantime.
	os.Chmod(adminPath, 0o644)
	opts := initOpts(dir, initModeSingle)
	opts.Force = true
	if _, err := runInitWith(context.Background(), opts, &out, probe); err != nil {
		t.Fatalf("init --force: %v", err)
	}
	if after := readKey(t, adminPath); after == before {
		t.Error("--force should rotate keys")
	}
	cfgAfter, _ := os.ReadFile(filepath.Join(dir, "coordinator.yaml"))
	if !bytes.Equal(cfgBefore, cfgAfter) {
		t.Error("coordinator.yaml content should be deterministic")
	}
	if _, err := config.LoadCoordinatorConfig(filepath.Join(dir, "coordinator.yaml")); err != nil {
		t.Errorf("config invalid after --force: %v", err)
	}
	entries, _ := os.ReadDir(filepath.Join(dir, "secrets"))
	for _, e := range entries {
		if strings.Contains(e.Name(), ".tmp-") {
			t.Errorf("leftover temp file %s", e.Name())
		}
	}
}

func TestInitStarterRecipeTemplating(t *testing.T) {
	cases := []struct {
		name        string
		gpus        []types.GPUState
		profile     string
		backend     string
		gpuCount    int
		ramGB       float64
		wantComment string
	}{
		{"nvidia", []types.GPUState{testNvidia}, "nvidia-cuda", "cuda", 1, 4, "Tesla V100-PCIE-32GB"},
		{"amd", []types.GPUState{testAMD}, "amd-rocm", "rocm", 1, 4, "0000:03:00.0"},
		{"intel", []types.GPUState{testIntel}, "intel-vulkan", "vulkan", 1, 4, "Intel Arc A770"},
		{"apple-metal", []types.GPUState{{PCIAddr: "apple:0", Name: "Apple M3 Ultra", Backend: "metal", VRAMTotalGB: 144}}, "apple-metal", "metal", 1, 4, "Apple M3 Ultra"},
		{"cpu-only", nil, "cpu", "cpu", 0, 8, "No GPU detected"},
		{"first-gpu-wins", []types.GPUState{testNvidia, testAMD}, "nvidia-cuda", "cuda", 1, 4, "0000:01:00.0"},
		{"unknown-backend-skipped", []types.GPUState{{PCIAddr: "x", Backend: "webgpu"}, testIntel}, "intel-vulkan", "vulkan", 1, 4, "Intel Arc"},
		{"only-unknown-backend", []types.GPUState{{PCIAddr: "x", Backend: "webgpu"}}, "cpu", "cpu", 0, 8, "No GPU detected"},
		{"hostile-name", []types.GPUState{{PCIAddr: "0000:09:00.0", Name: "Evil\nrecipe: pwned", Backend: "cuda", VRAMTotalGB: 8}}, "nvidia-cuda", "cuda", 1, 4, "Evil recipe: pwned"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			profile, data := starterRecipe(tc.gpus)
			if profile != tc.profile {
				t.Errorf("profile = %q, want %q", profile, tc.profile)
			}
			r, err := config.ParseRecipe(data)
			if err != nil {
				t.Fatalf("ParseRecipe: %v\n%s", err, data)
			}
			if r.Name != initStarterRecipe || r.Model != initStarterModel {
				t.Errorf("name/model = %q/%q", r.Name, r.Model)
			}
			if r.Requires.Backend != tc.backend || r.Requires.GPUCount != tc.gpuCount || r.Requires.RAMGB != tc.ramGB {
				t.Errorf("requires = %+v", r.Requires)
			}
			wantDriver := config.DriverSystemdScope
			if tc.backend == "metal" {
				wantDriver = config.DriverProcess
			}
			if r.Lifecycle.Driver != wantDriver || r.Lifecycle.Command[0] != "/path/to/llama-server" ||
				!strings.Contains(strings.Join(r.Lifecycle.Command, " "), "/path/to/model.gguf") {
				t.Errorf("lifecycle = %+v", r.Lifecycle)
			}
			if r.Capabilities.Context < initGuaranteedContext {
				t.Errorf("context %d below guaranteed %d", r.Capabilities.Context, initGuaranteedContext)
			}
			if !strings.Contains(string(data), tc.wantComment) {
				t.Errorf("recipe missing %q\n%s", tc.wantComment, data)
			}
		})
	}
}

func TestInitFlagsAndNodeID(t *testing.T) {
	opts, err := parseInitFlags(nil)
	if err != nil {
		t.Fatal(err)
	}
	if opts.Dir != initDefaultDir || opts.Mode != initModeSingle || opts.CoordinatorURL != initDefaultCoordinatorURL || opts.Force || opts.Node == "" {
		t.Errorf("defaults = %+v", opts)
	}
	if opts.Node != sanitizeNodeID(opts.Node) {
		t.Errorf("default node %q is not sanitized", opts.Node)
	}

	opts, err = parseInitFlags([]string{"--dir", ".", "--mode", "agent", "--node", "gpu-box.lan", "--coordinator-url", "https://c:8092/", "--force"})
	if err != nil {
		t.Fatal(err)
	}
	if opts.Dir != "." || opts.Mode != initModeAgent || opts.Node != "gpu-box.lan" || opts.CoordinatorURL != "https://c:8092" || !opts.Force {
		t.Errorf("parsed = %+v", opts)
	}

	for _, bad := range [][]string{
		{"--mode", "cluster"},
		{"--node", "My Box"},
		{"--coordinator-url", "coord:8092"},
		{"--dir", ""},
		{"extra-arg"},
	} {
		if _, err := parseInitFlags(bad); err == nil {
			t.Errorf("parseInitFlags(%q) should fail", bad)
		}
	}

	for in, want := range map[string]string{
		"Fedora.Local":   "fedora.local",
		"My Gaming PC!!": "my-gaming-pc",
		"--box_1--":      "box_1",
		"":               initFallbackNode,
		"   ":            initFallbackNode,
		"日本":             initFallbackNode,
	} {
		if got := sanitizeNodeID(in); got != want {
			t.Errorf("sanitizeNodeID(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestInitProbeErrorIsNonFatal(t *testing.T) {
	dir := t.TempDir()
	var out bytes.Buffer
	res, err := runInitWith(context.Background(), initOpts(dir, initModeSingle), &out,
		fakeProbe([]types.GPUState{testIntel}, errors.New("nvidia-smi: exit status 9")))
	if err != nil {
		t.Fatalf("init: %v", err)
	}
	if res.Profile != "intel-vulkan" {
		t.Errorf("profile = %q", res.Profile)
	}
	if !strings.Contains(out.String(), "nvidia-smi: exit status 9") {
		t.Errorf("probe error not reported:\n%s", out.String())
	}
}
