package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/hwprobe"
	"github.com/danexpo/tarmac/internal/types"
)

// Init modes.
const (
	initModeSingle      = "single"
	initModeCoordinator = "coordinator"
	initModeAgent       = "agent"
)

const (
	initDefaultDir            = "./tarmac-config"
	initDefaultCoordinatorURL = "http://127.0.0.1:8092"
	initFallbackNode          = "local-node"
	initStarterRecipe         = "starter-llm"
	initStarterModel          = "local-llm"
	initGuaranteedContext     = 8192
	initKeyBytes              = 24 // 48 hex chars
	initProbeTimeout          = 15 * time.Second
)

// initOptions is the parsed `tarmac init` command line.
type initOptions struct {
	Dir            string
	Mode           string
	Node           string
	CoordinatorURL string
	Force          bool
}

// gpuProber is hwprobe.ProbeAllGPUs; tests swap in a fake.
type gpuProber func(ctx context.Context) ([]types.GPUState, error)

// initFile is one file `tarmac init` writes, relative to the config dir.
type initFile struct {
	Rel    string
	Data   []byte
	Perm   os.FileMode
	Secret bool
}

// initResult reports what `tarmac init` did (used by tests and output).
type initResult struct {
	Dir     string // absolute
	Mode    string
	Node    string
	GPUs    []types.GPUState
	Profile string // starter recipe profile, "" when no recipe was written
	Files   []string
}

func runInit(args []string) error {
	opts, err := parseInitFlags(args)
	if err != nil {
		return err
	}
	probe := func(ctx context.Context) ([]types.GPUState, error) {
		return hwprobe.ProbeAllGPUs(ctx, hwprobe.ProbeConfig{})
	}
	_, err = runInitWith(context.Background(), opts, os.Stdout, probe)
	return err
}

func parseInitFlags(args []string) (initOptions, error) {
	fs := flag.NewFlagSet("init", flag.ContinueOnError)
	dir := fs.String("dir", initDefaultDir, "directory to create the config in")
	mode := fs.String("mode", initModeSingle, "single (one machine), coordinator (cluster brain), or agent (GPU node joining a coordinator)")
	node := fs.String("node", "", "node ID for this machine (default: sanitized hostname)")
	coordURL := fs.String("coordinator-url", initDefaultCoordinatorURL, "coordinator URL agents connect to (agent mode)")
	force := fs.Bool("force", false, "overwrite existing coordinator.yaml, recipe and secret files (rotates keys)")
	if err := fs.Parse(args); err != nil {
		return initOptions{}, err
	}
	if fs.NArg() > 0 {
		return initOptions{}, fmt.Errorf("unexpected argument %q (use --dir <path>)", fs.Arg(0))
	}
	opts := initOptions{
		Dir:            strings.TrimSpace(*dir),
		Mode:           strings.ToLower(strings.TrimSpace(*mode)),
		Node:           strings.TrimSpace(*node),
		CoordinatorURL: strings.TrimRight(strings.TrimSpace(*coordURL), "/"),
		Force:          *force,
	}
	if err := opts.validate(); err != nil {
		return initOptions{}, err
	}
	return opts, nil
}

func (o *initOptions) validate() error {
	if o.Dir == "" {
		return errors.New("--dir must not be empty")
	}
	switch o.Mode {
	case initModeSingle, initModeCoordinator, initModeAgent:
	default:
		return fmt.Errorf("--mode %q is invalid (want %s, %s, or %s)", o.Mode, initModeSingle, initModeCoordinator, initModeAgent)
	}
	if o.Node == "" {
		h, _ := os.Hostname()
		o.Node = sanitizeNodeID(h)
	} else if s := sanitizeNodeID(o.Node); s != o.Node {
		return fmt.Errorf("--node %q is invalid: use lowercase letters, digits, '.', '_' or '-' (e.g. %q)", o.Node, s)
	}
	if o.CoordinatorURL == "" {
		o.CoordinatorURL = initDefaultCoordinatorURL
	}
	u, err := url.Parse(o.CoordinatorURL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return fmt.Errorf("--coordinator-url %q is invalid (want e.g. http://coordinator-host:8092)", o.CoordinatorURL)
	}
	return nil
}

// sanitizeNodeID lowercases s and maps anything outside [a-z0-9._-] to '-',
// collapsing runs and trimming separators. Empty results become "local-node".
func sanitizeNodeID(s string) string {
	var b strings.Builder
	lastDash := false
	for _, r := range strings.ToLower(strings.TrimSpace(s)) {
		switch {
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9', r == '.', r == '_':
			b.WriteRune(r)
			lastDash = false
		default:
			if !lastDash {
				b.WriteByte('-')
				lastDash = true
			}
		}
	}
	out := strings.Trim(b.String(), "-._")
	if out == "" {
		return initFallbackNode
	}
	return out
}

func runInitWith(ctx context.Context, opts initOptions, out io.Writer, probe gpuProber) (*initResult, error) {
	if err := opts.validate(); err != nil {
		return nil, err
	}
	absDir, err := filepath.Abs(opts.Dir)
	if err != nil {
		return nil, fmt.Errorf("resolve --dir: %w", err)
	}
	res := &initResult{Dir: absDir, Mode: opts.Mode, Node: opts.Node}

	// 1. Refuse to clobber anything before doing any work.
	if !opts.Force {
		var existing []string
		for _, rel := range initPlannedFiles(opts.Mode) {
			if _, err := os.Lstat(filepath.Join(absDir, rel)); err == nil {
				existing = append(existing, rel)
			} else if !errors.Is(err, os.ErrNotExist) {
				return nil, fmt.Errorf("check %s: %w", filepath.Join(absDir, rel), err)
			}
		}
		if len(existing) > 0 {
			return nil, fmt.Errorf("refusing to overwrite existing files in %s: %s\n"+
				"  Re-run with --force to regenerate them (this ROTATES all keys: clients and agents must get the new ones),\n"+
				"  or pick a fresh directory with --dir <path>", absDir, strings.Join(existing, ", "))
		}
	}

	fmt.Fprintf(out, "tarmac init — %s setup in %s\n\n", modeLabel(opts.Mode), absDir)

	// 2. Hardware (best effort; a coordinator-only host still shows what it has).
	if probe != nil {
		pctx, cancel := context.WithTimeout(ctx, initProbeTimeout)
		gpus, perr := probe(pctx)
		cancel()
		res.GPUs = gpus
		printDetectedHardware(out, gpus, perr)
	}

	// 3. Render every file in memory first.
	var files []initFile
	for _, rel := range initPlannedFiles(opts.Mode) {
		f := initFile{Rel: rel, Perm: 0o644}
		switch {
		case strings.HasPrefix(rel, "secrets"+string(filepath.Separator)):
			key, err := generateKey()
			if err != nil {
				return nil, err
			}
			f.Data, f.Perm, f.Secret = []byte(key+"\n"), 0o600, true
		case rel == "coordinator.yaml":
			f.Data = coordinatorYAML()
		default:
			res.Profile, f.Data = starterRecipe(res.GPUs)
		}
		files = append(files, f)
	}

	// 4. Directories, then files.
	if err := os.MkdirAll(absDir, 0o755); err != nil {
		return nil, fmt.Errorf("create %s: %w", absDir, err)
	}
	for _, d := range []string{"secrets", "state"} {
		p := filepath.Join(absDir, d)
		if err := os.MkdirAll(p, 0o700); err != nil {
			return nil, fmt.Errorf("create %s: %w", p, err)
		}
		if err := os.Chmod(p, 0o700); err != nil { // tighten a pre-existing dir
			return nil, fmt.Errorf("chmod %s: %w", p, err)
		}
	}
	if opts.Mode != initModeCoordinator {
		if err := os.MkdirAll(filepath.Join(absDir, "recipes"), 0o755); err != nil {
			return nil, fmt.Errorf("create recipes dir: %w", err)
		}
	}
	for _, f := range files {
		if err := writeFileAtomic(filepath.Join(absDir, f.Rel), f.Data, f.Perm); err != nil {
			return nil, err
		}
		res.Files = append(res.Files, f.Rel)
	}

	// 5. Prove the output loads exactly as `tarmac up/coordinator/agent` will load it.
	summary, err := validateInitOutput(absDir, opts.Mode)
	if err != nil {
		return nil, fmt.Errorf("generated config failed validation (please report this bug): %w", err)
	}

	printInitSummary(out, opts, res, files, summary)
	return res, nil
}

// initPlannedFiles lists, relative to --dir, every file a mode writes.
func initPlannedFiles(mode string) []string {
	keys := []string{"cluster"}
	if mode != initModeAgent {
		keys = append(keys, "admin", "webui", "agents")
	}
	var out []string
	for _, k := range keys {
		out = append(out, filepath.Join("secrets", k+".key"))
	}
	if mode != initModeCoordinator {
		out = append(out, filepath.Join("recipes", initStarterRecipe+".yaml"))
	}
	if mode != initModeAgent {
		out = append(out, "coordinator.yaml")
	}
	return out
}

func modeLabel(mode string) string {
	switch mode {
	case initModeSingle:
		return "single-node"
	case initModeAgent:
		return "GPU agent node"
	}
	return mode
}

func generateKey() (string, error) {
	buf := make([]byte, initKeyBytes)
	if _, err := rand.Read(buf); err != nil {
		return "", fmt.Errorf("generate key: %w", err)
	}
	return hex.EncodeToString(buf), nil
}

// writeFileAtomic writes data via a temp file + rename so a crash never leaves a
// half-written key, and the final file has exactly perm regardless of umask or
// the permissions of a file being replaced.
func writeFileAtomic(path string, data []byte, perm os.FileMode) error {
	tmp, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".tmp-*")
	if err != nil {
		return fmt.Errorf("write %s: %w", path, err)
	}
	tmpName := tmp.Name()
	cleanup := func(e error) error {
		tmp.Close()
		os.Remove(tmpName)
		return fmt.Errorf("write %s: %w", path, e)
	}
	if err := tmp.Chmod(perm); err != nil {
		return cleanup(err)
	}
	if _, err := tmp.Write(data); err != nil {
		return cleanup(err)
	}
	if err := tmp.Sync(); err != nil {
		return cleanup(err)
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmpName)
		return fmt.Errorf("write %s: %w", path, err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		os.Remove(tmpName)
		return fmt.Errorf("write %s: %w", path, err)
	}
	return nil
}

type initValidation struct {
	Models, APIKeys, Recipes int
	Warnings                 []string
}

func validateInitOutput(dir, mode string) (initValidation, error) {
	var v initValidation
	var cfg *config.CoordinatorConfig
	if mode != initModeAgent {
		c, err := config.LoadCoordinatorConfig(filepath.Join(dir, "coordinator.yaml"))
		if err != nil {
			return v, err
		}
		cfg = c
		v.Models, v.APIKeys = len(c.Models), len(c.APIKeys)
	}
	if mode != initModeCoordinator {
		recipes, err := config.LoadRecipesDir(filepath.Join(dir, "recipes"))
		if err != nil {
			return v, err
		}
		if _, ok := recipes[initStarterRecipe]; !ok {
			return v, fmt.Errorf("recipe %q missing from %s", initStarterRecipe, filepath.Join(dir, "recipes"))
		}
		v.Recipes = len(recipes)
		if cfg != nil {
			w, err := config.VerifyGuaranteedEnvelopes(cfg, recipes)
			if err != nil {
				return v, err
			}
			v.Warnings = w
		}
	}
	return v, nil
}

// --- templates ---------------------------------------------------------------

// starterRecipe picks a recipe profile from the first GPU with a known backend
// (GPUs arrive sorted by PCI address) and renders recipes/starter-llm.yaml.
// Profiles: nvidia-cuda, amd-rocm, intel-vulkan, cpu.
func starterRecipe(gpus []types.GPUState) (profile string, yaml []byte) {
	var gpu *types.GPUState
	for i := range gpus {
		switch gpus[i].Backend {
		case "cuda", "rocm", "vulkan", "metal":
			gpu = &gpus[i]
		}
		if gpu != nil {
			break
		}
	}

	driver := "systemd-scope"
	if runtime.GOOS != "linux" {
		driver = "process"
	}

	var header, requires, engineArgs string
	if gpu == nil {
		profile = "cpu"
		header = "# No GPU detected: CPU-only starter recipe. Pick a small model (1-4B, Q4) for usable speed."
		requires = "requires:\n  backend: cpu\n  ram_gb: 8\n"
		engineArgs = "    - \"-ngl\"\n    - \"0\"\n"
	} else {
		var vendor string
		switch gpu.Backend {
		case "cuda":
			profile, vendor = "nvidia-cuda", "NVIDIA (CUDA build of llama.cpp)"
		case "rocm":
			profile, vendor = "amd-rocm", "AMD (ROCm/HIP build of llama.cpp)"
		case "metal":
			profile, vendor = "apple-metal", "Apple Silicon (Metal build of llama.cpp)"
			driver = "process"
		default:
			profile, vendor = "intel-vulkan", "Intel Arc (Vulkan build of llama.cpp)"
		}
		header = fmt.Sprintf("# Detected %s: %s, %.1f GB VRAM at %s.\n"+
			"# To pin this exact card, replace gpu_count with: devices: [%q]",
			vendor, oneLine(gpu.Name), gpu.VRAMTotalGB, oneLine(gpu.PCIAddr), oneLine(gpu.PCIAddr))
		requires = fmt.Sprintf("requires:\n  gpu_count: 1\n  backend: %s\n  min_free_vram_gb: 6\n  ram_gb: 4\n", gpu.Backend)
		engineArgs = "    - \"-ngl\"\n    - \"99\"\n"
	}
	ctxLen := 32768
	if gpu == nil {
		ctxLen = initGuaranteedContext
	}

	s := fmt.Sprintf(`# Starter recipe generated by `+"`tarmac init`"+` (profile: %[1]s).
%[2]s
#
# TODO before first use:
#   1. Replace /path/to/llama-server with your llama.cpp server binary.
#   2. Replace /path/to/model.gguf with a GGUF model (a 7-8B Q4_K_M fits in ~6 GB VRAM).
#   3. Optional: list both paths under requires.files so this recipe is only
#      advertised once the files exist on this node.
# Already running an engine yourself? Set lifecycle.driver: external, drop
# lifecycle.command, and point health/telemetry/protocol URLs at its port.
recipe: %[3]s
model: %[4]s
capabilities:
  context: %[5]d
  vision: false
  tools: true
  slots: 1
%[6]spriors:
  cold_load_s: 20
  prefill_tps: 500
  decode_tps: 20
lifecycle:
  driver: %[8]s
  ttl_s: 900
  command:
    - "/path/to/llama-server"
    - "-m"
    - "/path/to/model.gguf"
    - "--jinja"
    - "--metrics"
    - "--slots"
    - "--host"
    - "127.0.0.1"
    - "--port"
    - "${PORT}"
    - "-c"
    - "%[5]d"
    - "-np"
    - "1"
%[7]s  startup_retries: 1
  health_url: "http://127.0.0.1:${PORT}/health"
  health_timeout_s: 120
telemetry:
  adapter: llamacpp
  url: "http://127.0.0.1:${PORT}/metrics"
  slots_url: "http://127.0.0.1:${PORT}/slots"
protocol:
  adapter: llm-api
  upstream: "http://127.0.0.1:${PORT}"
`, profile, header, initStarterRecipe, initStarterModel, ctxLen, requires, engineArgs, driver)
	return profile, []byte(s)
}

// oneLine keeps hardware strings from breaking out of a YAML comment.
func oneLine(s string) string {
	return strings.Join(strings.Fields(s), " ")
}

func coordinatorYAML() []byte {
	return []byte(fmt.Sprintf(`# Generated by `+"`tarmac init`"+`. Paths are relative to this file's directory.
listen: "0.0.0.0:8092"
stats_listen: "0.0.0.0:8099" # live dashboard at http://localhost:8099/
cluster_secret_file: "./secrets/cluster.key"
state_dir: "./state"

api_keys:
  - name: admin # control plane: status, pin, drain, lease, reload
    key_file: "./secrets/admin.key"
    scope: admin
    default_priority: interactive
    max_priority: interactive
    allow_pin: true
    allowed_models: ["*"]
    allowed_services: ["*"]
  - name: webui # chat front ends (Open WebUI, etc.)
    key_file: "./secrets/webui.key"
    scope: data
    default_priority: interactive
    max_priority: interactive
    allowed_models: ["*"]
    allowed_services: ["*"]
  - name: agents # coding agents and scripts
    key_file: "./secrets/agents.key"
    scope: data
    default_priority: agent
    max_priority: agent
    allow_pin: true
    allowed_models: ["*"]

scheduler:
  global_idle_ttl_s: 1800
  speculative_warmup: true
  warmup_cooldown_s: 180
  warmup_unused_ttl_s: 300
  sticky_hysteresis_pct: 20
  sticky_hysteresis_s: 5.0
  send_loading_state: true

models:
  %[1]s:
    display_name: "Local LLM (starter)"
    listed: true
    guaranteed: { context: %[2]d, vision: false, tools: true }
    quality_order: [%[3]q]
`, initStarterModel, initGuaranteedContext, initStarterRecipe))
}

// --- output ------------------------------------------------------------------

func printDetectedHardware(out io.Writer, gpus []types.GPUState, probeErr error) {
	fmt.Fprintln(out, "Hardware")
	if len(gpus) == 0 {
		fmt.Fprintln(out, "  no GPUs detected (CPU-only starter recipe)")
	}
	for _, g := range gpus {
		fmt.Fprintf(out, "  GPU %s  %-8s %-36s %5.1f GB VRAM\n", g.PCIAddr, gpuVendor(g.Backend), oneLine(g.Name), g.VRAMTotalGB)
	}
	if probeErr != nil {
		fmt.Fprintf(out, "  note: some GPU probes failed (continuing): %v\n", oneLine(probeErr.Error()))
	}
	fmt.Fprintln(out)
}

func gpuVendor(backend string) string {
	switch backend {
	case "cuda":
		return "NVIDIA"
	case "rocm":
		return "AMD"
	case "vulkan":
		return "Intel"
	case "metal":
		return "Apple"
	}
	return backend
}

func printInitSummary(out io.Writer, opts initOptions, res *initResult, files []initFile, v initValidation) {
	dir := res.Dir
	p := func(rel string) string { return filepath.Join(dir, rel) }

	fmt.Fprintf(out, "Created in %s\n", dir)
	for _, f := range files {
		note := ""
		if f.Secret {
			note = "  (0600)"
		}
		fmt.Fprintf(out, "  %s%s\n", f.Rel, note)
	}
	fmt.Fprintln(out, "  secrets/ state/  (0700)")
	fmt.Fprintln(out)

	if res.Profile != "" {
		fmt.Fprintf(out, "Starter recipe profile: %s\n\n", res.Profile)
	}

	fmt.Fprint(out, "Validated: ")
	var parts []string
	if opts.Mode != initModeAgent {
		parts = append(parts, fmt.Sprintf("coordinator.yaml (%d model, %d API keys)", v.Models, v.APIKeys))
	}
	if opts.Mode != initModeCoordinator {
		parts = append(parts, fmt.Sprintf("recipes/ (%d recipe)", v.Recipes))
	}
	fmt.Fprintln(out, strings.Join(parts, ", "))
	for _, w := range v.Warnings {
		fmt.Fprintf(out, "  warning: %s\n", w)
	}
	fmt.Fprintln(out)

	if opts.Mode != initModeAgent {
		fmt.Fprintln(out, "API keys (send as: Authorization: Bearer $(cat <file>))")
		fmt.Fprintf(out, "  admin   %s   control plane: tarmac status/pin/drain/lease\n", p("secrets/admin.key"))
		fmt.Fprintf(out, "  webui   %s   chat front ends\n", p("secrets/webui.key"))
		fmt.Fprintf(out, "  agents  %s   coding agents and scripts\n\n", p("secrets/agents.key"))
	}

	recipe := p(filepath.Join("recipes", initStarterRecipe+".yaml"))
	fmt.Fprintln(out, "Next steps")
	switch opts.Mode {
	case initModeSingle:
		fmt.Fprintf(out, "  1. Edit %s: set the real llama-server and .gguf paths.\n", recipe)
		fmt.Fprintf(out, "  2. Start everything on this machine:\n       tarmac up --config %s --recipes %s --node %s\n",
			shellQuote(p("coordinator.yaml")), shellQuote(p("recipes")), opts.Node)
		fmt.Fprintln(out, "  3. Dashboard: http://localhost:8099/")
		fmt.Fprintf(out, "  4. Try it:\n       curl -s http://127.0.0.1:8092/v1/chat/completions \\\n"+
			"         -H \"Authorization: Bearer $(cat %s)\" -H 'Content-Type: application/json' \\\n"+
			"         -d '{\"model\":\"%s\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}'\n",
			shellQuote(p("secrets/agents.key")), initStarterModel)
	case initModeCoordinator:
		fmt.Fprintf(out, "  1. Start the coordinator:\n       tarmac coordinator --config %s\n", shellQuote(p("coordinator.yaml")))
		fmt.Fprintln(out, "  2. Dashboard: http://localhost:8099/")
		fmt.Fprintf(out, "  3. On each GPU node:\n       tarmac init --mode agent --node <node-id> --coordinator-url http://<this-host>:8092\n")
		fmt.Fprintf(out, "     then copy %s over that node's secrets/cluster.key (e.g. with scp).\n", p("secrets/cluster.key"))
		fmt.Fprintf(out, "  4. Models: edit %s (local-llm runs on any node recipe named %q).\n", p("coordinator.yaml"), initStarterRecipe)
	case initModeAgent:
		host := advertisedHost(opts.Node)
		fmt.Fprintf(out, "  1. IMPORTANT: replace %s with the coordinator's secrets/cluster.key\n"+
			"     (the generated one is a placeholder; agents must share the coordinator's key), e.g.:\n"+
			"       scp <coordinator-host>:<config-dir>/secrets/cluster.key %s\n",
			p("secrets/cluster.key"), shellQuote(p("secrets/cluster.key")))
		fmt.Fprintf(out, "  2. Edit %s: set the real llama-server and .gguf paths.\n", recipe)
		fmt.Fprintf(out, "  3. Join the coordinator:\n       tarmac agent --node %s --coordinator %s \\\n"+
			"         --cluster-key %s --recipes %s \\\n"+
			"         --listen 0.0.0.0:8190 --data-addr http://%s:8190 --state %s\n",
			opts.Node, opts.CoordinatorURL, shellQuote(p("secrets/cluster.key")), shellQuote(p("recipes")),
			host, shellQuote(p(filepath.Join("state", "agent-"+opts.Node+".json"))))
		fmt.Fprintf(out, "  4. Dashboard (on the coordinator): %s\n", dashboardURL(opts.CoordinatorURL))
	}
}

// advertisedHost is the hostname the coordinator should dial back on.
func advertisedHost(node string) string {
	if h, err := os.Hostname(); err == nil && strings.TrimSpace(h) != "" {
		return strings.TrimSpace(h)
	}
	return node
}

func dashboardURL(coordURL string) string {
	u, err := url.Parse(coordURL)
	if err != nil || u.Hostname() == "" {
		return "http://localhost:8099/"
	}
	return "http://" + net.JoinHostPort(u.Hostname(), "8099") + "/"
}

// shellQuote quotes p only when it needs it, keeping common paths copy-paste clean.
func shellQuote(p string) string {
	if p != "" && strings.IndexFunc(p, func(r rune) bool {
		return !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || strings.ContainsRune("/._-+:@,=", r))
	}) < 0 {
		return p
	}
	return "'" + strings.ReplaceAll(p, "'", `'\''`) + "'"
}
