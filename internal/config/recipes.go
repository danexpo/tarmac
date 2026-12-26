package config

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/danexpo/tarmac/internal/types"
)

// Lifecycle drivers.
const (
	DriverSystemdScope = "systemd-scope"
	DriverSystemdUnit  = "systemd-unit"
	DriverExternal     = "external"
	// DriverProcess spawns lifecycle.command directly as a child process group
	// (no systemd); it works on Linux, macOS and Windows.
	DriverProcess = "process"
)

// Backend names a recipe can require. BackendApple is an alias that
// ParseRecipe normalizes to BackendMetal, the backend hwprobe reports for
// Apple Silicon GPUs.
const (
	BackendMetal = "metal"
	BackendApple = "apple"
)

// Telemetry adapters.
const (
	TelemetryLlamaCpp     = "llamacpp"
	TelemetryJSONMetrics  = "json-metrics"
	TelemetryComfyUIQueue = "comfyui-queue"
	TelemetryProxyOnly    = "proxy-only"
)

// Protocol adapters.
const (
	ProtocolLLMAPI          = "llm-api"
	ProtocolHTTPPassthrough = "http-passthrough"
)

// LoadRecipesDir parses every *.yaml / *.yml file directly inside dir (not
// recursive) and returns recipes keyed by name. Duplicate names are an error.
func LoadRecipesDir(dir string) (map[string]types.RecipeSpec, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("read recipes dir: %w", err)
	}
	names := make([]string, 0, len(entries))
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		switch strings.ToLower(filepath.Ext(e.Name())) {
		case ".yaml", ".yml":
			names = append(names, e.Name())
		}
	}
	sort.Strings(names)

	out := make(map[string]types.RecipeSpec, len(names))
	from := make(map[string]string, len(names))
	for _, n := range names {
		path := filepath.Join(dir, n)
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, fmt.Errorf("read recipe: %w", err)
		}
		r, err := ParseRecipe(data)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		if prev, dup := from[r.Name]; dup {
			return nil, fmt.Errorf("%s: recipe %q is already defined in %s", path, r.Name, prev)
		}
		from[r.Name] = path
		out[r.Name] = r
	}
	return out, nil
}

// ParseRecipe decodes and validates one node-local recipe (DESIGN.md §4.3).
// Unknown keys are rejected.
func ParseRecipe(data []byte) (types.RecipeSpec, error) {
	var r types.RecipeSpec
	if err := decodeStrict(data, &r); err != nil {
		return types.RecipeSpec{}, fmt.Errorf("parse recipe: %w", err)
	}
	if err := ValidateRecipe(r); err != nil {
		return types.RecipeSpec{}, err
	}
	r.Requires.Backend = NormalizeBackend(r.Requires.Backend)
	return r, nil
}

// NormalizeBackend maps backend aliases onto the names hwprobe reports:
// "apple" (any case) and "Metal" become "metal". Other values are returned
// unchanged.
func NormalizeBackend(b string) string {
	if strings.EqualFold(b, BackendApple) || strings.EqualFold(b, BackendMetal) {
		return BackendMetal
	}
	return b
}

// ValidateRecipe checks a recipe's structural invariants.
func ValidateRecipe(r types.RecipeSpec) error {
	name := strings.TrimSpace(r.Name)
	if name == "" {
		return errors.New("recipe: name is required")
	}
	if name != r.Name {
		return fmt.Errorf("recipe %q: name has leading or trailing whitespace", r.Name)
	}
	wrap := func(format string, args ...any) error {
		return fmt.Errorf("recipe %q: %s", r.Name, fmt.Sprintf(format, args...))
	}

	hasModel := strings.TrimSpace(r.Model) != ""
	hasService := strings.TrimSpace(r.Service) != ""
	if hasModel == hasService {
		return wrap("exactly one of model or service must be set")
	}

	// Capabilities.
	c := r.Capabilities
	if hasModel && c.Context <= 0 {
		return wrap("capabilities.context must be > 0 for a model recipe")
	}
	if c.Context < 0 || c.MaxPoolContext < 0 || c.Slots < 0 || c.CacheSessions < 0 || c.InteractiveReservedSlots < 0 {
		return wrap("capabilities values must be >= 0")
	}
	if c.InteractiveReservedSlots >= c.EffectiveSlots() && c.InteractiveReservedSlots > 0 {
		return wrap("capabilities.interactive_reserved_slots (%d) must be below slots (%d)", c.InteractiveReservedSlots, c.EffectiveSlots())
	}

	// Requires: explicit devices XOR gpu_count; neither only for CPU / external recipes.
	q := r.Requires
	if q.GPUCount < 0 {
		return wrap("requires.gpu_count must be >= 0")
	}
	hasDevices := len(q.Devices) > 0
	hasCount := q.GPUCount > 0
	switch {
	case hasDevices && hasCount:
		return wrap("requires.devices and requires.gpu_count are mutually exclusive")
	case !hasDevices && !hasCount:
		if r.Lifecycle.Driver != DriverExternal && !strings.EqualFold(q.Backend, "cpu") {
			return wrap("requires.devices or requires.gpu_count is required (omit both only for backend: cpu or driver: external)")
		}
	}
	seenDev := make(map[string]bool, len(q.Devices))
	for _, d := range q.Devices {
		if strings.TrimSpace(d) == "" {
			return wrap("requires.devices contains an empty entry")
		}
		if seenDev[d] {
			return wrap("requires.devices lists %q twice", d)
		}
		seenDev[d] = true
	}
	if q.MinFreeVRAMGB < 0 || q.RAMGB < 0 {
		return wrap("requires.min_free_vram_gb and requires.ram_gb must be >= 0")
	}
	if r.Priors.ColdLoadS < 0 || r.Priors.PrefillTPS < 0 || r.Priors.DecodeTPS < 0 {
		return wrap("priors must be >= 0")
	}

	// Lifecycle.
	l := r.Lifecycle
	switch l.Driver {
	case DriverSystemdScope, DriverProcess:
		if len(l.Command) == 0 {
			return wrap("lifecycle.command is required for driver %s", l.Driver)
		}
	case DriverSystemdUnit:
		if strings.TrimSpace(l.Unit) == "" {
			return wrap("lifecycle.unit is required for driver %s", l.Driver)
		}
		if strings.TrimSpace(l.WorkingDir) != "" {
			return wrap("lifecycle.working_dir is not supported for driver %s (set WorkingDirectory in the systemd unit instead)", l.Driver)
		}
	case DriverExternal:
		if strings.TrimSpace(l.WorkingDir) != "" {
			return wrap("lifecycle.working_dir is not supported for driver %s", l.Driver)
		}
	default:
		return wrap("lifecycle.driver %q is invalid (want %s, %s, %s, or %s)", l.Driver, DriverSystemdScope, DriverSystemdUnit, DriverProcess, DriverExternal)
	}
	if l.Driver == DriverSystemdScope {
		if err := validateSystemdScopeProps(l.SystemdProps); err != nil {
			return wrap("%v", err)
		}
	}
	if l.StartupRetries < 0 || l.HealthTimeoutS < 0 || l.StopTimeoutS < 0 || (l.TTLS != nil && *l.TTLS < 0) {
		return wrap("lifecycle startup_retries, health_timeout_s, stop_timeout_s and ttl_s must be >= 0")
	}

	switch r.Telemetry.Adapter {
	case TelemetryLlamaCpp, TelemetryJSONMetrics, TelemetryComfyUIQueue, TelemetryProxyOnly:
	default:
		return wrap("telemetry.adapter %q is invalid (want %s, %s, %s, or %s)", r.Telemetry.Adapter,
			TelemetryLlamaCpp, TelemetryJSONMetrics, TelemetryComfyUIQueue, TelemetryProxyOnly)
	}

	switch r.Protocol.Adapter {
	case ProtocolLLMAPI, ProtocolHTTPPassthrough:
	default:
		return wrap("protocol.adapter %q is invalid (want %s or %s)", r.Protocol.Adapter, ProtocolLLMAPI, ProtocolHTTPPassthrough)
	}
	return nil
}

// nonScopeSystemdProps maps service/exec-only systemd properties (lowercased)
// that `systemd-run --scope -p ...` rejects at runtime, to an optional hint.
var nonScopeSystemdProps = map[string]string{
	"workingdirectory":       "use lifecycle.working_dir instead",
	"execstart":              "use lifecycle.command instead",
	"execstartpre":           "scope units do not support ExecStartPre",
	"execstartpost":          "scope units do not support ExecStartPost",
	"execstop":               "scope units do not support ExecStop",
	"execstoppost":           "scope units do not support ExecStopPost",
	"execreload":             "scope units do not support ExecReload",
	"environment":            "use lifecycle.env instead",
	"environmentfile":        "use lifecycle.env instead",
	"passenvironment":        "use lifecycle.env instead",
	"unsetenvironment":       "wrap command with /usr/bin/env -u instead",
	"user":                   "scope units inherit the caller user",
	"group":                  "scope units inherit the caller group",
	"supplementarygroups":    "scope units do not support SupplementaryGroups",
	"restart":                "use lifecycle.startup_retries instead",
	"restartsec":             "scope units do not support RestartSec",
	"type":                   "scope units do not support service Type",
	"standardoutput":         "tarmac manages scope logs automatically",
	"standarderror":          "tarmac manages scope logs automatically",
	"standardinput":          "scope units do not support StandardInput",
	"rootdirectory":          "scope units do not support RootDirectory",
	"runtimedirectory":       "scope units do not support RuntimeDirectory",
	"statedirectory":         "scope units do not support StateDirectory",
	"cachedirectory":         "scope units do not support CacheDirectory",
	"logsdirectory":          "scope units do not support LogsDirectory",
	"configurationdirectory": "scope units do not support ConfigurationDirectory",
	"umask":                  "scope units do not support UMask",
	"limitnofile":            "scope units do not support LimitNOFILE",
	"limitnproc":             "scope units do not support LimitNPROC",
	"limitmemlock":           "scope units do not support LimitMEMLOCK",
	"limitcore":              "scope units do not support LimitCORE",
	"limitas":                "scope units do not support LimitAS",
	"nice":                   "scope units do not support Nice",
	"oomscoreadjust":         "scope units do not support OOMScoreAdjust",
	"protectsystem":          "scope units do not support ProtectSystem",
	"protecthome":            "scope units do not support ProtectHome",
	"privatetmp":             "scope units do not support PrivateTmp",
	"nonewprivileges":        "scope units do not support NoNewPrivileges",
}

func validateSystemdScopeProps(props []string) error {
	for _, prop := range props {
		key, _, hasEq := strings.Cut(prop, "=")
		key = strings.TrimSpace(key)
		if !hasEq || key == "" {
			return fmt.Errorf("lifecycle.systemd_props entry %q must have Key=Value format", prop)
		}
		if hint, bad := nonScopeSystemdProps[strings.ToLower(key)]; bad {
			return fmt.Errorf("lifecycle.systemd_props %q is not a valid systemd scope property (%s)", key, hint)
		}
	}
	return nil
}
