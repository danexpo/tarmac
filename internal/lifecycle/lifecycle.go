// Package lifecycle starts, stops and watches recipe engines for the tarmac
// node agent, and runs CLI leases inside their own systemd scopes.
//
// Drivers:
//   - systemd-scope: the agent runs the recipe command via
//     `systemd-run --user --scope --collect --unit=tarmac-inst-<recipe>.scope`.
//     The engine lives in its own cgroup, so an agent restart does not kill it;
//     StateStore.ReAdopt picks it up again.
//   - systemd-unit: `systemctl --user start <unit>` for an existing unit. A unit
//     written "system:<name>" uses the system manager instead of --user.
//     Recipe env cannot be passed to an existing unit and is ignored.
//   - process: the agent spawns the recipe command directly (no systemd) in a
//     new process group, on Linux, macOS or Windows. The Handle records the
//     PID and its start-time signature, so ReAdopt after an agent restart
//     never adopts (or kills) an unrelated process that reused the PID. Stop
//     sends SIGTERM to the group (CTRL_BREAK on Windows), waits up to
//     Manager.StopTimeout, then SIGKILLs the group.
//   - external: the engine is managed elsewhere; the agent only polls health.
//
// ${PORT} and ${GPU_INDICES} (comma-joined backend device indices) are
// expanded in the command, env, systemd props, unit, health/telemetry URLs and
// protocol upstream.
package lifecycle

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

// Lifecycle drivers.
const (
	DriverSystemdScope = "systemd-scope"
	DriverSystemdUnit  = "systemd-unit"
	DriverExternal     = "external"
	DriverProcess      = "process"
)

// Defaults for Manager fields left at zero.
const (
	DefaultRetryDelay    = 5 * time.Second
	DefaultPollInterval  = 500 * time.Millisecond
	DefaultHealthTimeout = 120 * time.Second
)

var (
	// ErrUnitActive is returned when Start finds the instance's unit already running.
	ErrUnitActive = errors.New("lifecycle: unit already active")
	// ErrEngineDied is returned when the engine exits before its health check passes.
	ErrEngineDied = errors.New("lifecycle: engine exited before becoming healthy")
	// ErrHealthTimeout is returned when the health check does not pass in time.
	ErrHealthTimeout = errors.New("lifecycle: health check timed out")
)

// Handle identifies one running (or adopted) instance. It is persisted by
// StateStore, so it holds only plain data.
type Handle struct {
	InstanceID   string    `json:"instance_id"`
	Recipe       string    `json:"recipe"`
	Driver       string    `json:"driver"`
	UnitName     string    `json:"unit_name,omitempty"`
	SystemUnit   bool      `json:"system_unit,omitempty"` // systemd-unit in the system manager
	Port         int       `json:"port,omitempty"`
	GPUs         []string  `json:"gpus,omitempty"`
	StartedAt    time.Time `json:"started_at"`
	UpstreamURL  string    `json:"upstream_url,omitempty"`
	HealthURL    string    `json:"health_url,omitempty"`
	TelemetryURL string    `json:"telemetry_url,omitempty"`
	PID          int       `json:"pid,omitempty"`
	// PIDStart is the process start-time signature (process driver), checked
	// before PID is trusted again.
	PIDStart     string `json:"pid_start,omitempty"`
	StopTimeoutS int    `json:"stop_timeout_s,omitempty"`
}

// StartSpec asks the Manager to start one instance of a recipe.
type StartSpec struct {
	InstanceID string
	Recipe     types.RecipeSpec
	Port       int
	GPUs       []string // PCI addresses, recorded in the Handle
	// GPUIndices are the backend device indices for the GPUs (ROCm / CUDA
	// numbering), used for ${GPU_INDICES} and *_VISIBLE_DEVICES.
	GPUIndices   []int
	HealthClient *http.Client // default: Manager.HealthClient
}

// Manager runs the lifecycle drivers. Configure fields before first use; they
// are not changed afterwards, so one Manager is safe for concurrent use.
type Manager struct {
	Runner        CmdRunner
	RetryDelay    time.Duration // wait between startup retries; default 5s
	PollInterval  time.Duration // health/liveness poll; default 500ms
	HealthTimeout time.Duration // used when the recipe sets no health_timeout_s; default 120s
	HealthClient  *http.Client  // default: 3s timeout client
	SystemdRun    string        // default "systemd-run"
	Systemctl     string        // default "systemctl"
	StopTimeout   time.Duration // process driver: SIGTERM -> SIGKILL grace; default 10s
	// Procs inspects and signals process-driver engines. Default: the Runner
	// when it implements ProcessOps, else OSProcesses.
	Procs ProcessOps
	Now   func() time.Time
}

// NewManager returns a Manager with defaults and the given runner (nil = ExecRunner).
func NewManager(r CmdRunner) *Manager {
	if r == nil {
		r = ExecRunner{}
	}
	return &Manager{Runner: r}
}

func (m *Manager) retryDelay() time.Duration {
	if m.RetryDelay > 0 {
		return m.RetryDelay
	}
	return DefaultRetryDelay
}

func (m *Manager) pollInterval() time.Duration {
	if m.PollInterval > 0 {
		return m.PollInterval
	}
	return DefaultPollInterval
}

func (m *Manager) healthClient(c *http.Client) *http.Client {
	if c != nil {
		return c
	}
	if m.HealthClient != nil {
		return m.HealthClient
	}
	return defaultHealthClient
}

var defaultHealthClient = &http.Client{Timeout: 3 * time.Second}

func (m *Manager) systemdRun() string {
	if m.SystemdRun != "" {
		return m.SystemdRun
	}
	return "systemd-run"
}

func (m *Manager) systemctl() string {
	if m.Systemctl != "" {
		return m.Systemctl
	}
	return "systemctl"
}

func (m *Manager) now() time.Time {
	if m.Now != nil {
		return m.Now()
	}
	return time.Now()
}

var unsafeUnitChars = regexp.MustCompile(`[^A-Za-z0-9_.-]+`)

func sanitizeUnitPart(s string) string {
	s = strings.Trim(unsafeUnitChars.ReplaceAllString(s, "-"), "-.")
	if s == "" {
		return "unnamed"
	}
	return s
}

// InstanceScopeUnit is the deterministic scope name for a recipe's instance.
func InstanceScopeUnit(recipe string) string {
	return "tarmac-inst-" + sanitizeUnitPart(recipe) + ".scope"
}

// LeaseScopeUnit is the deterministic scope name for a CLI lease.
func LeaseScopeUnit(leaseID string) string {
	return "tarmac-lease-" + sanitizeUnitPart(leaseID) + ".scope"
}

// ExpandRecipe returns a deep copy of r with ${PORT} and ${GPU_INDICES}
// substituted.
func ExpandRecipe(r types.RecipeSpec, port int, gpuIndices []int) types.RecipeSpec {
	idx := make([]string, len(gpuIndices))
	for i, v := range gpuIndices {
		idx[i] = strconv.Itoa(v)
	}
	rep := strings.NewReplacer("${PORT}", strconv.Itoa(port), "${GPU_INDICES}", strings.Join(idx, ","))
	expandAll := func(in []string) []string {
		if in == nil {
			return nil
		}
		out := make([]string, len(in))
		for i, s := range in {
			out[i] = rep.Replace(s)
		}
		return out
	}
	out := r
	lc := &out.Lifecycle
	lc.Command = expandAll(r.Lifecycle.Command)
	lc.WorkingDir = rep.Replace(r.Lifecycle.WorkingDir)
	lc.SystemdProps = expandAll(r.Lifecycle.SystemdProps)
	if r.Lifecycle.Env != nil {
		lc.Env = make(map[string]string, len(r.Lifecycle.Env))
		for k, v := range r.Lifecycle.Env {
			lc.Env[k] = rep.Replace(v)
		}
	}
	if r.Lifecycle.TTLS != nil {
		ttl := *r.Lifecycle.TTLS
		lc.TTLS = &ttl
	}
	lc.Unit = rep.Replace(r.Lifecycle.Unit)
	lc.HealthURL = rep.Replace(r.Lifecycle.HealthURL)
	out.Telemetry.URL = rep.Replace(r.Telemetry.URL)
	out.Telemetry.SlotsURL = rep.Replace(r.Telemetry.SlotsURL)
	out.Protocol.Upstream = rep.Replace(r.Protocol.Upstream)
	out.Requires.Files = append([]string(nil), r.Requires.Files...)
	out.Requires.Devices = append([]string(nil), r.Requires.Devices...)
	return out
}

// engineEnv is the recipe env plus the device-visibility variable for the
// recipe's backend, unless the recipe sets it itself. Only the backend's own
// variable is set: HIP also honours CUDA_VISIBLE_DEVICES, and setting both on
// ROCm would filter the device list twice.
func engineEnv(r types.RecipeSpec, gpuIndices []int) map[string]string {
	env := make(map[string]string, len(r.Lifecycle.Env)+2)
	for k, v := range r.Lifecycle.Env {
		env[k] = v
	}
	if len(gpuIndices) == 0 {
		return env
	}
	idx := make([]string, len(gpuIndices))
	for i, v := range gpuIndices {
		idx[i] = strconv.Itoa(v)
	}
	joined := strings.Join(idx, ",")
	setDefault := func(k, v string) {
		if _, ok := env[k]; !ok {
			env[k] = v
		}
	}
	switch r.Requires.Backend {
	case "rocm":
		setDefault("ROCR_VISIBLE_DEVICES", joined)
	case "cuda":
		setDefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID") // match nvidia-smi / hwprobe indices
		setDefault("CUDA_VISIBLE_DEVICES", joined)
	case "vulkan":
		setDefault("GGML_VK_VISIBLE_DEVICES", joined)
	case "sycl":
		setDefault("ONEAPI_DEVICE_SELECTOR", "level_zero:"+joined)
	case "metal", "apple":
		// Apple Silicon has one unified-memory GPU and no visibility variable.
	}
	return env
}

// parseUnit splits "system:<unit>" / "user:<unit>" / "<unit>".
func parseUnit(u string) (name string, system bool) {
	if rest, ok := strings.CutPrefix(u, "system:"); ok {
		return rest, true
	}
	if rest, ok := strings.CutPrefix(u, "user:"); ok {
		return rest, false
	}
	return u, false
}

func (m *Manager) systemctlArgs(system bool, args ...string) []string {
	if system {
		return args
	}
	return append([]string{"--user"}, args...)
}

// Start launches spec's recipe and returns once its health check passes.
func (m *Manager) Start(ctx context.Context, spec StartSpec) (Handle, error) {
	r := ExpandRecipe(spec.Recipe, spec.Port, spec.GPUIndices)
	h := Handle{
		InstanceID:   spec.InstanceID,
		Recipe:       r.Name,
		Driver:       r.Lifecycle.Driver,
		Port:         spec.Port,
		GPUs:         append([]string(nil), spec.GPUs...),
		UpstreamURL:  r.Protocol.Upstream,
		HealthURL:    r.Lifecycle.HealthURL,
		TelemetryURL: r.Telemetry.URL,
		StopTimeoutS: r.Lifecycle.StopTimeoutS,
	}
	timeout := m.HealthTimeout
	if r.Lifecycle.HealthTimeoutS > 0 {
		timeout = time.Duration(r.Lifecycle.HealthTimeoutS) * time.Second
	} else if timeout <= 0 {
		timeout = DefaultHealthTimeout
	}
	client := m.healthClient(spec.HealthClient)

	switch r.Lifecycle.Driver {
	case DriverSystemdScope:
		return m.startScope(ctx, h, r, spec.GPUIndices, client, timeout)
	case DriverSystemdUnit:
		return m.startUnit(ctx, h, r, client, timeout)
	case DriverProcess:
		return m.startProcess(ctx, h, r, spec.GPUIndices, client, timeout)
	case DriverExternal:
		if err := m.waitHealthy(ctx, h.HealthURL, client, timeout, nil); err != nil {
			return Handle{}, fmt.Errorf("lifecycle: external %s: %w", r.Name, err)
		}
		h.StartedAt = m.now()
		return h, nil
	default:
		return Handle{}, fmt.Errorf("lifecycle: recipe %s: unknown driver %q", r.Name, r.Lifecycle.Driver)
	}
}

type exitResult struct {
	code int
	err  error
}

type logTailer interface {
	LogOffset(logName string) int64
	LogTail(logName string, offset int64, maxBytes int) string
}

func (m *Manager) logOffset(logName string) int64 {
	if lt, ok := m.Runner.(logTailer); ok {
		return lt.LogOffset(logName)
	}
	return 0
}

func (m *Manager) logTail(logName string, offset int64) string {
	if lt, ok := m.Runner.(logTailer); ok {
		return lt.LogTail(logName, offset, 4096)
	}
	return ""
}

func (m *Manager) startScope(ctx context.Context, h Handle, r types.RecipeSpec, gpuIndices []int, client *http.Client, timeout time.Duration) (Handle, error) {
	if len(r.Lifecycle.Command) == 0 {
		return Handle{}, fmt.Errorf("lifecycle: recipe %s: systemd-scope needs a command", r.Name)
	}
	h.UnitName = InstanceScopeUnit(r.Name)
	if m.unitActive(ctx, h.UnitName, false) {
		return Handle{}, fmt.Errorf("%w: %s", ErrUnitActive, h.UnitName)
	}
	env := engineEnv(r, gpuIndices)
	args := m.scopeArgs(h.UnitName, r.Lifecycle.WorkingDir, r.Lifecycle.SystemdProps, r.Lifecycle.Command)
	attempts := 1 + max(r.Lifecycle.StartupRetries, 0)

	var lastErr error
	for attempt := 1; attempt <= attempts; attempt++ {
		if attempt > 1 {
			select {
			case <-ctx.Done():
				return Handle{}, ctx.Err()
			case <-time.After(m.retryDelay()):
			}
		}
		logOff := m.logOffset(h.UnitName)
		pid, wait, err := m.Runner.StartBackground(m.systemdRun(), args, env)
		if err != nil {
			return Handle{}, fmt.Errorf("lifecycle: systemd-run %s: %w", h.UnitName, err)
		}
		exited := make(chan exitResult, 1)
		go func() {
			code, err := wait()
			exited <- exitResult{code, err}
		}()
		err = m.waitHealthy(ctx, h.HealthURL, client, timeout, exited)
		if err == nil {
			h.PID = pid
			h.StartedAt = m.now()
			return h, nil
		}
		// Never leave a half-started engine holding the cards.
		stopCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
		_ = m.stopUnit(stopCtx, h.UnitName, false)
		cancel()
		if snippet := m.logTail(h.UnitName, logOff); snippet != "" {
			lastErr = fmt.Errorf("lifecycle: %s attempt %d/%d: %w (%s)", h.UnitName, attempt, attempts, err, snippet)
		} else {
			lastErr = fmt.Errorf("lifecycle: %s attempt %d/%d: %w", h.UnitName, attempt, attempts, err)
		}
		if !errors.Is(err, ErrEngineDied) {
			return Handle{}, lastErr
		}
	}
	return Handle{}, lastErr
}

func (m *Manager) scopeArgs(unit, workingDir string, props, cmd []string) []string {
	args := []string{"--user", "--scope", "--quiet", "--collect", "--unit=" + unit}
	if workingDir != "" {
		args = append(args, "--working-directory="+workingDir)
	}
	for _, p := range props {
		args = append(args, "-p", p)
	}
	args = append(args, "--")
	return append(args, cmd...)
}

func (m *Manager) startUnit(ctx context.Context, h Handle, r types.RecipeSpec, client *http.Client, timeout time.Duration) (Handle, error) {
	unit, system := parseUnit(r.Lifecycle.Unit)
	if unit == "" {
		return Handle{}, fmt.Errorf("lifecycle: recipe %s: systemd-unit needs a unit", r.Name)
	}
	h.UnitName, h.SystemUnit = unit, system
	_, stderr, code, err := m.Runner.Run(ctx, m.systemctl(), m.systemctlArgs(system, "start", unit), nil)
	if err != nil {
		return Handle{}, fmt.Errorf("lifecycle: systemctl start %s: %w", unit, err)
	}
	if code != 0 {
		return Handle{}, fmt.Errorf("lifecycle: systemctl start %s: exit %d: %s", unit, code, strings.TrimSpace(string(stderr)))
	}
	dead := func() bool {
		state := m.unitState(ctx, unit, system)
		return state == "failed" || state == "inactive"
	}
	if err := m.waitHealthyFn(ctx, h.HealthURL, client, timeout, dead); err != nil {
		return Handle{}, fmt.Errorf("lifecycle: %s: %w", unit, err)
	}
	h.StartedAt = m.now()
	return h, nil
}

// waitHealthy polls url until it answers 200. exited, when non-nil, reports
// the engine process exiting, which fails the wait with ErrEngineDied. With no
// url, the engine counts as healthy if it is still running after one poll.
func (m *Manager) waitHealthy(ctx context.Context, url string, client *http.Client, timeout time.Duration, exited <-chan exitResult) error {
	var dead func() bool
	var died exitResult
	if exited != nil {
		dead = func() bool {
			select {
			case died = <-exited:
				return true
			default:
				return false
			}
		}
	}
	err := m.waitHealthyFn(ctx, url, client, timeout, dead)
	if errors.Is(err, ErrEngineDied) && exited != nil {
		if died.err != nil {
			return fmt.Errorf("%w (wait: %v)", ErrEngineDied, died.err)
		}
		return fmt.Errorf("%w (exit %d)", ErrEngineDied, died.code)
	}
	return err
}

func (m *Manager) waitHealthyFn(ctx context.Context, url string, client *http.Client, timeout time.Duration, dead func() bool) error {
	deadline := time.NewTimer(timeout)
	defer deadline.Stop()
	tick := time.NewTicker(m.pollInterval())
	defer tick.Stop()
	if url == "" {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-tick.C:
		}
		if dead != nil && dead() {
			return ErrEngineDied
		}
		return nil
	}
	for {
		if dead != nil && dead() {
			return ErrEngineDied
		}
		if healthOK(ctx, client, url) {
			return nil
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-deadline.C:
			return fmt.Errorf("%w after %s (%s)", ErrHealthTimeout, timeout, url)
		case <-tick.C:
		}
	}
}

func healthOK(ctx context.Context, client *http.Client, url string) bool {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return false
	}
	resp, err := client.Do(req)
	if err != nil {
		return false
	}
	resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}

// unitState returns `systemctl is-active` output ("active", "failed", ...).
func (m *Manager) unitState(ctx context.Context, unit string, system bool) string {
	out, _, _, err := m.Runner.Run(ctx, m.systemctl(), m.systemctlArgs(system, "is-active", unit), nil)
	if err != nil {
		return "unknown"
	}
	return strings.TrimSpace(string(out))
}

func (m *Manager) unitActive(ctx context.Context, unit string, system bool) bool {
	switch m.unitState(ctx, unit, system) {
	case "active", "activating", "reloading":
		return true
	}
	return false
}

// UnitActive reports whether h's systemd unit is running, or for the process
// driver whether its engine process is alive with the recorded start-time
// signature. External handles have no unit and always report true.
func (m *Manager) UnitActive(ctx context.Context, h Handle) bool {
	if h.Driver == DriverProcess {
		return m.processRunning(h)
	}
	if h.Driver == DriverExternal {
		return true
	}
	if h.UnitName == "" {
		return false
	}
	return m.unitActive(ctx, h.UnitName, h.SystemUnit)
}

// stopUnit stops a unit, treating exit 5 (unit not loaded) as success.
func (m *Manager) stopUnit(ctx context.Context, unit string, system bool) error {
	_, stderr, code, err := m.Runner.Run(ctx, m.systemctl(), m.systemctlArgs(system, "stop", unit), nil)
	if err != nil {
		return fmt.Errorf("lifecycle: systemctl stop %s: %w", unit, err)
	}
	if code != 0 && code != 5 {
		return fmt.Errorf("lifecycle: systemctl stop %s: exit %d: %s", unit, code, strings.TrimSpace(string(stderr)))
	}
	return nil
}

// Stop stops the instance. A unit or process that is already gone is not an
// error, and neither is a PID that now belongs to another process (it is left
// alone). External engines are left alone.
func (m *Manager) Stop(ctx context.Context, h Handle) error {
	switch h.Driver {
	case DriverSystemdScope, DriverSystemdUnit:
		if h.UnitName == "" {
			return fmt.Errorf("lifecycle: stop %s: handle has no unit", h.InstanceID)
		}
		return m.stopUnit(ctx, h.UnitName, h.SystemUnit)
	case DriverProcess:
		if h.PID <= 0 {
			return fmt.Errorf("lifecycle: stop %s: handle has no pid", h.InstanceID)
		}
		return m.stopProcessGroupWithTimeout(ctx, h.PID, h.PIDStart, m.stopTimeoutFor(h.StopTimeoutS))
	case DriverExternal:
		return nil
	default:
		return fmt.Errorf("lifecycle: stop %s: unknown driver %q", h.InstanceID, h.Driver)
	}
}

// IsAlive reports whether the instance's unit (systemd drivers) or process
// (process driver) is running and its health URL, if any, answers 200.
func (m *Manager) IsAlive(ctx context.Context, h Handle) bool {
	if !m.UnitActive(ctx, h) {
		return false
	}
	if h.HealthURL == "" {
		return true
	}
	return healthOK(ctx, m.healthClient(nil), h.HealthURL)
}

// RunLeaseScope runs cmd inside tarmac-lease-<leaseID>.scope and blocks until
// it exits, returning its exit code. Cancelling ctx stops the scope (killing
// the command) and returns ctx.Err() with the resulting exit code.
func (m *Manager) RunLeaseScope(ctx context.Context, leaseID string, props []string, env map[string]string, cmd []string) (string, int, error) {
	unit := LeaseScopeUnit(leaseID)
	if len(cmd) == 0 {
		return unit, -1, fmt.Errorf("lifecycle: lease %s: empty command", leaseID)
	}
	if m.unitActive(ctx, unit, false) {
		return unit, -1, fmt.Errorf("%w: %s", ErrUnitActive, unit)
	}
	_, wait, err := m.Runner.StartBackground(m.systemdRun(), m.scopeArgs(unit, "", props, cmd), env)
	if err != nil {
		return unit, -1, fmt.Errorf("lifecycle: systemd-run %s: %w", unit, err)
	}
	exited := make(chan exitResult, 1)
	go func() {
		code, err := wait()
		exited <- exitResult{code, err}
	}()
	select {
	case res := <-exited:
		return unit, res.code, res.err
	case <-ctx.Done():
		stopCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
		defer cancel()
		stopErr := m.stopUnit(stopCtx, unit, false)
		select {
		case res := <-exited:
			return unit, res.code, errors.Join(ctx.Err(), stopErr)
		case <-stopCtx.Done():
			return unit, -1, errors.Join(ctx.Err(), stopErr, fmt.Errorf("lifecycle: %s did not exit after stop", unit))
		}
	}
}
