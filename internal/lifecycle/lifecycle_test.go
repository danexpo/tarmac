package lifecycle

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

// healthServer answers 200 on /health once ready is set, 503 before.
type healthServer struct {
	*httptest.Server
	ready atomic.Bool
	hits  atomic.Int64
}

func newHealthServer(t *testing.T) *healthServer {
	t.Helper()
	hs := &healthServer{}
	hs.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hs.hits.Add(1)
		if r.URL.Path != "/health" {
			http.NotFound(w, r)
			return
		}
		if hs.ready.Load() {
			w.WriteHeader(http.StatusOK)
			return
		}
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	t.Cleanup(hs.Close)
	return hs
}

func (hs *healthServer) port(t *testing.T) int {
	t.Helper()
	_, p, err := net.SplitHostPort(hs.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	n, _ := strconv.Atoi(p)
	return n
}

func fastManager(f *FakeSystemd) *Manager {
	m := NewManager(f)
	m.RetryDelay = 10 * time.Millisecond
	m.PollInterval = 5 * time.Millisecond
	return m
}

func qwenRecipe() types.RecipeSpec {
	return types.RecipeSpec{
		Name:     "qwen4-35b/fnfl q4",
		Model:    "qwen4",
		Requires: types.RecipeRequires{Backend: "rocm", GPUCount: 2},
		Lifecycle: types.LifecycleSpec{
			Driver:  DriverSystemdScope,
			Command: []string{"/engines/llama-server", "-m", "/models/q.gguf", "--port", "${PORT}", "--devices", "${GPU_INDICES}"},
			Env: map[string]string{
				"HSA_ENABLE_SDMA": "0",
				"TARMAC_DEVS":     "rocm:${GPU_INDICES}",
			},
			SystemdProps:   []string{"MemoryMax=12G"},
			StartupRetries: 1,
			HealthURL:      "http://127.0.0.1:${PORT}/health",
			HealthTimeoutS: 5,
		},
		Telemetry: types.TelemetrySpec{Adapter: "json-metrics", URL: "http://127.0.0.1:${PORT}/metrics"},
		Protocol:  types.ProtocolSpec{Adapter: "llm-api", Upstream: "http://127.0.0.1:${PORT}"},
	}
}

func TestUnitNames(t *testing.T) {
	cases := map[string]string{
		"qwen4-35b":         "tarmac-inst-qwen4-35b.scope",
		"qwen4-35b/fnfl q4": "tarmac-inst-qwen4-35b-fnfl-q4.scope",
		"flux.2_klein":      "tarmac-inst-flux.2_klein.scope",
		"../../etc":         "tarmac-inst-etc.scope",
		"":                  "tarmac-inst-unnamed.scope",
	}
	for in, want := range cases {
		if got := InstanceScopeUnit(in); got != want {
			t.Errorf("InstanceScopeUnit(%q) = %q, want %q", in, got, want)
		}
	}
	if got := LeaseScopeUnit("lease-7f3a"); got != "tarmac-lease-lease-7f3a.scope" {
		t.Errorf("LeaseScopeUnit = %q", got)
	}
	if got := LeaseScopeUnit("a b;rm -rf"); got != "tarmac-lease-a-b-rm--rf.scope" {
		t.Errorf("LeaseScopeUnit sanitize = %q", got)
	}
}

func TestExpandRecipe(t *testing.T) {
	r := qwenRecipe()
	ttl := 600
	r.Lifecycle.TTLS = &ttl
	r.Lifecycle.Unit = "llama@${PORT}.service"
	x := ExpandRecipe(r, 8131, []int{1, 0})

	wantCmd := []string{"/engines/llama-server", "-m", "/models/q.gguf", "--port", "8131", "--devices", "1,0"}
	if !slices.Equal(x.Lifecycle.Command, wantCmd) {
		t.Errorf("command = %v", x.Lifecycle.Command)
	}
	if x.Lifecycle.Env["TARMAC_DEVS"] != "rocm:1,0" || x.Lifecycle.Env["HSA_ENABLE_SDMA"] != "0" {
		t.Errorf("env = %v", x.Lifecycle.Env)
	}
	if x.Lifecycle.HealthURL != "http://127.0.0.1:8131/health" ||
		x.Telemetry.URL != "http://127.0.0.1:8131/metrics" ||
		x.Protocol.Upstream != "http://127.0.0.1:8131" ||
		x.Lifecycle.Unit != "llama@8131.service" {
		t.Errorf("urls: %q %q %q %q", x.Lifecycle.HealthURL, x.Telemetry.URL, x.Protocol.Upstream, x.Lifecycle.Unit)
	}
	// Deep copy: the original recipe is untouched.
	if r.Lifecycle.Command[4] != "${PORT}" || r.Lifecycle.Env["TARMAC_DEVS"] != "rocm:${GPU_INDICES}" {
		t.Error("ExpandRecipe mutated its input")
	}
	*x.Lifecycle.TTLS = 1
	if *r.Lifecycle.TTLS != 600 {
		t.Error("TTLS pointer shared")
	}
	if got := ExpandRecipe(r, 1, nil).Lifecycle.Command[6]; got != "" {
		t.Errorf("no indices -> %q", got)
	}
}

func TestEngineEnvVisibleDevices(t *testing.T) {
	r := qwenRecipe()
	env := engineEnv(ExpandRecipe(r, 1, []int{1}), []int{1})
	if env["ROCR_VISIBLE_DEVICES"] != "1" {
		t.Errorf("rocm: %v", env)
	}
	if _, ok := env["CUDA_VISIBLE_DEVICES"]; ok {
		t.Error("rocm recipe must not get CUDA_VISIBLE_DEVICES (HIP would filter twice)")
	}
	r.Requires.Backend = "cuda"
	env = engineEnv(r, []int{0, 1})
	if env["CUDA_VISIBLE_DEVICES"] != "0,1" || env["CUDA_DEVICE_ORDER"] != "PCI_BUS_ID" {
		t.Errorf("cuda: %v", env)
	}
	r.Lifecycle.Env["CUDA_VISIBLE_DEVICES"] = "7"
	if env = engineEnv(r, []int{0}); env["CUDA_VISIBLE_DEVICES"] != "7" {
		t.Errorf("recipe override lost: %v", env)
	}
	if env = engineEnv(r, nil); env["CUDA_DEVICE_ORDER"] != "" {
		t.Errorf("no gpus -> no visibility vars: %v", env)
	}
}

func TestStartScopeExpandsAndBecomesHealthy(t *testing.T) {
	hs := newHealthServer(t)
	port := hs.port(t)
	f := NewFakeSystemd()
	f.OnStart = func(unit string, attempt int, cmd []string, env map[string]string) FakeProc {
		hs.ready.Store(true)
		return FakeProc{}
	}
	m := fastManager(f)
	h, err := m.Start(context.Background(), StartSpec{
		InstanceID: "inst-1", Recipe: qwenRecipe(), Port: port,
		GPUs: []string{"0000:0f:00.0", "0000:0c:00.0"}, GPUIndices: []int{1, 0},
	})
	if err != nil {
		t.Fatal(err)
	}
	unit := "tarmac-inst-qwen4-35b-fnfl-q4.scope"
	if h.UnitName != unit || h.Driver != DriverSystemdScope || h.Port != port || h.PID == 0 || h.StartedAt.IsZero() {
		t.Errorf("handle = %+v", h)
	}
	base := "http://127.0.0.1:" + strconv.Itoa(port)
	if h.UpstreamURL != base || h.HealthURL != base+"/health" || h.TelemetryURL != base+"/metrics" {
		t.Errorf("urls = %q %q %q", h.UpstreamURL, h.HealthURL, h.TelemetryURL)
	}
	if !slices.Equal(h.GPUs, []string{"0000:0f:00.0", "0000:0c:00.0"}) {
		t.Errorf("gpus = %v", h.GPUs)
	}

	runs := f.CallsMatching("systemd-run")
	if len(runs) != 1 {
		t.Fatalf("systemd-run calls = %d", len(runs))
	}
	wantArgs := []string{"--user", "--scope", "--quiet", "--collect", "--unit=" + unit, "-p", "MemoryMax=12G", "--",
		"/engines/llama-server", "-m", "/models/q.gguf", "--port", strconv.Itoa(port), "--devices", "1,0"}
	if !slices.Equal(runs[0].Args, wantArgs) {
		t.Errorf("args =\n %v\nwant\n %v", runs[0].Args, wantArgs)
	}
	env := runs[0].Env
	if env["ROCR_VISIBLE_DEVICES"] != "1,0" || env["TARMAC_DEVS"] != "rocm:1,0" || env["HSA_ENABLE_SDMA"] != "0" {
		t.Errorf("env = %v", env)
	}
	if !m.IsAlive(context.Background(), h) {
		t.Error("IsAlive false after start")
	}

	// A second start of the same recipe must not clobber the running scope.
	if _, err := m.Start(context.Background(), StartSpec{InstanceID: "inst-2", Recipe: qwenRecipe(), Port: port}); !errors.Is(err, ErrUnitActive) {
		t.Errorf("double start: %v", err)
	}

	if err := m.Stop(context.Background(), h); err != nil {
		t.Fatal(err)
	}
	if f.Active(unit) || m.IsAlive(context.Background(), h) {
		t.Error("still alive after Stop")
	}
	// Stopping again hits exit 5 (not loaded), which is fine.
	if err := m.Stop(context.Background(), h); err != nil {
		t.Errorf("second stop: %v", err)
	}
}

// ROCm engines sometimes abort while loading; the first attempt dies before
// /health answers and the retry succeeds.
func TestStartScopeRetriesEarlyCrash(t *testing.T) {
	hs := newHealthServer(t)
	f := NewFakeSystemd()
	f.OnStart = func(unit string, attempt int, cmd []string, env map[string]string) FakeProc {
		if attempt == 1 {
			return FakeProc{ExitAfter: 20 * time.Millisecond, ExitCode: 134}
		}
		go func() { time.Sleep(20 * time.Millisecond); hs.ready.Store(true) }()
		return FakeProc{}
	}
	m := fastManager(f)
	start := time.Now()
	h, err := m.Start(context.Background(), StartSpec{InstanceID: "i", Recipe: qwenRecipe(), Port: hs.port(t), GPUIndices: []int{0}})
	if err != nil {
		t.Fatal(err)
	}
	if got := f.Attempts(h.UnitName); got != 2 {
		t.Errorf("attempts = %d, want 2", got)
	}
	if time.Since(start) < m.RetryDelay {
		t.Error("retry did not wait RetryDelay")
	}
	// The dead first attempt was cleaned up with systemctl --user stop before the retry.
	calls := f.Calls()
	stopIdx, secondRunIdx, runs := -1, -1, 0
	for i, c := range calls {
		if c.Name == "systemctl" && slices.Equal(c.Args, []string{"--user", "stop", h.UnitName}) && stopIdx < 0 {
			stopIdx = i
		}
		if c.Name == "systemd-run" {
			runs++
			if runs == 2 {
				secondRunIdx = i
			}
		}
	}
	if stopIdx < 0 || secondRunIdx < 0 || stopIdx > secondRunIdx {
		t.Errorf("cleanup stop at %d, second run at %d", stopIdx, secondRunIdx)
	}
	if !f.Active(h.UnitName) {
		t.Error("retried engine not running")
	}
}

func TestStartScopeGivesUpAfterRetries(t *testing.T) {
	hs := newHealthServer(t)
	f := NewFakeSystemd()
	f.OnStart = func(string, int, []string, map[string]string) FakeProc {
		return FakeProc{ExitAfter: 5 * time.Millisecond, ExitCode: 134}
	}
	m := fastManager(f)
	r := qwenRecipe()
	r.Lifecycle.StartupRetries = 2
	_, err := m.Start(context.Background(), StartSpec{InstanceID: "i", Recipe: r, Port: hs.port(t)})
	if !errors.Is(err, ErrEngineDied) || !strings.Contains(err.Error(), "exit 134") || !strings.Contains(err.Error(), "attempt 3/3") {
		t.Fatalf("err = %v", err)
	}
	unit := InstanceScopeUnit(r.Name)
	if f.Attempts(unit) != 3 || f.Active(unit) {
		t.Errorf("attempts %d active %v", f.Attempts(unit), f.Active(unit))
	}
}

func TestStartScopeHealthTimeoutStopsWithoutRetry(t *testing.T) {
	hs := newHealthServer(t) // never ready
	f := NewFakeSystemd()
	m := fastManager(f)
	m.HealthTimeout = 50 * time.Millisecond
	r := qwenRecipe()
	r.Lifecycle.HealthTimeoutS = 0
	_, err := m.Start(context.Background(), StartSpec{InstanceID: "i", Recipe: r, Port: hs.port(t)})
	if !errors.Is(err, ErrHealthTimeout) {
		t.Fatalf("err = %v", err)
	}
	unit := InstanceScopeUnit(r.Name)
	if f.Attempts(unit) != 1 || f.Active(unit) {
		t.Errorf("hung engine: attempts %d active %v", f.Attempts(unit), f.Active(unit))
	}
}

func TestStartScopeContextCancelStopsEngine(t *testing.T) {
	hs := newHealthServer(t)
	f := NewFakeSystemd()
	m := fastManager(f)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel()
	_, err := m.Start(ctx, StartSpec{InstanceID: "i", Recipe: qwenRecipe(), Port: hs.port(t)})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v", err)
	}
	if f.Active(InstanceScopeUnit(qwenRecipe().Name)) {
		t.Error("engine left running after cancel")
	}
}

func TestStartScopeNoHealthURL(t *testing.T) {
	f := NewFakeSystemd()
	m := fastManager(f)
	r := qwenRecipe()
	r.Lifecycle.HealthURL = ""
	h, err := m.Start(context.Background(), StartSpec{InstanceID: "i", Recipe: r, Port: 9000})
	if err != nil || !m.IsAlive(context.Background(), h) {
		t.Fatalf("err %v alive %v", err, m.IsAlive(context.Background(), h))
	}

	f2 := NewFakeSystemd()
	f2.OnStart = func(string, int, []string, map[string]string) FakeProc {
		return FakeProc{ExitAfter: time.Millisecond, ExitCode: 1}
	}
	r.Lifecycle.StartupRetries = 0
	m2 := fastManager(f2)
	m2.PollInterval = 30 * time.Millisecond
	if _, err := m2.Start(context.Background(), StartSpec{InstanceID: "i", Recipe: r, Port: 9000}); !errors.Is(err, ErrEngineDied) {
		t.Errorf("instant crash without health URL: %v", err)
	}
}

func TestStopIgnoresExit5AndReportsOtherFailures(t *testing.T) {
	f := NewFakeSystemd()
	m := fastManager(f)
	gone := Handle{InstanceID: "x", Driver: DriverSystemdScope, UnitName: "tarmac-inst-gone.scope"}
	if err := m.Stop(context.Background(), gone); err != nil {
		t.Errorf("exit 5 must be ignored: %v", err)
	}
	if c := f.CallsMatching("stop tarmac-inst-gone.scope"); len(c) != 1 || c[0].Args[0] != "--user" {
		t.Errorf("stop call = %+v", c)
	}

	bad := &failingRunner{code: 1}
	m2 := NewManager(bad)
	if err := m2.Stop(context.Background(), gone); err == nil {
		t.Error("exit 1 must be reported")
	}
	if err := m.Stop(context.Background(), Handle{Driver: DriverExternal}); err != nil {
		t.Errorf("external stop: %v", err)
	}
	if len(f.CallsMatching("stop")) != 1 {
		t.Error("external stop must not call systemctl")
	}
	if err := m.Stop(context.Background(), Handle{Driver: "docker"}); err == nil {
		t.Error("unknown driver must error")
	}
}

type failingRunner struct{ code int }

func (r *failingRunner) Run(context.Context, string, []string, map[string]string) ([]byte, []byte, int, error) {
	return nil, []byte("boom"), r.code, nil
}

func (r *failingRunner) StartBackground(string, []string, map[string]string) (int, func() (int, error), error) {
	return 0, nil, errors.New("boom")
}

func TestSystemdUnitDriver(t *testing.T) {
	hs := newHealthServer(t)
	hs.ready.Store(true)
	f := NewFakeSystemd()
	m := fastManager(f)
	r := types.RecipeSpec{
		Name: "comfyui",
		Lifecycle: types.LifecycleSpec{
			Driver:         DriverSystemdUnit,
			Unit:           "comfyui.service",
			HealthURL:      "http://127.0.0.1:${PORT}/health",
			HealthTimeoutS: 2,
		},
		Protocol: types.ProtocolSpec{Adapter: "http-passthrough", Upstream: "http://127.0.0.1:${PORT}"},
	}
	h, err := m.Start(context.Background(), StartSpec{InstanceID: "c", Recipe: r, Port: hs.port(t)})
	if err != nil {
		t.Fatal(err)
	}
	if h.UnitName != "comfyui.service" || h.SystemUnit || !f.Active("comfyui.service") {
		t.Errorf("handle %+v", h)
	}
	if c := f.CallsMatching("start comfyui.service"); len(c) != 1 || !slices.Equal(c[0].Args, []string{"--user", "start", "comfyui.service"}) {
		t.Errorf("start calls %+v", c)
	}
	if len(f.CallsMatching("systemd-run")) != 0 {
		t.Error("systemd-unit must not use systemd-run")
	}
	if !m.IsAlive(context.Background(), h) {
		t.Error("not alive")
	}
	hs.ready.Store(false)
	if m.IsAlive(context.Background(), h) {
		t.Error("alive with failing health")
	}
	if err := m.Stop(context.Background(), h); err != nil || f.Active("comfyui.service") {
		t.Errorf("stop: %v", err)
	}

	// System manager units drop --user.
	r.Lifecycle.Unit = "system:sfnx-flash.service"
	hs.ready.Store(true)
	h, err = m.Start(context.Background(), StartSpec{InstanceID: "s", Recipe: r, Port: hs.port(t)})
	if err != nil || !h.SystemUnit || h.UnitName != "sfnx-flash.service" {
		t.Fatalf("system unit: %+v %v", h, err)
	}
	if c := f.CallsMatching("start sfnx-flash.service"); len(c) != 1 || c[0].Args[0] != "start" {
		t.Errorf("system start call %+v", c)
	}
	if err := m.Stop(context.Background(), h); err != nil {
		t.Fatal(err)
	}
	if c := f.CallsMatching("stop sfnx-flash.service"); len(c) != 1 || c[0].Args[0] != "stop" {
		t.Errorf("system stop call %+v", c)
	}

	// A failing start job is reported.
	f.UnitStartExit = map[string]int{"broken.service": 1}
	r.Lifecycle.Unit = "broken.service"
	if _, err := m.Start(context.Background(), StartSpec{InstanceID: "b", Recipe: r, Port: hs.port(t)}); err == nil || !strings.Contains(err.Error(), "exit 1") {
		t.Errorf("broken unit: %v", err)
	}
}

func TestSystemdUnitDiesWhileLoading(t *testing.T) {
	hs := newHealthServer(t) // never ready
	f := NewFakeSystemd()
	m := fastManager(f)
	r := types.RecipeSpec{Name: "u", Lifecycle: types.LifecycleSpec{
		Driver: DriverSystemdUnit, Unit: "u.service", HealthURL: hs.URL + "/health", HealthTimeoutS: 5,
	}}
	go func() { time.Sleep(20 * time.Millisecond); f.SetActive("u.service", false) }()
	if _, err := m.Start(context.Background(), StartSpec{InstanceID: "u", Recipe: r}); !errors.Is(err, ErrEngineDied) {
		t.Errorf("err = %v", err)
	}
}

func TestExternalDriver(t *testing.T) {
	hs := newHealthServer(t)
	f := NewFakeSystemd()
	m := fastManager(f)
	r := types.RecipeSpec{
		Name:      "sfnx-flash",
		Lifecycle: types.LifecycleSpec{Driver: DriverExternal, HealthURL: hs.URL + "/health", HealthTimeoutS: 5},
		Protocol:  types.ProtocolSpec{Adapter: "llm-api", Upstream: hs.URL},
	}
	go func() { time.Sleep(20 * time.Millisecond); hs.ready.Store(true) }()
	h, err := m.Start(context.Background(), StartSpec{InstanceID: "e", Recipe: r})
	if err != nil {
		t.Fatal(err)
	}
	if h.UnitName != "" || h.UpstreamURL != hs.URL || hs.hits.Load() < 2 {
		t.Errorf("handle %+v hits %d", h, hs.hits.Load())
	}
	if len(f.Calls()) != 0 {
		t.Errorf("external driver ran commands: %+v", f.Calls())
	}
	if !m.IsAlive(context.Background(), h) {
		t.Error("not alive")
	}
	hs.ready.Store(false)
	if m.IsAlive(context.Background(), h) {
		t.Error("alive while unhealthy")
	}
	if err := m.Stop(context.Background(), h); err != nil {
		t.Error(err)
	}

	r.Lifecycle.HealthTimeoutS = 0
	m.HealthTimeout = 30 * time.Millisecond
	if _, err := m.Start(context.Background(), StartSpec{InstanceID: "e", Recipe: r}); !errors.Is(err, ErrHealthTimeout) {
		t.Errorf("timeout: %v", err)
	}
}

func TestUnknownDriver(t *testing.T) {
	m := fastManager(NewFakeSystemd())
	if _, err := m.Start(context.Background(), StartSpec{Recipe: types.RecipeSpec{Name: "x", Lifecycle: types.LifecycleSpec{Driver: "docker"}}}); err == nil {
		t.Error("want error")
	}
	if _, err := m.Start(context.Background(), StartSpec{Recipe: types.RecipeSpec{Name: "x", Lifecycle: types.LifecycleSpec{Driver: DriverSystemdScope}}}); err == nil {
		t.Error("scope without command must error")
	}
	if _, err := m.Start(context.Background(), StartSpec{Recipe: types.RecipeSpec{Name: "x", Lifecycle: types.LifecycleSpec{Driver: DriverSystemdUnit}}}); err == nil {
		t.Error("unit driver without unit must error")
	}
}

func TestRunLeaseScope(t *testing.T) {
	f := NewFakeSystemd()
	var gotCmd []string
	var gotEnv map[string]string
	f.OnStart = func(unit string, attempt int, cmd []string, env map[string]string) FakeProc {
		gotCmd, gotEnv = cmd, env
		return FakeProc{ExitAfter: 10 * time.Millisecond, ExitCode: 3}
	}
	m := fastManager(f)
	unit, code, err := m.RunLeaseScope(context.Background(), "eval-1",
		[]string{"MemoryMax=16G"}, map[string]string{"ROCR_VISIBLE_DEVICES": "0,1"}, []string{"./eval/run.sh", "--all"})
	if err != nil {
		t.Fatal(err)
	}
	if unit != "tarmac-lease-eval-1.scope" || code != 3 {
		t.Errorf("unit %q code %d", unit, code)
	}
	if !slices.Equal(gotCmd, []string{"./eval/run.sh", "--all"}) || gotEnv["ROCR_VISIBLE_DEVICES"] != "0,1" {
		t.Errorf("cmd %v env %v", gotCmd, gotEnv)
	}
	run := f.CallsMatching("systemd-run")[0]
	if !slices.Contains(run.Args, "--unit=tarmac-lease-eval-1.scope") || !slices.Contains(run.Args, "MemoryMax=16G") {
		t.Errorf("args %v", run.Args)
	}
	if f.Active(unit) {
		t.Error("scope still active after command exit")
	}

	// Cancelling the lease kills the command via systemctl stop.
	f.OnStart = nil
	ctx, cancel := context.WithCancel(context.Background())
	go func() { time.Sleep(20 * time.Millisecond); cancel() }()
	unit, code, err = m.RunLeaseScope(ctx, "bench", nil, nil, []string{"./bench.sh"})
	if !errors.Is(err, context.Canceled) || code != 143 || f.Active(unit) {
		t.Errorf("cancel: code %d err %v active %v", code, err, f.Active(unit))
	}

	if _, _, err := m.RunLeaseScope(context.Background(), "x", nil, nil, nil); err == nil {
		t.Error("empty command must error")
	}
	f.SetActive(LeaseScopeUnit("dup"), true)
	if _, _, err := m.RunLeaseScope(context.Background(), "dup", nil, nil, []string{"true"}); !errors.Is(err, ErrUnitActive) {
		t.Errorf("duplicate lease: %v", err)
	}
}

func TestStateStoreSaveLoad(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sub", "agent-state.json")
	s := NewStateStore(path)
	st, err := s.Load()
	if err != nil || len(st.Instances) != 0 || st.Leases == nil {
		t.Fatalf("missing file: %+v %v", st, err)
	}
	started := time.Date(2026, 12, 4, 10, 0, 0, 0, time.UTC)
	st.Instances["i1"] = Handle{InstanceID: "i1", Recipe: "qwen4", Driver: DriverSystemdScope, UnitName: "tarmac-inst-qwen4.scope",
		Port: 8131, GPUs: []string{"0000:0c:00.0"}, StartedAt: started, UpstreamURL: "http://127.0.0.1:8131"}
	st.Leases["l1"] = LeaseRecord{ID: "l1", UnitName: "tarmac-lease-l1.scope", Purpose: "eval", GPUs: []string{"0000:0f:00.0"}, StartedAt: started}
	if err := s.Save(st); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Errorf("mode = %v", info.Mode().Perm())
	}
	entries, _ := os.ReadDir(filepath.Dir(path))
	if len(entries) != 1 {
		t.Errorf("temp files left behind: %v", entries)
	}
	got, err := s.Load()
	if err != nil {
		t.Fatal(err)
	}
	if h := got.Instances["i1"]; h.UnitName != "tarmac-inst-qwen4.scope" || !h.StartedAt.Equal(started) || h.GPUs[0] != "0000:0c:00.0" {
		t.Errorf("instance = %+v", h)
	}
	if got.Leases["l1"].Purpose != "eval" || got.Version != StateVersion || got.UpdatedAt.IsZero() {
		t.Errorf("state = %+v", got)
	}

	if err := s.Update(func(p *PersistedState) { delete(p.Leases, "l1") }); err != nil {
		t.Fatal(err)
	}
	if got, _ := s.Load(); len(got.Leases) != 0 || len(got.Instances) != 1 {
		t.Errorf("after update: %+v", got)
	}

	if err := os.WriteFile(path, []byte(`{"version":99}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Load(); err == nil {
		t.Error("future version must error")
	}
	if err := os.WriteFile(path, []byte(`{nope`), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Load(); err == nil {
		t.Error("corrupt file must error")
	}
}

func TestStateStoreConcurrentUpdates(t *testing.T) {
	s := NewStateStore(filepath.Join(t.TempDir(), "state.json"))
	done := make(chan error, 20)
	for i := range 20 {
		go func() {
			id := "i" + strconv.Itoa(i)
			done <- s.Update(func(p *PersistedState) { p.Instances[id] = Handle{InstanceID: id, Driver: DriverExternal} })
		}()
	}
	for range 20 {
		if err := <-done; err != nil {
			t.Fatal(err)
		}
	}
	if st, _ := s.Load(); len(st.Instances) != 20 {
		t.Errorf("lost updates: %d", len(st.Instances))
	}
}

// An agent restart: the old agent started an engine and a lease, then died.
// The new agent re-adopts the live scopes without stopping them and drops the
// records whose scopes are gone.
func TestReAdoptAfterAgentRestart(t *testing.T) {
	hs := newHealthServer(t)
	hs.ready.Store(true)
	dir := t.TempDir()
	path := filepath.Join(dir, "state.json")

	// Old agent.
	f := NewFakeSystemd()
	old := fastManager(f)
	h, err := old.Start(context.Background(), StartSpec{InstanceID: "live", Recipe: qwenRecipe(), Port: hs.port(t), GPUIndices: []int{0}})
	if err != nil {
		t.Fatal(err)
	}
	store := NewStateStore(path)
	err = store.Update(func(p *PersistedState) {
		p.Instances["live"] = h
		p.Instances["dead"] = Handle{InstanceID: "dead", Recipe: "gone", Driver: DriverSystemdScope, UnitName: InstanceScopeUnit("gone")}
		p.Instances["ext"] = Handle{InstanceID: "ext", Recipe: "sfnx", Driver: DriverExternal, UpstreamURL: "http://node-cuda:8080"}
		p.Instances["unit"] = Handle{InstanceID: "unit", Recipe: "comfy", Driver: DriverSystemdUnit, UnitName: "comfyui.service"}
		p.Leases["l-live"] = LeaseRecord{ID: "l-live", UnitName: LeaseScopeUnit("l-live")}
		p.Leases["l-dead"] = LeaseRecord{ID: "l-dead", UnitName: LeaseScopeUnit("l-dead")}
	})
	if err != nil {
		t.Fatal(err)
	}
	f.SetActive(LeaseScopeUnit("l-live"), true)
	f.SetActive("comfyui.service", true)
	callsBefore := len(f.Calls())

	// New agent process: fresh Manager and StateStore, same systemd.
	m := fastManager(f)
	adopted, err := NewStateStore(path).ReAdopt(context.Background(), m)
	if err != nil {
		t.Fatal(err)
	}
	var ids []string
	for id := range adopted.Instances {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	if !slices.Equal(ids, []string{"ext", "live", "unit"}) {
		t.Errorf("adopted instances = %v", ids)
	}
	if _, ok := adopted.Leases["l-live"]; !ok || len(adopted.Leases) != 1 {
		t.Errorf("adopted leases = %v", adopted.Leases)
	}
	if !f.Active(h.UnitName) || !f.Active("comfyui.service") || !f.Active(LeaseScopeUnit("l-live")) {
		t.Error("ReAdopt stopped a live unit")
	}
	for _, c := range f.Calls()[callsBefore:] {
		if slices.Contains(c.Args, "stop") && (slices.Contains(c.Args, h.UnitName) || slices.Contains(c.Args, "comfyui.service")) {
			t.Errorf("live unit stopped: %+v", c)
		}
		if c.Name == "systemd-run" {
			t.Errorf("ReAdopt started something: %+v", c)
		}
	}
	if !m.IsAlive(context.Background(), adopted.Instances["live"]) {
		t.Error("adopted engine not alive")
	}
	// The pruned state was saved.
	reloaded, err := NewStateStore(path).Load()
	if err != nil || len(reloaded.Instances) != 3 || len(reloaded.Leases) != 1 {
		t.Errorf("saved state: %+v %v", reloaded, err)
	}
	// And the adopted handle can still be stopped by the new agent.
	if err := m.Stop(context.Background(), adopted.Instances["live"]); err != nil || f.Active(h.UnitName) {
		t.Errorf("stop adopted: %v", err)
	}
}

func TestStartScopeWorkingDirFlag(t *testing.T) {
	hs := newHealthServer(t)
	hs.ready.Store(true)
	f := NewFakeSystemd()
	m := fastManager(f)

	r := qwenRecipe()
	r.Lifecycle.WorkingDir = "/srv/engines/maya"
	_, err := m.Start(context.Background(), StartSpec{
		InstanceID: "inst-wd",
		Recipe:     r,
		Port:       hs.port(t),
		GPUs:       []string{"0000:0c:00.0"},
		GPUIndices: []int{0},
	})
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	runs := f.CallsMatching("systemd-run")
	if len(runs) != 1 {
		t.Fatalf("expected 1 systemd-run call, got %d", len(runs))
	}
	wantFlag := "--working-directory=/srv/engines/maya"
	if !slices.Contains(runs[0].Args, wantFlag) {
		t.Fatalf("systemd-run args %v missing %q", runs[0].Args, wantFlag)
	}
	wdIdx := slices.Index(runs[0].Args, wantFlag)
	sepIdx := slices.Index(runs[0].Args, "--")
	if wdIdx < 0 || sepIdx < 0 || wdIdx > sepIdx {
		t.Fatalf("expected %q before '--' in %v", wantFlag, runs[0].Args)
	}
}

func TestExecRunnerLogTailIncludedOnStartupFailure(t *testing.T) {
	logDir := t.TempDir()
	runner := ExecRunner{LogDir: logDir}
	m := NewManager(runner)
	m.RetryDelay = 10 * time.Millisecond
	m.PollInterval = 10 * time.Millisecond

	r := types.RecipeSpec{
		Name:  "broken-proc",
		Model: "test",
		Lifecycle: types.LifecycleSpec{
			Driver:         DriverProcess,
			Command:        []string{"/bin/sh", "-c", "echo 'Unknown assignment: WorkingDirectory=/bad' >&2; exit 1"},
			WorkingDir:     t.TempDir(),
			StartupRetries: 0,
			HealthURL:      "http://127.0.0.1:1/health",
			HealthTimeoutS: 5,
		},
	}
	_, err := m.Start(context.Background(), StartSpec{
		InstanceID: "inst-broken",
		Recipe:     r,
		Port:       18199,
	})
	if err == nil {
		t.Fatal("expected Start to fail")
	}
	if !errors.Is(err, ErrEngineDied) {
		t.Fatalf("expected ErrEngineDied, got %v", err)
	}
	if !strings.Contains(err.Error(), "Unknown assignment: WorkingDirectory=/bad") {
		t.Fatalf("expected log snippet in error, got: %v", err)
	}
}

func TestUnitActiveRejectsEmptyUnitForSystemdDrivers(t *testing.T) {
	m := NewManager(NewFakeSystemd())
	if m.UnitActive(context.Background(), Handle{InstanceID: "i1", Driver: DriverSystemdScope, UnitName: ""}) {
		t.Fatal("expected empty systemd-scope unit name to report inactive")
	}
	if m.UnitActive(context.Background(), Handle{InstanceID: "i2", Driver: DriverSystemdUnit, UnitName: ""}) {
		t.Fatal("expected empty systemd-unit unit name to report inactive")
	}
	if !m.UnitActive(context.Background(), Handle{InstanceID: "i3", Driver: DriverExternal, UnitName: ""}) {
		t.Fatal("expected external driver handle with empty unit name to report active")
	}
}
