//go:build unix

package lifecycle

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

// These tests run real short-lived `sh` process groups against a fake HTTP
// health endpoint.

func needSh(t *testing.T) string {
	t.Helper()
	sh, err := exec.LookPath("sh")
	if err != nil {
		t.Skip("no sh")
	}
	return sh
}

// markerHealth answers 200 once the marker file exists, else 503.
func markerHealth(t *testing.T, marker string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if _, err := os.Stat(marker); err == nil {
			w.WriteHeader(http.StatusOK)
			return
		}
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func procManager(t *testing.T, logDir string) *Manager {
	t.Helper()
	m := NewManager(ExecRunner{LogDir: logDir})
	m.PollInterval = 20 * time.Millisecond
	m.RetryDelay = 10 * time.Millisecond
	m.HealthTimeout = 5 * time.Second
	m.StopTimeout = 3 * time.Second
	return m
}

func procRecipe(name, health string, cmd ...string) types.RecipeSpec {
	return types.RecipeSpec{
		Name:      name,
		Requires:  types.RecipeRequires{Backend: "cuda", GPUCount: 1},
		Lifecycle: types.LifecycleSpec{Driver: DriverProcess, Command: cmd, HealthURL: health},
	}
}

func osAlive(pid int) bool {
	_, err := OSProcesses{}.Identity(pid)
	return err == nil
}

func waitPIDGone(t *testing.T, pid int) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for osAlive(pid) {
		if time.Now().After(deadline) {
			t.Fatalf("pid %d still alive", pid)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func readPID(t *testing.T, path string) int {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		raw, err := os.ReadFile(path)
		if err == nil {
			if pid, err := strconv.Atoi(strings.TrimSpace(string(raw))); err == nil && pid > 0 {
				return pid
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("no pid in %s", path)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// spawnUnrelated starts a process the Manager did not start, in its own group.
func spawnUnrelated(t *testing.T) *exec.Cmd {
	t.Helper()
	c := exec.Command("sleep", "30")
	c.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := c.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = c.Process.Kill()
		_ = c.Wait()
	})
	return c
}

func TestOSProcessesIdentity(t *testing.T) {
	ops := OSProcesses{}
	a, err := ops.Identity(os.Getpid())
	if err != nil || a == "" {
		t.Fatalf("own identity = %q, %v", a, err)
	}
	b, _ := ops.Identity(os.Getpid())
	if a != b {
		t.Errorf("identity not stable: %q vs %q", a, b)
	}
	if !ops.GroupAlive(syscall.Getpgrp()) {
		t.Error("own process group not alive")
	}
	c := spawnUnrelated(t)
	if s, err := ops.Identity(c.Process.Pid); err != nil || s == a {
		t.Errorf("child identity = %q, %v (own %q)", s, err, a)
	}
	_ = c.Process.Kill()
	_ = c.Wait()
	if _, err := ops.Identity(c.Process.Pid); err == nil {
		t.Error("reaped child still has an identity")
	}
	if ops.GroupAlive(c.Process.Pid) {
		t.Error("reaped child's group still alive")
	}
	if err := ops.SignalGroup(c.Process.Pid, false); err != nil {
		t.Errorf("signal to a gone group: %v", err)
	}
	for _, bad := range []int{0, -1} {
		if _, err := ops.Identity(bad); err == nil {
			t.Errorf("Identity(%d) succeeded", bad)
		}
		if ops.GroupAlive(bad) {
			t.Errorf("GroupAlive(%d) true", bad)
		}
	}
}

func TestProcessDriverStartIsAliveStop(t *testing.T) {
	sh := needSh(t)
	dir := t.TempDir()
	ready, childFile := filepath.Join(dir, "ready"), filepath.Join(dir, "child.pid")
	srv := markerHealth(t, ready)
	logDir := filepath.Join(dir, "logs")
	m := procManager(t, logDir)

	script := `echo "cvd=$CUDA_VISIBLE_DEVICES order=$CUDA_DEVICE_ORDER log=${TARMAC_LOG_NAME:-unset}"
sleep 30 & echo $! > "$1"
touch "$2"
wait`
	r := procRecipe("proc/test 1", srv.URL+"/health", sh, "-c", script, "sh", childFile, ready)
	ctx := context.Background()
	h, err := m.Start(ctx, StartSpec{InstanceID: "i1", Recipe: r, GPUs: []string{"0000:01:00.0"}, GPUIndices: []int{3}})
	if err != nil {
		t.Fatal(err)
	}
	if h.Driver != DriverProcess || h.PID <= 0 || h.PIDStart == "" || h.UnitName != "" || h.StartedAt.IsZero() {
		t.Fatalf("handle = %+v", h)
	}
	child := readPID(t, childFile)
	if !m.IsAlive(ctx, h) || !m.UnitActive(ctx, h) {
		t.Fatal("engine not alive after Start")
	}
	if pg, err := syscall.Getpgid(child); err != nil || pg != h.PID {
		t.Fatalf("child pgid = %d, %v; want leader pid %d", pg, err, h.PID)
	}

	start := time.Now()
	if err := m.Stop(ctx, h); err != nil {
		t.Fatal(err)
	}
	if el := time.Since(start); el > 2*time.Second {
		t.Errorf("graceful stop took %s (SIGTERM should suffice)", el)
	}
	waitPIDGone(t, h.PID)
	waitPIDGone(t, child)
	if m.IsAlive(ctx, h) {
		t.Error("alive after Stop (health still answers 200; process must decide)")
	}
	if err := m.Stop(ctx, h); err != nil {
		t.Errorf("second Stop: %v", err)
	}

	logPath := filepath.Join(logDir, "tarmac-inst-proc-test-1.log")
	raw, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatalf("log: %v", err)
	}
	if got := string(raw); !strings.Contains(got, "cvd=3 order=PCI_BUS_ID log=unset") {
		t.Errorf("log = %q", got)
	}
}

func TestProcessDriverReAdoptAcrossManagers(t *testing.T) {
	sh := needSh(t)
	dir := t.TempDir()
	ready := filepath.Join(dir, "ready")
	srv := markerHealth(t, ready)
	store := NewStateStore(filepath.Join(dir, "state.json"))
	ctx := context.Background()

	m1 := procManager(t, "")
	h, err := m1.Start(ctx, StartSpec{InstanceID: "keep", Recipe: procRecipe("keep", srv.URL, sh, "-c", `touch "$1"; exec sleep 30`, "sh", ready)})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m1.Stop(context.Background(), h) })

	// A record whose PID was recycled by an unrelated process: same PID, other
	// start signature. ReAdopt must drop it without killing that process.
	other := spawnUnrelated(t)
	recycled := Handle{InstanceID: "recycled", Recipe: "x", Driver: DriverProcess, PID: other.Process.Pid, PIDStart: "proc:1"}
	// A record whose process is long gone.
	gone := exec.Command("true")
	if err := gone.Run(); err != nil {
		t.Fatal(err)
	}
	dead := Handle{InstanceID: "dead", Recipe: "y", Driver: DriverProcess, PID: gone.Process.Pid, PIDStart: "proc:1"}

	if err := store.Update(func(st *PersistedState) {
		st.Instances[h.InstanceID] = h
		st.Instances[recycled.InstanceID] = recycled
		st.Instances[dead.InstanceID] = dead
	}); err != nil {
		t.Fatal(err)
	}

	// "Agent restart": a fresh Manager and store reading the same file.
	m2 := procManager(t, "")
	st, err := NewStateStore(store.Path()).ReAdopt(ctx, m2)
	if err != nil {
		t.Fatal(err)
	}
	if len(st.Instances) != 1 {
		t.Fatalf("instances after ReAdopt = %v", st.Instances)
	}
	got, ok := st.Instances["keep"]
	if !ok || got.PID != h.PID || got.PIDStart != h.PIDStart {
		t.Fatalf("adopted = %+v, want %+v", got, h)
	}
	if !osAlive(other.Process.Pid) {
		t.Fatal("ReAdopt killed an unrelated process that reused a PID")
	}
	if m2.IsAlive(ctx, recycled) {
		t.Error("recycled PID reported alive")
	}
	if err := m2.Stop(ctx, recycled); err != nil || !osAlive(other.Process.Pid) {
		t.Fatalf("Stop on recycled PID: err %v, alive %v", err, osAlive(other.Process.Pid))
	}

	if !m2.IsAlive(ctx, got) {
		t.Fatal("adopted engine not alive")
	}
	if err := m2.Stop(ctx, got); err != nil {
		t.Fatal(err)
	}
	waitPIDGone(t, h.PID)
	st, err = store.ReAdopt(ctx, m2)
	if err != nil || len(st.Instances) != 0 {
		t.Fatalf("after stop: %v, %v", st.Instances, err)
	}
}

func TestProcessDriverEarlyCrashRetries(t *testing.T) {
	sh := needSh(t)
	dir := t.TempDir()
	count := filepath.Join(dir, "count")
	srv := markerHealth(t, filepath.Join(dir, "never"))
	m := procManager(t, "")
	r := procRecipe("crash", srv.URL, sh, "-c", `echo x >> "$1"; exit 3`, "sh", count)
	r.Lifecycle.StartupRetries = 2

	start := time.Now()
	_, err := m.Start(context.Background(), StartSpec{InstanceID: "c", Recipe: r})
	if !errors.Is(err, ErrEngineDied) || !strings.Contains(err.Error(), "exit 3") || !strings.Contains(err.Error(), "attempt 3/3") {
		t.Fatalf("err = %v", err)
	}
	if el := time.Since(start); el > 3*time.Second {
		t.Errorf("crash detection took %s", el)
	}
	raw, _ := os.ReadFile(count)
	if n := strings.Count(string(raw), "x"); n != 3 {
		t.Errorf("attempts = %d, want 3", n)
	}
}

func TestProcessDriverEarlyCrashNoHealthURL(t *testing.T) {
	sh := needSh(t)
	m := procManager(t, "")
	m.PollInterval = 200 * time.Millisecond
	_, err := m.Start(context.Background(), StartSpec{InstanceID: "c", Recipe: procRecipe("crash2", "", sh, "-c", "exit 7")})
	if !errors.Is(err, ErrEngineDied) || !strings.Contains(err.Error(), "exit 7") {
		t.Fatalf("err = %v", err)
	}
}

func TestProcessDriverHealthTimeoutKillsGroup(t *testing.T) {
	sh := needSh(t)
	dir := t.TempDir()
	childFile := filepath.Join(dir, "child.pid")
	srv := markerHealth(t, filepath.Join(dir, "never"))
	m := procManager(t, "")
	m.HealthTimeout = 300 * time.Millisecond
	r := procRecipe("slow", srv.URL, sh, "-c", `sleep 30 & echo $! > "$1"; wait`, "sh", childFile)
	r.Lifecycle.StartupRetries = 3 // a timeout is not retried

	_, err := m.Start(context.Background(), StartSpec{InstanceID: "s", Recipe: r})
	if !errors.Is(err, ErrHealthTimeout) || !strings.Contains(err.Error(), "attempt 1/4") {
		t.Fatalf("err = %v", err)
	}
	waitPIDGone(t, readPID(t, childFile))
}

func TestProcessDriverStopEscalatesToSIGKILL(t *testing.T) {
	sh := needSh(t)
	dir := t.TempDir()
	ready, childFile := filepath.Join(dir, "ready"), filepath.Join(dir, "child.pid")
	srv := markerHealth(t, ready)
	m := procManager(t, "")
	m.StopTimeout = 300 * time.Millisecond
	// SIG_IGN for TERM is inherited by the sleep children too.
	script := `trap "" TERM; sleep 30 & echo $! > "$1"; touch "$2"; while :; do sleep 1; done`
	ctx := context.Background()
	h, err := m.Start(ctx, StartSpec{InstanceID: "t", Recipe: procRecipe("stubborn", srv.URL, sh, "-c", script, "sh", childFile, ready)})
	if err != nil {
		t.Fatal(err)
	}
	child := readPID(t, childFile)
	start := time.Now()
	if err := m.Stop(ctx, h); err != nil {
		t.Fatal(err)
	}
	if el := time.Since(start); el < 300*time.Millisecond {
		t.Errorf("stop returned after %s, before the stop timeout", el)
	}
	waitPIDGone(t, h.PID)
	waitPIDGone(t, child)
}

func TestProcessDriverOrphanedGroupStoppedOnReAdopt(t *testing.T) {
	sh := needSh(t)
	dir := t.TempDir()
	ready, childFile := filepath.Join(dir, "ready"), filepath.Join(dir, "child.pid")
	srv := markerHealth(t, ready)
	m := procManager(t, "")
	// The leader exits soon after becoming healthy, leaving its child behind
	// in the same process group (still holding the "GPU").
	script := `sleep 30 & echo $! > "$1"; touch "$2"; sleep 0.3; exit 0`
	ctx := context.Background()
	h, err := m.Start(ctx, StartSpec{InstanceID: "o", Recipe: procRecipe("orphan", srv.URL, sh, "-c", script, "sh", childFile, ready)})
	if err != nil {
		t.Fatal(err)
	}
	child := readPID(t, childFile)
	waitPIDGone(t, h.PID)
	if !osAlive(child) {
		t.Fatal("child should outlive the leader")
	}
	store := NewStateStore(filepath.Join(dir, "state.json"))
	if err := store.Update(func(st *PersistedState) { st.Instances[h.InstanceID] = h }); err != nil {
		t.Fatal(err)
	}
	st, err := store.ReAdopt(ctx, m)
	if err != nil || len(st.Instances) != 0 {
		t.Fatalf("ReAdopt: %v, %v", st.Instances, err)
	}
	waitPIDGone(t, child)
}

func TestProcessDriverStartCancelStopsEngine(t *testing.T) {
	sh := needSh(t)
	dir := t.TempDir()
	ready := filepath.Join(dir, "ready")
	srv := markerHealth(t, ready)
	m := procManager(t, "")
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(150 * time.Millisecond)
		cancel()
	}()
	// Never healthy: cancelling Start must stop the half-started engine.
	_, err := m.Start(ctx, StartSpec{InstanceID: "x", Recipe: procRecipe("cancel", srv.URL, sh, "-c", `echo $$ > "$1"; exec sleep 30`, "sh", filepath.Join(dir, "pid"))})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v", err)
	}
	waitPIDGone(t, readPID(t, filepath.Join(dir, "pid")))
}
