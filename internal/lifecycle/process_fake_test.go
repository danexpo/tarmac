package lifecycle

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

func TestParseProcStat(t *testing.T) {
	// Field 2 with spaces and a ')' inside must not shift the fields.
	line := "4242 (my (weird) cmd) S 1 4242 4242 0 -1 4194560 100 0 0 0 1 2 0 0 20 0 1 0 987654 1234 56 18446744073709551615"
	state, start, err := parseProcStat(line)
	if err != nil || state != 'S' || start != "987654" {
		t.Fatalf("got %c %q %v", state, start, err)
	}
	if st, _, err := parseProcStat("1 (z) Z 0 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 55 0 0"); err != nil || st != 'Z' {
		t.Errorf("zombie: %c %v", st, err)
	}
	for _, bad := range []string{"", "no paren here", "1 (x) S 1 2 3"} {
		if _, _, err := parseProcStat(bad); err == nil {
			t.Errorf("parseProcStat(%q) succeeded", bad)
		}
	}
}

func TestParsePsStatStart(t *testing.T) {
	state, start, err := parsePsStatStart("Ss   Thu Dec  4 10:00:00 2026\n")
	if err != nil || state != "Ss" || start != "Thu Dec 4 10:00:00 2026" {
		t.Fatalf("got %q %q %v", state, start, err)
	}
	if st, _, err := parsePsStatStart("Z+ Fri Dec  5 01:02:03 2026"); err != nil || st != "Z+" {
		t.Errorf("zombie: %q %v", st, err)
	}
	for _, bad := range []string{"", "   ", "S"} {
		if _, _, err := parsePsStatStart(bad); err == nil {
			t.Errorf("parsePsStatStart(%q) succeeded", bad)
		}
	}
}

func TestLogBaseName(t *testing.T) {
	cases := []struct {
		name string
		args []string
		env  map[string]string
		want string
	}{
		{"systemd-run", []string{"--user", "--unit=tarmac-inst-a.scope", "--", "x"}, map[string]string{LogNameEnv: "ignored"}, "tarmac-inst-a.scope"},
		{"/opt/bin/llama-server", []string{"--port", "1"}, map[string]string{LogNameEnv: "tarmac-inst-q"}, "tarmac-inst-q"},
		{"/opt/bin/llama-server", nil, nil, "llama-server"},
		{`C:\llama\llama-server.exe`, nil, nil, "llama-server"},
		{"x", nil, map[string]string{LogNameEnv: "../../etc/passwd"}, "etc-passwd"},
	}
	for _, c := range cases {
		if got := logBaseName(c.name, c.args, c.env); got != c.want {
			t.Errorf("logBaseName(%q, %v, %v) = %q, want %q", c.name, c.args, c.env, got, c.want)
		}
	}
	env := strings.Join(mergeEnv(map[string]string{LogNameEnv: "x", "KEEP": "1"}), "\n")
	if strings.Contains(env, LogNameEnv+"=x") || !strings.Contains(env, "KEEP=1") {
		t.Error("LogNameEnv must be stripped from the child environment, other vars kept")
	}
}

func TestEngineEnvMetal(t *testing.T) {
	for _, b := range []string{"metal", "apple"} {
		r := types.RecipeSpec{Requires: types.RecipeRequires{Backend: b}, Lifecycle: types.LifecycleSpec{Env: map[string]string{"A": "1"}}}
		env := engineEnv(r, []int{0})
		if len(env) != 1 || env["A"] != "1" {
			t.Errorf("%s env = %v, want only the recipe env", b, env)
		}
	}
}

func okServer(t *testing.T) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {}))
	t.Cleanup(srv.Close)
	return srv
}

func fakeProcManager(f *FakeSystemd) *Manager {
	m := NewManager(f)
	m.PollInterval = 5 * time.Millisecond
	m.RetryDelay = time.Millisecond
	m.StopTimeout = 100 * time.Millisecond
	return m
}

func TestFakeProcessDriver(t *testing.T) {
	f := NewFakeSystemd()
	m := fakeProcManager(f)
	srv := okServer(t)
	r := types.RecipeSpec{
		Name:      "mac-q",
		Requires:  types.RecipeRequires{Backend: "metal", GPUCount: 1},
		Lifecycle: types.LifecycleSpec{Driver: DriverProcess, Command: []string{"/bin/llama-server", "--port", "${PORT}"}, HealthURL: srv.URL},
	}
	ctx := context.Background()
	h, err := m.Start(ctx, StartSpec{InstanceID: "m", Recipe: r, Port: 9100, GPUIndices: []int{0}})
	if err != nil {
		t.Fatal(err)
	}
	calls := f.Calls()
	if len(calls) != 1 || calls[0].Name != "/bin/llama-server" || len(calls[0].Args) != 2 || calls[0].Args[1] != "9100" {
		t.Fatalf("calls = %+v (want the command spawned directly, no systemd-run)", calls)
	}
	if calls[0].Env[LogNameEnv] != "tarmac-inst-mac-q" || calls[0].Env["CUDA_VISIBLE_DEVICES"] != "" {
		t.Errorf("env = %v", calls[0].Env)
	}
	if len(f.CallsMatching("systemctl")) != 0 {
		t.Error("process driver called systemctl")
	}
	if h.PID == 0 || h.PIDStart == "" || !m.IsAlive(ctx, h) || !f.PIDAlive(h.PID) {
		t.Fatalf("handle %+v not alive", h)
	}
	if err := m.Stop(ctx, h); err != nil {
		t.Fatal(err)
	}
	if m.IsAlive(ctx, h) || f.PIDAlive(h.PID) {
		t.Error("alive after Stop")
	}
	if err := m.Stop(ctx, h); err != nil {
		t.Errorf("second Stop: %v", err)
	}
	if err := m.Stop(ctx, Handle{InstanceID: "z", Driver: DriverProcess}); err == nil {
		t.Error("Stop without a pid succeeded")
	}
}

func TestFakeProcessDriverEscalation(t *testing.T) {
	f := NewFakeSystemd()
	f.OnStart = func(string, int, []string, map[string]string) FakeProc { return FakeProc{IgnoreTerm: true} }
	m := fakeProcManager(f)
	srv := okServer(t)
	r := types.RecipeSpec{Name: "stubborn", Lifecycle: types.LifecycleSpec{Driver: DriverProcess, Command: []string{"x"}, HealthURL: srv.URL}}
	ctx := context.Background()
	h, err := m.Start(ctx, StartSpec{InstanceID: "s", Recipe: r})
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	if err := m.Stop(ctx, h); err != nil {
		t.Fatal(err)
	}
	if el := time.Since(start); el < m.StopTimeout {
		t.Errorf("forced kill after %s, before StopTimeout %s", el, m.StopTimeout)
	}
	if f.PIDAlive(h.PID) {
		t.Error("still alive after forced kill")
	}
}

func TestFakeProcessDriverCrashAndReAdopt(t *testing.T) {
	f := NewFakeSystemd()
	f.OnStart = func(_ string, attempt int, _ []string, _ map[string]string) FakeProc {
		if attempt == 1 {
			return FakeProc{ExitAfter: time.Millisecond, ExitCode: 134}
		}
		return FakeProc{}
	}
	m := fakeProcManager(f)
	// Healthy only once the second attempt runs, so attempt 1 must be seen dying.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if f.Attempts("tarmac-inst-flaky") < 2 {
			w.WriteHeader(http.StatusServiceUnavailable)
		}
	}))
	defer srv.Close()
	r := types.RecipeSpec{Name: "flaky", Lifecycle: types.LifecycleSpec{Driver: DriverProcess, Command: []string{"x"}, HealthURL: srv.URL}}
	ctx := context.Background()
	if _, err := m.Start(ctx, StartSpec{InstanceID: "f", Recipe: r}); !errors.Is(err, ErrEngineDied) || !strings.Contains(err.Error(), "exit 134") {
		t.Fatalf("no retries: err = %v", err)
	}

	f = NewFakeSystemd()
	f.OnStart = func(_ string, attempt int, _ []string, _ map[string]string) FakeProc {
		if attempt == 1 {
			return FakeProc{ExitAfter: time.Millisecond, ExitCode: 134}
		}
		return FakeProc{}
	}
	m = fakeProcManager(f)
	r.Lifecycle.StartupRetries = 1
	h, err := m.Start(ctx, StartSpec{InstanceID: "f", Recipe: r})
	if err != nil {
		t.Fatalf("retry: %v", err)
	}
	if n := f.Attempts("tarmac-inst-flaky"); n != 2 {
		t.Errorf("attempts = %d, want 2", n)
	}

	store := NewStateStore(filepath.Join(t.TempDir(), "state.json"))
	if err := store.Update(func(st *PersistedState) {
		st.Instances["f"] = h
		st.Instances["stale"] = Handle{InstanceID: "stale", Driver: DriverProcess, PID: 1, PIDStart: "fake:1"}
	}); err != nil {
		t.Fatal(err)
	}
	st, err := store.ReAdopt(ctx, m)
	if err != nil || len(st.Instances) != 1 || st.Instances["f"].PID != h.PID {
		t.Fatalf("ReAdopt = %v, %v", st.Instances, err)
	}
	if err := m.Stop(ctx, h); err != nil {
		t.Fatal(err)
	}
}
