package lifecycle

import (
	"context"
	"os"
	"os/exec"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

// TestRealSystemdScope starts a throwaway HTTP server in a real user scope,
// checks it, and stops it. Opt-in: TARMAC_REAL_HOST=1 (needs systemd --user
// and python3).
func TestRealSystemdScope(t *testing.T) {
	if os.Getenv("TARMAC_REAL_HOST") == "" {
		t.Skip("set TARMAC_REAL_HOST=1 to use the real systemd --user")
	}
	py, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("no python3")
	}
	m := NewManager(ExecRunner{LogDir: t.TempDir()})
	m.PollInterval = 100 * time.Millisecond
	r := types.RecipeSpec{
		Name: "tarmac-selftest",
		Lifecycle: types.LifecycleSpec{
			Driver:         DriverSystemdScope,
			Command:        []string{py, "-m", "http.server", "--bind", "127.0.0.1", "${PORT}"},
			SystemdProps:   []string{"MemoryMax=256M"},
			HealthURL:      "http://127.0.0.1:${PORT}/",
			HealthTimeoutS: 15,
		},
	}
	ctx := context.Background()
	h, err := m.Start(ctx, StartSpec{InstanceID: "selftest", Recipe: r, Port: 18977})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("handle: %+v", h)
	if !m.IsAlive(ctx, h) {
		t.Error("not alive")
	}
	if err := m.Stop(ctx, h); err != nil {
		t.Fatal(err)
	}
	if m.IsAlive(ctx, h) {
		t.Error("alive after stop")
	}
	if err := m.Stop(ctx, h); err != nil {
		t.Errorf("second stop (exit 5 path): %v", err)
	}
	unit, code, err := m.RunLeaseScope(ctx, "selftest", nil, map[string]string{"X": "7"}, []string{"sh", "-c", "exit $X"})
	if err != nil || code != 7 {
		t.Errorf("lease %s: code %d err %v", unit, code, err)
	}
}
