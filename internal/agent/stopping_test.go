package agent

import (
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/hwprobe"
	"github.com/danexpo/tarmac/internal/types"
)

func TestStoppingGPUsPreventFalseForeignBusy(t *testing.T) {
	a, err := New(Config{NodeID: "node-test"})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	const pci = "0000:01:00.0"
	a.mu.Lock()
	a.beginStoppingGPUsLocked([]string{pci})
	managed := make(map[string]bool)
	now := time.Now()
	for p, st := range a.stoppingGPUs {
		if st.active > 0 || now.Before(st.until) {
			managed[p] = true
		}
	}
	a.mu.Unlock()

	gpus := []types.GPUState{{PCIAddr: pci, VRAMUsedGB: 28.0, VRAMTotalGB: 32.0}}
	out := hwprobe.ApplyForeignBusy(gpus, managed, 2.0)
	if out[0].ForeignBusy {
		t.Fatalf("expected GPU being stopped to not be flagged foreign_busy")
	}

	// After Stop returns, grace window still protects VRAM-drain phase.
	a.mu.Lock()
	a.endStoppingGPUsLocked([]string{pci})
	st := a.stoppingGPUs[pci]
	a.mu.Unlock()
	if st.active != 0 || !time.Now().Before(st.until) {
		t.Fatalf("expected active=0 and grace window in future, got %+v", st)
	}
}
