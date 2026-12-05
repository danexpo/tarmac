package hwprobe

import (
	"context"
	"os"
	"testing"
)

// TestRealHost probes this machine. Opt-in: TARMAC_REAL_HOST=1.
func TestRealHost(t *testing.T) {
	if os.Getenv("TARMAC_REAL_HOST") == "" {
		t.Skip("set TARMAC_REAL_HOST=1 to probe this machine")
	}
	hs, err := ProbeHost(ProbeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("host: %+v", hs)
	gpus, err := ProbeAllGPUs(context.Background(), ProbeConfig{})
	if err != nil {
		t.Error(err)
	}
	for _, g := range gpus {
		t.Logf("gpu: %+v", g)
	}
}
