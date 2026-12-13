package main

import (
	"bytes"
	"strings"
	"testing"

	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/types"
)

func TestWriteStatusDecodeThroughputFormatting(t *testing.T) {
	t.Run("idle fleet stays clean", func(t *testing.T) {
		snap := scheduler.StatusSnapshot{
			Active:   0,
			QueueLen: 0,
			Nodes: []scheduler.NodeStatusSummary{
				{
					ID:     "node-cuda",
					Health: types.NodeHealthy,
					Host:   types.HostState{RAMAvailGB: 48.0, RAMTotalGB: 64.0},
					Instances: []scheduler.InstanceStatusSummary{
						{
							ID:         "inst_v100",
							Recipe:     "qwen4-v100-fnfl",
							Model:      "qwen4",
							Status:     types.InstanceReady,
							InFlight:   0,
							SlotsTotal: 4,
							DecodeTPS:  286.0,
							PrefillTPS: 6300,
						},
					},
				},
			},
		}

		var buf bytes.Buffer
		writeStatus(&buf, snap)
		out := buf.String()

		if strings.Contains(out, "decode=") {
			t.Fatalf("idle top line should omit decode=, got:\n%s", out)
		}
		if strings.Contains(out, "DEC 0") || strings.Contains(out, "t/s total") {
			t.Fatalf("idle node header should omit DEC summary, got:\n%s", out)
		}
		if strings.Contains(out, "/slot") {
			t.Fatalf("idle instance row should omit /slot suffix, got:\n%s", out)
		}
		if !strings.Contains(out, "0/4") || !strings.Contains(out, "286.0") {
			t.Fatalf("expected idle slots and solo decode speed, got:\n%s", out)
		}
	})

	t.Run("single active slot avoids redundant per-slot label", func(t *testing.T) {
		snap := scheduler.StatusSnapshot{
			Active:         1,
			TotalDecodeTPS: 280.0,
			Nodes: []scheduler.NodeStatusSummary{
				{
					ID:             "node-cuda",
					Health:         types.NodeHealthy,
					Host:           types.HostState{RAMAvailGB: 48.0, RAMTotalGB: 64.0},
					TotalDecodeTPS: 280.0,
					Instances: []scheduler.InstanceStatusSummary{
						{
							ID:                 "inst_v100",
							Recipe:             "qwen4-v100-fnfl",
							Model:              "qwen4",
							Status:             types.InstanceReady,
							InFlight:           1,
							SlotsTotal:         4,
							DecodeTPS:          280.0,
							AggregateDecodeTPS: 280.0,
							PrefillTPS:         6100,
						},
					},
				},
			},
		}

		var buf bytes.Buffer
		writeStatus(&buf, snap)
		out := buf.String()

		if !strings.Contains(out, "decode=280.0 t/s") {
			t.Fatalf("expected fleet decode=280.0 t/s, got:\n%s", out)
		}
		if !strings.Contains(out, "== node-cuda [healthy]  RAM 48.0/64.0 GB avail  DEC 280.0 t/s\n") {
			t.Fatalf("expected clean single-slot node header, got:\n%s", out)
		}
		if strings.Contains(out, "/slot") || strings.Contains(out, "total") {
			t.Fatalf("single-slot output should stay uncluttered, got:\n%s", out)
		}
	})

	t.Run("multi-slot instance distinguishes aggregate and per-slot", func(t *testing.T) {
		snap := scheduler.StatusSnapshot{
			Active:         4,
			TotalDecodeTPS: 400.0,
			Nodes: []scheduler.NodeStatusSummary{
				{
					ID:             "node-cuda",
					Health:         types.NodeHealthy,
					Host:           types.HostState{RAMAvailGB: 42.5, RAMTotalGB: 64.0},
					TotalDecodeTPS: 400.0,
					Instances: []scheduler.InstanceStatusSummary{
						{
							ID:                 "inst_v100",
							Recipe:             "qwen4-v100-fnfl",
							Model:              "qwen4",
							Status:             types.InstanceReady,
							InFlight:           4,
							SlotsTotal:         4,
							DecodeTPS:          100.0,
							AggregateDecodeTPS: 400.0,
							PrefillTPS:         3000,
							CachedSessions:     4,
						},
					},
				},
			},
		}

		var buf bytes.Buffer
		writeStatus(&buf, snap)
		out := buf.String()

		for _, want := range []string{
			"decode=400.0 t/s",
			"== node-cuda [healthy]  RAM 42.5/64.0 GB avail  DEC 400.0 t/s total",
			"4/4",
			"400.0 (100.0/slot)",
		} {
			if !strings.Contains(out, want) {
				t.Errorf("expected %q in status output, got:\n%s", want, out)
			}
		}
	})

	t.Run("multiple active instances sum on node header and fall back when aggregate fields omitted", func(t *testing.T) {
		// Simulates talking to an older coordinator that only sends per-slot DecodeTPS.
		snap := scheduler.StatusSnapshot{
			Active: 3,
			Nodes: []scheduler.NodeStatusSummary{
				{
					ID:     "node-cuda",
					Health: types.NodeHealthy,
					Instances: []scheduler.InstanceStatusSummary{
						{
							ID:         "inst_a",
							Recipe:     "qwen4-v100-fnfl",
							Model:      "qwen4",
							Status:     types.InstanceReady,
							InFlight:   2,
							SlotsTotal: 4,
							DecodeTPS:  100.0,
							PrefillTPS: 3000,
						},
						{
							ID:         "inst_b",
							Recipe:     "small-helper",
							Model:      "helper",
							Status:     types.InstanceReady,
							InFlight:   1,
							SlotsTotal: 2,
							DecodeTPS:  80.0,
							PrefillTPS: 1500,
						},
					},
				},
			},
		}

		var buf bytes.Buffer
		writeStatus(&buf, snap)
		out := buf.String()

		for _, want := range []string{
			"decode=280.0 t/s",
			"== node-cuda [healthy]  DEC 280.0 t/s total",
			"200.0 (100.0/slot)",
			"1/2",
			"80.0",
		} {
			if !strings.Contains(out, want) {
				t.Errorf("expected %q in fallback status output, got:\n%s", want, out)
			}
		}
		if strings.Contains(out, "80.0 (") {
			t.Errorf("1-slot instance row should not show per-slot parenthetical, got:\n%s", out)
		}
	})
}
