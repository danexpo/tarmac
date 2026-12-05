package scheduler

import (
	"context"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

func TestDesiredStateReconciliationAndCoordinatorRestartAdoption(t *testing.T) {
	now := time.Date(2026, 12, 4, 22, 30, 0, 0, time.UTC)
	st := NewFleetState(now)
	st.Models["qwen4"] = types.ModelSpec{
		ID: "qwen4", Guaranteed: types.Envelope{Context: 131072, Vision: true, Tools: true},
		QualityOrder: []string{"qwen4-v100-fnfl"},
	}
	eng := NewEngine(st, DefaultPolicy())

	// Simulate coordinator restart: agent sends first heartbeat with an already-running engine & lease!
	desired := eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID:   "svr6800k",
		DataAddr: "http://192.168.1.104:8190",
		Host:     types.HostState{RAMTotalGB: 128, RAMAvailGB: 96, RAMHeadroomGB: 8},
		GPUs: []types.GPUState{
			{PCIAddr: "0000:01:00.0", BackendIndex: 0, Backend: "cuda", VRAMTotalGB: 32, VRAMUsedGB: 24},
			{PCIAddr: "0000:02:00.0", BackendIndex: 1, Backend: "cuda", VRAMTotalGB: 32, VRAMUsedGB: 24},
		},
		AvailableRecipes: map[string]types.RecipeSpec{
			"qwen4-v100-fnfl": {
				Name: "qwen4-v100-fnfl", Model: "qwen4",
				Capabilities: types.RecipeCapabilities{Context: 262144, Vision: true, Tools: true, Slots: 4},
				Requires:     types.RecipeRequires{Devices: []string{"0000:01:00.0", "0000:02:00.0"}, Backend: "cuda", MinFreeVRAMGB: 28, RAMGB: 16},
				Priors:       types.RecipePriors{ColdLoadS: 18, PrefillTPS: 6300, DecodeTPS: 286},
			},
		},
		ObservedInstances: []types.ObservedInstance{
			{
				InstanceID: "inst_qwen4-v100-fnfl", Recipe: "qwen4-v100-fnfl", Model: "qwen4",
				Status: types.InstanceReady, Port: 18100, UpstreamURL: "http://192.168.1.104:8190/proxy/inst_qwen4-v100-fnfl",
				GPUs: []string{"0000:01:00.0", "0000:02:00.0"}, RAMGB: 16, SlotsTotal: 4,
			},
		},
	})

	// Coordinator MUST adopt the running instance into DesiredState rather than killing it!
	if len(desired.Instances) != 1 || desired.Instances[0].Recipe != "qwen4-v100-fnfl" {
		t.Fatalf("expected running instance adopted into DesiredState, got %+v", desired.Instances)
	}

	// UpstreamTarget MUST resolve to agent-proxied UpstreamURL!
	u, _, ok := eng.UpstreamTarget("svr6800k", "qwen4-v100-fnfl")
	if !ok || u != "http://192.168.1.104:8190/proxy/inst_qwen4-v100-fnfl" {
		t.Fatalf("expected agent proxy upstream URL, got ok=%v url=%q", ok, u)
	}

	// Start a WatchDesired long-poll in background, then request a lease with RestorePrevious=true.
	watchDone := make(chan types.DesiredState, 1)
	go func() {
		ds, err := eng.WatchDesired(context.Background(), "svr6800k", desired.Revision)
		if err == nil {
			watchDone <- ds
		}
	}()
	time.Sleep(15 * time.Millisecond)

	grant, err := eng.RequestLease(LeaseRequest{
		NodeID:          "svr6800k",
		Owner:           "clipd",
		Purpose:         "video-clip",
		AllGPUs:         true,
		RestorePrevious: true,
	})
	if err != nil {
		t.Fatalf("RequestLease failed: %v", err)
	}
	if !grant.Ready || len(grant.AllocatedGPUs) != 2 || len(grant.EvictedIdle) != 1 {
		t.Fatalf("unexpected lease grant: %+v", grant)
	}

	select {
	case ds := <-watchDone:
		if len(ds.Instances) != 0 || len(ds.Leases) != 1 {
			t.Fatalf("WatchDesired expected 0 instances and 1 lease, got %+v", ds)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("WatchDesired did not wake on lease mutation")
	}

	// Release lease -> previous qwen4-v100-fnfl recipe MUST be restored into DesiredState!
	restored, err := eng.ReleaseLeaseByID(grant.LeaseID)
	if err != nil {
		t.Fatalf("ReleaseLeaseByID failed: %v", err)
	}
	if len(restored) != 1 || restored[0] != "qwen4-v100-fnfl" {
		t.Fatalf("expected qwen4-v100-fnfl restored, got %v", restored)
	}
	after := eng.DesiredState("svr6800k")
	if len(after.Instances) != 1 || len(after.Leases) != 0 {
		t.Fatalf("expected 1 restored instance and 0 leases, got %+v", after)
	}
}

func TestReapIdleRespectsPinnedAndWarmupUnusedTTL(t *testing.T) {
	now := time.Date(2026, 12, 4, 22, 40, 0, 0, time.UTC)
	st := makeDanFleet(now)
	pinnedTTL := 0
	r := st.Nodes["svr6800k"].AvailableRecipes["qwen4-v100-fnfl"]
	r.Lifecycle.Driver = "systemd-unit"
	r.Lifecycle.TTLS = &pinnedTTL
	st.Nodes["svr6800k"].AvailableRecipes["qwen4-v100-fnfl"] = r

	rPC := st.Nodes["5900xoma"].AvailableRecipes["qwen4-pc-fnfl"]
	rPC.Lifecycle.Driver = "systemd-scope"
	st.Nodes["5900xoma"].AvailableRecipes["qwen4-pc-fnfl"] = rPC

	eng := NewEngine(st, DefaultPolicy())

	// Seed both instances via heartbeat so they're adopted into DesiredState.
	eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID: "svr6800k",
		ObservedInstances: []types.ObservedInstance{
			{InstanceID: "inst_v100", Recipe: "qwen4-v100-fnfl", Model: "qwen4", Status: types.InstanceReady, IdleMS: 7200_000},
		},
	})
	eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID: "5900xoma",
		ObservedInstances: []types.ObservedInstance{
			{InstanceID: "inst_pc", Recipe: "qwen4-pc-fnfl", Model: "qwen4", Status: types.InstanceReady, IdleMS: 2000_000},
		},
	})

	reaped := eng.ReapIdle(1800)
	if len(reaped) != 1 || reaped[0] != "5900xoma/qwen4-pc-fnfl" {
		t.Fatalf("expected only non-pinned PC instance reaped, got %v", reaped)
	}
}
