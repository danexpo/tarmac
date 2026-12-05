package scheduler

import (
	"context"
	"strings"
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
		NodeID:   "node-cuda",
		DataAddr: "http://10.0.0.10:8190",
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
				Status: types.InstanceReady, Port: 18100, UpstreamURL: "http://10.0.0.10:8190/proxy/inst_qwen4-v100-fnfl",
				GPUs: []string{"0000:01:00.0", "0000:02:00.0"}, RAMGB: 16, SlotsTotal: 4,
			},
		},
	})

	// Coordinator MUST adopt the running instance into DesiredState rather than killing it!
	if len(desired.Instances) != 1 || desired.Instances[0].Recipe != "qwen4-v100-fnfl" {
		t.Fatalf("expected running instance adopted into DesiredState, got %+v", desired.Instances)
	}

	// UpstreamTarget MUST resolve to agent-proxied UpstreamURL!
	u, _, ok := eng.UpstreamTarget("node-cuda", "qwen4-v100-fnfl")
	if !ok || u != "http://10.0.0.10:8190/proxy/inst_qwen4-v100-fnfl" {
		t.Fatalf("expected agent proxy upstream URL, got ok=%v url=%q", ok, u)
	}

	// Start a WatchDesired long-poll in background, then request a lease with RestorePrevious=true.
	watchDone := make(chan types.DesiredState, 1)
	go func() {
		ds, err := eng.WatchDesired(context.Background(), "node-cuda", desired.Revision)
		if err == nil {
			watchDone <- ds
		}
	}()
	time.Sleep(15 * time.Millisecond)

	grant, err := eng.RequestLease(LeaseRequest{
		NodeID:          "node-cuda",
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
	after := eng.DesiredState("node-cuda")
	if len(after.Instances) != 1 || len(after.Leases) != 0 {
		t.Fatalf("expected 1 restored instance and 0 leases, got %+v", after)
	}
}

func TestReapIdleRespectsPinnedAndWarmupUnusedTTL(t *testing.T) {
	now := time.Date(2026, 12, 4, 22, 40, 0, 0, time.UTC)
	st := makeTestFleet(now)
	pinnedTTL := 0
	r := st.Nodes["node-cuda"].AvailableRecipes["qwen4-v100-fnfl"]
	r.Lifecycle.Driver = "systemd-unit"
	r.Lifecycle.TTLS = &pinnedTTL
	st.Nodes["node-cuda"].AvailableRecipes["qwen4-v100-fnfl"] = r

	rPC := st.Nodes["node-rocm"].AvailableRecipes["qwen4-pc-fnfl"]
	rPC.Lifecycle.Driver = "systemd-scope"
	st.Nodes["node-rocm"].AvailableRecipes["qwen4-pc-fnfl"] = rPC

	eng := NewEngine(st, DefaultPolicy())

	// Seed both instances via heartbeat so they're adopted into DesiredState.
	eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID: "node-cuda",
		ObservedInstances: []types.ObservedInstance{
			{InstanceID: "inst_v100", Recipe: "qwen4-v100-fnfl", Model: "qwen4", Status: types.InstanceReady, IdleMS: 7200_000},
		},
	})
	eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID: "node-rocm",
		ObservedInstances: []types.ObservedInstance{
			{InstanceID: "inst_pc", Recipe: "qwen4-pc-fnfl", Model: "qwen4", Status: types.InstanceReady, IdleMS: 2000_000},
		},
	})

	reaped := eng.ReapIdle(1800)
	if len(reaped) != 1 || reaped[0] != "node-rocm/qwen4-pc-fnfl" {
		t.Fatalf("expected only non-pinned PC instance reaped, got %v", reaped)
	}
}

func TestReapExpiredLeasesHonorsTTLAndRestoresPrevious(t *testing.T) {
	now := time.Date(2026, 12, 4, 22, 50, 0, 0, time.UTC)
	st := makeTestFleet(now)
	eng := NewEngine(st, DefaultPolicy())

	// Seed a warm instance on node-cuda so RestorePrevious has something to restore.
	eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID: "node-cuda",
		GPUs:   st.Nodes["node-cuda"].GPUs,
		ObservedInstances: []types.ObservedInstance{
			{
				InstanceID: "inst_v100", Recipe: "qwen4-v100-fnfl", Model: "qwen4",
				Status: types.InstanceReady, GPUs: []string{"0000:01:00.0", "0000:02:00.0"},
			},
		},
	})

	// Lease 1: standalone with 60s TTL + RestorePrevious on node-cuda.
	g1, err := eng.RequestLease(LeaseRequest{
		NodeID: "node-cuda", Owner: "dan", Purpose: "manual-test",
		AllGPUs: true, TTLSeconds: 60, RestorePrevious: true,
	})
	if err != nil {
		t.Fatalf("RequestLease g1 failed: %v", err)
	}
	// Lease 2: command-scoped with TTL=0 (never auto-expires) on node-rocm.
	g2, err := eng.RequestLease(LeaseRequest{
		NodeID: "node-rocm", Owner: "dan", Purpose: "long-eval",
		GPUCount: 1, TTLSeconds: 0,
	})
	if err != nil {
		t.Fatalf("RequestLease g2 failed: %v", err)
	}

	// At +30s neither should expire.
	eng.SetNow(now.Add(30 * time.Second))
	if exp := eng.ReapExpiredLeases(); len(exp) != 0 {
		t.Fatalf("expected 0 expired at +30s, got %v", exp)
	}

	// At +65s, g1 MUST expire and restore qwen4-v100-fnfl; g2 (TTL=0) MUST remain active!
	eng.SetNow(now.Add(65 * time.Second))
	exp := eng.ReapExpiredLeases()
	if len(exp) != 1 || exp[0] != g1.LeaseID {
		t.Fatalf("expected only %s expired at +65s, got %v", g1.LeaseID, exp)
	}
	active := eng.ListLeases()
	if len(active) != 1 || active[0].ID != g2.LeaseID {
		t.Fatalf("expected only TTL=0 lease %s still active, got %+v", g2.LeaseID, active)
	}
	ds := eng.DesiredState("node-cuda")
	if len(ds.Instances) != 1 || ds.Instances[0].Recipe != "qwen4-v100-fnfl" {
		t.Fatalf("expected qwen4-v100-fnfl restored after TTL expiry, got %+v", ds.Instances)
	}
}

func TestUnloadRefusesStartingAndStaleHeartbeatCannotRevive(t *testing.T) {
	now := time.Date(2026, 12, 4, 22, 55, 0, 0, time.UTC)
	st := makeTestFleet(now)
	eng := NewEngine(st, DefaultPolicy())

	// Seed a starting instance via heartbeat.
	eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID: "node-cuda",
		GPUs:   st.Nodes["node-cuda"].GPUs,
		ObservedInstances: []types.ObservedInstance{
			{
				InstanceID: "inst_starting", Recipe: "qwen4-v100-fnfl", Model: "qwen4",
				Status: types.InstanceStarting, GPUs: []string{"0000:01:00.0", "0000:02:00.0"},
			},
		},
	})
	if err := eng.UnloadInstance("node-cuda", "inst_starting"); err == nil || !strings.Contains(err.Error(), "starting") {
		t.Fatalf("expected UnloadInstance to refuse starting instance, got %v", err)
	}

	// Mark it ready, then unload it cleanly.
	eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID: "node-cuda",
		GPUs:   st.Nodes["node-cuda"].GPUs,
		ObservedInstances: []types.ObservedInstance{
			{
				InstanceID: "inst_starting", Recipe: "qwen4-v100-fnfl", Model: "qwen4",
				Status: types.InstanceReady, GPUs: []string{"0000:01:00.0", "0000:02:00.0"},
			},
		},
	})
	if err := eng.UnloadInstance("node-cuda", "inst_starting"); err != nil {
		t.Fatalf("UnloadInstance ready failed: %v", err)
	}

	// A stale in-flight heartbeat arriving before the agent finishes stopping must NOT revive it as Ready.
	eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID: "node-cuda",
		GPUs:   st.Nodes["node-cuda"].GPUs,
		ObservedInstances: []types.ObservedInstance{
			{
				InstanceID: "inst_starting", Recipe: "qwen4-v100-fnfl", Model: "qwen4",
				Status: types.InstanceReady, GPUs: []string{"0000:01:00.0", "0000:02:00.0"},
			},
		},
	})
	for _, n := range eng.StatusSnapshot().Nodes {
		if n.ID != "node-cuda" {
			continue
		}
		for _, inst := range n.Instances {
			if inst.ID == "inst_starting" && inst.Status == types.InstanceReady {
				t.Fatalf("stale heartbeat revived unloaded instance as Ready!")
			}
		}
	}
}
