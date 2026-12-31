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

	// Also mark the pinned instance as SpeculativeUnused: ttl_s == 0 must STILL prevent reaping.
	eng.mu.Lock()
	st.Nodes["node-cuda"].Instances["inst_v100"].SpeculativeUnused = true
	eng.mu.Unlock()

	reaped := eng.ReapIdle(1800)
	if len(reaped) != 1 || reaped[0] != "node-rocm/qwen4-pc-fnfl" {
		t.Fatalf("expected only non-pinned PC instance reaped (pinned ttl_s=0 survives even if SpeculativeUnused), got %v", reaped)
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

// Agents echo leases back without expiry or restore flags; a heartbeat must not erase the coordinator's copy.
func TestHeartbeatKeepsLeaseExpiry(t *testing.T) {
	now := time.Date(2026, 12, 4, 22, 50, 0, 0, time.UTC)
	st := makeTestFleet(now)
	eng := NewEngine(st, DefaultPolicy())

	grant := func(node string, ttl int) string {
		t.Helper()
		g, err := eng.RequestLease(LeaseRequest{
			NodeID: node, Owner: "dan", Purpose: "eval", GPUCount: 1, TTLSeconds: ttl, RestorePrevious: ttl > 0,
		})
		if err != nil {
			t.Fatalf("RequestLease on %s failed: %v", node, err)
		}
		return g.LeaseID
	}
	timed, open := grant("node-cuda", 60), grant("node-rocm", 0)
	beat := func() {
		for node, id := range map[string]string{"node-cuda": timed, "node-rocm": open} {
			eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
				NodeID: node, GPUs: st.Nodes[node].GPUs,
				ObservedLeases: []types.ObservedLease{{LeaseID: id, Owner: "dan", Purpose: "eval", Active: true}},
			})
		}
	}

	eng.SetNow(now.Add(20 * time.Second))
	beat()
	for _, l := range eng.ListLeases() {
		switch l.ID {
		case timed:
			if !l.ExpiresAt.Equal(now.Add(60*time.Second)) || l.EstRemaining != 40*time.Second || !l.RestorePrevious {
				t.Fatalf("timed lease lost its terms after a heartbeat: %+v", l)
			}
		case open:
			if !l.ExpiresAt.IsZero() || l.EstRemaining != 0 {
				t.Fatalf("lease without a TTL gained an expiry: %+v", l)
			}
		}
	}
	if exp := eng.ReapExpiredLeases(); len(exp) != 0 {
		t.Fatalf("expected none expired at +20s, got %v", exp)
	}

	eng.SetNow(now.Add(61 * time.Second))
	beat()
	if exp := eng.ReapExpiredLeases(); len(exp) != 1 || exp[0] != timed {
		t.Fatalf("expected only %s expired at +61s, got %v", timed, exp)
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

func TestColdStartFailureFailsFastAndClearsDesired(t *testing.T) {
	now := time.Date(2026, 12, 8, 14, 0, 0, 0, time.UTC)
	st := NewFleetState(now)
	st.Models["deepseek-xs"] = types.ModelSpec{
		ID:           "deepseek-xs",
		Guaranteed:   types.Envelope{Context: 524288, Vision: true, Tools: true},
		QualityOrder: []string{"deepseek-pc-xs"},
	}
	recipeV1 := types.RecipeSpec{
		Name:  "deepseek-pc-xs",
		Model: "deepseek-xs",
		Capabilities: types.RecipeCapabilities{
			Context: 524288, Vision: true, Tools: true, Slots: 1,
		},
		Requires: types.RecipeRequires{
			Devices: []string{"0000:0c:00.0", "0000:0f:00.0"}, Backend: "rocm", MinFreeVRAMGB: 14, RAMGB: 64,
		},
		Priors: types.RecipePriors{ColdLoadS: 42, PrefillTPS: 720, DecodeTPS: 29},
		Lifecycle: types.LifecycleSpec{
			Driver:       "systemd-scope",
			Command:      []string{"/usr/bin/python3", "server.py"},
			SystemdProps: []string{"MemoryMax=115G", "WorkingDirectory=/bad"},
		},
	}
	eng := NewEngine(st, DefaultPolicy())

	// Initial heartbeat registers node & recipe.
	eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID: "node-rocm",
		Host:   types.HostState{RAMTotalGB: 128, RAMAvailGB: 100, RAMHeadroomGB: 8},
		GPUs: []types.GPUState{
			{PCIAddr: "0000:0c:00.0", BackendIndex: 0, Backend: "rocm", VRAMTotalGB: 16},
			{PCIAddr: "0000:0f:00.0", BackendIndex: 1, Backend: "rocm", VRAMTotalGB: 16},
		},
		AvailableRecipes: map[string]types.RecipeSpec{"deepseek-pc-xs": recipeV1},
	})

	// Submit a request -> ActionStartAndRoute and queued waiter.
	plan := eng.Submit(types.Request{
		ID:              "req-xs-1",
		Arrival:         now,
		RequestedModel:  "deepseek-xs",
		Priority:        types.PriorityAgent,
		EstPromptTokens: 2048,
	})
	if plan.Action != types.ActionStartAndRoute {
		t.Fatalf("expected ActionStartAndRoute, got %s (%s)", plan.Action, plan.RejectReason)
	}
	dsBefore := eng.DesiredState("node-rocm")
	if len(dsBefore.Instances) != 1 || dsBefore.Instances[0].Recipe != "deepseek-pc-xs" {
		t.Fatalf("expected deepseek-pc-xs in desired state, got %+v", dsBefore.Instances)
	}

	waitDone := make(chan types.Plan, 1)
	go func() {
		p, err := eng.Wait(context.Background(), "req-xs-1")
		if err == nil {
			waitDone <- p
		}
	}()

	// Agent reports InstanceFailed with root error.
	errMsg := "lifecycle: tarmac-inst-deepseek-pc-xs.scope attempt 2/2: exit 1 (Unknown assignment: WorkingDirectory=/bad)"
	dsAfter := eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID: "node-rocm",
		Host:   types.HostState{RAMTotalGB: 128, RAMAvailGB: 100, RAMHeadroomGB: 8},
		GPUs: []types.GPUState{
			{PCIAddr: "0000:0c:00.0", BackendIndex: 0, Backend: "rocm", VRAMTotalGB: 16},
			{PCIAddr: "0000:0f:00.0", BackendIndex: 1, Backend: "rocm", VRAMTotalGB: 16},
		},
		AvailableRecipes: map[string]types.RecipeSpec{"deepseek-pc-xs": recipeV1},
		ObservedInstances: []types.ObservedInstance{
			{
				InstanceID: "inst_deepseek-pc-xs",
				Recipe:     "deepseek-pc-xs",
				Model:      "deepseek-xs",
				Status:     types.InstanceFailed,
				LastError:  errMsg,
			},
		},
	})

	// 1. DesiredState must drop the failed instance so unrelated bumps never retry it.
	if len(dsAfter.Instances) != 0 {
		t.Fatalf("expected failed instance removed from DesiredState, got %+v", dsAfter.Instances)
	}

	// 2. Queued waiter must wake immediately with ActionReject (503) and the root error.
	select {
	case woken := <-waitDone:
		if woken.Action != types.ActionReject || woken.RejectCode != 503 {
			t.Fatalf("expected 503 ActionReject, got action=%s code=%d reason=%q", woken.Action, woken.RejectCode, woken.RejectReason)
		}
		if !strings.Contains(woken.RejectReason, "Unknown assignment: WorkingDirectory=/bad") {
			t.Fatalf("expected root error in RejectReason, got %q", woken.RejectReason)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("queued waiter hung after cold-start failure")
	}

	// 3. StatusSnapshot surfaces both instance LastError and node StartFailures.
	snap := eng.StatusSnapshot()
	if len(snap.Nodes) != 1 || len(snap.Nodes[0].StartFailures) != 1 || !strings.Contains(snap.Nodes[0].StartFailures[0].Error, "Unknown assignment") {
		t.Fatalf("expected StartFailures in StatusSnapshot, got %+v", snap.Nodes)
	}

	// 4. Fixing the recipe and heartbeating clears cooldown immediately.
	recipeV2 := recipeV1
	recipeV2.Lifecycle.WorkingDir = "/srv/maya"
	recipeV2.Lifecycle.SystemdProps = []string{"MemoryMax=115G"}
	eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID: "node-rocm",
		Host:   types.HostState{RAMTotalGB: 128, RAMAvailGB: 100, RAMHeadroomGB: 8},
		GPUs: []types.GPUState{
			{PCIAddr: "0000:0c:00.0", BackendIndex: 0, Backend: "rocm", VRAMTotalGB: 16},
			{PCIAddr: "0000:0f:00.0", BackendIndex: 1, Backend: "rocm", VRAMTotalGB: 16},
		},
		AvailableRecipes: map[string]types.RecipeSpec{"deepseek-pc-xs": recipeV2},
	})
	plan2 := eng.Submit(types.Request{
		ID:              "req-xs-2",
		Arrival:         now.Add(time.Second),
		RequestedModel:  "deepseek-xs",
		Priority:        types.PriorityAgent,
		EstPromptTokens: 2048,
	})
	if plan2.Action != types.ActionStartAndRoute {
		t.Fatalf("expected immediate retry after recipe fix, got %s (%s)", plan2.Action, plan2.RejectReason)
	}
}

func TestColdStartFailureFailsOverToHealthyNode(t *testing.T) {
	now := time.Date(2026, 12, 8, 14, 5, 0, 0, time.UTC)
	st := makeTestFleet(now)
	eng := NewEngine(st, DefaultPolicy())

	// Seed node-rocm and node-cuda with heartbeats (neither warm yet).
	st.Nodes["node-cuda"].Instances = map[string]*types.InstanceState{}
	st.Nodes["node-rocm"].Instances = map[string]*types.InstanceState{}

	// Submit request -> starts whichever cold node scores best first.
	plan := eng.Submit(types.Request{
		ID:              "req-fo-1",
		Arrival:         now,
		RequestedModel:  "qwen4",
		Priority:        types.PriorityAgent,
		EstPromptTokens: 2048,
	})
	if plan.Action != types.ActionStartAndRoute {
		t.Fatalf("expected ActionStartAndRoute, got %s (%s)", plan.Action, plan.RejectReason)
	}
	firstNode := plan.TargetNodeID
	firstRecipe := plan.TargetRecipe
	otherNode := "node-cuda"
	if firstNode == "node-cuda" {
		otherNode = "node-rocm"
	}

	// First node reports startup failure -> drainQueueLocked must automatically fail over to the other node!
	eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID:           firstNode,
		Host:             st.Nodes[firstNode].Host,
		GPUs:             st.Nodes[firstNode].GPUs,
		AvailableRecipes: st.Nodes[firstNode].AvailableRecipes,
		ObservedInstances: []types.ObservedInstance{
			{
				InstanceID: "inst_" + firstRecipe,
				Recipe:     firstRecipe,
				Model:      "qwen4",
				Status:     types.InstanceFailed,
				LastError:  "init failed",
			},
		},
	})

	otherDesired := eng.DesiredState(otherNode)
	if len(otherDesired.Instances) != 1 {
		t.Fatalf("expected automatic failover start on %s, got %+v", otherNode, otherDesired.Instances)
	}
}

func TestEvictionCostPinnedKeepsReloadUndecayed(t *testing.T) {
	now := time.Date(2026, 12, 26, 14, 0, 0, 0, time.UTC)
	st := makeTestFleet(now)
	pol := DefaultPolicy()
	pinnedTTL := 0
	rec := st.Nodes["node-cuda"].AvailableRecipes["qwen4-v100-fnfl"]
	rec.Priors.ColdLoadS = 72
	rec.Lifecycle.TTLS = &pinnedTTL
	st.Nodes["node-cuda"].AvailableRecipes["qwen4-v100-fnfl"] = rec

	inst := &types.InstanceState{
		ID:       "inst_pinned",
		NodeID:   "node-cuda",
		Recipe:   "qwen4-v100-fnfl",
		Model:    "qwen4",
		Status:   types.InstanceReady,
		IdleFor:  45 * time.Minute,
		LastUsed: now.Add(-45 * time.Minute),
	}
	cost := evictCostForInstance(st.Nodes["node-cuda"], inst, now, pol)
	if cost < 71.9 {
		t.Fatalf("expected pinned ttl_s=0 recipe to keep cold_load_s=72 undecayed after 45m idle, got %.2f", cost)
	}
}

func TestColdFallbackTriggersSpeculativeWarmupOnDifferentNode(t *testing.T) {
	now := time.Date(2026, 12, 26, 14, 5, 0, 0, time.UTC)
	st := makeTestFleet(now)
	// Make V100 higher quality (rank 0) with slow cold load (72s), and PC fallback (rank 1) with fast cold load (10s).
	rV100 := st.Nodes["node-cuda"].AvailableRecipes["qwen4-v100-fnfl"]
	rV100.Priors.ColdLoadS = 72
	st.Nodes["node-cuda"].AvailableRecipes["qwen4-v100-fnfl"] = rV100
	rPC := st.Nodes["node-rocm"].AvailableRecipes["qwen4-pc-fnfl"]
	rPC.Priors.ColdLoadS = 10
	st.Nodes["node-rocm"].AvailableRecipes["qwen4-pc-fnfl"] = rPC

	eng := NewEngine(st, DefaultPolicy())
	plan := eng.Submit(types.Request{
		ID:              "req-cold-fb",
		Arrival:         now,
		RequestedModel:  "qwen4",
		Priority:        types.PriorityInteractive,
		EstPromptTokens: 2048,
	})
	if plan.Action != types.ActionStartAndRoute || plan.TargetNodeID != "node-rocm" {
		t.Fatalf("expected cold start on faster PC fallback, got %s %s/%s", plan.Action, plan.TargetNodeID, plan.TargetRecipe)
	}
	if plan.SpeculativeWarmup == nil || plan.SpeculativeWarmup.NodeID != "node-cuda" || plan.SpeculativeWarmup.Recipe != "qwen4-v100-fnfl" {
		t.Fatalf("expected parallel speculative warmup of node-cuda/qwen4-v100-fnfl, got %+v", plan.SpeculativeWarmup)
	}
	// Verify reservation was recorded on node-cuda.
	ds := eng.DesiredState("node-cuda")
	if len(ds.Instances) != 1 || ds.Instances[0].Recipe != "qwen4-v100-fnfl" {
		t.Fatalf("expected node-cuda desired state to include speculative warmup, got %+v", ds.Instances)
	}
}

func TestReconcileKeepWarmFreeCapacityHoldAndBackoff(t *testing.T) {
	now := time.Date(2026, 12, 26, 14, 10, 0, 0, time.UTC)
	st := makeTestFleet(now)
	pinnedTTL := 0
	rV100 := st.Nodes["node-cuda"].AvailableRecipes["qwen4-v100-fnfl"]
	rV100.Lifecycle.Driver = "systemd-scope"
	rV100.Lifecycle.TTLS = &pinnedTTL
	rV100.Lifecycle.KeepWarm = true
	st.Nodes["node-cuda"].AvailableRecipes["qwen4-v100-fnfl"] = rV100

	eng := NewEngine(st, DefaultPolicy())

	// Before first heartbeat (unadopted), ReconcileKeepWarm must do nothing.
	if got := eng.ReconcileKeepWarm(); len(got) != 0 {
		t.Fatalf("expected no keep_warm before node adoption, got %+v", got)
	}

	// Empty heartbeat adopts node-cuda with free GPUs -> ReconcileKeepWarm starts recipe.
	eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID:           "node-cuda",
		Host:             st.Nodes["node-cuda"].Host,
		GPUs:             st.Nodes["node-cuda"].GPUs,
		AvailableRecipes: st.Nodes["node-cuda"].AvailableRecipes,
	})
	warmed := eng.ReconcileKeepWarm()
	if len(warmed) != 1 || warmed[0].NodeID != "node-cuda" || warmed[0].Recipe != "qwen4-v100-fnfl" {
		t.Fatalf("expected keep_warm start on free node-cuda, got %+v", warmed)
	}

	// Mark ready via heartbeat, then manually unload -> keep_warm hold prevents immediate reload.
	eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID:           "node-cuda",
		Host:             st.Nodes["node-cuda"].Host,
		GPUs:             st.Nodes["node-cuda"].GPUs,
		AvailableRecipes: st.Nodes["node-cuda"].AvailableRecipes,
		ObservedInstances: []types.ObservedInstance{
			{
				InstanceID: "inst_qwen4-v100-fnfl",
				Recipe:     "qwen4-v100-fnfl",
				Model:      "qwen4",
				Status:     types.InstanceReady,
				GPUs:       []string{"0000:01:00.0", "0000:02:00.0"},
			},
		},
	})
	if err := eng.UnloadInstance("node-cuda", "inst_qwen4-v100-fnfl"); err != nil {
		t.Fatalf("UnloadInstance: %v", err)
	}
	if got := eng.ReconcileKeepWarm(); len(got) != 0 {
		t.Fatalf("expected manual unload hold to suppress immediate keep_warm reload, got %+v", got)
	}

	// A real request clears the manual unload hold.
	eng.Submit(types.Request{
		ID:              "req-lift-hold",
		Arrival:         now.Add(time.Minute),
		RequestedModel:  "qwen4",
		PinNode:         "node-cuda",
		PinRecipe:       "qwen4-v100-fnfl",
		EstPromptTokens: 1024,
	})

	// Simulate startup failure -> backoff suppresses immediate keep_warm retry.
	eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID:           "node-cuda",
		Host:             st.Nodes["node-cuda"].Host,
		GPUs:             st.Nodes["node-cuda"].GPUs,
		AvailableRecipes: st.Nodes["node-cuda"].AvailableRecipes,
		ObservedInstances: []types.ObservedInstance{
			{
				InstanceID: "inst_qwen4-v100-fnfl",
				Recipe:     "qwen4-v100-fnfl",
				Model:      "qwen4",
				Status:     types.InstanceFailed,
				LastError:  "oom",
			},
		},
	})
	if got := eng.ReconcileKeepWarm(); len(got) != 0 {
		t.Fatalf("expected failure backoff to suppress keep_warm retry, got %+v", got)
	}
}
