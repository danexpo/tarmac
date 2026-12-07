package scheduler

import (
	"fmt"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

func TestAggregateTelemetryDividedPerSlot(t *testing.T) {
	now := time.Date(2026, 12, 7, 15, 30, 0, 0, time.UTC)
	st := makeTestFleet(now)
	eng := NewEngine(st, DefaultPolicy())

	// Register V100 external instance with 4 slots.
	eng.SyncExternalInstance(ExternalSync{
		NodeID:     "node-cuda",
		InstanceID: "ext_v100",
		RecipeName: "qwen4-v100-fnfl",
		Healthy:    true,
		NodeHealth: types.NodeHealthy,
		SlotsTotal: 4,
	})

	// Fill 4 slots so InFlight=4.
	for i := 1; i <= 4; i++ {
		p := eng.Submit(types.Request{
			ID:              fmt.Sprintf("r_%d", i),
			Arrival:         now,
			RequestedModel:  "qwen4-v100",
			Priority:        types.PriorityAgent,
			SessionKey:      fmt.Sprintf("s_%d", i),
			EstPromptTokens: 4000,
		})
		if p.Action != types.ActionRoute {
			t.Fatalf("r_%d expected route, got %s", i, p.Action)
		}
	}

	// Simulate repeated aggregate telemetry polls reporting 295 t/s total across 4 active slots (~73.75 t/s per slot).
	for i := 0; i < 20; i++ {
		eng.SyncExternalInstance(ExternalSync{
			NodeID:     "node-cuda",
			InstanceID: "ext_v100",
			RecipeName: "qwen4-v100-fnfl",
			Healthy:    true,
			NodeHealth: types.NodeHealthy,
			SlotsTotal: 4,
			SlotsBusy:  4,
			DecodeTPS:  295.0,
			PrefillTPS: 3000.0,
		})
	}

	inst := st.Nodes["node-cuda"].Instances["ext_v100"]
	perSlot := inst.Rates.DecodeTPS[types.ConcurrencyBucket(4)]
	if perSlot < 60 || perSlot > 95 {
		t.Fatalf("expected per-slot decode EWMA near ~74 t/s (not aggregate 295 t/s), got %.2f", perSlot)
	}

	// Dashboard Summary.TotalDecodeTPS must still reflect aggregate throughput (perSlot * 4).
	dash := eng.DashboardSnapshot()
	if dash.Summary.TotalDecodeTPS < 240 || dash.Summary.TotalDecodeTPS > 360 {
		t.Fatalf("expected aggregate TotalDecodeTPS near ~295 t/s, got %.2f", dash.Summary.TotalDecodeTPS)
	}

	// Also verify agent heartbeat path divides aggregate DecodeTPS across busy slots.
	eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
		NodeID:   "node-rocm",
		DataAddr: "http://10.0.0.20:8190",
		ObservedInstances: []types.ObservedInstance{
			{
				InstanceID:  "inst_qwen4-pc-fnfl",
				Recipe:      "qwen4-pc-fnfl",
				Model:       "qwen4",
				Status:      types.InstanceReady,
				Port:        18100,
				UpstreamURL: "http://10.0.0.20:8190/proxy/inst_qwen4-pc-fnfl",
				GPUs:        []string{"0000:0f:00.0", "0000:0c:00.0"},
				SlotsTotal:  2,
				SlotsBusy:   2,
				DecodeTPS:   160.0, // 80 t/s per slot across 2 slots
			},
		},
	})
	pcInst := st.Nodes["node-rocm"].Instances["inst_qwen4-pc-fnfl"]
	for i := 0; i < 20; i++ {
		eng.ApplyAgentHeartbeat(types.AgentHeartbeat{
			NodeID:   "node-rocm",
			DataAddr: "http://10.0.0.20:8190",
			ObservedInstances: []types.ObservedInstance{
				{
					InstanceID:  "inst_qwen4-pc-fnfl",
					Recipe:      "qwen4-pc-fnfl",
					Model:       "qwen4",
					Status:      types.InstanceReady,
					Port:        18100,
					UpstreamURL: "http://10.0.0.20:8190/proxy/inst_qwen4-pc-fnfl",
					GPUs:        []string{"0000:0f:00.0", "0000:0c:00.0"},
					SlotsTotal:  2,
					SlotsBusy:   2,
					DecodeTPS:   160.0,
				},
			},
		})
	}
	pcPerSlot := pcInst.Rates.DecodeTPS[2]
	if pcPerSlot < 70 || pcPerSlot > 100 {
		t.Fatalf("expected agent heartbeat per-slot decode EWMA near ~80 t/s, got %.2f", pcPerSlot)
	}
}

func TestLiveQueueWaitReflectsOverrunAndQueueDepth(t *testing.T) {
	now := time.Date(2026, 12, 7, 15, 30, 0, 0, time.UTC)
	st := makeTestFleet(now)

	// V100 has 4 busy turns that overran their initial 3s estimates (running 40s, 70s, 80s, 115s).
	v100 := &types.InstanceState{
		ID:            "inst_v100",
		NodeID:        "node-cuda",
		Recipe:        "qwen4-v100-fnfl",
		Model:         "qwen4",
		Status:        types.InstanceReady,
		AllocatedGPUs: []string{"0000:01:00.0", "0000:02:00.0"},
		SlotsTotal:    4,
		InFlight:      4,
		InFlightTurns: []types.InFlightTurn{
			{RequestID: "a1", StartedAt: now.Add(-115 * time.Second), EstTotalS: 3.0},
			{RequestID: "a2", StartedAt: now.Add(-80 * time.Second), EstTotalS: 3.0},
			{RequestID: "a3", StartedAt: now.Add(-70 * time.Second), EstTotalS: 3.0},
			{RequestID: "a4", StartedAt: now.Add(-40 * time.Second), EstTotalS: 3.0},
		},
		QueuedWaiting: 1, // one request already queued ahead
		LastUsed:      now,
	}
	st.Nodes["node-cuda"].Instances["inst_v100"] = v100

	// PC FNFL is warm & completely idle.
	st.Nodes["node-rocm"].Instances["inst_pc"] = &types.InstanceState{
		ID:            "inst_pc",
		NodeID:        "node-rocm",
		Recipe:        "qwen4-pc-fnfl",
		Model:         "qwen4",
		Status:        types.InstanceReady,
		AllocatedGPUs: []string{"0000:0f:00.0", "0000:0c:00.0"},
		SlotsTotal:    2,
		InFlight:      0,
		LastUsed:      now,
	}

	// Incoming 25K request (even if sticky to V100 with 20K cache) should see ~35s queue wait
	// (2nd shortest overrun turn = 70s*0.5 = 35s) and spill to idle warm PC instead of queuing!
	v100.SessionLRU = []types.SessionCacheEntry{{SessionKey: "sess_q", CachedTokens: 20000, LastUsed: now}}
	st.Sticky["sess_q"] = StickyBinding{NodeID: "node-cuda", InstanceID: "inst_v100", Recipe: "qwen4-v100-fnfl", LastUsed: now}

	plan := Decide(st, types.Request{
		ID:              "req_spill",
		Arrival:         now,
		RequestedModel:  "qwen4",
		Priority:        types.PriorityAgent,
		SessionKey:      "sess_q",
		EstPromptTokens: 25000,
	}, DefaultPolicy())

	var v100Cand types.CandidateExplain
	for _, c := range plan.Explain.Candidates {
		if c.NodeID == "node-cuda" && c.Recipe == "qwen4-v100-fnfl" {
			v100Cand = c
		}
	}
	if v100Cand.QueueWaitS < 30.0 {
		t.Fatalf("expected realistic queue_wait_s >= 30s for 2nd queued request behind 40s-115s overruns, got %.2fs", v100Cand.QueueWaitS)
	}
	if plan.Action != types.ActionRoute || plan.TargetNodeID != "node-rocm" || plan.TargetRecipe != "qwen4-pc-fnfl" {
		t.Fatalf("expected spillover to idle warm node-rocm/qwen4-pc-fnfl, got %s %s/%s (%s)",
			plan.Action, plan.TargetNodeID, plan.TargetRecipe, plan.Explain.Reason)
	}
}

func TestColdStartAntiStealingPreventsOrphaning(t *testing.T) {
	now := time.Date(2026, 12, 7, 15, 26, 14, 0, time.UTC)
	st := makeTestFleet(now)
	st.Nodes["node-cuda"].Instances["inst_v100"] = &types.InstanceState{
		ID:            "inst_v100",
		NodeID:        "node-cuda",
		Recipe:        "qwen4-v100-fnfl",
		Model:         "qwen4",
		Status:        types.InstanceReady,
		AllocatedGPUs: []string{"0000:01:00.0", "0000:02:00.0"},
		SlotsTotal:    4,
		LastUsed:      now,
	}
	eng := NewEngine(st, DefaultPolicy())

	// 4 turns fill all 4 slots on V100.
	for i := 1; i <= 4; i++ {
		p := eng.Submit(types.Request{
			ID:              fmt.Sprintf("lane_%d", i),
			Arrival:         now,
			RequestedModel:  "qwen4",
			Priority:        types.PriorityAgent,
			SessionKey:      fmt.Sprintf("sess_%d", i),
			EstPromptTokens: 25000,
			EstOutputTokens: 2000,
		})
		if p.Action != types.ActionRoute || p.TargetNodeID != "node-cuda" {
			t.Fatalf("lane_%d expected route to node-cuda, got %s %s", i, p.Action, p.TargetNodeID)
		}
	}

	// Advance 45s so all 4 V100 turns have overrun their initial estimates (rem >= 22.5s);
	// lane 5 arrives and triggers cold start on node-rocm/qwen4-pc-fnfl!
	tStart := now.Add(45 * time.Second)
	eng.SetNow(tStart)
	p5 := eng.Submit(types.Request{
		ID:              "lane_5",
		Arrival:         tStart,
		RequestedModel:  "qwen4",
		Priority:        types.PriorityAgent,
		SessionKey:      "sess_5",
		EstPromptTokens: 14000,
	})
	if p5.Action != types.ActionStartAndRoute || p5.TargetNodeID != "node-rocm" || p5.TargetRecipe != "qwen4-pc-fnfl" {
		t.Fatalf("lane_5 expected start_and_route on node-rocm/qwen4-pc-fnfl, got %s %s/%s (%s)",
			p5.Action, p5.TargetNodeID, p5.TargetRecipe, p5.Explain.Reason)
	}

	// 6 seconds later (2s of boot left on PC), lane_1 finishes on V100 (V100 still has 3 active turns!).
	// Anti-stealing MUST hold lane_5 for booting node-rocm instead of stealing it back to busy V100.
	eng.SetNow(tStart.Add(6 * time.Second))
	dispatched := eng.Complete("lane_1", CompletionObs{
		ActualPromptTokens: 25000, ActualOutputTokens: 200, PrefillMS: 4000, DecodeMS: 2000,
	})
	for _, d := range dispatched {
		if d.RequestID == "lane_5" && d.TargetNodeID == "node-cuda" {
			t.Fatalf("lane_5 was stolen onto busy node-cuda while node-rocm was 2s from ready: %+v", d)
		}
	}
	if eng.QueueLen() != 1 {
		t.Fatalf("expected lane_5 still held in queue for booting node-rocm, QueueLen=%d", eng.QueueLen())
	}

	// 2 seconds later, node-rocm reports ready -> lane_5 dispatches immediately onto node-rocm!
	eng.SetNow(tStart.Add(8 * time.Second))
	readyDispatched := eng.MarkInstanceReady("node-rocm", &types.InstanceState{
		ID:            "inst_pc_fnfl",
		Recipe:        "qwen4-pc-fnfl",
		Model:         "qwen4",
		AllocatedGPUs: []string{"0000:0f:00.0", "0000:0c:00.0"},
		SlotsTotal:    2,
	})
	if len(readyDispatched) != 1 || readyDispatched[0].RequestID != "lane_5" || readyDispatched[0].TargetNodeID != "node-rocm" {
		t.Fatalf("expected lane_5 dispatched onto newly ready node-rocm, got %+v", readyDispatched)
	}
}

func TestThroughputModeSpreadsBurstAcrossNodesAndKeepsStickiness(t *testing.T) {
	now := time.Date(2026, 12, 7, 15, 26, 0, 0, time.UTC)
	st := makeTestFleet(now)
	st.Nodes["node-cuda"].Instances["inst_v100"] = &types.InstanceState{
		ID:            "inst_v100",
		NodeID:        "node-cuda",
		Recipe:        "qwen4-v100-fnfl",
		Model:         "qwen4",
		Status:        types.InstanceReady,
		AllocatedGPUs: []string{"0000:01:00.0", "0000:02:00.0"},
		SlotsTotal:    4,
		LastUsed:      now,
	}
	st.Nodes["node-rocm"].Instances["inst_pc"] = &types.InstanceState{
		ID:            "inst_pc",
		NodeID:        "node-rocm",
		Recipe:        "qwen4-pc-fnfl",
		Model:         "qwen4",
		Status:        types.InstanceReady,
		AllocatedGPUs: []string{"0000:0f:00.0", "0000:0c:00.0"},
		SlotsTotal:    2,
		LastUsed:      now,
	}
	// Update PC FNFL pool to 49K (matching production 2-slot Chinook recipe) so two 18K turns fit in parallel.
	pcRec := st.Nodes["node-rocm"].AvailableRecipes["qwen4-pc-fnfl"]
	pcRec.Capabilities.Context = 49152
	pcRec.Capabilities.MaxPoolContext = 49152
	pcRec.Priors.PrefillTPS = 2900
	pcRec.Priors.DecodeTPS = 220
	st.Nodes["node-rocm"].AvailableRecipes["qwen4-pc-fnfl"] = pcRec

	pol := DefaultPolicy()
	pol.RoutingMode = types.RoutingModeThroughput
	eng := NewEngine(st, pol)

	// Burst of 6 parallel lanes (18K prompt each) MUST spread across BOTH nodes (4 V100 + 2 PC, zero queuing).
	byNode := make(map[string]int)
	homeNode := make(map[string]string)
	for i := 1; i <= 6; i++ {
		sess := fmt.Sprintf("sess_burst_%d", i)
		p := eng.Submit(types.Request{
			ID:              fmt.Sprintf("burst_%d", i),
			Arrival:         now,
			RequestedModel:  "qwen4",
			Priority:        types.PriorityAgent,
			SessionKey:      sess,
			EstPromptTokens: 18000,
		})
		if p.Action != types.ActionRoute {
			t.Fatalf("burst_%d expected immediate route across 6 warm slots, got %s (%s)", i, p.Action, p.Explain.Reason)
		}
		if p.Explain.RoutingMode != types.RoutingModeThroughput {
			t.Fatalf("expected explain routing_mode=throughput, got %q", p.Explain.RoutingMode)
		}
		byNode[p.TargetNodeID]++
		homeNode[sess] = p.TargetNodeID
	}
	if byNode["node-cuda"] != 4 || byNode["node-rocm"] != 2 {
		t.Fatalf("expected 4 on node-cuda and 2 on node-rocm, got %v", byNode)
	}

	// Complete all 6 Turn 1 requests so each session warms its home node's KV cache.
	eng.SetNow(now.Add(10 * time.Second))
	for i := 1; i <= 6; i++ {
		eng.Complete(fmt.Sprintf("burst_%d", i), CompletionObs{
			ActualPromptTokens: 18000, ActualOutputTokens: 300, PrefillMS: 6000, DecodeMS: 2000,
		})
	}

	// Turn 2 of every session (19K prompt, 18K cached on its home node) MUST stay sticky to its home node!
	eng.SetNow(now.Add(12 * time.Second))
	for i := 1; i <= 6; i++ {
		sess := fmt.Sprintf("sess_burst_%d", i)
		p := eng.Submit(types.Request{
			ID:              fmt.Sprintf("burst_t2_%d", i),
			Arrival:         now.Add(12 * time.Second),
			RequestedModel:  "qwen4",
			Priority:        types.PriorityAgent,
			SessionKey:      sess,
			EstPromptTokens: 19000,
		})
		if p.Action != types.ActionRoute || p.TargetNodeID != homeNode[sess] {
			t.Fatalf("Turn 2 of %s expected sticky route to %s, got %s %s (%s)",
				sess, homeNode[sess], p.Action, p.TargetNodeID, p.Explain.Reason)
		}
	}
}

func TestThroughputModeColdStartBurstSpreadsWithoutOverQueuing(t *testing.T) {
	now := time.Date(2026, 12, 7, 15, 26, 0, 0, time.UTC)
	st := makeTestFleet(now)
	st.Nodes["node-cuda"].Instances["inst_v100"] = &types.InstanceState{
		ID:            "inst_v100",
		NodeID:        "node-cuda",
		Recipe:        "qwen4-v100-fnfl",
		Model:         "qwen4",
		Status:        types.InstanceReady,
		AllocatedGPUs: []string{"0000:01:00.0", "0000:02:00.0"},
		SlotsTotal:    4,
		LastUsed:      now,
	}
	pcRec := st.Nodes["node-rocm"].AvailableRecipes["qwen4-pc-fnfl"]
	pcRec.Capabilities.Context = 49152
	pcRec.Capabilities.MaxPoolContext = 49152
	pcRec.Priors.PrefillTPS = 2900
	pcRec.Priors.DecodeTPS = 220
	st.Nodes["node-rocm"].AvailableRecipes["qwen4-pc-fnfl"] = pcRec

	pol := DefaultPolicy()
	pol.RoutingMode = types.RoutingModeThroughput
	eng := NewEngine(st, pol)

	// 6 concurrent lanes arrive while V100 is warm (4 slots) and PC is cold (2 slots).
	// V100 should take 4 immediate routes, and PC should trigger 1 cold start + 1 queued waiter (not all 4 piled onto PC).
	v100Routes := 0
	pcStarts := 0
	pcQueues := 0
	for i := 1; i <= 6; i++ {
		p := eng.Submit(types.Request{
			ID:              fmt.Sprintf("cold_%d", i),
			Arrival:         now,
			RequestedModel:  "qwen4",
			Priority:        types.PriorityAgent,
			SessionKey:      fmt.Sprintf("sess_cold_%d", i),
			EstPromptTokens: 18000,
		})
		switch {
		case p.Action == types.ActionRoute && p.TargetNodeID == "node-cuda":
			v100Routes++
		case p.Action == types.ActionStartAndRoute && p.TargetNodeID == "node-rocm":
			pcStarts++
		case p.Action == types.ActionQueue && p.TargetNodeID == "node-rocm":
			pcQueues++
		default:
			t.Fatalf("unexpected plan for cold_%d: %s %s/%s (%s)", i, p.Action, p.TargetNodeID, p.TargetRecipe, p.Explain.Reason)
		}
	}
	if v100Routes != 4 || pcStarts != 1 || pcQueues != 1 {
		t.Fatalf("expected 4 V100 routes + 1 PC cold start + 1 PC queued, got v100=%d pcStarts=%d pcQueues=%d",
			v100Routes, pcStarts, pcQueues)
	}
}

func TestBudgetWithMinContextAndGuaranteedConcurrency(t *testing.T) {
	now := time.Date(2026, 12, 7, 15, 30, 0, 0, time.UTC)
	st := makeTestFleet(now)
	st.Nodes["node-cuda"].Instances["inst_v100"] = &types.InstanceState{
		ID:            "inst_v100",
		NodeID:        "node-cuda",
		Recipe:        "qwen4-v100-fnfl",
		Model:         "qwen4",
		Status:        types.InstanceReady,
		AllocatedGPUs: []string{"0000:01:00.0", "0000:02:00.0"},
		SlotsTotal:    4,
		LastUsed:      now,
	}
	st.Nodes["node-rocm"].Instances["inst_pc_fnfl"] = &types.InstanceState{
		ID:            "inst_pc_fnfl",
		NodeID:        "node-rocm",
		Recipe:        "qwen4-pc-fnfl", // 32K ctx, 2 slots, idle
		Model:         "qwen4",
		Status:        types.InstanceReady,
		AllocatedGPUs: []string{"0000:0f:00.0", "0000:0c:00.0"},
		SlotsTotal:    2,
		LastUsed:      now,
	}
	eng := NewEngine(st, DefaultPolicy())

	// Unfiltered budget sees 6 total slots (4 V100 + 2 PC 32K), but GuaranteedConcurrency is only 4 (131K+).
	allRep, err := eng.Budget("qwen4", types.PriorityAgent)
	if err != nil {
		t.Fatalf("Budget failed: %v", err)
	}
	if allRep.RecommendedConcurrency != 6 || allRep.GuaranteedConcurrency != 4 || allRep.GuaranteedSubagents != 3 {
		t.Fatalf("unexpected unfiltered budget: rec=%d guar=%d guarSub=%d",
			allRep.RecommendedConcurrency, allRep.GuaranteedConcurrency, allRep.GuaranteedSubagents)
	}

	// Filtered to min_context=65536: excludes 32K PC FNFL, counts idle-swappable 131K PC Q4 (1 slot) + 4 V100 = 5!
	longRep, err := eng.BudgetWithContext("qwen4", types.PriorityAgent, 65536)
	if err != nil {
		t.Fatalf("BudgetWithContext failed: %v", err)
	}
	if longRep.RecommendedConcurrency != 5 || longRep.RecommendedSubagents != 4 {
		t.Fatalf("expected 5 long-context slots (4 V100 + 1 swappable PC Q4), got rec=%d sub=%d lanes=%+v",
			longRep.RecommendedConcurrency, longRep.RecommendedSubagents, longRep.Lanes)
	}
}

func TestStatusSnapshotPrefersResolvedUpstreamURL(t *testing.T) {
	now := time.Date(2026, 12, 7, 15, 30, 0, 0, time.UTC)
	st := makeTestFleet(now)
	rec := st.Nodes["node-rocm"].AvailableRecipes["qwen4-pc-fnfl"]
	rec.Protocol.Upstream = "http://127.0.0.1:${PORT}"
	st.Nodes["node-rocm"].AvailableRecipes["qwen4-pc-fnfl"] = rec
	st.Nodes["node-rocm"].Instances["inst_qwen4-pc-fnfl"] = &types.InstanceState{
		ID:          "inst_qwen4-pc-fnfl",
		NodeID:      "node-rocm",
		Recipe:      "qwen4-pc-fnfl",
		Model:       "qwen4",
		Status:      types.InstanceReady,
		UpstreamURL: "http://10.0.0.20:8190/proxy/inst_qwen4-pc-fnfl",
		SlotsTotal:  2,
		LastUsed:    now,
	}
	eng := NewEngine(st, DefaultPolicy())

	snap := eng.StatusSnapshot()
	for _, n := range snap.Nodes {
		if n.ID != "node-rocm" {
			continue
		}
		if len(n.Instances) != 1 || n.Instances[0].Upstream != "http://10.0.0.20:8190/proxy/inst_qwen4-pc-fnfl" {
			t.Fatalf("expected resolved agent upstream URL in status snapshot, got %+v", n.Instances)
		}
		return
	}
	t.Fatal("node-rocm not found in status snapshot")
}
