package scheduler

import (
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

// makeTestFleet builds a realistic FleetState mirroring node-rocm (2x RX 6900 XT) + node-cuda (2x Tesla V100 32GB).
func makeTestFleet(now time.Time) *FleetState {
	st := NewFleetState(now)

	st.Models["qwen4"] = types.ModelSpec{
		ID:          "qwen4",
		DisplayName: "Qwen4 35B-A3B",
		Listed:      true,
		Guaranteed:  types.Envelope{Context: 131072, Vision: true, Tools: true},
		QualityOrder: []string{
			"qwen4-v100-fnfl",
			"qwen4-pc-fnfl",
			"qwen4-pc-q4",
		},
		Aliases: map[string]types.AliasSpec{
			"qwen4-v100":    {PinRecipe: "qwen4-v100-fnfl", ContextOverride: 262144},
			"qwen4-pc-fnfl": {PinRecipe: "qwen4-pc-fnfl", ContextOverride: 32768},
			"qwen4-35b-a3b": {PinRecipe: "qwen4-pc-q4"},
		},
	}

	st.Models["deepseek-v4.1-flash-1017"] = types.ModelSpec{
		ID:           "deepseek-v4.1-flash-1017",
		DisplayName:  "DeepSeek V4.1 Flash 1017",
		Listed:       true,
		Guaranteed:   types.Envelope{Context: 524288, Vision: true, Tools: true},
		QualityOrder: []string{"deepseek-pc-xs"},
		Aliases: map[string]types.AliasSpec{
			"deepseek": {},
			"xs-agents": {
				PriorityOverride: types.PriorityBatch,
				ExtraRecipes:     []string{"deepseek-v100-xs"},
			},
			"xs-box": {PinRecipe: "deepseek-v100-xs"},
		},
	}

	st.Models["qwen3.5-9b"] = types.ModelSpec{
		ID:           "qwen3.5-9b",
		DisplayName:  "Qwen3.5 9B",
		Listed:       false,
		Guaranteed:   types.Envelope{Context: 131072, Vision: true, Tools: true},
		QualityOrder: []string{"qwen35-9b-pc"},
	}

	st.Models["helper-9b"] = types.ModelSpec{
		ID:           "helper-9b",
		DisplayName:  "Helper 9B",
		Listed:       false,
		Guaranteed:   types.Envelope{Context: 65536, Vision: false, Tools: true},
		QualityOrder: []string{"helper-9b-pc"},
	}

	// Node 1: node-rocm (2x RX 6900 XT, 128 GB RAM)
	pc := &types.NodeState{
		ID:            "node-rocm",
		Health:        types.NodeHealthy,
		DataAddr:      "http://127.0.0.1:8190",
		LastHeartbeat: now,
		Host: types.HostState{
			RAMTotalGB:    128,
			RAMAvailGB:    96,
			RAMHeadroomGB: 8,
			CPUCores:      24,
		},
		GPUs: []types.GPUState{
			{PCIAddr: "0000:0f:00.0", BackendIndex: 0, Name: "RX 6900 XT", Backend: "rocm", VRAMTotalGB: 16, VRAMUsedGB: 0.2, VRAMUnmanagedGB: 0.2, PCIeGen: 4, PCIeMaxGen: 4},
			{PCIAddr: "0000:0c:00.0", BackendIndex: 1, Name: "RX 6900 XT", Backend: "rocm", VRAMTotalGB: 16, VRAMUsedGB: 0.5, VRAMUnmanagedGB: 0.5, PCIeGen: 4, PCIeMaxGen: 4},
		},
		AvailableRecipes: map[string]types.RecipeSpec{
			"qwen4-pc-fnfl": {
				Name:  "qwen4-pc-fnfl",
				Model: "qwen4",
				Capabilities: types.RecipeCapabilities{
					Context: 32768, MaxPoolContext: 32768, Vision: false, Tools: true, Slots: 2,
				},
				Requires: types.RecipeRequires{
					Devices: []string{"0000:0f:00.0", "0000:0c:00.0"}, Backend: "rocm", MinFreeVRAMGB: 14, RAMGB: 4,
				},
				Priors: types.RecipePriors{ColdLoadS: 8, PrefillTPS: 1884, DecodeTPS: 202},
			},
			"qwen4-pc-q4": {
				Name:  "qwen4-pc-q4",
				Model: "qwen4",
				Capabilities: types.RecipeCapabilities{
					Context: 131072, MaxPoolContext: 131072, Vision: true, Tools: true, Slots: 1,
				},
				Requires: types.RecipeRequires{
					Devices: []string{"0000:0f:00.0", "0000:0c:00.0"}, Backend: "rocm", MinFreeVRAMGB: 14, RAMGB: 24,
				},
				Priors: types.RecipePriors{ColdLoadS: 6, PrefillTPS: 2200, DecodeTPS: 75},
			},
			"deepseek-pc-xs": {
				Name:  "deepseek-pc-xs",
				Model: "deepseek-v4.1-flash-1017",
				Capabilities: types.RecipeCapabilities{
					Context: 524288, MaxPoolContext: 524288, Vision: true, Tools: true, Slots: 1,
				},
				Requires: types.RecipeRequires{
					Devices: []string{"0000:0f:00.0", "0000:0c:00.0"}, Backend: "rocm", MinFreeVRAMGB: 14, RAMGB: 64,
				},
				Priors: types.RecipePriors{ColdLoadS: 45, PrefillTPS: 500, DecodeTPS: 30},
			},
			"qwen35-9b-pc": {
				Name:  "qwen35-9b-pc",
				Model: "qwen3.5-9b",
				Capabilities: types.RecipeCapabilities{
					Context: 131072, Vision: true, Tools: true, Slots: 2,
				},
				Requires: types.RecipeRequires{
					GPUCount: 1, Backend: "rocm", MinFreeVRAMGB: 10, RAMGB: 4,
				},
				Priors: types.RecipePriors{ColdLoadS: 3, PrefillTPS: 1500, DecodeTPS: 110},
			},
			"helper-9b-pc": {
				Name:  "helper-9b-pc",
				Model: "helper-9b",
				Capabilities: types.RecipeCapabilities{
					Context: 65536, Vision: false, Tools: true, Slots: 2,
				},
				Requires: types.RecipeRequires{
					GPUCount: 1, Backend: "rocm", MinFreeVRAMGB: 10, RAMGB: 4,
				},
				Priors: types.RecipePriors{ColdLoadS: 3, PrefillTPS: 1500, DecodeTPS: 110},
			},
		},
		Instances:           make(map[string]*types.InstanceState),
		Leases:              make(map[string]*types.LeaseState),
		PendingReservations: make(map[string]*types.Reservation),
	}

	// Node 2: node-cuda (2x Tesla V100 32GB, 128 GB RAM)
	box := &types.NodeState{
		ID:            "node-cuda",
		Health:        types.NodeHealthy,
		DataAddr:      "http://10.0.0.10:8190",
		LastHeartbeat: now,
		Host: types.HostState{
			RAMTotalGB:    128,
			RAMAvailGB:    100,
			RAMHeadroomGB: 8,
			CPUCores:      12,
		},
		GPUs: []types.GPUState{
			{PCIAddr: "0000:01:00.0", BackendIndex: 0, Name: "V100 32GB", Backend: "cuda", VRAMTotalGB: 32, VRAMUsedGB: 0.1, VRAMUnmanagedGB: 0.1, PCIeGen: 3, PCIeMaxGen: 3},
			{PCIAddr: "0000:02:00.0", BackendIndex: 1, Name: "V100 32GB", Backend: "cuda", VRAMTotalGB: 32, VRAMUsedGB: 0.1, VRAMUnmanagedGB: 0.1, PCIeGen: 3, PCIeMaxGen: 3},
		},
		AvailableRecipes: map[string]types.RecipeSpec{
			"qwen4-v100-fnfl": {
				Name:  "qwen4-v100-fnfl",
				Model: "qwen4",
				Capabilities: types.RecipeCapabilities{
					Context: 262144, MaxPoolContext: 524288, Vision: true, Tools: true, Slots: 4, InteractiveReservedSlots: 1,
				},
				Requires: types.RecipeRequires{
					Devices: []string{"0000:01:00.0", "0000:02:00.0"}, Backend: "cuda", MinFreeVRAMGB: 28, RAMGB: 16,
				},
				Priors: types.RecipePriors{ColdLoadS: 18, PrefillTPS: 6300, DecodeTPS: 286},
			},
			"deepseek-v100-xs": {
				Name:  "deepseek-v100-xs",
				Model: "deepseek-v4.1-flash-1017",
				Capabilities: types.RecipeCapabilities{
					Context: 81920, MaxPoolContext: 81920, Vision: false, Tools: true, Slots: 1,
				},
				Requires: types.RecipeRequires{
					Devices: []string{"0000:01:00.0", "0000:02:00.0"}, Backend: "cuda", MinFreeVRAMGB: 28, RAMGB: 48,
				},
				Priors: types.RecipePriors{ColdLoadS: 90, PrefillTPS: 900, DecodeTPS: 42},
			},
		},
		Instances:           make(map[string]*types.InstanceState),
		Leases:              make(map[string]*types.LeaseState),
		PendingReservations: make(map[string]*types.Reservation),
	}

	st.Nodes[pc.ID] = pc
	st.Nodes[box.ID] = box
	return st
}

// Scenario 1: qwen4 during clipd lease on V100 -> spills to PC FNFL HIP, then speculatively warms V100 once clipd ends, then migrates.
func TestScenario1_Qwen4ClipdSpilloverAndSpeculativeWarmup(t *testing.T) {
	now := time.Date(2026, 12, 4, 20, 0, 0, 0, time.UTC)
	st := makeTestFleet(now)
	eng := NewEngine(st, DefaultPolicy())

	// clipd holds both V100s on node-cuda.
	_, _, err := eng.AcquireLease(&types.LeaseState{
		ID:            "lease_clipd",
		NodeID:        "node-cuda",
		Owner:         "clipd",
		Purpose:       "video-clip",
		AllocatedGPUs: []string{"0000:01:00.0", "0000:02:00.0"},
		EstRemaining:  45 * time.Second,
	})
	if err != nil {
		t.Fatalf("AcquireLease failed: %v", err)
	}

	// Turn 1: 18K prompt, text-only, agent priority -> must start qwen4-pc-fnfl immediately (202 t/s).
	turn1 := types.Request{
		ID:              "req_t1",
		Arrival:         now,
		Protocol:        types.ProtocolOpenAIChat,
		RequestedModel:  "qwen4",
		Priority:        types.PriorityAgent,
		SessionKey:      "sess_refactor",
		EstPromptTokens: 18000,
	}
	p1 := eng.Submit(turn1)
	if p1.Action != types.ActionStartAndRoute || p1.TargetNodeID != "node-rocm" || p1.TargetRecipe != "qwen4-pc-fnfl" {
		t.Fatalf("Turn 1 expected start_and_route on node-rocm/qwen4-pc-fnfl, got %s %s/%s (%s)",
			p1.Action, p1.TargetNodeID, p1.TargetRecipe, p1.Explain.Reason)
	}

	// PC finishes loading qwen4-pc-fnfl -> queued Turn 1 dispatches immediately.
	eng.SetNow(now.Add(8 * time.Second))
	dispatched := eng.MarkInstanceReady("node-rocm", &types.InstanceState{
		ID:             "inst_pc_fnfl",
		Recipe:         "qwen4-pc-fnfl",
		Model:          "qwen4",
		AllocatedGPUs:  []string{"0000:0f:00.0", "0000:0c:00.0"},
		AllocatedRAMGB: 4,
		SlotsTotal:     2,
	})
	if len(dispatched) != 1 || dispatched[0].Action != types.ActionRoute || dispatched[0].TargetInstanceID != "inst_pc_fnfl" {
		t.Fatalf("Expected Turn 1 dispatched onto inst_pc_fnfl, got %+v", dispatched)
	}

	// Turn 1 completes with 18K prompt, 600 output.
	eng.SetNow(now.Add(18 * time.Second))
	eng.Complete("req_t1", CompletionObs{
		ActualPromptTokens: 18000,
		ActualOutputTokens: 600,
		PrefillMS:          9500,
		DecodeMS:           3000,
	})

	// clipd finishes and releases the V100 lease!
	eng.SetNow(now.Add(40 * time.Second))
	eng.ReleaseLease("node-cuda", "lease_clipd")

	// Turn 2 (20K tokens): warm on PC FNFL, V100 is cold & FREE -> serve immediately on PC AND fire speculative warmup on V100!
	turn2 := types.Request{
		ID:              "req_t2",
		Arrival:         now.Add(41 * time.Second),
		Protocol:        types.ProtocolOpenAIChat,
		RequestedModel:  "qwen4",
		Priority:        types.PriorityAgent,
		SessionKey:      "sess_refactor",
		EstPromptTokens: 20000,
	}
	p2 := eng.Submit(turn2)
	if p2.Action != types.ActionRoute || p2.TargetInstanceID != "inst_pc_fnfl" {
		t.Fatalf("Turn 2 expected immediate warm route on inst_pc_fnfl, got %s %s/%s", p2.Action, p2.TargetNodeID, p2.TargetRecipe)
	}
	if p2.SpeculativeWarmup == nil || p2.SpeculativeWarmup.NodeID != "node-cuda" || p2.SpeculativeWarmup.Recipe != "qwen4-v100-fnfl" {
		t.Fatalf("Turn 2 expected speculative warmup of node-cuda/qwen4-v100-fnfl, got %+v", p2.SpeculativeWarmup)
	}
	eng.Complete("req_t2", CompletionObs{ActualPromptTokens: 20000, ReusedTokens: 18600, ActualOutputTokens: 600, PrefillMS: 800, DecodeMS: 3000})

	// V100 warmup completes!
	eng.SetNow(now.Add(60 * time.Second))
	eng.MarkInstanceReady("node-cuda", &types.InstanceState{
		ID:                       "inst_v100_fnfl",
		Recipe:                   "qwen4-v100-fnfl",
		Model:                    "qwen4",
		AllocatedGPUs:            []string{"0000:01:00.0", "0000:02:00.0"},
		AllocatedRAMGB:           16,
		SlotsTotal:               4,
		InteractiveReservedSlots: 1,
	})

	// Turn 3 grows to 45K context (> 32K*1.15 grey zone of PC FNFL) -> seamlessly migrates to warm V100!
	turn3 := types.Request{
		ID:              "req_t3",
		Arrival:         now.Add(65 * time.Second),
		Protocol:        types.ProtocolOpenAIChat,
		RequestedModel:  "qwen4",
		Priority:        types.PriorityAgent,
		SessionKey:      "sess_refactor",
		EstPromptTokens: 45000,
	}
	p3 := eng.Submit(turn3)
	if p3.Action != types.ActionRoute || p3.TargetNodeID != "node-cuda" || p3.TargetRecipe != "qwen4-v100-fnfl" {
		t.Fatalf("Turn 3 expected seamless migration to warm node-cuda/qwen4-v100-fnfl, got %s %s/%s (%s)",
			p3.Action, p3.TargetNodeID, p3.TargetRecipe, p3.Explain.Reason)
	}
}

// Scenario 2: 120K-token warm session stays queued for busy warm box (6s wait) rather than paying 133s+ re-read elsewhere.
func TestScenario2_DeepContextStaysOnBusyWarmBoxOverFullReread(t *testing.T) {
	now := time.Date(2026, 12, 4, 20, 10, 0, 0, time.UTC)
	st := makeTestFleet(now)

	// Both PC and V100 have warm DeepSeek instances (say via xs-agents); PC has 120K cache for sess_deep and 1 turn with 6s left.
	st.Nodes["node-rocm"].Instances["inst_pc_xs"] = &types.InstanceState{
		ID:                    "inst_pc_xs",
		NodeID:                "node-rocm",
		Recipe:                "deepseek-pc-xs",
		Model:                 "deepseek-v4.1-flash-1017",
		Status:                types.InstanceReady,
		AllocatedGPUs:         []string{"0000:0f:00.0", "0000:0c:00.0"},
		AllocatedRAMGB:        64,
		SlotsTotal:            1,
		InFlight:              1,
		InFlightEstRemainingS: []float64{6.0},
		LastUsed:              now,
		SessionLRU: []types.SessionCacheEntry{
			{SessionKey: "sess_deep", CachedTokens: 68000, LastUsed: now.Add(-10 * time.Second)},
		},
	}
	st.Nodes["node-cuda"].Instances["inst_box_xs"] = &types.InstanceState{
		ID:             "inst_box_xs",
		NodeID:         "node-cuda",
		Recipe:         "deepseek-v100-xs",
		Model:          "deepseek-v4.1-flash-1017",
		Status:         types.InstanceReady,
		AllocatedGPUs:  []string{"0000:01:00.0", "0000:02:00.0"},
		AllocatedRAMGB: 48,
		SlotsTotal:     1,
		InFlight:       0,
		LastUsed:       now.Add(-5 * time.Second),
	}
	st.Sticky["sess_deep"] = StickyBinding{NodeID: "node-rocm", InstanceID: "inst_pc_xs", Recipe: "deepseek-pc-xs", LastUsed: now.Add(-10 * time.Second)}

	// Deep turn (70K prompt, fits box 80K too!): waiting 6s on PC + 2K delta beats 70K/900=78s re-read on idle box!
	pDeep := Decide(st, types.Request{
		ID:              "req_deep",
		Arrival:         now,
		RequestedModel:  "xs-agents",
		Priority:        types.PriorityAgent,
		SessionKey:      "sess_deep",
		EstPromptTokens: 70000,
	}, DefaultPolicy())
	if pDeep.Action != types.ActionQueue || pDeep.TargetNodeID != "node-rocm" {
		t.Fatalf("Deep warm session expected ActionQueue for node-rocm (wait 6s vs 78s re-read), got %s %s (%s)",
			pDeep.Action, pDeep.TargetNodeID, pDeep.Explain.Reason)
	}

	// Fresh 2K turn (no cache on PC): jumps immediately to idle box!
	pFresh := Decide(st, types.Request{
		ID:              "req_fresh",
		Arrival:         now,
		RequestedModel:  "xs-agents",
		Priority:        types.PriorityBatch,
		SessionKey:      "sess_fresh",
		EstPromptTokens: 2000,
	}, DefaultPolicy())
	if pFresh.Action != types.ActionRoute || pFresh.TargetNodeID != "node-cuda" {
		t.Fatalf("Fresh 2K turn expected immediate route to idle node-cuda, got %s %s (%s)",
			pFresh.Action, pFresh.TargetNodeID, pFresh.Explain.Reason)
	}
}

// Scenario 3: Parent agent's 400K idle XS cache on PC is protected from subagent eviction; decays cleanly after long idle.
func TestScenario3_ParentXSProtectedFromSubagentEviction(t *testing.T) {
	now := time.Date(2026, 12, 4, 20, 20, 0, 0, time.UTC)
	st := makeTestFleet(now)

	// Parent agent's 400K XS session on PC went idle 15s ago while its subagent calls qwen4.
	st.Nodes["node-rocm"].Instances["inst_pc_xs"] = &types.InstanceState{
		ID:             "inst_pc_xs",
		NodeID:         "node-rocm",
		Recipe:         "deepseek-pc-xs",
		Model:          "deepseek-v4.1-flash-1017",
		Status:         types.InstanceReady,
		AllocatedGPUs:  []string{"0000:0f:00.0", "0000:0c:00.0"},
		AllocatedRAMGB: 64,
		SlotsTotal:     1,
		InFlight:       0,
		LastUsed:       now.Add(-15 * time.Second),
		SessionLRU: []types.SessionCacheEntry{
			{SessionKey: "sess_parent", CachedTokens: 400000, LastUsed: now.Add(-15 * time.Second)},
		},
	}

	// Subagent asks for qwen4 (20K tokens): even though PC FNFL loads in 8s vs V100 18s,
	// evicting the 400K XS cache costs ~800s -> must choose node-cuda and leave PC XS untouched!
	plan := Decide(st, types.Request{
		ID:              "req_sub",
		Arrival:         now,
		RequestedModel:  "qwen4",
		Priority:        types.PriorityAgent,
		SessionKey:      "sess_sub",
		EstPromptTokens: 20000,
	}, DefaultPolicy())

	if plan.TargetNodeID != "node-cuda" || len(plan.EvictInstances) != 0 {
		t.Fatalf("Subagent should route to free node-cuda without evicting parent 400K XS, got %s/%s evict=%v (%s)",
			plan.TargetNodeID, plan.TargetRecipe, plan.EvictInstances, plan.Explain.Reason)
	}

	// Verify eviction cost math: 15s idle is huge (>700s); 45 min idle decays below 1s.
	pol := DefaultPolicy()
	freshCost := evictCostForInstance(st.Nodes["node-rocm"], st.Nodes["node-rocm"].Instances["inst_pc_xs"], now, pol)
	staleCost := evictCostForInstance(st.Nodes["node-rocm"], st.Nodes["node-rocm"].Instances["inst_pc_xs"], now.Add(45*time.Minute), pol)
	if freshCost < 700 || staleCost > 1.0 {
		t.Fatalf("Unexpected eviction decay curve: freshCost=%.1fs (want >700s), staleCost=%.2fs (want <1s)", freshCost, staleCost)
	}
}

// Scenario 4: 4-worker batch swarm respects InteractiveReservedSlots; interactive chat starts immediately; lease drains busy without killing.
func TestScenario4_SwarmYieldsToInteractiveAndComfyUILease(t *testing.T) {
	now := time.Date(2026, 12, 4, 20, 30, 0, 0, time.UTC)
	st := makeTestFleet(now)
	st.Nodes["node-cuda"].Instances["inst_v100"] = &types.InstanceState{
		ID:                       "inst_v100",
		NodeID:                   "node-cuda",
		Recipe:                   "qwen4-v100-fnfl",
		Model:                    "qwen4",
		Status:                   types.InstanceReady,
		AllocatedGPUs:            []string{"0000:01:00.0", "0000:02:00.0"},
		AllocatedRAMGB:           16,
		SlotsTotal:               4,
		InteractiveReservedSlots: 1,
		LastUsed:                 now,
	}
	eng := NewEngine(st, DefaultPolicy())

	// Check swarm budget BEFORE launching: V100 exposes 3 batch slots (4 - 1 reserved), PC FNFL has 2 cold free slots.
	budget, err := eng.Budget("qwen4", types.PriorityBatch)
	if err != nil {
		t.Fatalf("Budget failed: %v", err)
	}
	if budget.RecommendedConcurrency < 3 {
		t.Fatalf("Expected >=3 recommended batch concurrency, got %+v", budget)
	}

	// Fill 3 batch slots on V100 (pinned to V100 so we explicitly test slot reservation).
	for i := 1; i <= 3; i++ {
		p := eng.Submit(types.Request{
			ID:              fmt.Sprintf("batch_%d", i),
			Arrival:         now,
			RequestedModel:  "qwen4-v100",
			Priority:        types.PriorityBatch,
			SessionKey:      fmt.Sprintf("sess_b%d", i),
			EstPromptTokens: 4000,
		})
		if p.Action != types.ActionRoute {
			t.Fatalf("batch_%d expected route, got %s (%s)", i, p.Action, p.Explain.Reason)
		}
	}

	// 4th batch worker MUST NOT take the 4th slot reserved for interactive!
	p4 := eng.Submit(types.Request{
		ID:              "batch_4",
		Arrival:         now,
		RequestedModel:  "qwen4-v100",
		Priority:        types.PriorityBatch,
		SessionKey:      "sess_b4",
		EstPromptTokens: 4000,
	})
	if p4.Action != types.ActionQueue {
		t.Fatalf("batch_4 must queue (4th slot reserved for interactive), got %s (%s)", p4.Action, p4.Explain.Reason)
	}

	// Interactive chat arrives -> immediately gets slot 4!
	pChat := eng.Submit(types.Request{
		ID:              "chat_1",
		Arrival:         now.Add(1 * time.Second),
		RequestedModel:  "qwen4-v100",
		Priority:        types.PriorityInteractive,
		SessionKey:      "sess_human",
		EstPromptTokens: 4000,
	})
	if pChat.Action != types.ActionRoute || pChat.TargetInstanceID != "inst_v100" {
		t.Fatalf("Interactive chat must immediately get reserved slot 4, got %s (%s)", pChat.Action, pChat.Explain.Reason)
	}

	// Now acquire a lease on node-cuda while 4 turns are in-flight -> Invariant 1: NEVER kills in-flight, marks draining!
	evicted, draining, err := eng.AcquireLease(&types.LeaseState{
		ID:            "lease_clipd_2",
		NodeID:        "node-cuda",
		Owner:         "clipd",
		Purpose:       "video-clip",
		AllocatedGPUs: []string{"0000:01:00.0", "0000:02:00.0"},
	})
	if err != nil {
		t.Fatalf("AcquireLease failed: %v", err)
	}
	if len(evicted) != 0 || len(draining) != 1 || draining[0] != "inst_v100" {
		t.Fatalf("Expected busy inst_v100 marked draining (not killed), got evicted=%v draining=%v", evicted, draining)
	}
}

// Scenario 5: Single-GPU packing (qwen3.5-9b on GPU0 + helper-9b on GPU1 without eviction) + hard RAM guard.
func TestScenario5_SingleGPUPackingAndRAMConstraint(t *testing.T) {
	now := time.Date(2026, 12, 4, 20, 40, 0, 0, time.UTC)
	st := makeTestFleet(now)
	eng := NewEngine(st, DefaultPolicy())

	// Start qwen3.5-9b (1 GPU, 4 GB RAM).
	p1 := eng.Submit(types.Request{
		ID:              "req_9b",
		Arrival:         now,
		RequestedModel:  "qwen3.5-9b",
		Priority:        types.PriorityAgent,
		SessionKey:      "sess_9b",
		EstPromptTokens: 2000,
	})
	if p1.Action != types.ActionStartAndRoute || len(p1.AssignedGPUs) != 1 {
		t.Fatalf("Expected 1-GPU start for qwen3.5-9b, got %s gpus=%v", p1.Action, p1.AssignedGPUs)
	}
	gpuA := p1.AssignedGPUs[0]
	eng.MarkInstanceReady("node-rocm", &types.InstanceState{
		ID:             "inst_9b",
		Recipe:         "qwen35-9b-pc",
		Model:          "qwen3.5-9b",
		AllocatedGPUs:  []string{gpuA},
		AllocatedRAMGB: 4,
		SlotsTotal:     2,
	})

	// Start helper-9b (1 GPU, 4 GB RAM) -> MUST pack onto the OTHER card with ZERO evictions!
	p2 := eng.Submit(types.Request{
		ID:              "req_helper",
		Arrival:         now.Add(2 * time.Second),
		RequestedModel:  "helper-9b",
		Priority:        types.PriorityAgent,
		SessionKey:      "sess_h",
		EstPromptTokens: 2000,
	})
	if p2.Action != types.ActionStartAndRoute || len(p2.AssignedGPUs) != 1 || p2.AssignedGPUs[0] == gpuA || len(p2.EvictInstances) != 0 {
		t.Fatalf("Expected helper-9b to pack onto second GPU with zero evictions, got %s gpus=%v evict=%v",
			p2.Action, p2.AssignedGPUs, p2.EvictInstances)
	}

	// Simulate low host RAM (only 14 GB free, headroom 8 GB -> 6 GB usable) -> 24 GB qwen4-pc-q4 must be rejected cleanly!
	stLowRAM := makeTestFleet(now)
	stLowRAM.Nodes["node-rocm"].Host.RAMAvailGB = 14
	delete(stLowRAM.Nodes, "node-cuda")
	pRAM := Decide(stLowRAM, types.Request{
		ID:              "req_ram",
		Arrival:         now,
		RequestedModel:  "qwen4-35b-a3b", // pins 24 GB qwen4-pc-q4
		Priority:        types.PriorityAgent,
		SessionKey:      "sess_ram",
		EstPromptTokens: 4000,
	}, DefaultPolicy())
	if pRAM.Action != types.ActionReject {
		t.Fatalf("Expected RAM-constrained recipe rejection, got %s (%s)", pRAM.Action, pRAM.Explain.Reason)
	}
}

// Scenario 6: 8 concurrent swarm workers arriving simultaneously on a cold fleet -> singleflight start, zero double-booking.
func TestScenario6_ConcurrentStampedeSingleflight(t *testing.T) {
	now := time.Date(2026, 12, 4, 20, 50, 0, 0, time.UTC)
	st := makeTestFleet(now)
	// Restrict to V100 box only so all 8 target the exact same cold recipe.
	delete(st.Nodes, "node-rocm")
	eng := NewEngine(st, DefaultPolicy())

	const workers = 8
	plans := make([]types.Plan, workers)
	var wg sync.WaitGroup
	wg.Add(workers)
	for i := 0; i < workers; i++ {
		i := i
		go func() {
			defer wg.Done()
			plans[i] = eng.Submit(types.Request{
				ID:              fmt.Sprintf("stampede_%d", i),
				Arrival:         now,
				RequestedModel:  "qwen4",
				Priority:        types.PriorityBatch,
				SessionKey:      fmt.Sprintf("sess_st_%d", i),
				EstPromptTokens: 3000,
			})
		}()
	}
	wg.Wait()

	starts := 0
	queued := 0
	for _, p := range plans {
		switch p.Action {
		case types.ActionStartAndRoute:
			starts++
		case types.ActionQueue:
			queued++
		default:
			t.Fatalf("Unexpected action in stampede: %s (%s)", p.Action, p.Explain.Reason)
		}
	}

	if starts != 1 {
		t.Fatalf("Singleflight violated: expected exactly 1 start_and_route, got %d (queued=%d)", starts, queued)
	}
	if eng.PendingReservations("node-cuda") != 1 {
		t.Fatalf("Expected exactly 1 pending reservation on node-cuda, got %d", eng.PendingReservations("node-cuda"))
	}
	if eng.QueueLen() != workers {
		t.Fatalf("Expected all %d requests waiting for cold instance, got queue len %d", workers, eng.QueueLen())
	}

	// Instance comes ready (4 slots, 1 interactive-reserved -> 3 batch slots dispatch immediately, 5 stay queued).
	dispatched := eng.MarkInstanceReady("node-cuda", &types.InstanceState{
		ID:                       "inst_v100_ready",
		Recipe:                   "qwen4-v100-fnfl",
		Model:                    "qwen4",
		AllocatedGPUs:            []string{"0000:01:00.0", "0000:02:00.0"},
		AllocatedRAMGB:           16,
		SlotsTotal:               4,
		InteractiveReservedSlots: 1,
	})
	if len(dispatched) != 3 || eng.QueueLen() != 5 {
		t.Fatalf("Expected 3 batch workers dispatched and 5 queued, got dispatched=%d queued=%d", len(dispatched), eng.QueueLen())
	}
}

// Scenario 7: 3-tier Qwen4 envelope routing (short text -> PC FNFL HIP; vision or >40K -> PC llama.cpp fallback when V100 leased).
func TestScenario7_ThreeTierQwen4EnvelopeFiltering(t *testing.T) {
	now := time.Date(2026, 12, 4, 21, 0, 0, 0, time.UTC)
	st := makeTestFleet(now)
	// Lease V100 box so only PC recipes are available.
	st.Nodes["node-cuda"].Leases["clip"] = &types.LeaseState{
		ID: "clip", NodeID: "node-cuda", Purpose: "clipd", Active: true,
		AllocatedGPUs: []string{"0000:01:00.0", "0000:02:00.0"},
	}

	// 1) 10K text turn -> chooses ultra-fast qwen4-pc-fnfl (202 t/s).
	pShort := Decide(st, types.Request{
		ID: "r_short", Arrival: now, RequestedModel: "qwen4", Priority: types.PriorityAgent,
		SessionKey: "s1", EstPromptTokens: 10000, HasImage: false,
	}, DefaultPolicy())
	if pShort.TargetRecipe != "qwen4-pc-fnfl" {
		t.Fatalf("Short text turn expected qwen4-pc-fnfl, got %s (%s)", pShort.TargetRecipe, pShort.Explain.Reason)
	}

	// 2) 10K image turn -> filters out qwen4-pc-fnfl (vision=false) and chooses qwen4-pc-q4 (vision=true)!
	pVision := Decide(st, types.Request{
		ID: "r_vision", Arrival: now, RequestedModel: "qwen4", Priority: types.PriorityAgent,
		SessionKey: "s2", EstPromptTokens: 10000, HasImage: true,
	}, DefaultPolicy())
	if pVision.TargetRecipe != "qwen4-pc-q4" {
		t.Fatalf("Vision turn expected qwen4-pc-q4 fallback, got %s (%s)", pVision.TargetRecipe, pVision.Explain.Reason)
	}

	// 3) 90K text turn -> filters out qwen4-pc-fnfl (32K ctx) and chooses qwen4-pc-q4 (131K ctx)!
	pLong := Decide(st, types.Request{
		ID: "r_long", Arrival: now, RequestedModel: "qwen4", Priority: types.PriorityAgent,
		SessionKey: "s3", EstPromptTokens: 90000, HasImage: false,
	}, DefaultPolicy())
	if pLong.TargetRecipe != "qwen4-pc-q4" {
		t.Fatalf("90K text turn expected qwen4-pc-q4 fallback, got %s (%s)", pLong.TargetRecipe, pLong.Explain.Reason)
	}
}

// Scenario 8: Budget never double-counts mutually exclusive cold recipes on the same node and reserves 1 slot for the caller.
func TestScenario8_BudgetDeduplicatesColdGPUsAndReservesCaller(t *testing.T) {
	now := time.Date(2026, 12, 4, 22, 0, 0, 0, time.UTC)
	st := makeTestFleet(now)
	st.Nodes["node-cuda"].Instances["inst_v100"] = &types.InstanceState{
		ID:                       "inst_v100",
		NodeID:                   "node-cuda",
		Recipe:                   "qwen4-v100-fnfl",
		Model:                    "qwen4",
		Status:                   types.InstanceReady,
		AllocatedGPUs:            []string{"0000:01:00.0", "0000:02:00.0"},
		AllocatedRAMGB:           16,
		SlotsTotal:               4,
		InteractiveReservedSlots: 1,
		LastUsed:                 now,
	}
	eng := NewEngine(st, DefaultPolicy())

	// Agent priority: 4 slots on V100 + 2 slots on PC (qwen4-pc-fnfl ONLY; qwen4-pc-q4 shares GPUs and must NOT be double-counted).
	rep, err := eng.Budget("qwen4", types.PriorityAgent)
	if err != nil {
		t.Fatalf("Budget failed: %v", err)
	}
	if rep.RecommendedConcurrency != 6 {
		t.Fatalf("Expected 6 total agent slots (4 V100 + 2 PC FNFL, no double count of PC Q4), got %d (%+v)", rep.RecommendedConcurrency, rep)
	}
	if rep.RecommendedSubagents != 5 {
		t.Fatalf("Expected 5 recommended_subagents (6 - 1 caller reserve), got %d", rep.RecommendedSubagents)
	}
	if len(rep.Lanes) != 2 {
		t.Fatalf("Expected 2 non-overlapping lanes (node-cuda + node-rocm), got %d (%+v)", len(rep.Lanes), rep.Lanes)
	}

	// Pinned alias qwen4-v100 only counts V100 lane.
	repPin, err := eng.Budget("qwen4-v100", types.PriorityAgent)
	if err != nil {
		t.Fatalf("Budget(qwen4-v100) failed: %v", err)
	}
	if repPin.RecommendedConcurrency != 4 || repPin.RecommendedSubagents != 3 || len(repPin.Lanes) != 1 {
		t.Fatalf("Expected pinned qwen4-v100 budget 4/3/1 lane, got %+v", repPin)
	}
}

// Scenario 9: Tiny cached tool turns must not poison V100 prefill/decode EWMAs or cause spurious cold starts on PC.
func TestScenario9_TinyCachedTurnsDoNotPoisonPrefillEWMA(t *testing.T) {
	now := time.Date(2026, 12, 4, 23, 0, 0, 0, time.UTC)
	st := makeTestFleet(now)
	st.Nodes["node-cuda"].Instances["inst_v100"] = &types.InstanceState{
		ID:                       "inst_v100",
		NodeID:                   "node-cuda",
		Recipe:                   "qwen4-v100-fnfl",
		Model:                    "qwen4",
		Status:                   types.InstanceReady,
		AllocatedGPUs:            []string{"0000:01:00.0", "0000:02:00.0"},
		AllocatedRAMGB:           16,
		SlotsTotal:               4,
		InteractiveReservedSlots: 1,
		LastUsed:                 now,
	}
	eng := NewEngine(st, DefaultPolicy())

	// Simulate 5 consecutive tiny cached tool turns (80 new tokens in 200ms -> 400 t/s, 12 output tokens in 120ms -> 100 t/s).
	for i := 1; i <= 5; i++ {
		id := fmt.Sprintf("cached_%d", i)
		p := eng.Submit(types.Request{
			ID: id, Arrival: now, RequestedModel: "qwen4", Priority: types.PriorityAgent,
			SessionKey: "coord_sess", EstPromptTokens: 28000,
		})
		if p.TargetRecipe != "qwen4-v100-fnfl" {
			t.Fatalf("turn %d expected qwen4-v100-fnfl, got %s", i, p.TargetRecipe)
		}
		eng.Complete(id, CompletionObs{
			ActualPromptTokens: 28080,
			ReusedTokens:       28000,
			ActualOutputTokens: 12,
			PrefillMS:          200,
			DecodeMS:           120,
		})
	}

	// Next fresh 40K turn MUST still route to idle warm V100 (NOT cold-start slow qwen4-pc-q4)!
	pNext := eng.Submit(types.Request{
		ID: "fresh_40k", Arrival: now, RequestedModel: "qwen4", Priority: types.PriorityAgent,
		SessionKey: "new_subagent", EstPromptTokens: 40000,
	})
	if pNext.Action != types.ActionRoute || pNext.TargetRecipe != "qwen4-v100-fnfl" {
		t.Fatalf("Fresh 40K turn should route to idle warm qwen4-v100-fnfl, got %s %s (%s)",
			pNext.Action, pNext.TargetRecipe, pNext.Explain.Reason)
	}
}
