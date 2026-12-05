package scheduler

import (
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

func TestStickyHysteresisPreventsPingPong(t *testing.T) {
	now := time.Date(2026, 12, 4, 21, 10, 0, 0, time.UTC)
	st := makeTestFleet(now)

	// Both PC FNFL and V100 FNFL are warm for qwen4. Session is sticky on PC FNFL with 10K warm cache.
	st.Nodes["node-rocm"].Instances["inst_pc"] = &types.InstanceState{
		ID: "inst_pc", NodeID: "node-rocm", Recipe: "qwen4-pc-fnfl", Model: "qwen4",
		Status: types.InstanceReady, AllocatedGPUs: []string{"0000:0f:00.0", "0000:0c:00.0"},
		SlotsTotal: 2, LastUsed: now,
		SessionLRU: []types.SessionCacheEntry{{SessionKey: "sess_hyst", CachedTokens: 10000, LastUsed: now}},
	}
	st.Nodes["node-cuda"].Instances["inst_v100"] = &types.InstanceState{
		ID: "inst_v100", NodeID: "node-cuda", Recipe: "qwen4-v100-fnfl", Model: "qwen4",
		Status: types.InstanceReady, AllocatedGPUs: []string{"0000:01:00.0", "0000:02:00.0"},
		SlotsTotal: 4, LastUsed: now,
	}
	st.Sticky["sess_hyst"] = StickyBinding{NodeID: "node-rocm", InstanceID: "inst_pc", Recipe: "qwen4-pc-fnfl", LastUsed: now}

	// Small turn (10.5K prompt, 400 out): V100 quality bonus might edge out PC by ~2-3s,
	// which is <5s hysteresis floor -> MUST stay on sticky PC!
	p := Decide(st, types.Request{
		ID: "req_hyst", Arrival: now, RequestedModel: "qwen4", Priority: types.PriorityAgent,
		SessionKey: "sess_hyst", EstPromptTokens: 10500, EstOutputTokens: 400,
	}, DefaultPolicy())
	if p.TargetInstanceID != "inst_pc" {
		t.Fatalf("Expected sticky hysteresis to hold inst_pc, got %s (sticky_kept=%v, candidates=%+v)",
			p.TargetInstanceID, p.Explain.StickyKept, p.Explain.Candidates)
	}
}

func TestPooledKVHeadroomMarksInstanceBusy(t *testing.T) {
	now := time.Date(2026, 12, 4, 21, 20, 0, 0, time.UTC)
	st := NewFleetState(now)
	st.Models["swift"] = types.ModelSpec{
		ID: "swift", Guaranteed: types.Envelope{Context: 98304}, QualityOrder: []string{"swift-pc"},
	}
	st.Nodes["node-rocm"] = &types.NodeState{
		ID: "node-rocm", Health: types.NodeHealthy, LastHeartbeat: now,
		AvailableRecipes: map[string]types.RecipeSpec{
			"swift-pc": {
				Name: "swift-pc", Model: "swift",
				Capabilities: types.RecipeCapabilities{Context: 98304, MaxPoolContext: 98304, Slots: 4},
				Priors:       types.RecipePriors{ColdLoadS: 6, PrefillTPS: 800, DecodeTPS: 70},
			},
		},
		Instances: map[string]*types.InstanceState{
			"inst_swift": {
				ID: "inst_swift", NodeID: "node-rocm", Recipe: "swift-pc", Model: "swift",
				Status: types.InstanceReady, SlotsTotal: 4,
				InFlight: 2, InFlightCtxTokens: 80000, // 80K of 98K pool already in-flight!
				InFlightEstRemainingS: []float64{5.0, 9.0},
				LastUsed:              now,
			},
		},
	}

	// 3rd request needs 30K tokens -> 80K + 30K > 98K pool -> MUST queue even though 2/4 slots are free!
	p := Decide(st, types.Request{
		ID: "req_pool", Arrival: now, RequestedModel: "swift", Priority: types.PriorityAgent,
		SessionKey: "s_pool", EstPromptTokens: 30000, EstOutputTokens: 500,
	}, DefaultPolicy())
	if p.Action != types.ActionQueue {
		t.Fatalf("Expected ActionQueue when pooled KV headroom exceeded, got %s (%s)", p.Action, p.Explain.Reason)
	}
}

func TestForeignBusyGPUSkippedAndMaxWaitFailFast(t *testing.T) {
	now := time.Date(2026, 12, 4, 21, 30, 0, 0, time.UTC)
	st := makeTestFleet(now)
	delete(st.Nodes, "node-cuda")

	// Mark GPU0 foreign_busy (e.g. user launched a game or standalone bench).
	st.Nodes["node-rocm"].GPUs[0].ForeignBusy = true

	// Single-GPU 9B model MUST skip foreign_busy GPU0 and pick GPU1!
	p1 := Decide(st, types.Request{
		ID: "req_fb", Arrival: now, RequestedModel: "qwen3.5-9b", Priority: types.PriorityAgent,
		SessionKey: "s_fb", EstPromptTokens: 1000,
	}, DefaultPolicy())
	if p1.Action != types.ActionStartAndRoute || len(p1.AssignedGPUs) != 1 || p1.AssignedGPUs[0] != "0000:0c:00.0" {
		t.Fatalf("Expected GPU1 (0000:0c:00.0) avoiding foreign_busy GPU0, got %s gpus=%v", p1.Action, p1.AssignedGPUs)
	}

	// Lease remaining card with 120s remaining; request with MaxWait=10s MUST fail fast with 503!
	st.Nodes["node-rocm"].Leases["l1"] = &types.LeaseState{
		ID: "l1", NodeID: "node-rocm", Purpose: "eval", Active: true,
		AllocatedGPUs: []string{"0000:0c:00.0"}, EstRemaining: 120 * time.Second,
	}
	p2 := Decide(st, types.Request{
		ID: "req_mw", Arrival: now, RequestedModel: "qwen3.5-9b", Priority: types.PriorityInteractive,
		SessionKey: "s_mw", EstPromptTokens: 1000, MaxWait: 10 * time.Second,
	}, DefaultPolicy())
	if p2.Action != types.ActionReject || p2.RejectCode != 503 {
		t.Fatalf("Expected 503 reject when lease remaining > MaxWait, got %s code=%d (%s)", p2.Action, p2.RejectCode, p2.RejectReason)
	}
}

func TestExplainRingAndConcurrencyBucketedEWMA(t *testing.T) {
	now := time.Date(2026, 12, 4, 21, 40, 0, 0, time.UTC)
	st := makeTestFleet(now)
	st.Nodes["node-cuda"].Instances["inst_v100"] = &types.InstanceState{
		ID: "inst_v100", NodeID: "node-cuda", Recipe: "qwen4-v100-fnfl", Model: "qwen4",
		Status: types.InstanceReady, AllocatedGPUs: []string{"0000:01:00.0", "0000:02:00.0"},
		SlotsTotal: 4, InteractiveReservedSlots: 1, LastUsed: now,
	}
	eng := NewEngine(st, DefaultPolicy())

	p := eng.Submit(types.Request{
		ID: "req_exp", Arrival: now, RequestedModel: "qwen4", Priority: types.PriorityAgent,
		SessionKey: "sess_ewma", EstPromptTokens: 5000,
	})
	if p.Action != types.ActionRoute {
		t.Fatalf("Expected route, got %s", p.Action)
	}
	rec, ok := eng.Explain("req_exp")
	if !ok || rec.ChosenRecipe != "qwen4-v100-fnfl" || len(rec.Candidates) == 0 {
		t.Fatalf("Expected valid ExplainRecord, got ok=%v rec=%+v", ok, rec)
	}

	eng.Complete("req_exp", CompletionObs{
		ActualPromptTokens: 5000, ReusedTokens: 0, ActualOutputTokens: 1000,
		PrefillMS: 1000, DecodeMS: 3333, // ~5000 t/s prefill, ~300 t/s decode
	})
	inst := st.Nodes["node-cuda"].Instances["inst_v100"]
	if inst.Rates.DecodeTPS[1] < 250 || inst.Rates.PrefillTPS[1] < 4000 {
		t.Fatalf("Expected bucket-1 EWMA updated, got %+v", inst.Rates)
	}
	if len(inst.SessionLRU) != 1 || inst.SessionLRU[0].CachedTokens != 6000 {
		t.Fatalf("Expected session LRU updated with 6000 cached tokens, got %+v", inst.SessionLRU)
	}
}
