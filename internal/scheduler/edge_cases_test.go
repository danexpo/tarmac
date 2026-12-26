package scheduler

import (
	"fmt"
	"strings"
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
		ActualPromptTokens: 10000, ReusedTokens: 0, ActualOutputTokens: 1000,
		PrefillMS: 2000, DecodeMS: 3333, // ~5000 t/s prefill, ~300 t/s decode
	})
	inst := st.Nodes["node-cuda"].Instances["inst_v100"]
	if inst.Rates.DecodeTPS[1] < 250 || inst.Rates.PrefillTPS[1] < 4000 {
		t.Fatalf("Expected bucket-1 EWMA updated, got %+v", inst.Rates)
	}
	if len(inst.SessionLRU) != 1 || inst.SessionLRU[0].CachedTokens != 11000 {
		t.Fatalf("Expected session LRU updated with 11000 cached tokens, got %+v", inst.SessionLRU)
	}
}

func TestSmallPrefillAndHeartbeatDoNotPoisonEWMA(t *testing.T) {
	now := time.Date(2026, 12, 26, 16, 0, 0, 0, time.UTC)
	st := makeTestFleet(now)
	st.Nodes["node-cuda"].Instances["inst_v100"] = &types.InstanceState{
		ID: "inst_v100", NodeID: "node-cuda", Recipe: "qwen4-v100-fnfl", Model: "qwen4",
		Status: types.InstanceReady, AllocatedGPUs: []string{"0000:01:00.0", "0000:02:00.0"},
		SlotsTotal: 2, LastUsed: now,
	}
	eng := NewEngine(st, DefaultPolicy())

	// Small 1500-token follow-up read at slow 250 tok/s must NOT populate or poison PrefillTPS.
	p := eng.Submit(types.Request{
		ID: "req_small", Arrival: now, RequestedModel: "qwen4", Priority: types.PriorityInteractive,
		SessionKey: "sess_1", EstPromptTokens: 20000,
	})
	if p.Action != types.ActionRoute {
		t.Fatalf("expected route, got %s", p.Action)
	}
	eng.Complete("req_small", CompletionObs{
		ActualPromptTokens: 20000, ReusedTokens: 18500, ActualOutputTokens: 200,
		PrefillMS: 6000, DecodeMS: 2000,
	})
	inst := st.Nodes["node-cuda"].Instances["inst_v100"]
	if v := inst.Rates.PrefillTPS[1]; v != 0 {
		t.Fatalf("expected small 1500-token prefill to be ignored, got PrefillTPS[1]=%v", v)
	}

	// Telemetry heartbeat with noisy PrefillTPS=220 must also not poison PrefillTPS.
	eng.SyncExternalInstance(ExternalSync{
		NodeID: "node-cuda", InstanceID: "inst_v100", RecipeName: "qwen4-v100-fnfl",
		Healthy: true, NodeHealth: types.NodeHealthy, SlotsTotal: 2,
		DecodeTPS: 250, PrefillTPS: 220,
	})
	if v := inst.Rates.PrefillTPS[1]; v != 0 {
		t.Fatalf("expected heartbeat PrefillTPS to be ignored, got PrefillTPS[1]=%v", v)
	}
}

func TestCacheSessionsRetainsDiskParkedSessions(t *testing.T) {
	now := time.Date(2026, 12, 26, 16, 0, 0, 0, time.UTC)
	st := makeTestFleet(now)
	rec := st.Nodes["node-cuda"].AvailableRecipes["qwen4-v100-fnfl"]
	rec.Capabilities.Slots = 1
	rec.Capabilities.CacheSessions = 8
	st.Nodes["node-cuda"].AvailableRecipes["qwen4-v100-fnfl"] = rec
	st.Nodes["node-cuda"].Instances["inst_v100"] = &types.InstanceState{
		ID: "inst_v100", NodeID: "node-cuda", Recipe: "qwen4-v100-fnfl", Model: "qwen4",
		Status: types.InstanceReady, AllocatedGPUs: []string{"0000:01:00.0", "0000:02:00.0"},
		SlotsTotal: 1, LastUsed: now,
	}
	eng := NewEngine(st, DefaultPolicy())

	for i := 0; i < 5; i++ {
		id := fmt.Sprintf("req_s%d", i)
		sess := fmt.Sprintf("sess_%d", i)
		p := eng.Submit(types.Request{
			ID: id, Arrival: now.Add(time.Duration(i) * time.Second),
			RequestedModel: "qwen4", Priority: types.PriorityInteractive,
			SessionKey: sess, EstPromptTokens: 10000,
		})
		if p.Action != types.ActionRoute {
			t.Fatalf("req %d: expected route, got %s", i, p.Action)
		}
		eng.Complete(id, CompletionObs{
			ActualPromptTokens: 10000, ActualOutputTokens: 200, PrefillMS: 2000, DecodeMS: 1000,
		})
	}
	inst := st.Nodes["node-cuda"].Instances["inst_v100"]
	if len(inst.SessionLRU) != 5 {
		t.Fatalf("expected 5 retained sessions with cache_sessions=8 on 1-slot recipe, got %d", len(inst.SessionLRU))
	}
}

func TestOfflineExternalCapableRecipeReturns503Not422(t *testing.T) {
	now := time.Date(2026, 12, 8, 21, 10, 0, 0, time.UTC)
	st := makeTestFleet(now)
	// Mark V100 262K recipe external and not running (simulating V100 box offline for testing).
	v100Rec := st.Nodes["node-cuda"].AvailableRecipes["qwen4-v100-fnfl"]
	v100Rec.Lifecycle.Driver = "external"
	st.Nodes["node-cuda"].AvailableRecipes["qwen4-v100-fnfl"] = v100Rec

	// 160K prompt exceeds PC 131K (grey zone 150.7K) but fits V100 262K -> transient 503, not permanent 422.
	p503 := Decide(st, types.Request{
		ID: "req_160k", Arrival: now, RequestedModel: "qwen4", Priority: types.PriorityInteractive,
		EstPromptTokens: 160000,
	}, DefaultPolicy())
	if p503.Action != types.ActionReject || p503.RejectCode != 503 {
		t.Fatalf("Expected retryable 503 when capable external recipe is offline, got %s code=%d (%s)", p503.Action, p503.RejectCode, p503.RejectReason)
	}
	if !strings.Contains(p503.RejectReason, "external recipe is not running") {
		t.Fatalf("Expected clear offline reason, got %q", p503.RejectReason)
	}

	// 600K prompt exceeds EVERY recipe on every node -> still permanent 422 with candidate details.
	p422 := Decide(st, types.Request{
		ID: "req_600k", Arrival: now, RequestedModel: "qwen4", Priority: types.PriorityInteractive,
		EstPromptTokens: 600000,
	}, DefaultPolicy())
	if p422.Action != types.ActionReject || p422.RejectCode != 422 {
		t.Fatalf("Expected 422 for impossible prompt length, got %s code=%d (%s)", p422.Action, p422.RejectCode, p422.RejectReason)
	}
	if !strings.Contains(p422.RejectReason, "exceeds recipe context") {
		t.Fatalf("Expected context detail in 422 reason, got %q", p422.RejectReason)
	}
}

func TestBusyGPUTemporaryBlockQueuesInsteadOf422(t *testing.T) {
	now := time.Date(2026, 12, 8, 21, 15, 0, 0, time.UTC)
	st := makeTestFleet(now)
	delete(st.Nodes, "node-cuda")

	// Expand PC Q4 to 262K and mark PC FNFL (32K) warm and actively serving 1 in-flight request.
	q4Rec := st.Nodes["node-rocm"].AvailableRecipes["qwen4-pc-q4"]
	q4Rec.Capabilities.Context = 262144
	q4Rec.Capabilities.MaxPoolContext = 262144
	st.Nodes["node-rocm"].AvailableRecipes["qwen4-pc-q4"] = q4Rec

	st.Nodes["node-rocm"].Instances["inst_pc_fnfl"] = &types.InstanceState{
		ID: "inst_pc_fnfl", NodeID: "node-rocm", Recipe: "qwen4-pc-fnfl", Model: "qwen4",
		Status: types.InstanceReady, AllocatedGPUs: []string{"0000:0f:00.0", "0000:0c:00.0"},
		SlotsTotal: 2, InFlight: 0, LastUsed: now,
	}
	eng := NewEngine(st, DefaultPolicy())

	// Put 1 active request onto qwen4-pc-fnfl so both GPUs are temporarily busy.
	pActive := eng.Submit(types.Request{
		ID: "req_short", Arrival: now, RequestedModel: "qwen4", Priority: types.PriorityAgent,
		EstPromptTokens: 4000,
	})
	if pActive.Action != types.ActionRoute || pActive.TargetRecipe != "qwen4-pc-fnfl" {
		t.Fatalf("Expected short request on warm qwen4-pc-fnfl, got %s/%s", pActive.Action, pActive.TargetRecipe)
	}

	// Long 160K request arrives needing qwen4-pc-q4 on the same GPUs -> MUST queue (not 422)!
	pLong := eng.Submit(types.Request{
		ID: "req_long", Arrival: now.Add(time.Second), RequestedModel: "qwen4", Priority: types.PriorityInteractive,
		EstPromptTokens: 160000,
	})
	if pLong.Action != types.ActionQueue {
		t.Fatalf("Expected ActionQueue when GPUs are busy with another recipe, got %s code=%d (%s)", pLong.Action, pLong.RejectCode, pLong.RejectReason)
	}

	// Once req_short completes, drainQueueLocked must immediately cold-start qwen4-pc-q4 (evicting idle qwen4-pc-fnfl).
	woken := eng.Complete("req_short", CompletionObs{ActualPromptTokens: 4000, ActualOutputTokens: 100})
	if len(woken) != 1 || woken[0].Action != types.ActionStartAndRoute || woken[0].TargetRecipe != "qwen4-pc-q4" {
		t.Fatalf("Expected queued long request to trigger qwen4-pc-q4 start after short turn completes, got %+v", woken)
	}
}
