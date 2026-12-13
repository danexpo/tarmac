package scheduler

import (
	"context"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

func TestQueueWaitDispatchAndClientCancel(t *testing.T) {
	now := time.Date(2026, 12, 4, 22, 0, 0, 0, time.UTC)
	st := makeTestFleet(now)
	delete(st.Nodes, "node-rocm")

	// Single-slot V100 instance currently busy.
	st.Nodes["node-cuda"].Instances["inst_v100"] = &types.InstanceState{
		ID: "inst_v100", NodeID: "node-cuda", Recipe: "qwen4-v100-fnfl", Model: "qwen4",
		Status: types.InstanceReady, AllocatedGPUs: []string{"0000:01:00.0", "0000:02:00.0"},
		SlotsTotal: 1, LastUsed: now,
	}
	eng := NewEngine(st, DefaultPolicy())

	p1 := eng.Submit(types.Request{
		ID: "r1", Arrival: now, RequestedModel: "qwen4", Priority: types.PriorityAgent,
		SessionKey: "s1", EstPromptTokens: 2000,
	})
	if p1.Action != types.ActionRoute {
		t.Fatalf("r1 expected route, got %s", p1.Action)
	}

	// r2 queues and waits; r3 queues and cancels when client disconnects.
	p2 := eng.Submit(types.Request{
		ID: "r2", Arrival: now, RequestedModel: "qwen4", Priority: types.PriorityInteractive,
		SessionKey: "s2", EstPromptTokens: 2000,
	})
	p3 := eng.Submit(types.Request{
		ID: "r3", Arrival: now, RequestedModel: "qwen4", Priority: types.PriorityBatch,
		SessionKey: "s3", EstPromptTokens: 2000,
	})
	if p2.Action != types.ActionQueue || p3.Action != types.ActionQueue {
		t.Fatalf("expected r2 and r3 queued, got %s and %s", p2.Action, p3.Action)
	}

	// Cancel r3 via context cancellation.
	cancelCtx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := eng.Wait(cancelCtx, "r3"); err == nil {
		t.Fatal("expected Wait(r3) to fail on cancelled ctx")
	}
	if eng.QueueLen() != 1 {
		t.Fatalf("expected r3 removed from queue after cancel, got QueueLen=%d", eng.QueueLen())
	}

	// Wait for r2 in a goroutine, then complete r1 -> r2 wakes with ActionRoute!
	waitDone := make(chan types.Plan, 1)
	go func() {
		plan, err := eng.Wait(context.Background(), "r2")
		if err != nil {
			t.Errorf("Wait(r2) unexpected error: %v", err)
			return
		}
		waitDone <- plan
	}()

	eng.Complete("r1", CompletionObs{ActualPromptTokens: 2000, ActualOutputTokens: 300, PrefillMS: 400, DecodeMS: 1000})

	select {
	case got := <-waitDone:
		if got.Action != types.ActionRoute || got.TargetInstanceID != "inst_v100" {
			t.Fatalf("expected r2 woke with route to inst_v100, got %+v", got)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for r2 wakeup")
	}
}

func TestRecordFailureQuarantineAndSyncExternal(t *testing.T) {
	now := time.Date(2026, 12, 4, 22, 10, 0, 0, time.UTC)
	st := makeTestFleet(now)
	eng := NewEngine(st, DefaultPolicy())

	// Sync V100 external instance ready -> appears in StatusSnapshot.
	eng.SyncExternalInstance(ExternalSync{
		NodeID:     "node-cuda",
		InstanceID: "ext_v100",
		RecipeName: "qwen4-v100-fnfl",
		Healthy:    true,
		NodeHealth: types.NodeHealthy,
		SlotsTotal: 4,
		DecodeTPS:  290,
		PrefillTPS: 6100,
	})
	snap := eng.StatusSnapshot()
	if len(snap.Nodes) != 2 {
		t.Fatalf("expected 2 nodes in snapshot, got %d", len(snap.Nodes))
	}

	// Quarantine V100 instance immediately after connection failure -> next qwen4 request routes to PC!
	eng.RecordFailure("node-cuda", "ext_v100", 30*time.Second, true)
	p := eng.Submit(types.Request{
		ID: "req_failover", Arrival: now, RequestedModel: "qwen4", Priority: types.PriorityAgent,
		SessionKey: "s_fo", EstPromptTokens: 4000,
	})
	if p.TargetNodeID != "node-rocm" {
		t.Fatalf("expected failover to node-rocm while ext_v100 quarantined, got %s (%s)", p.TargetNodeID, p.Explain.Reason)
	}
}

func TestStatusSnapshotAggregateDecodeTPS(t *testing.T) {
	now := time.Date(2026, 12, 13, 15, 0, 0, 0, time.UTC)
	st := makeTestFleet(now)
	st.Nodes["node-cuda"].Instances["inst_v100"] = &types.InstanceState{
		ID:            "inst_v100",
		NodeID:        "node-cuda",
		Recipe:        "qwen4-v100-fnfl",
		Model:         "qwen4",
		Status:        types.InstanceReady,
		AllocatedGPUs: []string{"0000:01:00.0", "0000:02:00.0"},
		SlotsTotal:    4,
		InFlight:      0,
		Rates: types.RateEWMA{
			DecodeTPS: map[int]float64{
				1: 280.0,
				2: 180.0,
				3: 100.0,
			},
			PrefillTPS: map[int]float64{1: 6000.0, 3: 3000.0},
		},
	}
	eng := NewEngine(st, DefaultPolicy())

	// 1) Idle: per-slot DecodeTPS reports solo rate; aggregate/node/fleet totals stay 0.
	snap := eng.StatusSnapshot()
	if snap.TotalDecodeTPS != 0 {
		t.Fatalf("idle fleet TotalDecodeTPS = %v, want 0", snap.TotalDecodeTPS)
	}
	var cudaNode *NodeStatusSummary
	for i := range snap.Nodes {
		if snap.Nodes[i].ID == "node-cuda" {
			cudaNode = &snap.Nodes[i]
			break
		}
	}
	if cudaNode == nil || len(cudaNode.Instances) != 1 {
		t.Fatalf("expected node-cuda with 1 instance, got %+v", snap.Nodes)
	}
	if cudaNode.TotalDecodeTPS != 0 {
		t.Fatalf("idle node TotalDecodeTPS = %v, want 0", cudaNode.TotalDecodeTPS)
	}
	if cudaNode.Instances[0].DecodeTPS != 280.0 || cudaNode.Instances[0].AggregateDecodeTPS != 0 {
		t.Fatalf("idle instance decode=%v agg=%v, want 280 / 0", cudaNode.Instances[0].DecodeTPS, cudaNode.Instances[0].AggregateDecodeTPS)
	}

	// 2) Single active slot: per-slot == aggregate == node total.
	st.Nodes["node-cuda"].Instances["inst_v100"].InFlight = 1
	snap = eng.StatusSnapshot()
	if snap.TotalDecodeTPS != 280.0 {
		t.Fatalf("1-slot fleet TotalDecodeTPS = %v, want 280", snap.TotalDecodeTPS)
	}
	if snap.Nodes[0].TotalDecodeTPS != 280.0 {
		t.Fatalf("1-slot node TotalDecodeTPS = %v, want 280", snap.Nodes[0].TotalDecodeTPS)
	}
	if snap.Nodes[0].Instances[0].DecodeTPS != 280.0 || snap.Nodes[0].Instances[0].AggregateDecodeTPS != 280.0 {
		t.Fatalf("1-slot instance decode=%v agg=%v, want 280 / 280", snap.Nodes[0].Instances[0].DecodeTPS, snap.Nodes[0].Instances[0].AggregateDecodeTPS)
	}

	// 3) 4/4 slots on node-cuda (100 t/s per slot = 400 t/s) + second active instance on node-cuda (1/2 at 75 t/s)
	//    + active instance on node-rocm (2/2 at 90 t/s = 180 t/s).
	st.Nodes["node-cuda"].Instances["inst_v100"].InFlight = 4
	st.Nodes["node-cuda"].Instances["inst_side"] = &types.InstanceState{
		ID:         "inst_side",
		NodeID:     "node-cuda",
		Recipe:     "qwen4-v100-fnfl",
		Model:      "qwen4",
		Status:     types.InstanceReady,
		SlotsTotal: 2,
		InFlight:   1,
		Rates: types.RateEWMA{
			DecodeTPS: map[int]float64{1: 75.0},
		},
	}
	st.Nodes["node-rocm"].Instances["inst_pc"] = &types.InstanceState{
		ID:         "inst_pc",
		NodeID:     "node-rocm",
		Recipe:     "qwen4-pc-fnfl",
		Model:      "qwen4",
		Status:     types.InstanceReady,
		SlotsTotal: 2,
		InFlight:   2,
		Rates: types.RateEWMA{
			DecodeTPS: map[int]float64{2: 90.0},
		},
	}

	snap = eng.StatusSnapshot()
	dash := eng.DashboardSnapshot()

	if snap.TotalDecodeTPS != 655.0 {
		t.Fatalf("multi-node fleet TotalDecodeTPS = %v, want 655 (400 + 75 + 180)", snap.TotalDecodeTPS)
	}
	if dash.Summary.TotalDecodeTPS != snap.TotalDecodeTPS {
		t.Fatalf("DashboardSummary.TotalDecodeTPS = %v != StatusSnapshot.TotalDecodeTPS = %v", dash.Summary.TotalDecodeTPS, snap.TotalDecodeTPS)
	}

	byNode := make(map[string]NodeStatusSummary, len(snap.Nodes))
	for _, n := range snap.Nodes {
		byNode[n.ID] = n
	}
	if got := byNode["node-cuda"].TotalDecodeTPS; got != 475.0 {
		t.Fatalf("node-cuda TotalDecodeTPS = %v, want 475", got)
	}
	if got := byNode["node-rocm"].TotalDecodeTPS; got != 180.0 {
		t.Fatalf("node-rocm TotalDecodeTPS = %v, want 180", got)
	}
	for _, inst := range byNode["node-cuda"].Instances {
		if inst.ID == "inst_v100" {
			if inst.DecodeTPS != 100.0 || inst.AggregateDecodeTPS != 400.0 {
				t.Fatalf("inst_v100 decode=%v agg=%v, want 100 / 400", inst.DecodeTPS, inst.AggregateDecodeTPS)
			}
		}
	}
}
