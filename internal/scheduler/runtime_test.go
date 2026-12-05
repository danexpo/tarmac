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
