package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/types"
)

func TestAgentHeartbeatWatchAndLeaseAPI(t *testing.T) {
	srv, _ := newTestServer(t, "http://127.0.0.1:1")
	h := srv.Handler()

	// 1) Heartbeat rejected without cluster secret.
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/tarmac/agent/heartbeat", bytes.NewBufferString(`{"node_id":"node-rocm"}`))
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without cluster secret, got %d", rec.Code)
	}

	// 2) Valid agent heartbeat registers GPUs & returns DesiredState.
	hbBytes, _ := json.Marshal(types.AgentHeartbeat{
		NodeID:   "node-rocm",
		DataAddr: "http://127.0.0.1:8190",
		Host:     types.HostState{RAMTotalGB: 128, RAMAvailGB: 96, RAMHeadroomGB: 8},
		GPUs: []types.GPUState{
			{PCIAddr: "0000:0f:00.0", BackendIndex: 0, Backend: "rocm", VRAMTotalGB: 16},
			{PCIAddr: "0000:0c:00.0", BackendIndex: 1, Backend: "rocm", VRAMTotalGB: 16},
		},
	})
	rec2 := httptest.NewRecorder()
	req2 := httptest.NewRequest(http.MethodPost, "/v1/tarmac/agent/heartbeat", bytes.NewReader(hbBytes))
	req2.Header.Set(HeaderClusterSecret, "test-server-secret-32-bytes-long")
	h.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("expected 200 on valid heartbeat, got %d: %s", rec2.Code, rec2.Body.String())
	}
	var ds types.DesiredState
	if err := json.Unmarshal(rec2.Body.Bytes(), &ds); err != nil || ds.NodeID != "node-rocm" || ds.Epoch == 0 {
		t.Fatalf("unexpected DesiredState: %+v (err=%v)", ds, err)
	}

	// 3) Admin requests a 1-GPU lease -> receives mapped GPU index & PCI address.
	rec3 := httptest.NewRecorder()
	req3 := httptest.NewRequest(http.MethodPost, "/v1/tarmac/leases",
		bytes.NewBufferString(`{"node":"node-rocm","owner":"dan","purpose":"eval","gpu_count":1,"ram_gb":16}`))
	req3.Header.Set("Authorization", "Bearer sk-admin")
	h.ServeHTTP(rec3, req3)
	if rec3.Code != http.StatusOK {
		t.Fatalf("expected 200 on POST /v1/tarmac/leases, got %d: %s", rec3.Code, rec3.Body.String())
	}
	var grant scheduler.LeaseGrant
	if err := json.Unmarshal(rec3.Body.Bytes(), &grant); err != nil || len(grant.AllocatedGPUs) != 1 || grant.LeaseID == "" {
		t.Fatalf("unexpected LeaseGrant: %+v", grant)
	}

	// 4) Agent watch with old revision returns immediately with the new lease!
	rec4 := httptest.NewRecorder()
	req4 := httptest.NewRequest(http.MethodGet, "/v1/tarmac/agent/watch?node=node-rocm&since_rev=0&timeout_ms=500", nil)
	req4.Header.Set(HeaderClusterSecret, "test-server-secret-32-bytes-long")
	h.ServeHTTP(rec4, req4)
	if rec4.Code != http.StatusOK {
		t.Fatalf("expected 200 on watch, got %d", rec4.Code)
	}
	var ds2 types.DesiredState
	_ = json.Unmarshal(rec4.Body.Bytes(), &ds2)
	if len(ds2.Leases) != 1 || ds2.Leases[0].LeaseID != grant.LeaseID {
		t.Fatalf("expected watch to return lease %s, got %+v", grant.LeaseID, ds2.Leases)
	}

	// 5) Release lease via DELETE /v1/tarmac/leases/<id>.
	rec5 := httptest.NewRecorder()
	req5 := httptest.NewRequest(http.MethodDelete, "/v1/tarmac/leases/"+grant.LeaseID, nil)
	req5.Header.Set("Authorization", "Bearer sk-admin")
	h.ServeHTTP(rec5, req5)
	if rec5.Code != http.StatusOK {
		t.Fatalf("expected 200 on DELETE lease, got %d: %s", rec5.Code, rec5.Body.String())
	}
}
