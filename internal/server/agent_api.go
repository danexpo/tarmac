package server

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/json"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/types"
)

const HeaderClusterSecret = "X-Tarmac-Cluster-Secret"

func (s *Server) requireClusterSecret(w http.ResponseWriter, r *http.Request) bool {
	cfg := s.Store.Get()
	if cfg == nil || len(cfg.ClusterSecret) == 0 {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "cluster secret unavailable"})
		return false
	}
	got := strings.TrimSpace(r.Header.Get(HeaderClusterSecret))
	if got == "" {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "missing cluster secret"})
		return false
	}
	wantHash := sha256.Sum256(cfg.ClusterSecret)
	gotHash := sha256.Sum256([]byte(got))
	if subtle.ConstantTimeCompare(wantHash[:], gotHash[:]) != 1 {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "invalid cluster secret"})
		return false
	}
	return true
}

func (s *Server) handleAgentHeartbeat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method must be POST"})
		return
	}
	if !s.requireClusterSecret(w, r) {
		return
	}
	var hb types.AgentHeartbeat
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 4<<20)).Decode(&hb); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid heartbeat JSON"})
		return
	}
	if strings.TrimSpace(hb.NodeID) == "" {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "node_id is required"})
		return
	}
	desired := s.Engine.ApplyAgentHeartbeat(hb)
	if s.OnNodeRecipes != nil && hb.AvailableRecipes != nil {
		s.OnNodeRecipes(hb.NodeID, hb.AvailableRecipes)
	}
	writeJSON(w, http.StatusOK, desired)
}

func (s *Server) handleAgentWatch(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method must be GET"})
		return
	}
	if !s.requireClusterSecret(w, r) {
		return
	}
	nodeID := strings.TrimSpace(r.URL.Query().Get("node"))
	if nodeID == "" {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "query parameter 'node' is required"})
		return
	}
	sinceRev, _ := strconv.ParseInt(strings.TrimSpace(r.URL.Query().Get("since_rev")), 10, 64)

	timeout := 25 * time.Second
	if rawT := strings.TrimSpace(r.URL.Query().Get("timeout_ms")); rawT != "" {
		if ms, err := strconv.Atoi(rawT); err == nil && ms > 0 && ms <= 60000 {
			timeout = time.Duration(ms) * time.Millisecond
		}
	}

	ctx, cancel := context.WithTimeout(r.Context(), timeout)
	defer cancel()

	desired, err := s.Engine.WatchDesired(ctx, nodeID, sinceRev)
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		// Clean long-poll timeout -> 204 so agent immediately re-polls.
		w.WriteHeader(http.StatusNoContent)
		return
	}
	writeJSON(w, http.StatusOK, desired)
}

func (s *Server) handleLeases(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.requireAuth(w, r, true); !ok {
		return
	}
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, http.StatusOK, map[string]any{"leases": s.Engine.ListLeases()})
	case http.MethodPost:
		var req scheduler.LeaseRequest
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid lease JSON"})
			return
		}
		grant, err := s.Engine.RequestLease(req)
		if err != nil {
			writeJSON(w, http.StatusConflict, map[string]string{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, grant)
	default:
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
	}
}

func (s *Server) handleLeaseByID(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.requireAuth(w, r, true); !ok {
		return
	}
	if r.Method != http.MethodDelete {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method must be DELETE"})
		return
	}
	leaseID := strings.Trim(strings.TrimPrefix(r.URL.Path, "/v1/tarmac/leases/"), "/")
	if leaseID == "" {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "lease id required"})
		return
	}
	restored, err := s.Engine.ReleaseLeaseByID(leaseID)
	if err != nil {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"status": "released", "lease_id": leaseID, "restored": restored})
}
