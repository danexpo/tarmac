package server

import (
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/types"
)

// handleUpstreamCompat handles both:
//  1. llama-swap compat: GET /upstream/<model>/health
//  2. Non-LLM service passthrough (HTTP + WebSocket): ANY /upstream/<service>/*
//     Protected by per-key allowed_services (e.g. comfyui, clipbox).
func (s *Server) handleUpstreamCompat(w http.ResponseWriter, r *http.Request) {
	key, ok := s.requireAuth(w, r, false)
	if !ok {
		return
	}
	rest := strings.TrimPrefix(r.URL.Path, "/upstream/")
	if rest == "" {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "service or model name required"})
		return
	}
	var name, subPath string
	if slash := strings.IndexByte(rest, '/'); slash < 0 {
		name = rest
		subPath = "/"
	} else {
		name = rest[:slash]
		subPath = rest[slash:]
	}

	// 1) If this is a model health check (/upstream/<model>/health), serve llama-swap compat.
	cfg := s.Store.Get()
	if cfg != nil && r.Method == http.MethodGet && subPath == "/health" {
		if _, isModel := config.ResolveModel(cfg, name); isModel {
			snap := s.Engine.StatusSnapshot()
			for _, n := range snap.Nodes {
				if n.Health != types.NodeHealthy {
					continue
				}
				for _, inst := range n.Instances {
					if (inst.Model == name || inst.Recipe == name) && inst.Status == types.InstanceReady && !inst.Quarantined {
						writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "node": n.ID, "recipe": inst.Recipe})
						return
					}
				}
			}
			writeJSON(w, http.StatusServiceUnavailable, map[string]any{"status": "unavailable", "model": name})
			return
		}
	}

	// 2) Otherwise treat as a non-LLM service (e.g. comfyui, clipbox) with strict key allow-list.
	if !config.AllowService(key, name) {
		writeJSON(w, http.StatusForbidden, map[string]string{"error": "key is not allowed to access service " + name})
		return
	}

	_, _, upstreamStr, err := s.Engine.EnsureService(r.Context(), name)
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": err.Error()})
		return
	}
	target, err := url.Parse(upstreamStr)
	if err != nil {
		writeJSON(w, http.StatusBadGateway, map[string]string{"error": "invalid service upstream URL"})
		return
	}

	var clusterSecret string
	if cfg != nil && len(cfg.ClusterSecret) > 0 && strings.Contains(upstreamStr, "/proxy/") {
		clusterSecret = string(cfg.ClusterSecret)
	}

	rp := &httputil.ReverseProxy{
		FlushInterval: -1,
		Director: func(req *http.Request) {
			req.URL.Scheme = target.Scheme
			req.URL.Host = target.Host
			req.URL.Path = strings.TrimRight(target.Path, "/") + subPath
			req.URL.RawQuery = r.URL.RawQuery
			req.Host = target.Host
			req.Header.Del("Authorization")
			req.Header.Del("X-Api-Key")
			if clusterSecret != "" {
				req.Header.Set(HeaderClusterSecret, clusterSecret)
			}
		},
	}
	rp.ServeHTTP(w, r)
}
