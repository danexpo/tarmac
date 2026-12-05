package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/envelope"
	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/types"
)

func setupProxyTest(t *testing.T, v100URL, pcURL string) (*Handler, *scheduler.Engine) {
	t.Helper()
	cfg := &config.CoordinatorConfig{
		ClusterSecret: []byte("test-cluster-secret-for-proxy-tests"),
		APIKeys: []config.APIKeySpec{
			{
				Name:            "claude-code",
				Key:             "sk-test-claude",
				Scope:           config.ScopeData,
				DefaultPriority: types.PriorityAgent,
				MaxPriority:     types.PriorityAgent,
				AllowPin:        true,
				AllowedModels:   []string{"*"},
			},
		},
		Models: map[string]types.ModelSpec{
			"qwen4": {
				ID:           "qwen4",
				DisplayName:  "Qwen4 35B-A3B",
				Listed:       true,
				Guaranteed:   types.Envelope{Context: 131072, Vision: true, Tools: true},
				QualityOrder: []string{"qwen4-v100", "qwen4-pc"},
			},
		},
	}
	store := config.NewStore(cfg)

	now := time.Now()
	st := scheduler.NewFleetState(now)
	st.Models = cfg.Models
	st.Nodes["node-cuda"] = &types.NodeState{
		ID:            "node-cuda",
		Health:        types.NodeHealthy,
		LastHeartbeat: now,
		AvailableRecipes: map[string]types.RecipeSpec{
			"qwen4-v100": {
				Name:         "qwen4-v100",
				Model:        "qwen4",
				Capabilities: types.RecipeCapabilities{Context: 262144, Vision: true, Tools: true, Slots: 2},
				Priors:       types.RecipePriors{ColdLoadS: 10, PrefillTPS: 6000, DecodeTPS: 280},
				Protocol:     types.ProtocolSpec{Adapter: "llm-api", Upstream: v100URL},
			},
		},
		Instances: map[string]*types.InstanceState{
			"inst_v100": {
				ID: "inst_v100", NodeID: "node-cuda", Recipe: "qwen4-v100", Model: "qwen4",
				Status: types.InstanceReady, SlotsTotal: 2, LastUsed: now,
			},
		},
	}
	st.Nodes["node-rocm"] = &types.NodeState{
		ID:            "node-rocm",
		Health:        types.NodeHealthy,
		LastHeartbeat: now,
		AvailableRecipes: map[string]types.RecipeSpec{
			"qwen4-pc": {
				Name:         "qwen4-pc",
				Model:        "qwen4",
				Capabilities: types.RecipeCapabilities{Context: 131072, Vision: true, Tools: true, Slots: 1},
				Priors:       types.RecipePriors{ColdLoadS: 6, PrefillTPS: 2000, DecodeTPS: 200},
				Protocol:     types.ProtocolSpec{Adapter: "llm-api", Upstream: pcURL},
			},
		},
		Instances: map[string]*types.InstanceState{
			"inst_pc": {
				ID: "inst_pc", NodeID: "node-rocm", Recipe: "qwen4-pc", Model: "qwen4",
				Status: types.InstanceReady, SlotsTotal: 1, LastUsed: now,
			},
		},
	}

	eng := scheduler.NewEngine(st, scheduler.DefaultPolicy())
	eng.UseRealClock(true)
	h := NewHandler(store, eng, envelope.NewRatioCalibrator())
	return h, eng
}

func TestOpenAIStreamingAndUsageCalibration(t *testing.T) {
	v100 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" {
			t.Errorf("upstream should not receive client Tarmac Authorization header")
		}
		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)
		fmt.Fprint(w, "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n")
		flusher.Flush()
		time.Sleep(15 * time.Millisecond)
		fmt.Fprint(w, "data: {\"id\":\"1\",\"choices\":[],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":40,\"prompt_tokens_details\":{\"cached_tokens\":80}}}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer v100.Close()

	h, eng := setupProxyTest(t, v100.URL, "http://127.0.0.1:1")
	srv := httptest.NewServer(h.HandleLLM(types.ProtocolOpenAIChat))
	defer srv.Close()

	body := `{"model":"qwen4","stream":true,"messages":[{"role":"user","content":"say hello"}]}`
	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer sk-test-claude")
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("request failed: %v", err)
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(resp.Body)

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", resp.StatusCode, string(data))
	}
	if resp.Header.Get("X-Tarmac-Node") != "node-cuda" || resp.Header.Get("X-Tarmac-Recipe") != "qwen4-v100" {
		t.Fatalf("unexpected routing headers: node=%q recipe=%q", resp.Header.Get("X-Tarmac-Node"), resp.Header.Get("X-Tarmac-Recipe"))
	}
	if !strings.Contains(string(data), "Hello") {
		t.Fatalf("missing streamed content: %s", string(data))
	}

	reqID := resp.Header.Get("X-Tarmac-Request-Id")
	if _, ok := eng.Explain(reqID); !ok {
		t.Fatalf("expected ExplainRecord stored for %q", reqID)
	}
}

func TestFirstByteFailoverQuarantinesBadUpstream(t *testing.T) {
	var v100Calls atomic.Int32
	v100 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		v100Calls.Add(1)
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer v100.Close()

	pc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"msg_1","type":"message","usage":{"input_tokens":50,"output_tokens":20}}`))
	}))
	defer pc.Close()

	h, _ := setupProxyTest(t, v100.URL, pc.URL)
	srv := httptest.NewServer(h.HandleLLM(types.ProtocolAnthropicMessages))
	defer srv.Close()

	body := `{"model":"qwen4","max_tokens":256,"messages":[{"role":"user","content":"hi"}]}`
	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/messages", strings.NewReader(body))
	req.Header.Set("x-api-key", "sk-test-claude")
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("request failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("expected 200 after failover, got %d: %s", resp.StatusCode, string(b))
	}
	if resp.Header.Get("X-Tarmac-Node") != "node-rocm" {
		t.Fatalf("expected failover to node-rocm, got %q", resp.Header.Get("X-Tarmac-Node"))
	}
	if v100Calls.Load() != 1 {
		t.Fatalf("expected v100 tried once before quarantine, got %d", v100Calls.Load())
	}
}

func TestClientDisconnectCancelsUpstreamAndFreesSlot(t *testing.T) {
	upCancelled := make(chan struct{}, 1)
	v100 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body) // real inference servers read the prompt body before prefill
		<-r.Context().Done()
		upCancelled <- struct{}{}
	}))
	defer v100.Close()

	h, eng := setupProxyTest(t, v100.URL, "http://127.0.0.1:1")
	srv := httptest.NewServer(h.HandleLLM(types.ProtocolOpenAIChat))
	defer srv.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Millisecond)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/v1/chat/completions",
		bytes.NewBufferString(`{"model":"qwen4","messages":[{"role":"user","content":"long prefill"}]}`))
	req.Header.Set("Authorization", "Bearer sk-test-claude")

	_, _ = http.DefaultClient.Do(req)

	select {
	case <-upCancelled:
	case <-time.After(2 * time.Second):
		t.Fatal("upstream request was not cancelled when client disconnected")
	}

	// Wait briefly for server goroutine to release slot and ensure healthy upstream was NOT quarantined!
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		snap := eng.StatusSnapshot()
		if snap.Active == 0 {
			for _, n := range snap.Nodes {
				for _, inst := range n.Instances {
					if inst.Quarantined {
						t.Fatalf("client disconnect must NOT quarantine healthy instance %s", inst.ID)
					}
				}
			}
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("expected active requests to drop to 0 after disconnect, got %d", eng.StatusSnapshot().Active)
}

func TestStatefulResponsesRejectedAndAnthropicErrorShape(t *testing.T) {
	h, _ := setupProxyTest(t, "http://127.0.0.1:1", "http://127.0.0.1:1")

	// 1) OpenAI Responses with previous_response_id -> 400
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/responses",
		strings.NewReader(`{"model":"qwen4","previous_response_id":"resp_123","input":"hi"}`))
	req.Header.Set("Authorization", "Bearer sk-test-claude")
	h.HandleLLM(types.ProtocolOpenAIResponses)(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for stateful /v1/responses, got %d: %s", rec.Code, rec.Body.String())
	}

	// 2) Unknown model on Anthropic endpoint -> native Anthropic error JSON
	rec2 := httptest.NewRecorder()
	req2 := httptest.NewRequest(http.MethodPost, "/v1/messages",
		strings.NewReader(`{"model":"does-not-exist","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`))
	req2.Header.Set("x-api-key", "sk-test-claude")
	h.HandleLLM(types.ProtocolAnthropicMessages)(rec2, req2)
	if rec2.Code != http.StatusNotFound {
		t.Fatalf("expected 404, got %d", rec2.Code)
	}
	var anthErr map[string]any
	if err := json.Unmarshal(rec2.Body.Bytes(), &anthErr); err != nil || anthErr["type"] != "error" {
		t.Fatalf("expected Anthropic error shape {type:error}, got: %s", rec2.Body.String())
	}
}

func TestOpenAIEmbeddingsAndCompletionsProxy(t *testing.T) {
	var seenPaths []string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenPaths = append(seenPaths, r.URL.Path)
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/v1/embeddings":
			_, _ = w.Write([]byte(`{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1,0.2]}],"model":"qwen4","usage":{"prompt_tokens":6,"total_tokens":6}}`))
		case "/v1/completions":
			_, _ = w.Write([]byte(`{"id":"cmpl-1","object":"text_completion","choices":[{"text":" return n"}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer up.Close()

	h, _ := setupProxyTest(t, up.URL, up.URL)

	// /v1/embeddings
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/embeddings",
		strings.NewReader(`{"model":"qwen4","input":["hello","world"]}`))
	req.Header.Set("Authorization", "Bearer sk-test-claude")
	h.HandleLLM(types.ProtocolOpenAIEmbeddings)(rec, req)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"embedding"`) {
		t.Fatalf("embeddings failed: %d %s", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("X-Tarmac-Node") == "" {
		t.Fatalf("missing X-Tarmac-Node header on embeddings response")
	}

	// /v1/completions
	rec2 := httptest.NewRecorder()
	req2 := httptest.NewRequest(http.MethodPost, "/v1/completions",
		strings.NewReader(`{"model":"qwen4","prompt":"def f(n):","max_tokens":16}`))
	req2.Header.Set("Authorization", "Bearer sk-test-claude")
	h.HandleLLM(types.ProtocolOpenAICompletions)(rec2, req2)
	if rec2.Code != http.StatusOK || !strings.Contains(rec2.Body.String(), `"text_completion"`) {
		t.Fatalf("completions failed: %d %s", rec2.Code, rec2.Body.String())
	}
	if len(seenPaths) != 2 || seenPaths[0] != "/v1/embeddings" || seenPaths[1] != "/v1/completions" {
		t.Fatalf("unexpected upstream paths: %v", seenPaths)
	}
}

// setupFallbackTest builds a two-model fleet: "primary" (fallback_models: ["backup-alias"])
// on node-a and "backup" on node-b. primaryHealth controls node-a.
func setupFallbackTest(t *testing.T, primaryURL, backupURL string, primaryHealth types.NodeHealth, keys []config.APIKeySpec) *Handler {
	t.Helper()
	cfg := &config.CoordinatorConfig{
		ClusterSecret: []byte("test-cluster-secret-for-proxy-tests"),
		APIKeys:       keys,
		Models: map[string]types.ModelSpec{
			"primary": {
				ID: "primary", Listed: true,
				Guaranteed:     types.Envelope{Context: 32768},
				QualityOrder:   []string{"primary-r"},
				FallbackModels: []string{"backup-alias"},
			},
			"backup": {
				ID: "backup", Listed: true,
				Guaranteed:   types.Envelope{Context: 32768},
				QualityOrder: []string{"backup-r"},
				Aliases:      map[string]types.AliasSpec{"backup-alias": {}},
			},
		},
	}
	now := time.Now()
	st := scheduler.NewFleetState(now)
	st.Models = cfg.Models
	node := func(id, recipe, model, url string, health types.NodeHealth) *types.NodeState {
		return &types.NodeState{
			ID: id, Health: health, LastHeartbeat: now,
			AvailableRecipes: map[string]types.RecipeSpec{
				recipe: {
					Name: recipe, Model: model,
					Capabilities: types.RecipeCapabilities{Context: 32768, Slots: 2},
					Priors:       types.RecipePriors{ColdLoadS: 5, PrefillTPS: 2000, DecodeTPS: 100},
					Protocol:     types.ProtocolSpec{Adapter: "llm-api", Upstream: url},
				},
			},
			Instances: map[string]*types.InstanceState{
				"inst_" + id: {
					ID: "inst_" + id, NodeID: id, Recipe: recipe, Model: model,
					Status: types.InstanceReady, SlotsTotal: 2, LastUsed: now,
				},
			},
		}
	}
	st.Nodes["node-a"] = node("node-a", "primary-r", "primary", primaryURL, primaryHealth)
	st.Nodes["node-b"] = node("node-b", "backup-r", "backup", backupURL, types.NodeHealthy)
	eng := scheduler.NewEngine(st, scheduler.DefaultPolicy())
	eng.UseRealClock(true)
	return NewHandler(config.NewStore(cfg), eng, envelope.NewRatioCalibrator())
}

func dataKey(name, secret string, models []string, rl *config.RateLimitSpec) config.APIKeySpec {
	return config.APIKeySpec{
		Name: name, Key: secret, Scope: config.ScopeData,
		DefaultPriority: types.PriorityAgent, MaxPriority: types.PriorityAgent,
		AllowedModels: models, RateLimit: rl,
	}
}

func jsonUpstream(t *testing.T, calls *atomic.Int32, usage string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"id":"x","object":"chat.completion","usage":%s}`, usage)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func doLLM(h *Handler, proto types.ProtocolKind, authHeader, authValue, body string) *httptest.ResponseRecorder {
	rec := httptest.NewRecorder()
	path := "/v1/chat/completions"
	if proto == types.ProtocolAnthropicMessages {
		path = "/v1/messages"
	}
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	req.Header.Set(authHeader, authValue)
	h.HandleLLM(proto)(rec, req)
	return rec
}

const chatBody = `{"model":"primary","messages":[{"role":"user","content":"hi"}]}`
const anthBody = `{"model":"primary","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`

func TestRateLimitRPMReturns429OpenAIShape(t *testing.T) {
	var calls atomic.Int32
	up := jsonUpstream(t, &calls, `{"prompt_tokens":5,"completion_tokens":5}`)
	h := setupFallbackTest(t, up.URL, up.URL, types.NodeHealthy, []config.APIKeySpec{
		dataKey("limited", "sk-limited", []string{"*"}, &config.RateLimitSpec{RequestsPerMinute: 2}),
	})

	for i, wantRemaining := range []string{"1", "0"} {
		rec := doLLM(h, types.ProtocolOpenAIChat, "Authorization", "Bearer sk-limited", chatBody)
		if rec.Code != http.StatusOK {
			t.Fatalf("request %d: %d %s", i, rec.Code, rec.Body.String())
		}
		if got := rec.Header().Get(HeaderRateLimitRemainingReqs); got != wantRemaining {
			t.Fatalf("request %d: remaining requests = %q, want %q", i, got, wantRemaining)
		}
		if rec.Header().Get(HeaderRateLimitRemainingDayTok) != "" {
			t.Fatal("daily header must be absent when daily_tokens is unlimited")
		}
	}

	rec := doLLM(h, types.ProtocolOpenAIChat, "Authorization", "Bearer sk-limited", chatBody)
	if rec.Code != http.StatusTooManyRequests {
		t.Fatalf("expected 429, got %d %s", rec.Code, rec.Body.String())
	}
	if ra, err := strconv.Atoi(rec.Header().Get("Retry-After")); err != nil || ra < 1 || ra > 60 {
		t.Fatalf("Retry-After = %q", rec.Header().Get("Retry-After"))
	}
	if rec.Header().Get(HeaderRateLimitRemainingReqs) != "0" {
		t.Fatalf("429 remaining requests = %q", rec.Header().Get(HeaderRateLimitRemainingReqs))
	}
	var oe struct {
		Error struct {
			Type string `json:"type"`
			Code int    `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &oe); err != nil || oe.Error.Type != "rate_limit_error" || oe.Error.Code != 429 {
		t.Fatalf("expected OpenAI rate_limit_error shape, got %s", rec.Body.String())
	}
	if calls.Load() != 2 {
		t.Fatalf("upstream calls = %d, want 2 (429 must not reach upstream)", calls.Load())
	}
}

func TestRateLimitDailyBudgetReturns429AnthropicShape(t *testing.T) {
	var calls atomic.Int32
	up := jsonUpstream(t, &calls, `{"input_tokens":120,"output_tokens":40}`)
	h := setupFallbackTest(t, up.URL, up.URL, types.NodeHealthy, []config.APIKeySpec{
		dataKey("budget", "sk-budget", []string{"*"}, &config.RateLimitSpec{DailyTokens: 100}),
		dataKey("free", "sk-free", []string{"*"}, nil),
	})

	rec := doLLM(h, types.ProtocolAnthropicMessages, "x-api-key", "sk-budget", anthBody)
	if rec.Code != http.StatusOK || rec.Header().Get(HeaderRateLimitRemainingDayTok) != "100" {
		t.Fatalf("first request: %d remaining=%q %s", rec.Code, rec.Header().Get(HeaderRateLimitRemainingDayTok), rec.Body.String())
	}
	// 160 measured tokens were recorded: the budget is exhausted until 00:00 UTC.
	rec = doLLM(h, types.ProtocolAnthropicMessages, "x-api-key", "sk-budget", anthBody)
	if rec.Code != http.StatusTooManyRequests {
		t.Fatalf("expected 429, got %d %s", rec.Code, rec.Body.String())
	}
	ra, err := strconv.Atoi(rec.Header().Get("Retry-After"))
	if err != nil || ra < 1 || ra > 86400 {
		t.Fatalf("Retry-After = %q", rec.Header().Get("Retry-After"))
	}
	if rec.Header().Get(HeaderRateLimitRemainingDayTok) != "0" {
		t.Fatalf("remaining daily tokens = %q", rec.Header().Get(HeaderRateLimitRemainingDayTok))
	}
	var ae struct {
		Type  string `json:"type"`
		Error struct {
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &ae); err != nil || ae.Type != "error" || ae.Error.Type != "rate_limit_error" ||
		!strings.Contains(ae.Error.Message, "daily token budget") {
		t.Fatalf("expected Anthropic rate_limit_error shape, got %s", rec.Body.String())
	}
	// Keys without rate_limit are unaffected and get no rate-limit headers.
	rec = doLLM(h, types.ProtocolAnthropicMessages, "x-api-key", "sk-free", anthBody)
	if rec.Code != http.StatusOK || rec.Header().Get(HeaderRateLimitRemainingReqs) != "" || rec.Header().Get(HeaderRateLimitRemainingDayTok) != "" {
		t.Fatalf("unlimited key: %d headers=%v", rec.Code, rec.Header())
	}
	if calls.Load() != 2 {
		t.Fatalf("upstream calls = %d, want 2", calls.Load())
	}
}

func TestFallbackWhenPrimaryHasNoHealthyNode(t *testing.T) {
	var primaryCalls, backupCalls atomic.Int32
	primary := jsonUpstream(t, &primaryCalls, `{}`)
	backup := jsonUpstream(t, &backupCalls, `{"prompt_tokens":3,"completion_tokens":2}`)
	h := setupFallbackTest(t, primary.URL, backup.URL, types.NodeOffline, []config.APIKeySpec{
		dataKey("all", "sk-all", []string{"*"}, nil),
	})

	rec := doLLM(h, types.ProtocolOpenAIChat, "Authorization", "Bearer sk-all", chatBody)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected fallback 200, got %d %s", rec.Code, rec.Body.String())
	}
	if got := rec.Header().Get(HeaderFallbackFrom); got != "primary" {
		t.Fatalf("%s = %q, want primary", HeaderFallbackFrom, got)
	}
	if got := rec.Header().Get(HeaderModel); got != "backup" {
		t.Fatalf("%s = %q, want backup", HeaderModel, got)
	}
	if rec.Header().Get("X-Tarmac-Node") != "node-b" || backupCalls.Load() != 1 || primaryCalls.Load() != 0 {
		t.Fatalf("node=%q backupCalls=%d primaryCalls=%d", rec.Header().Get("X-Tarmac-Node"), backupCalls.Load(), primaryCalls.Load())
	}
}

func TestFallbackAfterPrimary503BeforeFirstByte(t *testing.T) {
	var primaryCalls, backupCalls atomic.Int32
	primary := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		primaryCalls.Add(1)
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer primary.Close()
	backup := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		backupCalls.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":9,\"output_tokens\":1}}}\n\n")
		fmt.Fprint(w, "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"from-backup\"}}\n\n")
	}))
	defer backup.Close()

	h := setupFallbackTest(t, primary.URL, backup.URL, types.NodeHealthy, []config.APIKeySpec{
		dataKey("all", "sk-all", []string{"*"}, &config.RateLimitSpec{RequestsPerMinute: 10}),
	})
	rec := doLLM(h, types.ProtocolAnthropicMessages, "x-api-key", "sk-all", anthBody)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "from-backup") {
		t.Fatalf("expected streamed fallback response, got %d %s", rec.Code, rec.Body.String())
	}
	if rec.Header().Get(HeaderFallbackFrom) != "primary" || rec.Header().Get(HeaderModel) != "backup" {
		t.Fatalf("fallback headers: from=%q model=%q", rec.Header().Get(HeaderFallbackFrom), rec.Header().Get(HeaderModel))
	}
	// The cascade counts as one request against the key's limit.
	if rec.Header().Get(HeaderRateLimitRemainingReqs) != "9" {
		t.Fatalf("remaining requests = %q, want 9", rec.Header().Get(HeaderRateLimitRemainingReqs))
	}
	if primaryCalls.Load() < 1 || backupCalls.Load() != 1 {
		t.Fatalf("primaryCalls=%d backupCalls=%d", primaryCalls.Load(), backupCalls.Load())
	}
	if !strings.HasPrefix(rec.Header().Get("X-Tarmac-Request-Id"), "trm_") || !strings.Contains(rec.Header().Get("X-Tarmac-Request-Id"), "_fb1") {
		t.Fatalf("request id = %q, want a _fb1 suffix", rec.Header().Get("X-Tarmac-Request-Id"))
	}
}

func TestPrimarySuccessSetsModelHeaderWithoutFallback(t *testing.T) {
	var calls atomic.Int32
	up := jsonUpstream(t, &calls, `{}`)
	h := setupFallbackTest(t, up.URL, up.URL, types.NodeHealthy, []config.APIKeySpec{
		dataKey("all", "sk-all", []string{"*"}, nil),
	})
	rec := doLLM(h, types.ProtocolOpenAIChat, "Authorization", "Bearer sk-all", chatBody)
	if rec.Code != http.StatusOK || rec.Header().Get(HeaderModel) != "primary" || rec.Header().Get(HeaderFallbackFrom) != "" {
		t.Fatalf("code=%d model=%q from=%q", rec.Code, rec.Header().Get(HeaderModel), rec.Header().Get(HeaderFallbackFrom))
	}
	if rec.Header().Get("X-Tarmac-Node") != "node-a" {
		t.Fatalf("node = %q", rec.Header().Get("X-Tarmac-Node"))
	}
}

func TestFallbackRespectsAllowedModels(t *testing.T) {
	var primaryCalls, backupCalls atomic.Int32
	primary := jsonUpstream(t, &primaryCalls, `{}`)
	backup := jsonUpstream(t, &backupCalls, `{}`)
	h := setupFallbackTest(t, primary.URL, backup.URL, types.NodeOffline, []config.APIKeySpec{
		dataKey("primary-only", "sk-primary-only", []string{"primary"}, nil),
		dataKey("alias-ok", "sk-alias-ok", []string{"primary", "backup-alias"}, nil),
	})

	rec := doLLM(h, types.ProtocolOpenAIChat, "Authorization", "Bearer sk-primary-only", chatBody)
	if rec.Code == http.StatusOK || rec.Code < 400 {
		t.Fatalf("restricted key must not reach the fallback, got %d %s", rec.Code, rec.Body.String())
	}
	if backupCalls.Load() != 0 || rec.Header().Get(HeaderFallbackFrom) != "" {
		t.Fatalf("backup was called (%d) or fallback header leaked", backupCalls.Load())
	}
	if strings.Contains(rec.Body.String(), "fallback models also unavailable") {
		t.Fatalf("skipped (forbidden) fallbacks must not be reported as tried: %s", rec.Body.String())
	}

	// A key allowed to use the alias listed in fallback_models may cascade.
	rec = doLLM(h, types.ProtocolOpenAIChat, "Authorization", "Bearer sk-alias-ok", chatBody)
	if rec.Code != http.StatusOK || rec.Header().Get(HeaderFallbackFrom) != "primary" || backupCalls.Load() != 1 {
		t.Fatalf("alias-allowed key: code=%d from=%q backupCalls=%d", rec.Code, rec.Header().Get(HeaderFallbackFrom), backupCalls.Load())
	}
}

func TestFallbackExhaustedReturnsPrimaryError(t *testing.T) {
	h := setupFallbackTest(t, "http://127.0.0.1:1", "http://127.0.0.1:1", types.NodeOffline, []config.APIKeySpec{
		dataKey("all", "sk-all", []string{"*"}, nil),
	})
	// Take the backup node offline too.
	h.Engine.SetNodeHealth("node-b", types.NodeOffline)
	rec := doLLM(h, types.ProtocolAnthropicMessages, "x-api-key", "sk-all", anthBody)
	if rec.Code < 400 || rec.Header().Get(HeaderFallbackFrom) != "" || rec.Header().Get(HeaderModel) != "" {
		t.Fatalf("code=%d headers=%v", rec.Code, rec.Header())
	}
	var ae map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &ae); err != nil || ae["type"] != "error" {
		t.Fatalf("expected Anthropic error shape, got %s", rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), "fallback models also unavailable: backup-alias") {
		t.Fatalf("expected tried fallbacks in message, got %s", rec.Body.String())
	}
}

func TestFallbackRewritesModelFieldInForwardedBody(t *testing.T) {
	var seenModel string
	backup := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var obj map[string]any
		_ = json.NewDecoder(r.Body).Decode(&obj)
		seenModel, _ = obj["model"].(string)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"ok","choices":[{"message":{"content":"hi"}}],"usage":{"prompt_tokens":4,"completion_tokens":2}}`))
	}))
	defer backup.Close()

	h := setupFallbackTest(t, "http://127.0.0.1:1", backup.URL, types.NodeOffline, []config.APIKeySpec{
		dataKey("all", "sk-all", []string{"*"}, nil),
	})
	rec := doLLM(h, types.ProtocolOpenAIChat, "Authorization", "Bearer sk-all", chatBody)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 on fallback, got %d: %s", rec.Code, rec.Body.String())
	}
	if seenModel != "backup" {
		t.Fatalf("expected forwarded body model rewritten to %q, got %q", "backup", seenModel)
	}
}
