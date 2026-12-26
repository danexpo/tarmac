package proxy

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/envelope"
	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/types"
)

const (
	defaultMaxBodyBytes   = 256 << 20 // 256 MiB (accommodates multi-image vision payloads)
	defaultQuarantineTime = 30 * time.Second
	// maxFallbackModels bounds how many fallback models one request may cascade through.
	maxFallbackModels = 8
)

// Response headers describing fallback cascading and per-key rate limits.
const (
	HeaderFallbackFrom             = "X-Tarmac-Fallback-From"
	HeaderModel                    = "X-Tarmac-Model"
	HeaderRateLimitRemainingReqs   = "X-RateLimit-Remaining-Requests"
	HeaderRateLimitRemainingDayTok = "X-RateLimit-Remaining-Daily-Tokens"
)

// Handler implements the OpenAI and Anthropic streaming passthrough data plane.
type Handler struct {
	Store          *config.Store
	Engine         *scheduler.Engine
	Calibrator     *envelope.RatioCalibrator
	HTTPClient     *http.Client
	MaxBodyBytes   int64
	OnStickyDirty  func()
	OnTriggerStart func(ctx context.Context, nodeID, recipe string) error
	// Limiter enforces per-API-key rate_limit blocks. NewHandler sets it; a nil value
	// is replaced with a fresh limiter on first use.
	Limiter *RateLimiter

	limiterOnce sync.Once
}

func (h *Handler) limiter() *RateLimiter {
	h.limiterOnce.Do(func() {
		if h.Limiter == nil {
			h.Limiter = NewRateLimiter()
		}
	})
	return h.Limiter
}

// NewHandler creates a streaming proxy handler with long-lived prefill-safe HTTP transport defaults.
func NewHandler(store *config.Store, eng *scheduler.Engine, cal *envelope.RatioCalibrator) *Handler {
	if cal == nil {
		cal = envelope.NewRatioCalibrator()
	}
	transport := &http.Transport{
		DialContext: (&net.Dialer{
			Timeout:   10 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		MaxIdleConns:          128,
		MaxIdleConnsPerHost:   32,
		IdleConnTimeout:       90 * time.Second,
		ResponseHeaderTimeout: 0, // long silent prefills (e.g. 20+ min XS reads) are normal
		ExpectContinueTimeout: 2 * time.Second,
	}
	return &Handler{
		Store:        store,
		Engine:       eng,
		Calibrator:   cal,
		HTTPClient:   &http.Client{Transport: transport},
		MaxBodyBytes: defaultMaxBodyBytes,
		Limiter:      NewRateLimiter(),
	}
}

// AuthenticateRequest extracts Bearer or x-api-key credentials and authenticates against cfg.
func AuthenticateRequest(cfg *config.CoordinatorConfig, r *http.Request) (*config.APIKeySpec, bool) {
	if auth := strings.TrimSpace(r.Header.Get("Authorization")); auth != "" {
		return cfg.Authenticate(auth)
	}
	if apiKey := strings.TrimSpace(r.Header.Get("x-api-key")); apiKey != "" {
		return cfg.Authenticate(apiKey)
	}
	return nil, false
}

// HandleLLM handles /v1/chat/completions, /v1/responses, /v1/messages, and /v1/messages/count_tokens.
func (h *Handler) HandleLLM(proto types.ProtocolKind) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			WriteError(w, proto, http.StatusMethodNotAllowed, "invalid_request_error", "method must be POST", 0)
			return
		}
		cfg := h.Store.Get()
		if cfg == nil {
			WriteError(w, proto, http.StatusServiceUnavailable, "server_error", "coordinator configuration unavailable", 2)
			return
		}
		key, ok := AuthenticateRequest(cfg, r)
		if !ok {
			WriteError(w, proto, http.StatusUnauthorized, "authentication_error", "invalid or missing API key", 0)
			return
		}

		limit := h.MaxBodyBytes
		if limit <= 0 {
			limit = defaultMaxBodyBytes
		}
		body, err := io.ReadAll(io.LimitReader(r.Body, limit+1))
		if err != nil {
			WriteError(w, proto, http.StatusBadRequest, "invalid_request_error", "failed to read request body", 0)
			return
		}
		if int64(len(body)) > limit {
			WriteError(w, proto, http.StatusRequestEntityTooLarge, "invalid_request_error", "request body exceeds maximum size", 0)
			return
		}

		now := time.Now()
		req, meas, err := envelope.ExtractWithMeasurement(proto, r.Header, body, key.Name, cfg.ClusterSecret, now, h.Calibrator)
		if err != nil {
			if errors.Is(err, envelope.ErrStatefulResponsesUnsupported) {
				WriteError(w, proto, http.StatusBadRequest, "invalid_request_error", err.Error(), 0)
				return
			}
			WriteError(w, proto, http.StatusBadRequest, "invalid_request_error", err.Error(), 0)
			return
		}

		rm, found := config.ResolveModel(cfg, req.RequestedModel)
		if !found {
			WriteError(w, proto, http.StatusNotFound, "not_found_error", fmt.Sprintf("unknown model %q", req.RequestedModel), 0)
			return
		}
		if !config.AllowResolved(key, rm) {
			WriteError(w, proto, http.StatusForbidden, "permission_error", fmt.Sprintf("key %q is not allowed to use model %q", key.Name, req.RequestedModel), 0)
			return
		}

		// Enforce API-key security caps on priority and pins.
		keyPriority := config.CapPriority(key, req.Priority)
		req.Priority = rm.ApplyPriority(keyPriority)
		if (req.PinNode != "" || req.PinRecipe != "") && !config.AllowPin(key) {
			WriteError(w, proto, http.StatusForbidden, "permission_error", "key is not permitted to pin placements", 0)
			return
		}

		// Per-key rate limits: counted once per client request, whatever fallbacks run.
		limitHeaders := http.Header{}
		limited := key.RateLimit.Enabled()
		if limited {
			dec, err := h.limiter().Allow(key.Name, key.RateLimit, req.EstPromptTokens, time.Time{})
			if err != nil {
				WriteError(w, proto, http.StatusInternalServerError, "server_error", err.Error(), 0)
				return
			}
			if key.RateLimit.RequestsPerMinute > 0 {
				limitHeaders.Set(HeaderRateLimitRemainingReqs, strconv.Itoa(dec.RemainingRPM))
			}
			if key.RateLimit.DailyTokens > 0 {
				limitHeaders.Set(HeaderRateLimitRemainingDayTok, strconv.Itoa(dec.RemainingDailyTokens))
			}
			if !dec.Allowed {
				copyHeaderValues(w.Header(), limitHeaders)
				WriteError(w, proto, http.StatusTooManyRequests, "rate_limit_error", dec.Reason, dec.RetryAfterS)
				return
			}
		}

		baseID := newRequestID()
		reqStart := time.Now()

		respHeaders := limitHeaders.Clone()
		respHeaders.Set(HeaderModel, rm.ModelID)
		res := h.dispatch(w, r, proto, body, *req, baseID, meas, reqStart, respHeaders)

		if res.fail != nil && res.fail.cascade && len(rm.Model.FallbackModels) > 0 {
			res = h.cascadeFallbacks(w, r, proto, cfg, key, body, req, rm, keyPriority, baseID, meas, reqStart, limitHeaders, res)
		}

		if res.fail != nil {
			copyHeaderValues(w.Header(), limitHeaders)
			WriteError(w, proto, res.fail.status, res.fail.errType, res.fail.msg, res.fail.retryAfter)
		}
		if limited && res.responded {
			total := res.usage.PromptTokens + res.usage.CompletionTokens
			if total <= 0 && res.status < http.StatusBadRequest {
				// A successful reply without usage (e.g. streaming without include_usage): charge the prompt estimate.
				total = req.EstPromptTokens
			}
			h.limiter().RecordTokens(key.Name, total, time.Time{})
		}
	}
}

// dispatchFailure is a failure that happened before any byte reached the client.
type dispatchFailure struct {
	status     int
	errType    string
	msg        string
	retryAfter int
	// cascade marks failures that a fallback model may recover from.
	cascade bool
}

type dispatchResult struct {
	// fail is set when nothing was written and the client is still connected; the
	// caller must write it (or recover by cascading to a fallback model).
	fail *dispatchFailure
	// responded is true once upstream response headers were sent to the client.
	responded bool
	status    int
	usage     usageMetrics
}

// dispatch schedules req and forwards it upstream with one transparent first-byte
// failover. It writes to w only once an upstream response starts; every earlier
// failure is returned unwritten.
func (h *Handler) dispatch(
	w http.ResponseWriter,
	r *http.Request,
	proto types.ProtocolKind,
	body []byte,
	req types.Request,
	baseID string,
	meas envelope.Measurement,
	reqStart time.Time,
	respHeaders http.Header,
) dispatchResult {
	// Up to 2 attempts: allows transparent first-byte failover if upstream #1 fails before headers/first byte.
	const maxAttempts = 2
	for attempt := 0; attempt < maxAttempts; attempt++ {
		attemptReq := req
		if attempt == 0 {
			attemptReq.ID = baseID
		} else {
			attemptReq.ID = fmt.Sprintf("%s_r%d", baseID, attempt)
			attemptReq.Arrival = time.Now()
		}

		plan := h.Engine.Submit(attemptReq)
		switch plan.Action {
		case types.ActionReject:
			code := plan.RejectCode
			if code == 0 {
				code = http.StatusServiceUnavailable
			}
			retryAfter := 0
			if code == http.StatusServiceUnavailable {
				retryAfter = 5
			}
			return dispatchResult{fail: &dispatchFailure{code, "overloaded_error", plan.RejectReason, retryAfter, true}}

		case types.ActionStartAndRoute, types.ActionQueue:
			if plan.Action == types.ActionStartAndRoute && h.OnTriggerStart != nil {
				go func(nodeID, recipe string) {
					ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
					defer cancel()
					_ = h.OnTriggerStart(ctx, nodeID, recipe)
				}(plan.TargetNodeID, plan.TargetRecipe)
				if plan.SpeculativeWarmup != nil {
					wp := plan.SpeculativeWarmup
					go func(nodeID, recipe string) {
						ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
						defer cancel()
						_ = h.OnTriggerStart(ctx, nodeID, recipe)
					}(wp.NodeID, wp.Recipe)
				}
			}
			waitCtx := r.Context()
			var cancelWait context.CancelFunc
			if attemptReq.MaxWait > 0 {
				waitCtx, cancelWait = context.WithTimeout(waitCtx, attemptReq.MaxWait)
			}
			woken, waitErr := h.Engine.Wait(waitCtx, attemptReq.ID)
			if cancelWait != nil {
				cancelWait()
			}
			if waitErr != nil {
				if r.Context().Err() != nil {
					return dispatchResult{} // client disconnected
				}
				return dispatchResult{fail: &dispatchFailure{http.StatusServiceUnavailable, "overloaded_error", "timed out waiting in queue", 5, true}}
			}
			if woken.Action != types.ActionRoute {
				code := woken.RejectCode
				if code == 0 {
					code = http.StatusServiceUnavailable
				}
				return dispatchResult{fail: &dispatchFailure{code, "overloaded_error", woken.RejectReason, 5, true}}
			}
			plan = woken
		}

		// Fire free-capacity speculative warmup asynchronously if planned.
		if plan.SpeculativeWarmup != nil && h.OnTriggerStart != nil {
			wp := plan.SpeculativeWarmup
			go func(nodeID, recipe string) {
				ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
				defer cancel()
				_ = h.OnTriggerStart(ctx, nodeID, recipe)
			}(wp.NodeID, wp.Recipe)
		}

		upstreamBase, upstreamKeyFile, ok := h.Engine.UpstreamTarget(plan.TargetNodeID, plan.TargetRecipe)
		if !ok {
			h.Engine.RecordFailure(plan.TargetNodeID, plan.TargetInstanceID, defaultQuarantineTime, true)
			h.Engine.Complete(attemptReq.ID, scheduler.CompletionObs{Failed: true})
			if attempt+1 < maxAttempts {
				continue
			}
			return dispatchResult{fail: &dispatchFailure{http.StatusBadGateway, "api_error", "no upstream URL configured for selected recipe", 2, true}}
		}

		out, retryable, err := h.forwardRequest(w, r, proto, upstreamBase, upstreamKeyFile, body, attemptReq, meas, plan, reqStart, respHeaders)
		if err != nil {
			// Never blame or quarantine a healthy upstream when the client cancelled the request.
			if r.Context().Err() == nil {
				h.Engine.RecordFailure(plan.TargetNodeID, plan.TargetInstanceID, defaultQuarantineTime, true)
			}
			h.Engine.Complete(attemptReq.ID, scheduler.CompletionObs{Failed: true})
			if r.Context().Err() != nil {
				return dispatchResult{}
			}
			if retryable && attempt+1 < maxAttempts {
				continue
			}
			if retryable {
				return dispatchResult{fail: &dispatchFailure{http.StatusBadGateway, "api_error", err.Error(), 2, true}}
			}
			return dispatchResult{responded: out.responded, status: out.status, usage: out.usage}
		}
		return dispatchResult{responded: out.responded, status: out.status, usage: out.usage}
	}
	return dispatchResult{fail: &dispatchFailure{http.StatusBadGateway, "api_error", "no upstream attempt succeeded", 2, true}}
}

// cascadeFallbacks walks the primary model's fallback_models (breadth first, then
// each fallback's own fallbacks) after the primary failed before its first byte.
// Models the key may not use are skipped; visited guards against loops even if a
// hot-reloaded config were to contain one. Returns the first non-cascadable result,
// or the primary failure annotated with the models tried.
func (h *Handler) cascadeFallbacks(
	w http.ResponseWriter,
	r *http.Request,
	proto types.ProtocolKind,
	cfg *config.CoordinatorConfig,
	key *config.APIKeySpec,
	body []byte,
	req *types.Request,
	rm config.ResolvedModel,
	keyPriority types.Priority,
	baseID string,
	meas envelope.Measurement,
	reqStart time.Time,
	limitHeaders http.Header,
	primary dispatchResult,
) dispatchResult {
	visited := map[string]bool{rm.ModelID: true}
	queue := append([]string(nil), rm.Model.FallbackModels...)
	var tried []string
	for len(queue) > 0 && len(tried) < maxFallbackModels {
		name := queue[0]
		queue = queue[1:]
		fbRM, ok := config.ResolveModel(cfg, name)
		if !ok || visited[fbRM.ModelID] {
			continue
		}
		visited[fbRM.ModelID] = true
		queue = append(queue, fbRM.Model.FallbackModels...)
		if !config.AllowResolved(key, fbRM) {
			continue
		}

		fbReq := *req
		fbReq.RequestedModel = name
		fbReq.Arrival = time.Now()
		// A pin targets the primary model's placements; let the fallback schedule freely.
		fbReq.PinNode = ""
		fbReq.PinRecipe = ""
		fbReq.Priority = fbRM.ApplyPriority(keyPriority)
		if req.MaxWait > 0 {
			// max_wait bounds the whole request, not each model tried.
			fbReq.MaxWait = max(req.MaxWait-time.Since(reqStart), time.Millisecond)
		}

		hdr := limitHeaders.Clone()
		hdr.Set(HeaderModel, fbRM.ModelID)
		hdr.Set(HeaderFallbackFrom, req.RequestedModel)
		tried = append(tried, name)
		fbBody := rewriteModelInBody(body, fbRM.ModelID)
		res := h.dispatch(w, r, proto, fbBody, fbReq, fmt.Sprintf("%s_fb%d", baseID, len(tried)), meas, reqStart, hdr)
		if res.fail == nil || !res.fail.cascade {
			return res
		}
	}
	if len(tried) > 0 {
		f := *primary.fail
		f.msg = fmt.Sprintf("%s (fallback models also unavailable: %s)", f.msg, strings.Join(tried, ", "))
		primary.fail = &f
	}
	return primary
}

// rewriteModelInBody replaces the top-level JSON "model" field with modelID so
// multi-model upstreams (vLLM, Ollama, cloud gateways) recognize fallback requests.
func rewriteModelInBody(body []byte, modelID string) []byte {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(body, &obj); err != nil || obj == nil {
		return body
	}
	encoded, err := json.Marshal(modelID)
	if err != nil {
		return body
	}
	obj["model"] = encoded
	out, err := json.Marshal(obj)
	if err != nil {
		return body
	}
	return out
}

// forwardOutcome reports what forwardRequest delivered to the client.
type forwardOutcome struct {
	responded bool
	status    int
	usage     usageMetrics
}

func (h *Handler) forwardRequest(
	w http.ResponseWriter,
	r *http.Request,
	proto types.ProtocolKind,
	upstreamBase string,
	upstreamKeyFile string,
	body []byte,
	req types.Request,
	meas envelope.Measurement,
	plan types.Plan,
	reqStart time.Time,
	respHeaders http.Header,
) (out forwardOutcome, retryableBeforeFirstByte bool, err error) {
	targetURL, err := joinUpstreamURL(upstreamBase, r.URL.Path, r.URL.RawQuery)
	if err != nil {
		return out, true, fmt.Errorf("invalid upstream URL: %w", err)
	}

	upReq, err := http.NewRequestWithContext(r.Context(), r.Method, targetURL, bytes.NewReader(body))
	if err != nil {
		return out, true, err
	}
	copyRequestHeaders(upReq.Header, r.Header)
	if upstreamKeyFile != "" {
		if rawKey, readErr := os.ReadFile(upstreamKeyFile); readErr == nil {
			if tok := strings.TrimSpace(string(rawKey)); tok != "" {
				upReq.Header.Set("Authorization", "Bearer "+tok)
			}
		}
	} else if strings.Contains(upstreamBase, "/proxy/") {
		if cfg := h.Store.Get(); cfg != nil && len(cfg.ClusterSecret) > 0 {
			upReq.Header.Set("X-Tarmac-Cluster-Secret", string(cfg.ClusterSecret))
		}
	}
	upReq.ContentLength = int64(len(body))

	dispatchStart := time.Now()
	resp, err := h.HTTPClient.Do(upReq)
	if err != nil {
		return out, true, fmt.Errorf("upstream dial/request failed: %w", err)
	}
	defer resp.Body.Close()

	// Before any byte is sent to the client, treat 502/503/504 as failover-eligible.
	if resp.StatusCode == http.StatusBadGateway || resp.StatusCode == http.StatusServiceUnavailable || resp.StatusCode == http.StatusGatewayTimeout {
		return out, true, fmt.Errorf("upstream returned %d", resp.StatusCode)
	}

	// Copy response headers & attach Tarmac observability headers.
	copyResponseHeaders(w.Header(), resp.Header)
	w.Header().Set("X-Tarmac-Request-Id", req.ID)
	w.Header().Set("X-Tarmac-Node", plan.TargetNodeID)
	w.Header().Set("X-Tarmac-Recipe", plan.TargetRecipe)
	w.Header().Set("X-Tarmac-Wait-Ms", strconv.FormatInt(dispatchStart.Sub(reqStart).Milliseconds(), 10))
	cacheHit := false
	for _, ce := range plan.Explain.Candidates {
		if ce.InstanceID == plan.TargetInstanceID && ce.CachedTokens > 0 {
			cacheHit = true
			break
		}
	}
	w.Header().Set("X-Tarmac-Cache-Hit", strconv.FormatBool(cacheHit))
	copyHeaderValues(w.Header(), respHeaders)
	w.WriteHeader(resp.StatusCode)
	out.responded = true
	out.status = resp.StatusCode

	isSSE := strings.Contains(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream")
	flusher, canFlush := w.(http.Flusher)

	var firstByteAt time.Time
	var usage usageMetrics

	if isSSE {
		var sniffer sseUsageSniffer
		buf := make([]byte, 16*1024)
		for {
			n, readErr := resp.Body.Read(buf)
			if n > 0 {
				if firstByteAt.IsZero() {
					firstByteAt = time.Now()
				}
				chunk := buf[:n]
				sniffer.Feed(chunk)
				if _, writeErr := w.Write(chunk); writeErr != nil {
					h.Engine.Complete(req.ID, scheduler.CompletionObs{Failed: true})
					out.usage = sniffer.metrics
					return out, false, nil
				}
				if canFlush {
					flusher.Flush()
				}
			}
			if readErr != nil {
				if !errors.Is(readErr, io.EOF) {
					h.Engine.Complete(req.ID, scheduler.CompletionObs{Failed: true})
					out.usage = sniffer.metrics
					return out, false, nil
				}
				break
			}
		}
		usage = sniffer.metrics
	} else {
		respBody, readErr := io.ReadAll(resp.Body)
		if readErr != nil {
			h.Engine.Complete(req.ID, scheduler.CompletionObs{Failed: true})
			return out, false, nil
		}
		firstByteAt = time.Now()
		_, _ = w.Write(respBody)
		usage = parseNonStreamUsage(respBody)
	}

	finishedAt := time.Now()
	prefillMS := 0.0
	decodeMS := 0.0
	if usage.PromptMS > 0 || usage.PredictedMS > 0 {
		// Engine reported exact server-side prefill/decode timings (llama.cpp / fnfl / Chinook).
		prefillMS = usage.PromptMS
		decodeMS = usage.PredictedMS
	} else if isSSE && !firstByteAt.IsZero() {
		// On streaming responses, wall-clock TTFT and stream duration approximate prefill and decode.
		// Require a meaningful decode sample (>=8 tokens, >=20ms) so tiny 2-token replies never spike EWMA.
		if pms := float64(firstByteAt.Sub(dispatchStart).Microseconds()) / 1000.0; pms >= 10 {
			prefillMS = pms
		}
		if dms := float64(finishedAt.Sub(firstByteAt).Microseconds()) / 1000.0; dms >= 20 && usage.CompletionTokens >= 8 {
			decodeMS = dms
		}
	}
	// On non-streaming responses without engine timings, prefill & decode cannot be separated from wall-clock;
	// leave both 0 so EWMA relies on engine /metrics telemetry instead of Write() microseconds.

	failed := resp.StatusCode >= 500 || usage.StreamError
	if failed && r.Context().Err() == nil {
		h.Engine.RecordFailure(plan.TargetNodeID, plan.TargetInstanceID, defaultQuarantineTime, false)
	}
	obs := scheduler.CompletionObs{
		ActualPromptTokens: usage.PromptTokens,
		ReusedTokens:       usage.ReusedTokens,
		ActualOutputTokens: usage.CompletionTokens,
		PrefillMS:          prefillMS,
		DecodeMS:           decodeMS,
		Failed:             failed,
	}
	h.Engine.Complete(req.ID, obs)

	if usage.PromptTokens > 0 && h.Calibrator != nil {
		h.Calibrator.ObserveMeasured(req.SessionKey, meas, usage.PromptTokens)
	}
	if h.OnStickyDirty != nil {
		h.OnStickyDirty()
	}
	out.usage = usage
	return out, false, nil
}

// HandleModels serves GET /v1/models advertising logical models with their guaranteed envelopes.
func (h *Handler) HandleModels(w http.ResponseWriter, r *http.Request) {
	cfg := h.Store.Get()
	if cfg == nil {
		WriteError(w, types.ProtocolOpenAIChat, http.StatusServiceUnavailable, "server_error", "config unavailable", 2)
		return
	}
	key, ok := AuthenticateRequest(cfg, r)
	if !ok {
		WriteError(w, types.ProtocolOpenAIChat, http.StatusUnauthorized, "authentication_error", "invalid or missing API key", 0)
		return
	}

	type modelObj struct {
		ID            string         `json:"id"`
		Object        string         `json:"object"`
		OwnedBy       string         `json:"owned_by"`
		Name          string         `json:"name,omitempty"`
		ContextLength int            `json:"context_length,omitempty"`
		Capabilities  types.Envelope `json:"capabilities"`
	}

	ids := make([]string, 0, len(cfg.Models))
	for id := range cfg.Models {
		ids = append(ids, id)
	}
	sort.Strings(ids)

	data := make([]modelObj, 0, len(ids))
	for _, id := range ids {
		m := cfg.Models[id]
		if !m.Listed || !config.AllowModel(key, id) {
			continue
		}
		data = append(data, modelObj{
			ID:            id,
			Object:        "model",
			OwnedBy:       "tarmac",
			Name:          m.DisplayName,
			ContextLength: m.Guaranteed.Context,
			Capabilities:  m.Guaranteed,
		})
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data":   data,
	})
}

func joinUpstreamURL(base, path, rawQuery string) (string, error) {
	u, err := url.Parse(base)
	if err != nil {
		return "", err
	}
	u.Path = strings.TrimRight(u.Path, "/") + "/" + strings.TrimLeft(path, "/")
	u.RawQuery = rawQuery
	return u.String(), nil
}

var hopByHopHeaders = map[string]bool{
	"Connection":          true,
	"Keep-Alive":          true,
	"Proxy-Authenticate":  true,
	"Proxy-Authorization": true,
	"Te":                  true,
	"Trailer":             true,
	"Transfer-Encoding":   true,
	"Upgrade":             true,
	"Authorization":       true, // never leak client's Tarmac bearer key to backend engines
	"X-Api-Key":           true,
}

func copyRequestHeaders(dst, src http.Header) {
	for k, vals := range src {
		ck := http.CanonicalHeaderKey(k)
		if hopByHopHeaders[ck] || strings.HasPrefix(ck, "X-Tarmac-") {
			continue
		}
		for _, v := range vals {
			dst.Add(ck, v)
		}
	}
}

// copyHeaderValues sets every header in src on dst, replacing existing values.
func copyHeaderValues(dst, src http.Header) {
	for k, vals := range src {
		dst[http.CanonicalHeaderKey(k)] = append([]string(nil), vals...)
	}
}

func copyResponseHeaders(dst, src http.Header) {
	for k, vals := range src {
		ck := http.CanonicalHeaderKey(k)
		if hopByHopHeaders[ck] || ck == "Content-Length" {
			continue
		}
		for _, v := range vals {
			dst.Add(ck, v)
		}
	}
}

func newRequestID() string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return "trm_" + hex.EncodeToString(b[:])
}
