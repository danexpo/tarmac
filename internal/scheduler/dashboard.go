package scheduler

import (
	"math"
	"sort"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

const (
	recentRequestCap     = 50
	sessionRetainWindow  = 30 * time.Minute
	sessionBetweenWindow = 90 * time.Second
)

// DashboardSummary aggregates high-level fleet counters for the web UI.
type DashboardSummary struct {
	ActiveRequests  int      `json:"active_requests"`
	QueuedRequests  int      `json:"queued_requests"`
	ActiveSessions  int      `json:"active_sessions"` // generating or between_turns (<90s)
	TotalDecodeTPS  float64  `json:"total_decode_tps"`
	TotalPrefillTPS float64  `json:"total_prefill_tps"`
	TotalPowerW     *float64 `json:"total_power_w,omitempty"`
	NodesHealthy    int      `json:"nodes_healthy"`
	NodesTotal      int      `json:"nodes_total"`
}

// ActiveRequestSummary describes one in-flight LLM stream (zero PII).
type ActiveRequestSummary struct {
	RequestID     string  `json:"req_id"`
	SessionID     string  `json:"session_id"`
	APIKey        string  `json:"api_key,omitempty"`
	Model         string  `json:"model"`
	NodeID        string  `json:"node"`
	Recipe        string  `json:"recipe"`
	Priority      string  `json:"priority"`
	PromptTokens  int     `json:"prompt_tokens"`
	CachedTokens  int     `json:"cached_tokens"`
	ElapsedS      float64 `json:"elapsed_s"`
	EstRemainingS float64 `json:"est_remaining_s"`
	Reason        string  `json:"reason,omitempty"`
}

// QueuedRequestSummary describes one request waiting for a slot or cold start.
type QueuedRequestSummary struct {
	RequestID    string  `json:"req_id"`
	SessionID    string  `json:"session_id"`
	APIKey       string  `json:"api_key,omitempty"`
	Model        string  `json:"model"`
	Priority     string  `json:"priority"`
	PromptTokens int     `json:"prompt_tokens"`
	WaitS        float64 `json:"wait_s"`
}

// CompletedRequestSummary records one recently finished turn for the live completions feed.
type CompletedRequestSummary struct {
	RequestID    string    `json:"req_id"`
	SessionID    string    `json:"session_id"`
	APIKey       string    `json:"api_key,omitempty"`
	Model        string    `json:"model"`
	NodeID       string    `json:"node"`
	Recipe       string    `json:"recipe"`
	Priority     string    `json:"priority"`
	PromptTokens int       `json:"prompt_tokens"`
	CachedTokens int       `json:"cached_tokens"`
	OutputTokens int       `json:"output_tokens"`
	DurationS    float64   `json:"duration_s"`
	PrefillTPS   float64   `json:"prefill_tps,omitempty"`
	DecodeTPS    float64   `json:"decode_tps,omitempty"`
	Failed       bool      `json:"failed,omitempty"`
	Reason       string    `json:"reason,omitempty"`
	CompletedAt  time.Time `json:"completed_at"`
}

// SessionSummary aggregates live & recent turns per opaque session (coordinator, delegate, or chat).
type SessionSummary struct {
	SessionID         string    `json:"session_id"`
	APIKey            string    `json:"api_key,omitempty"`
	Model             string    `json:"model"`
	Priority          string    `json:"priority"`
	Status            string    `json:"status"` // generating | between_turns | idle
	LastNode          string    `json:"last_node"`
	LastRecipe        string    `json:"last_recipe"`
	ActiveTurns       int       `json:"active_turns"`
	Turns             int       `json:"turns"`
	LastPromptTokens  int       `json:"last_prompt_tokens"`
	TotalOutputTokens int       `json:"total_output_tokens"`
	CacheHitPct       float64   `json:"cache_hit_pct"`
	LastDecodeTPS     float64   `json:"last_decode_tps,omitempty"`
	LastSeenS         float64   `json:"last_seen_s"`
	FirstSeen         time.Time `json:"first_seen"`
	LastSeen          time.Time `json:"last_seen"`
}

// DashboardSnapshot is the full zero-PII payload backing GET /api/dashboard and /v1/tarmac/dashboard.
type DashboardSnapshot struct {
	Timestamp time.Time                 `json:"timestamp"`
	UptimeS   float64                   `json:"uptime_s"`
	Summary   DashboardSummary          `json:"summary"`
	Nodes     []NodeStatusSummary       `json:"nodes"`
	Pins      map[string]PinOverride    `json:"pins,omitempty"`
	Active    []ActiveRequestSummary    `json:"active"`
	Queued    []QueuedRequestSummary    `json:"queued"`
	Sessions  []SessionSummary          `json:"sessions"`
	Recent    []CompletedRequestSummary `json:"recent"`
}

type sessionActivity struct {
	sessionID         string
	apiKey            string
	model             string
	priority          string
	lastNode          string
	lastRecipe        string
	activeTurns       int
	turns             int
	lastPromptTokens  int
	totalOutputTokens int
	totalPromptTokens int
	totalCachedTokens int
	lastDecodeTPS     float64
	firstSeen         time.Time
	lastSeen          time.Time
}

func shortSessionID(key string) string {
	if key == "" {
		return "anon"
	}
	if len(key) > 10 {
		return key[:10]
	}
	return key
}

func (e *Engine) recordSessionStartLocked(req types.Request, nodeID, recipe string) {
	if e.sessions == nil {
		e.sessions = make(map[string]*sessionActivity)
	}
	sid := shortSessionID(req.SessionKey)
	sa, ok := e.sessions[sid]
	if !ok {
		sa = &sessionActivity{
			sessionID: sid,
			firstSeen: e.state.Now,
		}
		e.sessions[sid] = sa
	}
	sa.apiKey = req.APIKeyName
	sa.model = req.RequestedModel
	sa.priority = req.Priority.String()
	sa.lastNode = nodeID
	sa.lastRecipe = recipe
	sa.activeTurns++
	if req.EstPromptTokens > 0 {
		sa.lastPromptTokens = req.EstPromptTokens
	}
	sa.lastSeen = e.state.Now
}

func (e *Engine) recordCompletionLocked(ar *activeReq, obs CompletionObs) {
	now := e.state.Now
	durS := 0.0
	if !ar.startedAt.IsZero() && now.After(ar.startedAt) {
		durS = now.Sub(ar.startedAt).Seconds()
	}

	promptTok := obs.ActualPromptTokens
	if promptTok <= 0 {
		promptTok = ar.req.EstPromptTokens
	}
	cachedTok := obs.ReusedTokens
	if cachedTok <= 0 && ar.cachedTokens > 0 {
		cachedTok = ar.cachedTokens
	}
	if cachedTok > promptTok {
		cachedTok = promptTok
	}

	prefillTPS := 0.0
	newTok := promptTok - cachedTok
	if newTok > 0 && obs.PrefillMS > 0 {
		prefillTPS = round2(float64(newTok) / (obs.PrefillMS / 1000.0))
	}
	decodeTPS := 0.0
	if obs.ActualOutputTokens > 0 && obs.DecodeMS > 0 {
		decodeTPS = round2(float64(obs.ActualOutputTokens) / (obs.DecodeMS / 1000.0))
	}

	sid := shortSessionID(ar.req.SessionKey)
	rec := CompletedRequestSummary{
		RequestID:    ar.req.ID,
		SessionID:    sid,
		APIKey:       ar.req.APIKeyName,
		Model:        ar.req.RequestedModel,
		NodeID:       ar.nodeID,
		Recipe:       ar.recipe,
		Priority:     ar.req.Priority.String(),
		PromptTokens: promptTok,
		CachedTokens: cachedTok,
		OutputTokens: obs.ActualOutputTokens,
		DurationS:    round2(durS),
		PrefillTPS:   prefillTPS,
		DecodeTPS:    decodeTPS,
		Failed:       obs.Failed,
		Reason:       ar.reason,
		CompletedAt:  now,
	}

	if len(e.recentRing) >= recentRequestCap {
		e.recentRing = append(e.recentRing[1:], rec)
	} else {
		e.recentRing = append(e.recentRing, rec)
	}

	if e.sessions == nil {
		e.sessions = make(map[string]*sessionActivity)
	}
	sa, ok := e.sessions[sid]
	if !ok {
		sa = &sessionActivity{
			sessionID: sid,
			firstSeen: ar.startedAt,
		}
		e.sessions[sid] = sa
	}
	sa.activeTurns = maxInt(0, sa.activeTurns-1)
	sa.turns++
	sa.lastNode = ar.nodeID
	sa.lastRecipe = ar.recipe
	sa.lastSeen = now
	if promptTok > 0 {
		sa.lastPromptTokens = promptTok
		sa.totalPromptTokens += promptTok
		sa.totalCachedTokens += cachedTok
	}
	if obs.ActualOutputTokens > 0 {
		sa.totalOutputTokens += obs.ActualOutputTokens
	}
	if decodeTPS > 0 {
		sa.lastDecodeTPS = decodeTPS
	}
}

// DashboardSnapshot returns a complete, zero-PII live view of fleet hardware, delegates/sessions,
// in-flight/queued streams, and recent completions for the embedded web dashboard.
func (e *Engine) DashboardSnapshot() DashboardSnapshot {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.tickNowLocked()

	now := e.state.Now
	status := e.statusSnapshotLocked()

	uptimeS := 0.0
	if !e.startedAt.IsZero() && now.After(e.startedAt) {
		uptimeS = round2(now.Sub(e.startedAt).Seconds())
	}

	// Active streams
	active := make([]ActiveRequestSummary, 0, len(e.active))
	for _, ar := range e.active {
		elapsed := 0.0
		if !ar.startedAt.IsZero() && now.After(ar.startedAt) {
			elapsed = now.Sub(ar.startedAt).Seconds()
		}
		active = append(active, ActiveRequestSummary{
			RequestID:     ar.req.ID,
			SessionID:     shortSessionID(ar.req.SessionKey),
			APIKey:        ar.req.APIKeyName,
			Model:         ar.req.RequestedModel,
			NodeID:        ar.nodeID,
			Recipe:        ar.recipe,
			Priority:      ar.req.Priority.String(),
			PromptTokens:  ar.req.EstPromptTokens,
			CachedTokens:  ar.cachedTokens,
			ElapsedS:      round2(elapsed),
			EstRemainingS: round2(math.Max(0, ar.estRemS-elapsed)),
			Reason:        ar.reason,
		})
	}
	sort.Slice(active, func(i, j int) bool {
		if active[i].ElapsedS != active[j].ElapsedS {
			return active[i].ElapsedS > active[j].ElapsedS
		}
		return active[i].RequestID < active[j].RequestID
	})

	// Queued streams
	queued := make([]QueuedRequestSummary, 0, len(e.queue))
	for _, item := range e.queue {
		waitS := 0.0
		if !item.queuedAt.IsZero() && now.After(item.queuedAt) {
			waitS = now.Sub(item.queuedAt).Seconds()
		}
		queued = append(queued, QueuedRequestSummary{
			RequestID:    item.req.ID,
			SessionID:    shortSessionID(item.req.SessionKey),
			APIKey:       item.req.APIKeyName,
			Model:        item.req.RequestedModel,
			Priority:     item.req.Priority.String(),
			PromptTokens: item.req.EstPromptTokens,
			WaitS:        round2(waitS),
		})
	}

	// Sessions (prune >30m idle; sort generating -> between_turns -> idle)
	sessions := make([]SessionSummary, 0, len(e.sessions))
	activeSessions := 0
	for sid, sa := range e.sessions {
		idleFor := now.Sub(sa.lastSeen)
		if sa.activeTurns == 0 && idleFor > sessionRetainWindow {
			delete(e.sessions, sid)
			continue
		}
		stateStr := "idle"
		if sa.activeTurns > 0 {
			stateStr = "generating"
			activeSessions++
		} else if idleFor <= sessionBetweenWindow {
			stateStr = "between_turns"
			activeSessions++
		}
		cachePct := 0.0
		if sa.totalPromptTokens > 0 {
			cachePct = round2(100.0 * float64(sa.totalCachedTokens) / float64(sa.totalPromptTokens))
		}
		lastSeenS := 0.0
		if idleFor > 0 {
			lastSeenS = round2(idleFor.Seconds())
		}
		sessions = append(sessions, SessionSummary{
			SessionID:         sa.sessionID,
			APIKey:            sa.apiKey,
			Model:             sa.model,
			Priority:          sa.priority,
			Status:            stateStr,
			LastNode:          sa.lastNode,
			LastRecipe:        sa.lastRecipe,
			ActiveTurns:       sa.activeTurns,
			Turns:             sa.turns,
			LastPromptTokens:  sa.lastPromptTokens,
			TotalOutputTokens: sa.totalOutputTokens,
			CacheHitPct:       cachePct,
			LastDecodeTPS:     sa.lastDecodeTPS,
			LastSeenS:         lastSeenS,
			FirstSeen:         sa.firstSeen,
			LastSeen:          sa.lastSeen,
		})
	}
	statusRank := func(s string) int {
		switch s {
		case "generating":
			return 0
		case "between_turns":
			return 1
		default:
			return 2
		}
	}
	sort.Slice(sessions, func(i, j int) bool {
		ri, rj := statusRank(sessions[i].Status), statusRank(sessions[j].Status)
		if ri != rj {
			return ri < rj
		}
		if !sessions[i].LastSeen.Equal(sessions[j].LastSeen) {
			return sessions[i].LastSeen.After(sessions[j].LastSeen)
		}
		return sessions[i].SessionID < sessions[j].SessionID
	})

	// Recent completions (newest first)
	recent := make([]CompletedRequestSummary, len(e.recentRing))
	for i := range e.recentRing {
		recent[len(e.recentRing)-1-i] = e.recentRing[i]
	}

	// Summary rollups
	totalDec := 0.0
	totalPre := 0.0
	totalPower := 0.0
	hasPower := false
	nodesHealthy := 0
	for _, n := range status.Nodes {
		if n.Health == types.NodeHealthy {
			nodesHealthy++
		}
		for _, g := range n.GPUs {
			if g.PowerW > 0 {
				totalPower += g.PowerW
				hasPower = true
			}
		}
		for _, inst := range n.Instances {
			if inst.InFlight > 0 {
				totalDec += inst.DecodeTPS * float64(inst.InFlight)
				totalPre += inst.PrefillTPS
			}
		}
	}
	var powerPtr *float64
	if hasPower {
		p := round2(totalPower)
		powerPtr = &p
	}

	return DashboardSnapshot{
		Timestamp: now,
		UptimeS:   uptimeS,
		Summary: DashboardSummary{
			ActiveRequests:  len(active),
			QueuedRequests:  len(queued),
			ActiveSessions:  activeSessions,
			TotalDecodeTPS:  round2(totalDec),
			TotalPrefillTPS: round2(totalPre),
			TotalPowerW:     powerPtr,
			NodesHealthy:    nodesHealthy,
			NodesTotal:      len(status.Nodes),
		},
		Nodes:    status.Nodes,
		Pins:     status.Pins,
		Active:   active,
		Queued:   queued,
		Sessions: sessions,
		Recent:   recent,
	}
}
