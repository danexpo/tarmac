package scheduler

import (
	"fmt"
	"sort"
	"sync"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

// CompletionObs reports observed metrics when an active request finishes.
type CompletionObs struct {
	ActualPromptTokens int
	ReusedTokens       int
	ActualOutputTokens int
	PrefillMS          float64
	DecodeMS           float64
	Failed             bool
}

// BudgetLane describes one model placement lane returned by GET /v1/tarmac/budget.
type BudgetLane struct {
	NodeID       string  `json:"node"`
	Recipe       string  `json:"recipe"`
	State        string  `json:"state"` // ready | cold_available | leased | busy
	FreeSlots    int     `json:"free_slots"`
	MaxContext   int     `json:"max_context"`
	EstDecodeTPS float64 `json:"est_decode_tps"`
}

// BudgetReport advises swarm orchestrators on live safe concurrency.
type BudgetReport struct {
	Model                  string       `json:"model"`
	Priority               string       `json:"priority"`
	MinContext             int          `json:"min_context,omitempty"`
	RecommendedConcurrency int          `json:"recommended_concurrency"`
	RecommendedSubagents   int          `json:"recommended_subagents"`
	GuaranteedConcurrency  int          `json:"guaranteed_concurrency,omitempty"`
	GuaranteedSubagents    int          `json:"guaranteed_subagents,omitempty"`
	ActiveRequests         int          `json:"active_requests"`
	Lanes                  []BudgetLane `json:"lanes"`
	Notes                  []string     `json:"notes,omitempty"`
}

type activeReq struct {
	req          types.Request
	nodeID       string
	instanceID   string
	recipe       string
	cachedTokens int
	reason       string
	ctxTokens    int
	estOut       int
	estRemS      float64
	startedAt    time.Time
}

type queuedReq struct {
	req              types.Request
	queuedAt         time.Time
	targetInstanceID string
	waitingNode      string
	waitingRecipe    string
	startedNode      string
	startedRecipe    string
}

// Engine serializes scheduling, reservations, in-flight admission counts,
// global priority queuing, desired-state reconciliation, lease tracking, and explain ring buffering.
type Engine struct {
	mu           sync.Mutex
	state        *FleetState
	policy       Policy
	realClock    bool
	startedAt    time.Time
	epoch        int64
	active       map[string]*activeReq // keyed by req.ID
	queue        []queuedReq
	waiters      map[string]chan types.Plan
	desired      map[string]*nodeDesired // keyed by nodeID
	desiredWatch map[string]chan struct{}
	leaseRestore    map[string][]types.DesiredInstance // keyed by leaseID when RestorePrevious is set
	agentManaged    map[string]bool                    // nodes updated by an agent heartbeat
	keepWarmHold    map[string]bool                    // node/recipe held off keep_warm after manual UnloadInstance
	keepWarmFails   map[string]int                     // consecutive start failures for keep_warm backoff
	keepWarmRetryAt map[string]time.Time               // earliest next keep_warm retry per node/recipe
	explainRing     []types.ExplainRecord
	explainIndex map[string]types.ExplainRecord
	explainCap   int
	recentRing   []CompletedRequestSummary
	sessions     map[string]*sessionActivity
	nextResSeq   int
}

// NewEngine creates a thread-safe coordinator scheduling engine.
func NewEngine(state *FleetState, pol Policy) *Engine {
	realClock := false
	if state == nil {
		state = NewFleetState(time.Now())
		realClock = true
	}
	started := state.Now
	if started.IsZero() {
		started = time.Now()
	}
	return &Engine{
		state:        state,
		policy:       pol,
		realClock:    realClock,
		startedAt:    started,
		epoch:        time.Now().UnixNano(),
		active:       make(map[string]*activeReq),
		waiters:      make(map[string]chan types.Plan),
		desired:      make(map[string]*nodeDesired),
		desiredWatch: make(map[string]chan struct{}),
		leaseRestore:    make(map[string][]types.DesiredInstance),
		agentManaged:    make(map[string]bool),
		keepWarmHold:    make(map[string]bool),
		keepWarmFails:   make(map[string]int),
		keepWarmRetryAt: make(map[string]time.Time),
		explainIndex:    make(map[string]types.ExplainRecord),
		explainCap:   500,
		sessions:     make(map[string]*sessionActivity),
	}
}

// UseRealClock switches the engine to always sample time.Now() on every operation.
func (e *Engine) UseRealClock(enabled bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.realClock = enabled
}

func (e *Engine) tickNowLocked() {
	if e.realClock {
		e.state.Now = time.Now()
	}
}

// SetNow advances the engine clock (useful for deterministic simulation tests).
func (e *Engine) SetNow(now time.Time) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.state.Now = now
}

// Submit runs Decide and atomically reserves slots, starts, evictions, or queues the request.
// Serialized under Engine.mu so concurrent arrivals never double-book GPUs or stampede warmups.
func (e *Engine) Submit(req types.Request) types.Plan {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.syncQueuedWaitingLocked(e.queue, "")
	return e.submitLocked(req, true, nil)
}

func (e *Engine) submitLocked(req types.Request, enqueueIfQueued bool, holdItem *queuedReq) types.Plan {
	e.tickNowLocked()
	if !req.Arrival.IsZero() && req.Arrival.After(e.state.Now) {
		e.state.Now = req.Arrival
	}
	plan := Decide(e.state, req, e.policy)

	// Cold-start affinity & anti-stealing: if this queued request specifically triggered a
	// cold start on (startedNode, startedRecipe), do not let drainQueue immediately steal it
	// onto a different warm instance that already carries active load:
	//   - while still booting (<=15s left): hold for the booting instance;
	//   - once ready with a free slot: honor the cold start so the new node warms its KV cache.
	if holdItem != nil && plan.Action == types.ActionRoute &&
		holdItem.startedNode != "" && holdItem.startedRecipe != "" &&
		plan.TargetNodeID != holdItem.startedNode {
		if readyCand, ok := e.readyStartedCandidateLocked(holdItem, plan); ok {
			plan.TargetNodeID = holdItem.startedNode
			plan.TargetRecipe = holdItem.startedRecipe
			plan.TargetInstanceID = readyCand.InstanceID
			plan.AssignedGPUs = append([]string(nil), readyCand.AssignedGPUs...)
			plan.SpeculativeWarmup = nil
			plan.Explain.ChosenNode = holdItem.startedNode
			plan.Explain.ChosenRecipe = holdItem.startedRecipe
			plan.Explain.Reason = fmt.Sprintf("routed to newly ready cold start %s/%s (score %.1fs)", holdItem.startedNode, holdItem.startedRecipe, readyCand.TotalScoreS)
		} else if e.shouldHoldForBootingStartLocked(holdItem, plan) {
			altNode := plan.TargetNodeID
			plan.Action = types.ActionQueue
			plan.TargetNodeID = holdItem.startedNode
			plan.TargetRecipe = holdItem.startedRecipe
			plan.TargetInstanceID = ""
			plan.Explain.Action = types.ActionQueue
			plan.Explain.ChosenNode = holdItem.startedNode
			plan.Explain.ChosenRecipe = holdItem.startedRecipe
			plan.Explain.Reason = fmt.Sprintf("holding for booting cold start %s/%s instead of stacking onto busy %s", holdItem.startedNode, holdItem.startedRecipe, altNode)
		}
	}

	e.recordExplainLocked(plan.Explain)

	switch plan.Action {
	case types.ActionRoute:
		e.reserveWarmSlotLocked(req, plan)
		if plan.SpeculativeWarmup != nil {
			e.reserveWarmupLocked(plan.SpeculativeWarmup)
		}

	case types.ActionStartAndRoute:
		e.reserveStartLocked(plan)
		if plan.SpeculativeWarmup != nil {
			e.reserveWarmupLocked(plan.SpeculativeWarmup)
		}
		// Queue this request until MarkInstanceReady transitions the new instance to ready.
		if enqueueIfQueued {
			e.enqueueLocked(queuedReq{
				req:           req,
				queuedAt:      e.state.Now,
				startedNode:   plan.TargetNodeID,
				startedRecipe: plan.TargetRecipe,
			})
		}

	case types.ActionQueue:
		if enqueueIfQueued {
			e.enqueueLocked(queuedReq{
				req:              req,
				queuedAt:         e.state.Now,
				targetInstanceID: plan.TargetInstanceID,
				waitingNode:      plan.TargetNodeID,
				waitingRecipe:    plan.TargetRecipe,
			})
		}
	}

	return plan
}

func (e *Engine) readyStartedCandidateLocked(item *queuedReq, plan types.Plan) (types.CandidateExplain, bool) {
	// Only prefer the newly booted instance when the alternative warm node is already busy with other turns.
	altBusy := false
	if altNode := e.state.Nodes[plan.TargetNodeID]; altNode != nil {
		if altInst := altNode.Instances[plan.TargetInstanceID]; altInst != nil && altInst.InFlight > 0 {
			altBusy = true
		}
	}
	if !altBusy {
		return types.CandidateExplain{}, false
	}
	for _, ce := range plan.Explain.Candidates {
		if ce.NodeID == item.startedNode && ce.Recipe == item.startedRecipe &&
			ce.Eligible && ce.Warm && !ce.Busy && ce.InstanceID != "" {
			return ce, true
		}
	}
	return types.CandidateExplain{}, false
}

func (e *Engine) shouldHoldForBootingStartLocked(item *queuedReq, plan types.Plan) bool {
	startNode := e.state.Nodes[item.startedNode]
	if startNode == nil || startNode.Health != types.NodeHealthy {
		return false
	}
	recipe, hasRecipe := startNode.AvailableRecipes[item.startedRecipe]
	_, _, coldLoadS := effectiveRates(recipe, nil, 1)
	if !hasRecipe {
		coldLoadS = 10
	}

	booting := false
	remLoadS := coldLoadS
	for _, res := range startNode.PendingReservations {
		if res.Recipe == item.startedRecipe {
			booting = true
			if e.state.Now.After(res.CreatedAt) {
				remLoadS = coldLoadS - e.state.Now.Sub(res.CreatedAt).Seconds()
			}
			break
		}
	}
	if !booting {
		for _, inst := range startNode.Instances {
			if inst.Recipe == item.startedRecipe && inst.Status == types.InstanceStarting {
				booting = true
				if !inst.LoadedAt.IsZero() && e.state.Now.After(inst.LoadedAt) {
					remLoadS = coldLoadS - e.state.Now.Sub(inst.LoadedAt).Seconds()
				}
				break
			}
		}
	}
	if !booting || remLoadS > 15.0 {
		return false
	}

	// Only hold when the alternative warm instance is already under active load (or has other waiters),
	// so a quiet idle warm node can still absorb a slow cold start.
	if altNode := e.state.Nodes[plan.TargetNodeID]; altNode != nil {
		if altInst := altNode.Instances[plan.TargetInstanceID]; altInst != nil {
			if altInst.InFlight > 0 {
				return true
			}
		}
	}
	return len(e.queue) > 1
}

func (e *Engine) syncQueuedWaitingLocked(items []queuedReq, excludeReqID string) {
	for _, node := range e.state.Nodes {
		for _, inst := range node.Instances {
			inst.QueuedWaiting = 0
		}
		for _, res := range node.PendingReservations {
			res.QueuedWaiting = 0
		}
	}
	for _, item := range items {
		if item.req.ID != "" && item.req.ID == excludeReqID {
			continue
		}
		if item.targetInstanceID != "" {
			for _, node := range e.state.Nodes {
				if inst, ok := node.Instances[item.targetInstanceID]; ok {
					inst.QueuedWaiting++
					break
				}
			}
			continue
		}
		wNode := item.waitingNode
		wRecipe := item.waitingRecipe
		if wNode == "" {
			wNode = item.startedNode
			wRecipe = item.startedRecipe
		}
		if wNode != "" && wRecipe != "" {
			if node := e.state.Nodes[wNode]; node != nil {
				for _, res := range node.PendingReservations {
					if res.Recipe == wRecipe {
						res.QueuedWaiting++
						break
					}
				}
			}
		}
	}
}

func (e *Engine) enqueueLocked(item queuedReq) {
	e.queue = append(e.queue, item)
	if item.req.ID != "" {
		if _, exists := e.waiters[item.req.ID]; !exists {
			e.waiters[item.req.ID] = make(chan types.Plan, 1)
		}
	}
}

func (e *Engine) notifyWaiterLocked(reqID string, plan types.Plan) {
	if ch, ok := e.waiters[reqID]; ok {
		select {
		case ch <- plan:
		default:
		}
		// Leave the buffered channel in e.waiters until Wait() consumes it (or CancelQueued removes it)
		// so a Complete() racing ahead of Wait() never loses the dispatched plan.
	}
}

func (e *Engine) reserveWarmSlotLocked(req types.Request, plan types.Plan) {
	node := e.state.Nodes[plan.TargetNodeID]
	if node == nil {
		return
	}
	modelName := ""
	if rec, ok := node.AvailableRecipes[plan.TargetRecipe]; ok {
		modelName = rec.Model
	}
	e.clearKeepWarmHoldForModelLocked(modelName, node.ID, plan.TargetRecipe)
	inst := node.Instances[plan.TargetInstanceID]
	if inst == nil {
		return
	}

	estOut := req.EstOutputTokens
	if estOut <= 0 {
		if ewma, ok := e.state.SessionOutEWMA[req.SessionKey]; ok && ewma > 0 {
			estOut = int(ewma)
		} else {
			estOut = e.policy.defaultOutputFor(req.Priority)
		}
	}

	estRemS := 2.0
	cachedTok := 0
	for _, ce := range plan.Explain.Candidates {
		if ce.InstanceID == inst.ID {
			cachedTok = ce.CachedTokens
			estRemS = ce.PrefillS + ce.DecodeS
			if estRemS < 1.0 {
				estRemS = 1.0
			}
			break
		}
	}

	ctxTokens := req.EstPromptTokens + estOut
	inst.InFlight++
	inst.InFlightCtxTokens += ctxTokens
	inst.InFlightEstRemainingS = append(inst.InFlightEstRemainingS, estRemS)
	inst.InFlightTurns = append(inst.InFlightTurns, types.InFlightTurn{
		RequestID: req.ID,
		StartedAt: e.state.Now,
		EstTotalS: estRemS,
	})
	inst.LastUsed = e.state.Now
	inst.IdleFor = 0
	inst.SpeculativeUnused = false
	e.clearKeepWarmHoldForModelLocked(inst.Model, node.ID, inst.Recipe)

	e.active[req.ID] = &activeReq{
		req:          req,
		nodeID:       node.ID,
		instanceID:   inst.ID,
		recipe:       inst.Recipe,
		cachedTokens: cachedTok,
		reason:       plan.Explain.Reason,
		ctxTokens:    ctxTokens,
		estOut:       estOut,
		estRemS:      estRemS,
		startedAt:    e.state.Now,
	}
	e.recordSessionStartLocked(req, node.ID, inst.Recipe)

	if req.SessionKey != "" {
		e.state.Sticky[req.SessionKey] = StickyBinding{
			NodeID:     node.ID,
			InstanceID: inst.ID,
			Recipe:     inst.Recipe,
			LastUsed:   e.state.Now,
		}
	}
}

func (e *Engine) reserveStartLocked(plan types.Plan) {
	node := e.state.Nodes[plan.TargetNodeID]
	if node == nil {
		return
	}
	modelName := ""
	if rec, ok := node.AvailableRecipes[plan.TargetRecipe]; ok {
		modelName = rec.Model
	}
	e.clearKeepWarmHoldForModelLocked(modelName, node.ID, plan.TargetRecipe)
	if node.PendingReservations == nil {
		node.PendingReservations = make(map[string]*types.Reservation)
	}
	// Singleflight guard: do not create duplicate start reservation for same recipe on same node.
	for _, existing := range node.PendingReservations {
		if existing.Recipe == plan.TargetRecipe {
			return
		}
	}
	// Mark idle eviction victims draining immediately so no other request routes to them,
	// and remove them from desired state so the agent stops them cleanly.
	for _, vid := range plan.EvictInstances {
		if victim, ok := node.Instances[vid]; ok && victim.InFlight == 0 {
			victim.Status = types.InstanceDraining
			e.removeDesiredInstanceLocked(node.ID, vid)
		}
	}

	e.nextResSeq++
	resID := fmt.Sprintf("res_%d", e.nextResSeq)
	node.PendingReservations[resID] = &types.Reservation{
		ID:             resID,
		NodeID:         node.ID,
		Recipe:         plan.TargetRecipe,
		GPUs:           append([]string(nil), plan.AssignedGPUs...),
		RAMGB:          plan.AssignedRAMGB,
		EvictInstances: append([]string(nil), plan.EvictInstances...),
		Speculative:    false,
		CreatedAt:      e.state.Now,
	}
	e.addDesiredInstanceLocked(node.ID, plan.TargetRecipe, plan.AssignedGPUs, plan.AssignedRAMGB, false)
}

func (e *Engine) reserveWarmupLocked(wp *types.WarmupPlan) {
	node := e.state.Nodes[wp.NodeID]
	if node == nil {
		return
	}
	if node.PendingReservations == nil {
		node.PendingReservations = make(map[string]*types.Reservation)
	}
	for _, existing := range node.PendingReservations {
		if existing.Recipe == wp.Recipe {
			return
		}
	}
	e.nextResSeq++
	resID := fmt.Sprintf("warmup_%d", e.nextResSeq)
	node.PendingReservations[resID] = &types.Reservation{
		ID:          resID,
		NodeID:      node.ID,
		Recipe:      wp.Recipe,
		GPUs:        append([]string(nil), wp.AssignedGPUs...),
		RAMGB:       wp.RAMGB,
		Speculative: true,
		CreatedAt:   e.state.Now,
	}
	e.state.WarmupLastAt[warmupKey(wp.NodeID, wp.Recipe)] = e.state.Now
	e.addDesiredInstanceLocked(node.ID, wp.Recipe, wp.AssignedGPUs, wp.RAMGB, true)
}

// Complete releases the active request's slot, updates observed EWMAs & session LRU,
// and re-evaluates the global priority queue.
func (e *Engine) Complete(reqID string, obs CompletionObs) []types.Plan {
	e.mu.Lock()
	defer e.mu.Unlock()

	ar, ok := e.active[reqID]
	if !ok {
		return nil
	}
	e.tickNowLocked()
	delete(e.active, reqID)
	e.recordCompletionLocked(ar, obs)

	node := e.state.Nodes[ar.nodeID]
	if node != nil {
		if inst := node.Instances[ar.instanceID]; inst != nil {
			concurrencyAtRun := maxInt(1, inst.InFlight)
			inst.InFlight = maxInt(0, inst.InFlight-1)
			inst.InFlightCtxTokens = maxInt(0, inst.InFlightCtxTokens-ar.ctxTokens)
			inst.InFlightEstRemainingS = removeFirstFloat(inst.InFlightEstRemainingS, ar.estRemS)
			inst.InFlightTurns = removeInFlightTurn(inst.InFlightTurns, reqID)
			inst.LastUsed = e.state.Now

			if !obs.Failed {
				inst.ConsecutiveFailures = 0
				e.updateMetricsLocked(node, inst, ar.req, obs, concurrencyAtRun)
			}
			// Invariant 1 drain completion: once a draining instance hits 0 in-flight, remove from desired state.
			if inst.Status == types.InstanceDraining && inst.InFlight == 0 {
				e.removeDesiredInstanceLocked(node.ID, inst.ID)
			}
		}
	}

	return e.drainQueueLocked()
}

func (e *Engine) updateMetricsLocked(node *types.NodeState, inst *types.InstanceState, req types.Request, obs CompletionObs, concurrency int) {
	alpha := e.policy.EWMAAlpha
	if alpha <= 0 || alpha > 1 {
		alpha = 0.3
	}
	bucket := types.ConcurrencyBucket(concurrency)

	if inst.Rates.PrefillTPS == nil {
		inst.Rates.PrefillTPS = make(map[int]float64)
	}
	if inst.Rates.DecodeTPS == nil {
		inst.Rates.DecodeTPS = make(map[int]float64)
	}

	var priorPrefill, priorDecode float64
	if rec, ok := node.AvailableRecipes[inst.Recipe]; ok {
		priorPrefill, priorDecode, _ = effectiveRates(rec, nil, bucket)
	}

	newTokens := obs.ActualPromptTokens - obs.ReusedTokens
	// Require a large uncached prefill (>=8192 new tokens, >=50ms) so short cached follow-up
	// turns (dominated by fixed per-turn restore and chunk overhead) never drag down steady-state
	// cold prefill speed and cause mis-routing onto slower nodes.
	if newTokens >= 8192 && obs.PrefillMS >= 50 {
		rate := float64(newTokens) / (obs.PrefillMS / 1000.0)
		blendRate(inst.Rates.PrefillTPS, bucket, priorPrefill, rate, alpha)
	}
	// Require a meaningful decode sample (>=32 output tokens, >=100ms) so short tool-call replies
	// don't drag down steady-state decode speed.
	if obs.ActualOutputTokens >= 32 && obs.DecodeMS >= 100 {
		rate := float64(obs.ActualOutputTokens) / (obs.DecodeMS / 1000.0)
		blendRate(inst.Rates.DecodeTPS, bucket, priorDecode, rate, alpha)
	}
	if req.SessionKey != "" && obs.ActualOutputTokens > 0 {
		e.state.SessionOutEWMA[req.SessionKey] = blendEWMA(e.state.SessionOutEWMA[req.SessionKey], float64(obs.ActualOutputTokens), alpha)
	}

	// Update per-instance session LRU sized by recipe cache_sessions (or SlotsTotal when unset).
	if req.SessionKey != "" {
		cached := obs.ActualPromptTokens + obs.ActualOutputTokens
		if cached <= 0 {
			cached = req.EstPromptTokens
		}
		capSlots := inst.SlotsTotal
		if r, ok := node.AvailableRecipes[inst.Recipe]; ok {
			if capSlots <= 0 {
				capSlots = r.Capabilities.EffectiveSlots()
			}
			if cs := r.Capabilities.EffectiveCacheSessions(); cs > capSlots {
				capSlots = cs
			}
		} else if capSlots <= 0 {
			capSlots = 1
		}
		upsertSessionLRU(inst, types.SessionCacheEntry{
			SessionKey:   req.SessionKey,
			PrefixHashes: append([]string(nil), req.PrefixHashes...),
			CachedTokens: cached,
			LastUsed:     e.state.Now,
		}, capSlots)
	}
}

func upsertSessionLRU(inst *types.InstanceState, entry types.SessionCacheEntry, capacity int) {
	filtered := make([]types.SessionCacheEntry, 0, len(inst.SessionLRU)+1)
	filtered = append(filtered, entry)
	for _, existing := range inst.SessionLRU {
		if existing.SessionKey == entry.SessionKey {
			continue
		}
		filtered = append(filtered, existing)
	}
	if capacity > 0 && len(filtered) > capacity {
		filtered = filtered[:capacity]
	}
	inst.SessionLRU = filtered
}

// MarkInstanceReady reconciles a newly started instance into FleetState, clears its reservation
// and evicted victims, and dispatches any queued requests that can now run.
func (e *Engine) MarkInstanceReady(nodeID string, inst *types.InstanceState) []types.Plan {
	e.mu.Lock()
	defer e.mu.Unlock()

	node := e.state.Nodes[nodeID]
	if node == nil {
		return nil
	}
	if node.Instances == nil {
		node.Instances = make(map[string]*types.InstanceState)
	}

	// Clear matching reservation and remove its evicted instances.
	wasSpeculative := false
	for resID, res := range node.PendingReservations {
		if res.Recipe == inst.Recipe {
			wasSpeculative = res.Speculative
			for _, vid := range res.EvictInstances {
				delete(node.Instances, vid)
			}
			delete(node.PendingReservations, resID)
			break
		}
	}

	inst.Status = types.InstanceReady
	inst.NodeID = nodeID
	if inst.LoadedAt.IsZero() {
		inst.LoadedAt = e.state.Now
	}
	if inst.LastUsed.IsZero() {
		inst.LastUsed = e.state.Now
	}
	inst.SpeculativeUnused = wasSpeculative
	node.Instances[inst.ID] = inst
	e.resetKeepWarmBackoffLocked(nodeID, inst.Recipe)

	return e.drainQueueLocked()
}

// AcquireLease grants a non-preemptible GPU/RAM lease on a node.
// Returns evicted idle instance IDs and draining busy instance IDs (never kills in-flight turns).
func (e *Engine) AcquireLease(lease *types.LeaseState) (evictedIdle []string, drainingBusy []string, err error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	node := e.state.Nodes[lease.NodeID]
	if node == nil {
		return nil, nil, fmt.Errorf("unknown node %q", lease.NodeID)
	}
	if node.Leases == nil {
		node.Leases = make(map[string]*types.LeaseState)
	}

	wantGPU := make(map[string]bool, len(lease.AllocatedGPUs))
	for _, pci := range lease.AllocatedGPUs {
		wantGPU[pci] = true
	}

	// Reject conflict with another already-active lease.
	for _, existing := range node.Leases {
		if !existing.Active {
			continue
		}
		for _, pci := range existing.AllocatedGPUs {
			if wantGPU[pci] {
				return nil, nil, fmt.Errorf("gpu %s already leased by %s", pci, existing.ID)
			}
		}
	}

	// Evict idle overlapping instances immediately; mark busy ones draining (Invariant 1).
	for id, inst := range node.Instances {
		overlaps := false
		for _, pci := range inst.AllocatedGPUs {
			if wantGPU[pci] {
				overlaps = true
				break
			}
		}
		if !overlaps {
			continue
		}
		if inst.InFlight == 0 {
			delete(node.Instances, id)
			evictedIdle = append(evictedIdle, id)
		} else {
			inst.Status = types.InstanceDraining
			drainingBusy = append(drainingBusy, id)
		}
	}

	lease.Active = true
	node.Leases[lease.ID] = lease
	sort.Strings(evictedIdle)
	sort.Strings(drainingBusy)
	return evictedIdle, drainingBusy, nil
}

// ReleaseLease releases an active lease and re-evaluates the global queue.
func (e *Engine) ReleaseLease(nodeID, leaseID string) []types.Plan {
	e.mu.Lock()
	defer e.mu.Unlock()

	node := e.state.Nodes[nodeID]
	if node == nil {
		return nil
	}
	delete(node.Leases, leaseID)
	return e.drainQueueLocked()
}

// QueueLen returns the number of currently queued requests.
func (e *Engine) QueueLen() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return len(e.queue)
}

// PendingReservations returns the number of active pending reservations on a node.
func (e *Engine) PendingReservations(nodeID string) int {
	e.mu.Lock()
	defer e.mu.Unlock()
	node := e.state.Nodes[nodeID]
	if node == nil {
		return 0
	}
	return len(node.PendingReservations)
}

// Explain retrieves the recorded decision trace for reqID.
func (e *Engine) Explain(reqID string) (types.ExplainRecord, bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	rec, ok := e.explainIndex[reqID]
	return rec, ok
}

// Budget computes live safe concurrency for swarm orchestrators (GET /v1/tarmac/budget).
func (e *Engine) Budget(model string, prio types.Priority) (BudgetReport, error) {
	return e.BudgetWithContext(model, prio, 0)
}

// BudgetWithContext computes live safe concurrency filtered to lanes supporting at least
// minContext tokens (0 = include all lanes, while still reporting guaranteed_concurrency).
func (e *Engine) BudgetWithContext(model string, prio types.Priority, minContext int) (BudgetReport, error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	target, ok := e.state.ResolveTarget(model)
	if !ok {
		return BudgetReport{}, fmt.Errorf("unknown model %q", model)
	}
	if prio == types.PriorityUnset {
		prio = types.PriorityBatch
	}
	if minContext < 0 {
		minContext = 0
	}

	// Honor alias pin and coordinator-level model pin so budget matches Decide().
	pinNode := ""
	pinRecipe := target.PinRecipe
	if coordPin, pinned := e.state.Pins[target.ModelID]; pinned {
		if pinNode == "" {
			pinNode = coordPin.NodeID
		}
		if pinRecipe == "" {
			pinRecipe = coordPin.Recipe
		}
	}

	guaranteedCtx := target.Guaranteed.Context
	if target.ContextOverride > 0 {
		guaranteedCtx = target.ContextOverride
	}

	report := BudgetReport{
		Model:          target.ModelID,
		Priority:       prio.String(),
		MinContext:     minContext,
		ActiveRequests: len(e.active),
	}

	nodeIDs := make([]string, 0, len(e.state.Nodes))
	for id := range e.state.Nodes {
		nodeIDs = append(nodeIDs, id)
	}
	sort.Strings(nodeIDs)

	maxRank := len(target.QualityRank)

	for _, nodeID := range nodeIDs {
		node := e.state.Nodes[nodeID]
		if node.Health != types.NodeHealthy {
			continue
		}
		if pinNode != "" && node.ID != pinNode {
			continue
		}
		for _, l := range node.Leases {
			if l.Active {
				report.Notes = append(report.Notes, fmt.Sprintf("%s GPUs %v leased to %s", node.ID, l.AllocatedGPUs, l.Purpose))
			}
		}

		recipeNames := make([]string, 0, len(node.AvailableRecipes))
		for rName := range node.AvailableRecipes {
			if !target.EligibleRecipes[rName] {
				continue
			}
			if pinRecipe != "" && rName != pinRecipe {
				continue
			}
			recipeNames = append(recipeNames, rName)
		}
		// Sort by quality_order rank first so higher-quality cold recipes win GPU claims on a node.
		sort.Slice(recipeNames, func(i, j int) bool {
			ri, okI := target.QualityRank[recipeNames[i]]
			if !okI {
				ri = maxRank
			}
			rj, okJ := target.QualityRank[recipeNames[j]]
			if !okJ {
				rj = maxRank
			}
			if ri != rj {
				return ri < rj
			}
			return recipeNames[i] < recipeNames[j]
		})

		type coldCand struct {
			name      string
			recipe    types.RecipeSpec
			placement placementResult
		}
		var coldCands []coldCand

		// Pass 1: warm ready instances (already placed on disjoint resources).
		for _, rName := range recipeNames {
			recipe := node.AvailableRecipes[rName]
			if minContext > 0 && recipe.Capabilities.Context > 0 && recipe.Capabilities.Context < minContext {
				report.Notes = append(report.Notes, fmt.Sprintf(
					"%s/%s excluded (max_context %d < min_context %d)",
					node.ID, rName, recipe.Capabilities.Context, minContext,
				))
				continue
			}
			var warmInst *types.InstanceState
			for _, inst := range node.Instances {
				if inst.Recipe == rName && inst.Status == types.InstanceReady {
					warmInst = inst
					break
				}
			}
			if warmInst != nil {
				slots := warmInst.SlotsTotal
				if slots <= 0 {
					slots = recipe.Capabilities.EffectiveSlots()
				}
				allowed := slots
				if prio == types.PriorityBatch {
					reserved := warmInst.InteractiveReservedSlots
					if reserved <= 0 {
						reserved = recipe.Capabilities.InteractiveReservedSlots
					}
					if reserved >= slots {
						reserved = maxInt(0, slots-1)
					}
					allowed = maxInt(0, slots-reserved)
				}
				free := maxInt(0, allowed-warmInst.InFlight)
				_, decTPS, _ := effectiveRates(recipe, warmInst, maxInt(1, warmInst.InFlight+1))
				stateStr := "ready"
				if free == 0 {
					stateStr = "busy"
				}
				report.Lanes = append(report.Lanes, BudgetLane{
					NodeID:       node.ID,
					Recipe:       rName,
					State:        stateStr,
					FreeSlots:    free,
					MaxContext:   recipe.Capabilities.Context,
					EstDecodeTPS: round2(decTPS),
				})
				report.RecommendedConcurrency += free
				if guaranteedCtx <= 0 || recipe.Capabilities.Context >= guaranteedCtx {
					report.GuaranteedConcurrency += free
				} else if free > 0 && minContext == 0 {
					report.Notes = append(report.Notes, fmt.Sprintf(
						"%s/%s caps at %d ctx (< guaranteed %d); use min_context= for long-context swarms",
						node.ID, rName, recipe.Capabilities.Context, guaranteedCtx,
					))
				}
				continue
			}

			// External recipes cannot be cold-started by Tarmac.
			if recipe.Lifecycle.Driver == "external" {
				continue
			}

			// Cold check: free capacity only (unless minContext > 0 allows evicting an idle shorter-context occupant).
			placement := findColdPlacement(node, recipe, e.state.Now, e.policy)
			allowIdleSwap := false
			if placement.OK && len(placement.EvictVictims) > 0 && minContext > 0 {
				allowIdleSwap = true
				for _, vid := range placement.EvictVictims {
					vInst := node.Instances[vid]
					if vInst == nil || vInst.InFlight > 0 {
						allowIdleSwap = false
						break
					}
					vRec := node.AvailableRecipes[vInst.Recipe]
					if vRec.Capabilities.Context >= minContext {
						allowIdleSwap = false
						break
					}
				}
			}
			if placement.OK && (len(placement.EvictVictims) == 0 || allowIdleSwap) {
				coldCands = append(coldCands, coldCand{name: rName, recipe: recipe, placement: placement})
			}
		}

		// Pass 2: greedily count non-overlapping cold-available recipes on this node (highest quality first)
		// so mutually exclusive recipes sharing the same GPUs (e.g. qwen4-pc-fnfl and qwen4-pc-q4) are never double-counted.
		pendingRAM := 0.0
		for _, r := range node.PendingReservations {
			pendingRAM += r.RAMGB
		}
		availColdRAM := node.Host.RAMAvailGB - pendingRAM - node.Host.RAMHeadroomGB
		claimedColdGPUs := make(map[string]string) // pci -> claiming recipe

		for _, cc := range coldCands {
			slots := cc.recipe.Capabilities.EffectiveSlots()
			if prio == types.PriorityBatch {
				reserved := cc.recipe.Capabilities.InteractiveReservedSlots
				if reserved >= slots {
					reserved = maxInt(0, slots-1)
				}
				slots = maxInt(0, slots-reserved)
			}

			conflictRecipe := ""
			for _, pci := range cc.placement.AssignedGPUs {
				if owner, taken := claimedColdGPUs[pci]; taken {
					conflictRecipe = owner
					break
				}
			}
			if conflictRecipe != "" {
				report.Notes = append(report.Notes, fmt.Sprintf(
					"%s: cold alternative %s (%d ctx, %d slots) shares GPUs with %s (not double-counted)",
					node.ID, cc.name, cc.recipe.Capabilities.Context, slots, conflictRecipe,
				))
				continue
			}
			if cc.recipe.Requires.RAMGB > 0 && cc.recipe.Requires.RAMGB > availColdRAM {
				report.Notes = append(report.Notes, fmt.Sprintf(
					"%s: cold alternative %s exceeds remaining host RAM after other cold lanes",
					node.ID, cc.name,
				))
				continue
			}

			for _, pci := range cc.placement.AssignedGPUs {
				claimedColdGPUs[pci] = cc.name
			}
			availColdRAM -= cc.recipe.Requires.RAMGB

			_, decTPS, _ := effectiveRates(cc.recipe, nil, 1)
			report.Lanes = append(report.Lanes, BudgetLane{
				NodeID:       node.ID,
				Recipe:       cc.name,
				State:        "cold_available",
				FreeSlots:    slots,
				MaxContext:   cc.recipe.Capabilities.Context,
				EstDecodeTPS: round2(decTPS),
			})
			report.RecommendedConcurrency += slots
			if guaranteedCtx <= 0 || cc.recipe.Capabilities.Context >= guaranteedCtx {
				report.GuaranteedConcurrency += slots
			} else if slots > 0 && minContext == 0 {
				report.Notes = append(report.Notes, fmt.Sprintf(
					"%s/%s caps at %d ctx (< guaranteed %d); use min_context= for long-context swarms",
					node.ID, cc.name, cc.recipe.Capabilities.Context, guaranteedCtx,
				))
			}
		}
	}

	report.RecommendedSubagents = maxInt(0, report.RecommendedConcurrency-1)
	report.GuaranteedSubagents = maxInt(0, report.GuaranteedConcurrency-1)
	report.Notes = append(report.Notes, "recommended_subagents reserves 1 slot for the calling coordinator (tool calls run between turns when active_requests excludes the caller)")

	return report, nil
}

// drainQueueLocked re-evaluates queued requests in effective-priority (priority + aging) order.
func (e *Engine) drainQueueLocked() []types.Plan {
	if len(e.queue) == 0 {
		return nil
	}

	now := e.state.Now
	sort.SliceStable(e.queue, func(i, j int) bool {
		pi := float64(e.queue[i].req.Priority) + now.Sub(e.queue[i].queuedAt).Seconds()*e.policy.QueueAgingPerSec
		pj := float64(e.queue[j].req.Priority) + now.Sub(e.queue[j].queuedAt).Seconds()*e.policy.QueueAgingPerSec
		return pi > pj
	})

	var dispatched []types.Plan
	remaining := make([]queuedReq, 0, len(e.queue))

	for i := range e.queue {
		item := e.queue[i]
		// Reflect higher-priority requests already kept queued ahead of this item.
		e.syncQueuedWaitingLocked(remaining, item.req.ID)
		plan := e.submitLocked(item.req, false, &item)
		switch plan.Action {
		case types.ActionRoute:
			dispatched = append(dispatched, plan)
			e.notifyWaiterLocked(item.req.ID, plan)
		case types.ActionStartAndRoute:
			// Start triggered; keep request queued until instance reports ready.
			item.startedNode = plan.TargetNodeID
			item.startedRecipe = plan.TargetRecipe
			item.targetInstanceID = ""
			dispatched = append(dispatched, plan)
			remaining = append(remaining, item)
		case types.ActionQueue:
			item.targetInstanceID = plan.TargetInstanceID
			item.waitingNode = plan.TargetNodeID
			item.waitingRecipe = plan.TargetRecipe
			remaining = append(remaining, item)
		case types.ActionReject:
			dispatched = append(dispatched, plan)
			e.notifyWaiterLocked(item.req.ID, plan)
		}
	}
	e.queue = remaining
	e.syncQueuedWaitingLocked(e.queue, "")
	return dispatched
}

func (e *Engine) recordExplainLocked(rec types.ExplainRecord) {
	if rec.RequestID == "" {
		return
	}
	if len(e.explainRing) >= e.explainCap {
		evicted := e.explainRing[0]
		e.explainRing = e.explainRing[1:]
		delete(e.explainIndex, evicted.RequestID)
	}
	e.explainRing = append(e.explainRing, rec)
	e.explainIndex[rec.RequestID] = rec
}

func blendEWMA(prev, sample, alpha float64) float64 {
	if prev <= 0 {
		return sample
	}
	return alpha*sample + (1-alpha)*prev
}

// blendRate seeds an empty concurrency bucket from the recipe's hardware prior before blending
// and clamps single-sample outliers so noisy cached turns or coarse telemetry windows never
// clobber a known hardware speed.
func blendRate(rates map[int]float64, bucket int, prior, sample, alpha float64) {
	if sample <= 0 {
		return
	}
	prev := rates[bucket]
	if prev <= 0 {
		prev = prior
	}
	if prior > 0 {
		if lo := prior * 0.2; sample < lo {
			sample = lo
		}
		if hi := prior * 3.0; sample > hi {
			sample = hi
		}
	}
	rates[bucket] = blendEWMA(prev, sample, alpha)
}

func removeFirstFloat(slice []float64, target float64) []float64 {
	for i, v := range slice {
		if v == target {
			return append(slice[:i], slice[i+1:]...)
		}
	}
	return slice
}

func removeInFlightTurn(slice []types.InFlightTurn, reqID string) []types.InFlightTurn {
	for i, t := range slice {
		if t.RequestID == reqID {
			return append(slice[:i], slice[i+1:]...)
		}
	}
	return slice
}
