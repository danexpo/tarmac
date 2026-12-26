package scheduler

import (
	"context"
	"fmt"
	"sort"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

// StatusSnapshot is a safe, JSON-serializable view of live cluster state for /v1/tarmac/status.
type StatusSnapshot struct {
	Timestamp      time.Time              `json:"timestamp"`
	QueueLen       int                    `json:"queue_len"`
	Active         int                    `json:"active_requests"`
	TotalDecodeTPS float64                `json:"total_decode_tps,omitempty"`
	Pins           map[string]PinOverride `json:"pins,omitempty"`
	Nodes          []NodeStatusSummary    `json:"nodes"`
}

// NodeStatusSummary summarizes one node's live state for operators and API clients.
type NodeStatusSummary struct {
	ID             string                  `json:"id"`
	Health         types.NodeHealth        `json:"health"`
	DataAddr       string                  `json:"data_addr,omitempty"`
	Host           types.HostState         `json:"host"`
	GPUs           []types.GPUState        `json:"gpus,omitempty"`
	Instances      []InstanceStatusSummary `json:"instances,omitempty"`
	Leases         []types.LeaseState      `json:"leases,omitempty"`
	PendingStarts  []string                `json:"pending_starts,omitempty"`
	StartFailures  []types.StartFailure    `json:"start_failures,omitempty"`
	Recipes        []string                `json:"available_recipes,omitempty"`
	TotalDecodeTPS float64                 `json:"total_decode_tps,omitempty"`
}

// InstanceStatusSummary summarizes one running engine instance.
// DecodeTPS is the per-slot decode speed at current concurrency (kept intact for routing
// and backwards-compatible consumers). AggregateDecodeTPS is the active aggregate decode
// throughput across in-flight slots (DecodeTPS * InFlight when InFlight > 0, else 0).
type InstanceStatusSummary struct {
	ID                 string               `json:"id"`
	Recipe             string               `json:"recipe"`
	Model              string               `json:"model,omitempty"`
	Service            string               `json:"service,omitempty"`
	Status             types.InstanceStatus `json:"status"`
	Upstream           string               `json:"upstream,omitempty"`
	AllocatedGPUs      []string             `json:"allocated_gpus,omitempty"`
	InFlight           int                  `json:"in_flight"`
	SlotsTotal         int                  `json:"slots_total"`
	DecodeTPS          float64              `json:"decode_tps"`
	AggregateDecodeTPS float64              `json:"aggregate_decode_tps,omitempty"`
	PrefillTPS         float64              `json:"prefill_tps"`
	CachedSessions     int                  `json:"cached_sessions"`
	Quarantined        bool                 `json:"quarantined,omitempty"`
	LastError          string               `json:"last_error,omitempty"`
}

// Wait blocks until a queued request is dispatched (ActionRoute or ActionReject) or ctx is cancelled.
// On cancellation, the request is cleanly removed from the global queue.
func (e *Engine) Wait(ctx context.Context, reqID string) (types.Plan, error) {
	e.mu.Lock()
	ch, ok := e.waiters[reqID]
	e.mu.Unlock()
	if !ok {
		return types.Plan{}, fmt.Errorf("request %q is not queued", reqID)
	}

	select {
	case plan := <-ch:
		e.mu.Lock()
		delete(e.waiters, reqID)
		e.mu.Unlock()
		return plan, nil
	case <-ctx.Done():
		// If drainQueueLocked already dequeued reqID and delivered a plan into ch
		// concurrently with ctx.Done(), release its reserved slot so InFlight never leaks.
		if !e.CancelQueued(reqID) {
			select {
			case plan := <-ch:
				if plan.Action == types.ActionRoute {
					e.Complete(reqID, CompletionObs{Failed: true})
				}
			default:
			}
		}
		return types.Plan{}, ctx.Err()
	}
}

// CancelQueued removes a waiting request from the global queue (e.g. on client disconnect).
func (e *Engine) CancelQueued(reqID string) bool {
	e.mu.Lock()
	defer e.mu.Unlock()

	delete(e.waiters, reqID)
	for i, item := range e.queue {
		if item.req.ID == reqID {
			e.queue = append(e.queue[:i], e.queue[i+1:]...)
			return true
		}
	}
	return false
}

// UpdateModels atomically swaps logical model definitions (used on config hot-reload).
func (e *Engine) UpdateModels(models map[string]types.ModelSpec) {
	e.mu.Lock()
	defer e.mu.Unlock()

	copied := make(map[string]types.ModelSpec, len(models))
	for k, v := range models {
		copied[k] = v
	}
	e.state.Models = copied
}

// SetPolicy updates scheduler tuning parameters live (used on config hot-reload).
func (e *Engine) SetPolicy(pol Policy) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.policy = pol
}

// UpsertNode registers or updates a node's static topology and available recipes without clobbering
// coordinator-owned in-flight counts, active leases, or session LRUs.
func (e *Engine) UpsertNode(node *types.NodeState) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.tickNowLocked()

	existing, ok := e.state.Nodes[node.ID]
	if !ok {
		if node.Health == "" {
			node.Health = types.NodeOffline
		}
		if node.Instances == nil {
			node.Instances = make(map[string]*types.InstanceState)
		}
		if node.Leases == nil {
			node.Leases = make(map[string]*types.LeaseState)
		}
		if node.PendingReservations == nil {
			node.PendingReservations = make(map[string]*types.Reservation)
		}
		if node.AvailableRecipes == nil {
			node.AvailableRecipes = make(map[string]types.RecipeSpec)
		}
		e.state.Nodes[node.ID] = node
		return
	}

	if node.Health != "" && existing.Health != types.NodeDraining {
		existing.Health = node.Health
	}
	if node.DataAddr != "" {
		existing.DataAddr = node.DataAddr
	}
	existing.LastHeartbeat = e.state.Now
	if node.Host.RAMTotalGB > 0 {
		existing.Host = node.Host
	}
	if len(node.GPUs) > 0 {
		existing.GPUs = append([]types.GPUState(nil), node.GPUs...)
	}
	if node.AvailableRecipes != nil {
		existing.AvailableRecipes = node.AvailableRecipes
	}
}

// SetNodeHealth updates a node's health (preserving NodeDraining unless explicitly changed via UndrainNode).
func (e *Engine) SetNodeHealth(nodeID string, health types.NodeHealth) []types.Plan {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.tickNowLocked()

	node, ok := e.state.Nodes[nodeID]
	if !ok {
		return nil
	}
	if node.Health == types.NodeDraining && health == types.NodeHealthy {
		return nil
	}
	prev := node.Health
	node.Health = health
	if health == types.NodeHealthy {
		node.LastHeartbeat = e.state.Now
	}
	if prev != types.NodeHealthy && health == types.NodeHealthy {
		return e.drainQueueLocked()
	}
	return nil
}

// DrainNode marks a node draining so no new requests are routed to it while in-flight turns finish.
func (e *Engine) DrainNode(nodeID string) error {
	e.mu.Lock()
	defer e.mu.Unlock()

	node, ok := e.state.Nodes[nodeID]
	if !ok {
		return fmt.Errorf("unknown node %q", nodeID)
	}
	node.Health = types.NodeDraining
	return nil
}

// UndrainNode returns a draining node to healthy and dispatches any queued work.
func (e *Engine) UndrainNode(nodeID string) ([]types.Plan, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.tickNowLocked()

	node, ok := e.state.Nodes[nodeID]
	if !ok {
		return nil, fmt.Errorf("unknown node %q", nodeID)
	}
	node.Health = types.NodeHealthy
	node.LastHeartbeat = e.state.Now
	return e.drainQueueLocked(), nil
}

// SetPin pins a logical model to a node and/or recipe.
func (e *Engine) SetPin(modelID string, pin PinOverride) error {
	e.mu.Lock()
	defer e.mu.Unlock()

	target, ok := e.state.ResolveTarget(modelID)
	if !ok {
		return fmt.Errorf("unknown model %q", modelID)
	}
	e.state.Pins[target.ModelID] = pin
	return nil
}

// ClearPin removes a logical model pin.
func (e *Engine) ClearPin(modelID string) error {
	e.mu.Lock()
	defer e.mu.Unlock()

	target, ok := e.state.ResolveTarget(modelID)
	if !ok {
		return fmt.Errorf("unknown model %q", modelID)
	}
	delete(e.state.Pins, target.ModelID)
	return nil
}

// ExternalSync holds live telemetry scraped from an external backend for SyncExternalInstance.
type ExternalSync struct {
	NodeID     string
	InstanceID string
	RecipeName string
	Healthy    bool
	NodeHealth types.NodeHealth
	SlotsTotal int
	SlotsBusy  int
	DecodeTPS  float64
	PrefillTPS float64
	LastReused int
	LastPrompt int
	GPUs       []types.GPUState
}

// SyncExternalInstance reconciles live poller telemetry for an external backend without clobbering
// coordinator-owned InFlight counters or SessionLRU entries.
func (e *Engine) SyncExternalInstance(sync ExternalSync) []types.Plan {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.tickNowLocked()

	node, ok := e.state.Nodes[sync.NodeID]
	if !ok {
		return nil
	}
	if sync.Healthy {
		node.LastHeartbeat = e.state.Now
	}
	if len(sync.GPUs) > 0 {
		node.GPUs = append([]types.GPUState(nil), sync.GPUs...)
	}

	recipe, hasRecipe := node.AvailableRecipes[sync.RecipeName]
	inst, exists := node.Instances[sync.InstanceID]

	if !sync.Healthy {
		if exists && inst.InFlight == 0 {
			inst.Status = types.InstanceFailed
		}
		// Only downgrade node health if NO other instance on this node is currently ready.
		if node.Health != types.NodeDraining && sync.NodeHealth != "" {
			anyReady := false
			for _, other := range node.Instances {
				if other.Status == types.InstanceReady {
					anyReady = true
					break
				}
			}
			if !anyReady {
				node.Health = sync.NodeHealth
			}
		}
		return nil
	}
	if node.Health != types.NodeDraining {
		node.Health = types.NodeHealthy
	}

	becameReady := false
	if !exists {
		slots := sync.SlotsTotal
		if slots <= 0 && hasRecipe {
			slots = recipe.Capabilities.EffectiveSlots()
		}
		if slots <= 0 {
			slots = 1
		}
		inst = &types.InstanceState{
			ID:                       sync.InstanceID,
			NodeID:                   sync.NodeID,
			Recipe:                   sync.RecipeName,
			Model:                    recipe.Model,
			Service:                  recipe.Service,
			Status:                   types.InstanceReady,
			AllocatedGPUs:            append([]string(nil), recipe.Requires.Devices...),
			AllocatedRAMGB:           recipe.Requires.RAMGB,
			LoadedAt:                 e.state.Now,
			LastUsed:                 e.state.Now,
			SlotsTotal:               slots,
			InteractiveReservedSlots: recipe.Capabilities.InteractiveReservedSlots,
		}
		node.Instances[sync.InstanceID] = inst
		becameReady = true
	} else {
		if inst.Status != types.InstanceReady && inst.Status != types.InstanceDraining {
			inst.Status = types.InstanceReady
			becameReady = true
		}
		if sync.SlotsTotal > 0 {
			inst.SlotsTotal = sync.SlotsTotal
		}
		inst.ConsecutiveFailures = 0
		if !inst.QuarantinedUntil.IsZero() && e.state.Now.After(inst.QuarantinedUntil) {
			inst.QuarantinedUntil = time.Time{}
		}
	}

	// Blend observed telemetry speeds into concurrency-bucketed EWMA (seeded from priors).
	// Telemetry DecodeTPS is aggregate across active slots; convert to per-slot before
	// blending into Rates.DecodeTPS[bucket] (which Decide() uses as per-request speed).
	alpha := e.policy.EWMAAlpha
	if alpha <= 0 || alpha > 1 {
		alpha = 0.3
	}
	teleAlpha := alpha * 0.5
	activeSlots := maxInt(1, maxInt(inst.InFlight, sync.SlotsBusy))
	bucket := types.ConcurrencyBucket(activeSlots)
	if inst.Rates.DecodeTPS == nil {
		inst.Rates.DecodeTPS = make(map[int]float64)
	}
	if inst.Rates.PrefillTPS == nil {
		inst.Rates.PrefillTPS = make(map[int]float64)
	}
	var priorPrefill, priorDecode float64
	if hasRecipe {
		priorPrefill, priorDecode, _ = effectiveRates(recipe, nil, activeSlots)
	}
	if sync.DecodeTPS > 1 {
		perSlotDecode := sync.DecodeTPS / float64(activeSlots)
		blendRate(inst.Rates.DecodeTPS, bucket, priorDecode, perSlotDecode, teleAlpha)
	}
	// Do not blend untagged heartbeat PrefillTPS into Rates.PrefillTPS: engine rolling means
	// include tiny cached follow-up reads dominated by fixed overhead. Steady-state cold prefill
	// speed is learned exclusively from >=8192-token reads in updateMetricsLocked (with recipe
	// priors as the initial seed).
	_ = priorPrefill

	if becameReady {
		// Clear any pending reservation for this recipe.
		for resID, res := range node.PendingReservations {
			if res.Recipe == sync.RecipeName {
				delete(node.PendingReservations, resID)
			}
		}
		return e.drainQueueLocked()
	}
	return nil
}

// RecordFailure increments an instance's failure counter and quarantines it if threshold is reached
// (or immediately when immediate=true, e.g., connection refused before first byte).
func (e *Engine) RecordFailure(nodeID, instID string, quarantineFor time.Duration, immediate bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.tickNowLocked()

	node := e.state.Nodes[nodeID]
	if node == nil {
		return
	}
	inst := node.Instances[instID]
	if inst == nil {
		return
	}
	inst.ConsecutiveFailures++
	if immediate || inst.ConsecutiveFailures >= 3 {
		if quarantineFor <= 0 {
			quarantineFor = 30 * time.Second
		}
		inst.QuarantinedUntil = e.state.Now.Add(quarantineFor)
	}
}

// UpstreamTarget returns the configured upstream URL and optional bearer key file for (nodeID, recipeName).
// If an agent-managed running instance advertises an UpstreamURL (e.g. agent local proxy), it takes precedence.
func (e *Engine) UpstreamTarget(nodeID, recipeName string) (upstreamURL, keyFile string, ok bool) {
	e.mu.Lock()
	defer e.mu.Unlock()

	node := e.state.Nodes[nodeID]
	if node == nil {
		return "", "", false
	}
	for _, inst := range node.Instances {
		if inst.Recipe == recipeName && inst.Status == types.InstanceReady && inst.UpstreamURL != "" {
			return inst.UpstreamURL, "", true
		}
	}
	recipe, exists := node.AvailableRecipes[recipeName]
	if !exists || recipe.Protocol.Upstream == "" {
		return "", "", false
	}
	return recipe.Protocol.Upstream, recipe.Protocol.UpstreamKeyFile, true
}

// UpstreamURL returns the configured upstream URL for (nodeID, recipeName).
func (e *Engine) UpstreamURL(nodeID, recipeName string) (string, bool) {
	u, _, ok := e.UpstreamTarget(nodeID, recipeName)
	return u, ok
}

// ExportSticky returns a deep copy of sticky bindings and per-session output EWMAs for persistence.
func (e *Engine) ExportSticky() (map[string]StickyBinding, map[string]float64) {
	e.mu.Lock()
	defer e.mu.Unlock()

	sticky := make(map[string]StickyBinding, len(e.state.Sticky))
	for k, v := range e.state.Sticky {
		sticky[k] = v
	}
	ewma := make(map[string]float64, len(e.state.SessionOutEWMA))
	for k, v := range e.state.SessionOutEWMA {
		ewma[k] = v
	}
	return sticky, ewma
}

// ImportSticky restores persisted sticky bindings and per-session output EWMAs on coordinator boot.
func (e *Engine) ImportSticky(sticky map[string]StickyBinding, ewma map[string]float64) {
	e.mu.Lock()
	defer e.mu.Unlock()

	for k, v := range sticky {
		e.state.Sticky[k] = v
	}
	for k, v := range ewma {
		if v > 0 {
			e.state.SessionOutEWMA[k] = v
		}
	}
}

// StatusSnapshot builds a complete read-only status snapshot of the fleet.
func (e *Engine) StatusSnapshot() StatusSnapshot {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.tickNowLocked()
	return e.statusSnapshotLocked()
}

func (e *Engine) statusSnapshotLocked() StatusSnapshot {

	pins := make(map[string]PinOverride, len(e.state.Pins))
	for k, v := range e.state.Pins {
		pins[k] = v
	}

	nodeIDs := make([]string, 0, len(e.state.Nodes))
	for id := range e.state.Nodes {
		nodeIDs = append(nodeIDs, id)
	}
	sort.Strings(nodeIDs)

	nodes := make([]NodeStatusSummary, 0, len(nodeIDs))
	fleetTotalDec := 0.0
	for _, id := range nodeIDs {
		n := e.state.Nodes[id]
		recNames := make([]string, 0, len(n.AvailableRecipes))
		for rn := range n.AvailableRecipes {
			recNames = append(recNames, rn)
		}
		sort.Strings(recNames)

		instIDs := make([]string, 0, len(n.Instances))
		for iid := range n.Instances {
			instIDs = append(instIDs, iid)
		}
		sort.Strings(instIDs)

		insts := make([]InstanceStatusSummary, 0, len(instIDs))
		nodeTotalDec := 0.0
		for _, iid := range instIDs {
			inst := n.Instances[iid]
			rec := n.AvailableRecipes[inst.Recipe]
			prefill, decode, _ := effectiveRates(rec, inst, maxInt(1, inst.InFlight))
			perSlotDec := round2(decode)
			aggDec := 0.0
			if inst.InFlight > 0 {
				aggDec = round2(perSlotDec * float64(inst.InFlight))
				nodeTotalDec += aggDec
			}
			quarantined := !inst.QuarantinedUntil.IsZero() && e.state.Now.Before(inst.QuarantinedUntil)
			insts = append(insts, InstanceStatusSummary{
				ID:                 inst.ID,
				Recipe:             inst.Recipe,
				Model:              inst.Model,
				Service:            inst.Service,
				Status:             inst.Status,
				Upstream:           firstNonEmpty(inst.UpstreamURL, rec.Protocol.Upstream),
				AllocatedGPUs:      append([]string(nil), inst.AllocatedGPUs...),
				InFlight:           inst.InFlight,
				SlotsTotal:         inst.SlotsTotal,
				DecodeTPS:          perSlotDec,
				AggregateDecodeTPS: aggDec,
				PrefillTPS:         round2(prefill),
				CachedSessions:     len(inst.SessionLRU),
				Quarantined:        quarantined,
				LastError:          inst.LastError,
			})
		}

		leases := make([]types.LeaseState, 0, len(n.Leases))
		for _, l := range n.Leases {
			if l.Active {
				leases = append(leases, *l)
			}
		}
		sort.Slice(leases, func(i, j int) bool { return leases[i].ID < leases[j].ID })

		var pendingStarts []string
		for _, r := range n.PendingReservations {
			pendingStarts = append(pendingStarts, r.Recipe)
		}
		sort.Strings(pendingStarts)

		var startFailures []types.StartFailure
		for _, sf := range n.StartFailures {
			if e.state.Now.Sub(sf.FailedAt) <= 5*time.Minute {
				startFailures = append(startFailures, sf)
			}
		}
		sort.Slice(startFailures, func(i, j int) bool { return startFailures[i].Recipe < startFailures[j].Recipe })

		nodeTotalDec = round2(nodeTotalDec)
		fleetTotalDec += nodeTotalDec

		nodes = append(nodes, NodeStatusSummary{
			ID:             n.ID,
			Health:         n.Health,
			DataAddr:       n.DataAddr,
			Host:           n.Host,
			GPUs:           append([]types.GPUState(nil), n.GPUs...),
			Instances:      insts,
			Leases:         leases,
			PendingStarts:  pendingStarts,
			StartFailures:  startFailures,
			Recipes:        recNames,
			TotalDecodeTPS: nodeTotalDec,
		})
	}

	return StatusSnapshot{
		Timestamp:      e.state.Now,
		QueueLen:       len(e.queue),
		Active:         len(e.active),
		TotalDecodeTPS: round2(fleetTotalDec),
		Pins:           pins,
		Nodes:          nodes,
	}
}
