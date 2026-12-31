package scheduler

import (
	"context"
	"fmt"
	"reflect"
	"sort"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

const (
	managedPortMin = 18100
	managedPortMax = 18299
)

type nodeDesired struct {
	revision  int64
	adopted   bool // true once initial agent heartbeat has been reconciled
	instances map[string]types.DesiredInstance
	leases    map[string]types.DesiredLease
}

// LeaseRequest specifies a whole-card GPU / RAM lease request for CLI or programmatic clients (e.g. clipd, eval).
type LeaseRequest struct {
	LeaseID         string   `json:"lease_id,omitempty"`
	NodeID          string   `json:"node"`
	Owner           string   `json:"owner"`
	Purpose         string   `json:"purpose"`
	AllGPUs         bool     `json:"all_gpus,omitempty"`
	GPUCount        int      `json:"gpu_count,omitempty"`
	GPUs            []string `json:"gpus,omitempty"` // explicit PCI addresses
	RAMGB           float64  `json:"ram_gb,omitempty"`
	TTLSeconds      int      `json:"ttl_seconds,omitempty"`
	RestorePrevious bool     `json:"restore_previous,omitempty"`
}

// LeaseGrant describes a granted (or draining-to-grant) hardware lease.
type LeaseGrant struct {
	LeaseID           string   `json:"lease_id"`
	NodeID            string   `json:"node"`
	AllocatedGPUs     []string `json:"allocated_gpus"`
	GPUIndices        []int    `json:"gpu_indices"`
	Backend           string   `json:"backend,omitempty"`
	RAMGB             float64  `json:"ram_gb,omitempty"`
	EvictedIdle       []string `json:"evicted_idle,omitempty"`
	DrainingInstances []string `json:"draining_instances,omitempty"`
	Ready             bool     `json:"ready"`
}

func (e *Engine) ensureNodeDesiredLocked(nodeID string) *nodeDesired {
	nd, ok := e.desired[nodeID]
	if !ok {
		nd = &nodeDesired{
			revision:  1,
			instances: make(map[string]types.DesiredInstance),
			leases:    make(map[string]types.DesiredLease),
		}
		e.desired[nodeID] = nd
	}
	return nd
}

func (e *Engine) bumpDesiredLocked(nodeID string) {
	nd := e.ensureNodeDesiredLocked(nodeID)
	nd.revision++
	if ch, ok := e.desiredWatch[nodeID]; ok {
		close(ch)
		delete(e.desiredWatch, nodeID)
	}
}

func (e *Engine) allocatePortLocked(nodeID string, nd *nodeDesired) int {
	used := make(map[int]bool)
	for _, di := range nd.instances {
		if di.Port > 0 {
			used[di.Port] = true
		}
	}
	if node := e.state.Nodes[nodeID]; node != nil {
		for _, inst := range node.Instances {
			if inst.Port > 0 {
				used[inst.Port] = true
			}
		}
	}
	for p := managedPortMin; p <= managedPortMax; p++ {
		if !used[p] {
			return p
		}
	}
	return managedPortMin
}

func (e *Engine) addDesiredInstanceLocked(nodeID, recipe string, gpus []string, ramGB float64, speculative bool) types.DesiredInstance {
	nd := e.ensureNodeDesiredLocked(nodeID)
	for _, existing := range nd.instances {
		if existing.Recipe == recipe {
			return existing
		}
	}
	instID := "inst_" + recipe
	port := e.allocatePortLocked(nodeID, nd)
	di := types.DesiredInstance{
		InstanceID:  instID,
		Recipe:      recipe,
		Port:        port,
		GPUs:        append([]string(nil), gpus...),
		RAMGB:       ramGB,
		Speculative: speculative,
	}
	nd.instances[instID] = di
	e.bumpDesiredLocked(nodeID)
	return di
}

func (e *Engine) removeDesiredInstanceLocked(nodeID, instID string) {
	nd, ok := e.desired[nodeID]
	if !ok {
		return
	}
	if _, exists := nd.instances[instID]; exists {
		delete(nd.instances, instID)
		e.bumpDesiredLocked(nodeID)
	}
}

// UnloadInstance removes a single idle managed instance from a node's desired
// state without affecting other instances sharing the node or its GPUs.
func (e *Engine) UnloadInstance(nodeID, instID string) error {
	e.mu.Lock()
	defer e.mu.Unlock()

	n, ok := e.state.Nodes[nodeID]
	if !ok {
		return fmt.Errorf("unknown node %q", nodeID)
	}
	inst, ok := n.Instances[instID]
	if !ok || inst.Status == types.InstanceFailed {
		return fmt.Errorf("instance %q is not loaded on node %q", instID, nodeID)
	}
	if inst.Status == types.InstanceStarting {
		return fmt.Errorf("instance %q is still starting; wait until ready before unloading", instID)
	}
	if inst.InFlight > 0 {
		return fmt.Errorf("busy (%d in flight)", inst.InFlight)
	}
	if rec, hasRec := n.AvailableRecipes[inst.Recipe]; hasRec && rec.Lifecycle.Driver == "external" {
		return fmt.Errorf("external backend; stop it on the node")
	}
	if len(inst.AllocatedGPUs) == 0 {
		nd := e.desired[nodeID]
		if nd == nil {
			return fmt.Errorf("no GPU binding (external backend; stop it on the node)")
		}
		if _, managed := nd.instances[instID]; !managed {
			return fmt.Errorf("no GPU binding (external backend; stop it on the node)")
		}
	}

	delete(n.Instances, instID)
	for resID, res := range n.PendingReservations {
		if res.Recipe == inst.Recipe {
			delete(n.PendingReservations, resID)
		}
	}
	if nd := e.ensureNodeDesiredLocked(nodeID); nd != nil {
		delete(nd.instances, instID)
		e.bumpDesiredLocked(nodeID)
	}
	e.keepWarmHold[warmupKey(nodeID, inst.Recipe)] = true
	return nil
}

func (e *Engine) clearKeepWarmHoldForModelLocked(model, nodeID, recipe string) {
	if nodeID != "" && recipe != "" {
		delete(e.keepWarmHold, warmupKey(nodeID, recipe))
	}
	if model == "" {
		return
	}
	for nID, n := range e.state.Nodes {
		for recName, rec := range n.AvailableRecipes {
			if rec.Model == model {
				delete(e.keepWarmHold, warmupKey(nID, recName))
			}
		}
	}
}

func (e *Engine) resetKeepWarmBackoffLocked(nodeID, recipe string) {
	key := warmupKey(nodeID, recipe)
	delete(e.keepWarmFails, key)
	delete(e.keepWarmRetryAt, key)
}

func (e *Engine) recordKeepWarmFailureLocked(nodeID, recipe string, now time.Time) {
	key := warmupKey(nodeID, recipe)
	fails := e.keepWarmFails[key] + 1
	e.keepWarmFails[key] = fails
	backoff := 30 * time.Second
	for i := 1; i < fails && backoff < 15*time.Minute; i++ {
		backoff *= 2
	}
	if backoff > 15*time.Minute {
		backoff = 15 * time.Minute
	}
	e.keepWarmRetryAt[key] = now.Add(backoff)
}

func (e *Engine) desiredSnapshotLocked(nodeID string) types.DesiredState {
	nd := e.ensureNodeDesiredLocked(nodeID)
	insts := make([]types.DesiredInstance, 0, len(nd.instances))
	for _, di := range nd.instances {
		insts = append(insts, di)
	}
	sort.Slice(insts, func(i, j int) bool { return insts[i].InstanceID < insts[j].InstanceID })

	leases := make([]types.DesiredLease, 0, len(nd.leases))
	for _, dl := range nd.leases {
		leases = append(leases, dl)
	}
	sort.Slice(leases, func(i, j int) bool { return leases[i].LeaseID < leases[j].LeaseID })

	return types.DesiredState{
		NodeID:    nodeID,
		Epoch:     e.epoch,
		Revision:  nd.revision,
		Instances: insts,
		Leases:    leases,
	}
}

// DesiredState returns the current revisioned desired state for nodeID.
func (e *Engine) DesiredState(nodeID string) types.DesiredState {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.desiredSnapshotLocked(nodeID)
}

// WatchDesired blocks until nodeID's desired revision exceeds sinceRev or ctx is cancelled.
func (e *Engine) WatchDesired(ctx context.Context, nodeID string, sinceRev int64) (types.DesiredState, error) {
	e.mu.Lock()
	nd := e.ensureNodeDesiredLocked(nodeID)
	if nd.revision > sinceRev {
		snap := e.desiredSnapshotLocked(nodeID)
		e.mu.Unlock()
		return snap, nil
	}
	ch, ok := e.desiredWatch[nodeID]
	if !ok {
		ch = make(chan struct{})
		e.desiredWatch[nodeID] = ch
	}
	e.mu.Unlock()

	select {
	case <-ch:
		e.mu.Lock()
		defer e.mu.Unlock()
		return e.desiredSnapshotLocked(nodeID), nil
	case <-ctx.Done():
		return types.DesiredState{}, ctx.Err()
	}
}

// ApplyAgentHeartbeat ingests a node agent's live observation, adopts already-running
// engines/leases on coordinator boot (restart safety), wakes queued work when instances
// become ready, and returns the node's current revisioned DesiredState.
func (e *Engine) ApplyAgentHeartbeat(hb types.AgentHeartbeat) types.DesiredState {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.tickNowLocked()

	now := e.state.Now
	e.agentManaged[hb.NodeID] = true
	nd := e.ensureNodeDesiredLocked(hb.NodeID)

	node, exists := e.state.Nodes[hb.NodeID]
	if !exists {
		node = &types.NodeState{
			ID:                  hb.NodeID,
			Health:              types.NodeHealthy,
			DataAddr:            hb.DataAddr,
			LastHeartbeat:       now,
			Host:                hb.Host,
			GPUs:                append([]types.GPUState(nil), hb.GPUs...),
			AvailableRecipes:    hb.AvailableRecipes,
			Instances:           make(map[string]*types.InstanceState),
			Leases:              make(map[string]*types.LeaseState),
			PendingReservations: make(map[string]*types.Reservation),
		}
		e.state.Nodes[hb.NodeID] = node
	} else {
		if node.Health != types.NodeDraining {
			node.Health = types.NodeHealthy
		}
		if hb.DataAddr != "" {
			node.DataAddr = hb.DataAddr
		}
		node.LastHeartbeat = now
		node.Host = hb.Host
		node.GPUs = append([]types.GPUState(nil), hb.GPUs...)
		if hb.AvailableRecipes != nil {
			// Clear any recorded start failure if the recipe definition changed or was removed.
			for rName := range node.StartFailures {
				nextRec, stillExists := hb.AvailableRecipes[rName]
				prevRec, hadPrev := node.AvailableRecipes[rName]
				if !stillExists || !hadPrev || !reflect.DeepEqual(prevRec, nextRec) {
					delete(node.StartFailures, rName)
				}
			}
			node.AvailableRecipes = hb.AvailableRecipes
		}
	}

	// On first heartbeat after coordinator start, adopt any already-running instances & leases
	// so a coordinator restart never tears down live engines or active leases.
	adopting := !nd.adopted
	if adopting {
		nd.adopted = true
	}

	seenInst := make(map[string]bool, len(hb.ObservedInstances))
	anyBecameReady := false
	anyFailed := false
	failCooldownS := e.policy.StartFailureCooldownS
	if failCooldownS <= 0 {
		failCooldownS = 15.0
	}
	failCooldown := time.Duration(failCooldownS * float64(time.Second))

	for _, obs := range hb.ObservedInstances {
		seenInst[obs.InstanceID] = true
		if adopting && (obs.Status == types.InstanceReady || obs.Status == types.InstanceStarting) {
			if _, ok := nd.instances[obs.InstanceID]; !ok {
				nd.instances[obs.InstanceID] = types.DesiredInstance{
					InstanceID: obs.InstanceID,
					Recipe:     obs.Recipe,
					Port:       obs.Port,
					GPUs:       append([]string(nil), obs.GPUs...),
					RAMGB:      obs.RAMGB,
				}
			}
		}

		recipe := node.AvailableRecipes[obs.Recipe]
		di, hasD := nd.instances[obs.InstanceID]
		// If the coordinator removed this managed instance from desired state (e.g. via UnloadInstance
		// or RequestLease), never let a stale in-flight heartbeat revive it as InstanceReady.
		obsStatus := obs.Status
		if !adopting && !hasD && recipe.Lifecycle.Driver != "external" && obsStatus != types.InstanceFailed {
			obsStatus = types.InstanceDraining
		}
		inst, ok := node.Instances[obs.InstanceID]
		if !ok {
			slots := obs.SlotsTotal
			if slots <= 0 {
				slots = recipe.Capabilities.EffectiveSlots()
			}
			inst = &types.InstanceState{
				ID:                       obs.InstanceID,
				NodeID:                   hb.NodeID,
				Recipe:                   obs.Recipe,
				Model:                    firstNonEmpty(obs.Model, recipe.Model),
				Service:                  firstNonEmpty(obs.Service, recipe.Service),
				Status:                   obsStatus,
				Port:                     obs.Port,
				UpstreamURL:              obs.UpstreamURL,
				AllocatedGPUs:            append([]string(nil), obs.GPUs...),
				AllocatedRAMGB:           obs.RAMGB,
				Uptime:                   time.Duration(obs.UptimeMS) * time.Millisecond,
				IdleFor:                  time.Duration(obs.IdleMS) * time.Millisecond,
				LoadedAt:                 now.Add(-time.Duration(obs.UptimeMS) * time.Millisecond),
				LastUsed:                 now.Add(-time.Duration(obs.IdleMS) * time.Millisecond),
				SlotsTotal:               slots,
				InteractiveReservedSlots: recipe.Capabilities.InteractiveReservedSlots,
				LastError:                obs.LastError,
			}
			if hasD {
				inst.SpeculativeUnused = di.Speculative
			}
			node.Instances[obs.InstanceID] = inst
			if obsStatus == types.InstanceReady {
				inst.LastError = ""
				delete(node.StartFailures, obs.Recipe)
				e.resetKeepWarmBackoffLocked(hb.NodeID, obs.Recipe)
				anyBecameReady = true
			}
		} else {
			prevStatus := inst.Status
			// Preserve coordinator-set InstanceDraining while in-flight turns finish or stop propagates.
			if inst.Status != types.InstanceDraining || obsStatus == types.InstanceFailed {
				inst.Status = obsStatus
			}
			if obsStatus == types.InstanceReady {
				inst.LastError = ""
				delete(node.StartFailures, obs.Recipe)
				e.resetKeepWarmBackoffLocked(hb.NodeID, obs.Recipe)
			} else if obs.LastError != "" {
				inst.LastError = obs.LastError
			}
			if obs.Port > 0 {
				inst.Port = obs.Port
			}
			if obs.UpstreamURL != "" {
				inst.UpstreamURL = obs.UpstreamURL
			}
			if len(obs.GPUs) > 0 {
				inst.AllocatedGPUs = append([]string(nil), obs.GPUs...)
			}
			if obs.SlotsTotal > 0 {
				inst.SlotsTotal = obs.SlotsTotal
			}
			inst.Uptime = time.Duration(obs.UptimeMS) * time.Millisecond
			if inst.InFlight == 0 && obs.IdleMS > 0 {
				inst.IdleFor = time.Duration(obs.IdleMS) * time.Millisecond
			}
			if prevStatus != types.InstanceReady && inst.Status == types.InstanceReady {
				anyBecameReady = true
			}
		}

		// Clear pending start reservation once observed ready or failed.
		if obs.Status == types.InstanceReady || obs.Status == types.InstanceFailed {
			for resID, res := range node.PendingReservations {
				if res.Recipe == obs.Recipe {
					delete(node.PendingReservations, resID)
				}
			}
		}

		// When a coordinator-desired start fails on the agent, remove it from desired state
		// so unrelated desired-state mutations never re-trigger broken starts, record a brief
		// cooldown with the root error, and wake queued waiters so they fail over or fail fast.
		if obs.Status == types.InstanceFailed && hasD {
			delete(nd.instances, obs.InstanceID)
			e.bumpDesiredLocked(hb.NodeID)
			if node.StartFailures == nil {
				node.StartFailures = make(map[string]types.StartFailure)
			}
			node.StartFailures[obs.Recipe] = types.StartFailure{
				Recipe:   obs.Recipe,
				Error:    obs.LastError,
				FailedAt: now,
				Until:    now.Add(failCooldown),
			}
			e.recordKeepWarmFailureLocked(hb.NodeID, obs.Recipe, now)
			anyFailed = true
		}

		// Blend live telemetry rates without clobbering coordinator-owned InFlight counts.
		// Telemetry DecodeTPS is aggregate across active slots; convert to per-slot before
		// blending into Rates.DecodeTPS[bucket] (which Decide() uses as per-request speed).
		alpha := e.policy.EWMAAlpha
		if alpha <= 0 || alpha > 1 {
			alpha = 0.3
		}
		teleAlpha := alpha * 0.5
		activeSlots := maxInt(1, maxInt(inst.InFlight, obs.SlotsBusy))
		bucket := types.ConcurrencyBucket(activeSlots)
		if inst.Rates.DecodeTPS == nil {
			inst.Rates.DecodeTPS = make(map[int]float64)
		}
		if inst.Rates.PrefillTPS == nil {
			inst.Rates.PrefillTPS = make(map[int]float64)
		}
		var priorPrefill, priorDecode float64
		if rec, ok := node.AvailableRecipes[inst.Recipe]; ok {
			priorPrefill, priorDecode, _ = effectiveRates(rec, nil, activeSlots)
		}
		if obs.DecodeTPS > 1 {
			perSlotDecode := obs.DecodeTPS / float64(activeSlots)
			blendRate(inst.Rates.DecodeTPS, bucket, priorDecode, perSlotDecode, teleAlpha)
		}
		if obs.PrefillTPS > 10 {
			blendRate(inst.Rates.PrefillTPS, bucket, priorPrefill, obs.PrefillTPS, teleAlpha)
		}
	}

	// Remove instances that are no longer observed by the agent AND have 0 in-flight turns.
	anyRemoved := false
	for id, inst := range node.Instances {
		if !seenInst[id] && inst.InFlight == 0 {
			delete(node.Instances, id)
			anyRemoved = true
		}
	}

	// Reconcile locally-owned agent leases (survive coordinator restarts!).
	seenLeases := make(map[string]bool, len(hb.ObservedLeases))
	for _, ol := range hb.ObservedLeases {
		seenLeases[ol.LeaseID] = true
		if adopting && ol.Active {
			if _, ok := nd.leases[ol.LeaseID]; !ok {
				nd.leases[ol.LeaseID] = types.DesiredLease{
					LeaseID: ol.LeaseID,
					Owner:   ol.Owner,
					Purpose: ol.Purpose,
					GPUs:    append([]string(nil), ol.GPUs...),
					RAMGB:   ol.RAMGB,
				}
			}
		}
		lease := &types.LeaseState{
			ID:             ol.LeaseID,
			NodeID:         hb.NodeID,
			Owner:          ol.Owner,
			Purpose:        ol.Purpose,
			AllocatedGPUs:  append([]string(nil), ol.GPUs...),
			AllocatedRAMGB: ol.RAMGB,
			Active:         ol.Active,
			EstRemaining:   time.Duration(ol.EstRemainingMS) * time.Millisecond,
		}
		// Expiry and restore are the coordinator's: agents do not report them, so carry them over.
		if prev, ok := node.Leases[ol.LeaseID]; ok {
			lease.ExpiresAt = prev.ExpiresAt
			lease.RestorePrevious = prev.RestorePrevious
			if !prev.ExpiresAt.IsZero() {
				lease.EstRemaining = max(0, prev.ExpiresAt.Sub(now))
			}
		}
		node.Leases[ol.LeaseID] = lease
	}
	// If the agent reports a previously desired lease as released (not observed after revision applied),
	// keep coordinator-created leases until explicitly released or expired unless hb.LastRevision >= nd.revision.
	for lid := range node.Leases {
		if !seenLeases[lid] {
			if _, stillDesired := nd.leases[lid]; !stillDesired {
				delete(node.Leases, lid)
			}
		}
	}

	if anyBecameReady || anyFailed || anyRemoved {
		e.drainQueueLocked()
	}

	return e.desiredSnapshotLocked(hb.NodeID)
}

// RequestLease allocates whole GPUs + RAM on req.NodeID for an external workload (CLI or programmatic API),
// immediately evicts idle overlapping instances from desired state, marks busy overlapping instances draining
// (Invariant 1), and records previous residents if RestorePrevious is requested.
func (e *Engine) RequestLease(req LeaseRequest) (LeaseGrant, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.tickNowLocked()

	node, ok := e.state.Nodes[req.NodeID]
	if !ok {
		return LeaseGrant{}, fmt.Errorf("unknown node %q", req.NodeID)
	}
	if node.Leases == nil {
		node.Leases = make(map[string]*types.LeaseState)
	}

	// Build set of GPUs already held by active leases.
	leasedGPUs := make(map[string]string)
	for _, l := range node.Leases {
		if !l.Active {
			continue
		}
		for _, pci := range l.AllocatedGPUs {
			leasedGPUs[pci] = l.ID
		}
	}

	gpuByPCI := make(map[string]types.GPUState, len(node.GPUs))
	for _, g := range node.GPUs {
		gpuByPCI[g.PCIAddr] = g
	}

	var chosen []types.GPUState
	switch {
	case req.AllGPUs:
		for _, g := range node.GPUs {
			if lid, busy := leasedGPUs[g.PCIAddr]; busy {
				return LeaseGrant{}, fmt.Errorf("gpu %s already leased by %s", g.PCIAddr, lid)
			}
			chosen = append(chosen, g)
		}
	case len(req.GPUs) > 0:
		for _, pci := range req.GPUs {
			g, exists := gpuByPCI[pci]
			if !exists {
				return LeaseGrant{}, fmt.Errorf("gpu %s not found on node %s", pci, req.NodeID)
			}
			if lid, busy := leasedGPUs[pci]; busy {
				return LeaseGrant{}, fmt.Errorf("gpu %s already leased by %s", pci, lid)
			}
			chosen = append(chosen, g)
		}
	case req.GPUCount > 0:
		// Prefer free cards first, then cards with idle instances, then cards with fewest in-flight turns.
		type cardScore struct {
			gpu      types.GPUState
			inFlight int
			occupied bool
		}
		var cands []cardScore
		for _, g := range node.GPUs {
			if _, busy := leasedGPUs[g.PCIAddr]; busy {
				continue
			}
			cs := cardScore{gpu: g}
			for _, inst := range node.Instances {
				if inst.Status == types.InstanceFailed {
					continue
				}
				for _, p := range inst.AllocatedGPUs {
					if p == g.PCIAddr {
						cs.occupied = true
						cs.inFlight += inst.InFlight
					}
				}
			}
			cands = append(cands, cs)
		}
		if len(cands) < req.GPUCount {
			return LeaseGrant{}, fmt.Errorf("node %s has only %d unleased GPU(s), requested %d", req.NodeID, len(cands), req.GPUCount)
		}
		sort.Slice(cands, func(i, j int) bool {
			if cands[i].occupied != cands[j].occupied {
				return !cands[i].occupied
			}
			if cands[i].inFlight != cands[j].inFlight {
				return cands[i].inFlight < cands[j].inFlight
			}
			return cands[i].gpu.PCIAddr < cands[j].gpu.PCIAddr
		})
		for i := 0; i < req.GPUCount; i++ {
			chosen = append(chosen, cands[i].gpu)
		}
	default:
		if req.RAMGB <= 0 {
			return LeaseGrant{}, fmt.Errorf("lease must specify all_gpus, gpu_count, gpus, or ram_gb")
		}
	}

	leaseID := req.LeaseID
	if leaseID == "" {
		e.nextResSeq++
		leaseID = fmt.Sprintf("lease_%d_%d", e.state.Now.Unix(), e.nextResSeq)
	}

	allocatedPCI := make([]string, 0, len(chosen))
	gpuIndices := make([]int, 0, len(chosen))
	wantGPU := make(map[string]bool, len(chosen))
	backend := ""
	for _, g := range chosen {
		allocatedPCI = append(allocatedPCI, g.PCIAddr)
		gpuIndices = append(gpuIndices, g.BackendIndex)
		wantGPU[g.PCIAddr] = true
		if backend == "" {
			backend = g.Backend
		}
	}

	nd := e.ensureNodeDesiredLocked(req.NodeID)
	var evictedIdle, drainingBusy []string
	var savedForRestore []types.DesiredInstance

	for id, inst := range node.Instances {
		if inst.Status == types.InstanceFailed {
			continue
		}
		overlaps := false
		for _, p := range inst.AllocatedGPUs {
			if wantGPU[p] {
				overlaps = true
				break
			}
		}
		if !overlaps {
			continue
		}
		if req.RestorePrevious {
			if di, ok := nd.instances[id]; ok {
				savedForRestore = append(savedForRestore, di)
			} else {
				savedForRestore = append(savedForRestore, types.DesiredInstance{
					InstanceID: id,
					Recipe:     inst.Recipe,
					Port:       inst.Port,
					GPUs:       append([]string(nil), inst.AllocatedGPUs...),
					RAMGB:      inst.AllocatedRAMGB,
				})
			}
		}
		if inst.InFlight == 0 {
			delete(node.Instances, id)
			delete(nd.instances, id)
			evictedIdle = append(evictedIdle, id)
		} else {
			inst.Status = types.InstanceDraining
			drainingBusy = append(drainingBusy, id)
		}
	}

	// Clear any pending start reservations whose GPUs overlap the new lease so they cannot wedge the node.
	for resID, res := range node.PendingReservations {
		for _, p := range res.GPUs {
			if wantGPU[p] {
				delete(node.PendingReservations, resID)
				break
			}
		}
	}

	if req.RestorePrevious && len(savedForRestore) > 0 {
		e.leaseRestore[leaseID] = savedForRestore
	}

	estRem := time.Duration(req.TTLSeconds) * time.Second
	var expiresAt time.Time
	if req.TTLSeconds > 0 {
		expiresAt = e.state.Now.Add(estRem)
	}
	node.Leases[leaseID] = &types.LeaseState{
		ID:              leaseID,
		NodeID:          req.NodeID,
		Owner:           firstNonEmpty(req.Owner, "admin"),
		Purpose:         firstNonEmpty(req.Purpose, "lease"),
		AllocatedGPUs:   allocatedPCI,
		AllocatedRAMGB:  req.RAMGB,
		Active:          true,
		EstRemaining:    estRem,
		ExpiresAt:       expiresAt,
		RestorePrevious: req.RestorePrevious,
	}
	nd.leases[leaseID] = types.DesiredLease{
		LeaseID:         leaseID,
		Owner:           firstNonEmpty(req.Owner, "admin"),
		Purpose:         firstNonEmpty(req.Purpose, "lease"),
		GPUs:            allocatedPCI,
		RAMGB:           req.RAMGB,
		TTLSeconds:      req.TTLSeconds,
		RestorePrevious: req.RestorePrevious,
	}
	e.bumpDesiredLocked(req.NodeID)

	sort.Strings(evictedIdle)
	sort.Strings(drainingBusy)
	return LeaseGrant{
		LeaseID:           leaseID,
		NodeID:            req.NodeID,
		AllocatedGPUs:     allocatedPCI,
		GPUIndices:        gpuIndices,
		Backend:           backend,
		RAMGB:             req.RAMGB,
		EvictedIdle:       evictedIdle,
		DrainingInstances: drainingBusy,
		Ready:             len(drainingBusy) == 0,
	}, nil
}

// ReleaseLeaseByID releases a lease across whichever node holds it, restores previously resident
// instances if RestorePrevious was requested, bumps desired revision, and drains queued work.
func (e *Engine) ReleaseLeaseByID(leaseID string) (restored []string, err error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.tickNowLocked()
	return e.releaseLeaseLocked(leaseID)
}

func (e *Engine) releaseLeaseLocked(leaseID string) (restored []string, err error) {
	var targetNodeID string
	for nid, n := range e.state.Nodes {
		if _, ok := n.Leases[leaseID]; ok {
			targetNodeID = nid
			delete(n.Leases, leaseID)
			break
		}
	}
	if targetNodeID == "" {
		for nid, nd := range e.desired {
			if _, ok := nd.leases[leaseID]; ok {
				targetNodeID = nid
				break
			}
		}
	}
	if targetNodeID == "" {
		return nil, fmt.Errorf("unknown lease %q", leaseID)
	}

	nd := e.ensureNodeDesiredLocked(targetNodeID)
	delete(nd.leases, leaseID)

	if prevList, ok := e.leaseRestore[leaseID]; ok {
		delete(e.leaseRestore, leaseID)
		for _, di := range prevList {
			if _, exists := nd.instances[di.InstanceID]; !exists {
				if di.Port == 0 {
					di.Port = e.allocatePortLocked(targetNodeID, nd)
				}
				nd.instances[di.InstanceID] = di
				restored = append(restored, di.Recipe)
			}
		}
	}

	e.bumpDesiredLocked(targetNodeID)
	e.drainQueueLocked()
	sort.Strings(restored)
	return restored, nil
}

// ReapExpiredLeases releases any active standalone leases whose ExpiresAt has passed.
func (e *Engine) ReapExpiredLeases() (expired []string) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.tickNowLocked()
	now := e.state.Now

	var toExpire []string
	for _, n := range e.state.Nodes {
		for id, l := range n.Leases {
			if l.Active && !l.ExpiresAt.IsZero() && !now.Before(l.ExpiresAt) {
				toExpire = append(toExpire, id)
			}
		}
	}
	sort.Strings(toExpire)
	for _, id := range toExpire {
		if _, err := e.releaseLeaseLocked(id); err == nil {
			expired = append(expired, id)
		}
	}
	return expired
}

// ListLeases returns all active leases across all nodes.
func (e *Engine) ListLeases() []types.LeaseState {
	e.mu.Lock()
	defer e.mu.Unlock()

	var out []types.LeaseState
	for _, n := range e.state.Nodes {
		for _, l := range n.Leases {
			if l.Active {
				out = append(out, *l)
			}
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

// ReapIdle removes idle managed instances that have exceeded their TTL (respecting ttl_s == 0 pinned).
func (e *Engine) ReapIdle(globalIdleTTLS float64) (reaped []string) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.tickNowLocked()
	now := e.state.Now

	for nodeID, node := range e.state.Nodes {
		nd, ok := e.desired[nodeID]
		if !ok {
			continue
		}
		bumped := false
		for id, inst := range node.Instances {
			if inst.InFlight > 0 || inst.Status != types.InstanceReady {
				continue
			}
			recipe, hasRecipe := node.AvailableRecipes[inst.Recipe]
			if hasRecipe && recipe.Lifecycle.Driver == "external" {
				continue
			}

			ttlS := globalIdleTTLS
			if hasRecipe && recipe.Lifecycle.TTLS != nil && *recipe.Lifecycle.TTLS == 0 {
				ttlS = 0 // pinned (ttl_s: 0) never idle-reaps, even if warmed speculatively
			} else if inst.SpeculativeUnused && e.policy.WarmupUnusedTTLS > 0 {
				ttlS = e.policy.WarmupUnusedTTLS
			} else if hasRecipe && recipe.Lifecycle.TTLS != nil {
				ttlS = float64(*recipe.Lifecycle.TTLS)
			}
			if ttlS <= 0 {
				continue // pinned (ttl: 0)
			}

			idleS := inst.IdleFor.Seconds()
			if !inst.LastUsed.IsZero() && now.After(inst.LastUsed) {
				if d := now.Sub(inst.LastUsed).Seconds(); d > idleS {
					idleS = d
				}
			}
			if idleS >= ttlS {
				if _, inDesired := nd.instances[id]; inDesired {
					delete(nd.instances, id)
					inst.Status = types.InstanceDraining
					reaped = append(reaped, nodeID+"/"+inst.Recipe)
					bumped = true
				}
			}
		}
		if bumped {
			e.bumpDesiredLocked(nodeID)
		}
	}
	sort.Strings(reaped)
	return reaped
}

// ReconcileKeepWarm proactively starts recipes marked lifecycle.keep_warm: true on
// healthy, adopted nodes whenever completely free capacity is available (zero evictions,
// no overlapping leases/reservations/foreign-busy GPUs), respecting manual-unload holds
// and exponential failure backoff.
func (e *Engine) ReconcileKeepWarm() []types.WarmupPlan {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.tickNowLocked()
	now := e.state.Now

	nodeIDs := make([]string, 0, len(e.state.Nodes))
	for id := range e.state.Nodes {
		nodeIDs = append(nodeIDs, id)
	}
	sort.Strings(nodeIDs)

	var started []types.WarmupPlan
	for _, nodeID := range nodeIDs {
		node := e.state.Nodes[nodeID]
		if node == nil || node.Health != types.NodeHealthy {
			continue
		}
		nd := e.desired[nodeID]
		if nd == nil || !nd.adopted {
			continue // wait until initial agent heartbeat adopts any already-running instances
		}

		recipeNames := make([]string, 0, len(node.AvailableRecipes))
		for name, rec := range node.AvailableRecipes {
			if rec.Lifecycle.KeepWarm && rec.Lifecycle.Driver != "external" {
				recipeNames = append(recipeNames, name)
			}
		}
		sort.Strings(recipeNames)

		for _, recName := range recipeNames {
			key := warmupKey(nodeID, recName)
			if e.keepWarmHold[key] {
				continue
			}
			if retryAt, ok := e.keepWarmRetryAt[key]; ok && now.Before(retryAt) {
				continue
			}
			if sf, failed := node.StartFailures[recName]; failed && now.Before(sf.Until) {
				continue
			}

			alreadyActive := false
			for _, di := range nd.instances {
				if di.Recipe == recName {
					alreadyActive = true
					break
				}
			}
			if !alreadyActive {
				for _, inst := range node.Instances {
					if inst.Recipe == recName && inst.Status != types.InstanceFailed {
						alreadyActive = true
						break
					}
				}
			}
			if !alreadyActive {
				for _, res := range node.PendingReservations {
					if res.Recipe == recName {
						alreadyActive = true
						break
					}
				}
			}
			if alreadyActive {
				continue
			}

			rec := node.AvailableRecipes[recName]
			pl := findColdPlacement(node, rec, now, e.policy)
			if !pl.OK || len(pl.EvictVictims) > 0 {
				continue // strictly free capacity only; never evict
			}

			if node.PendingReservations == nil {
				node.PendingReservations = make(map[string]*types.Reservation)
			}
			e.nextResSeq++
			resID := fmt.Sprintf("keepwarm_%d", e.nextResSeq)
			node.PendingReservations[resID] = &types.Reservation{
				ID:          resID,
				NodeID:      nodeID,
				Recipe:      recName,
				GPUs:        append([]string(nil), pl.AssignedGPUs...),
				RAMGB:       rec.Requires.RAMGB,
				Speculative: false,
				CreatedAt:   now,
			}
			e.addDesiredInstanceLocked(nodeID, recName, pl.AssignedGPUs, rec.Requires.RAMGB, false)
			started = append(started, types.WarmupPlan{
				NodeID:       nodeID,
				Recipe:       recName,
				AssignedGPUs: append([]string(nil), pl.AssignedGPUs...),
				RAMGB:        rec.Requires.RAMGB,
			})
		}
	}
	return started
}

// SweepStaleAgents transitions silent agent-managed nodes through healthy -> suspect -> offline.
func (e *Engine) SweepStaleAgents(suspectAfter, offlineAfter time.Duration) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.tickNowLocked()
	now := e.state.Now

	for nodeID := range e.agentManaged {
		node := e.state.Nodes[nodeID]
		if node == nil || node.Health == types.NodeDraining {
			continue
		}
		age := now.Sub(node.LastHeartbeat)
		switch {
		case age >= offlineAfter:
			node.Health = types.NodeOffline
		case age >= suspectAfter:
			node.Health = types.NodeSuspect
		}
	}
}

// EnsureService finds or starts a non-LLM service recipe (e.g., comfyui, clipbox) and waits
// until the service instance is ready, returning its target node, instance ID, and upstream URL.
func (e *Engine) EnsureService(ctx context.Context, serviceName string) (nodeID, instID, upstreamURL string, err error) {
	for {
		e.mu.Lock()
		e.tickNowLocked()

		// 1. Check if already running & ready on any healthy node.
		nodeIDs := make([]string, 0, len(e.state.Nodes))
		for id := range e.state.Nodes {
			nodeIDs = append(nodeIDs, id)
		}
		sort.Strings(nodeIDs)

		for _, nid := range nodeIDs {
			n := e.state.Nodes[nid]
			if n.Health != types.NodeHealthy {
				continue
			}
			for _, inst := range n.Instances {
				if inst.Service == serviceName && inst.Status == types.InstanceReady {
					inst.LastUsed = e.state.Now
					inst.IdleFor = 0
					u := inst.UpstreamURL
					if u == "" {
						u = n.AvailableRecipes[inst.Recipe].Protocol.Upstream
					}
					e.mu.Unlock()
					return nid, inst.ID, u, nil
				}
			}
		}

		// 2. Otherwise check if starting or startable on a healthy node.
		var targetNode string
		var targetRecipe types.RecipeSpec
		alreadyStarting := false
		for _, nid := range nodeIDs {
			n := e.state.Nodes[nid]
			if n.Health != types.NodeHealthy {
				continue
			}
			for _, rec := range n.AvailableRecipes {
				if rec.Service != serviceName {
					continue
				}
				for _, inst := range n.Instances {
					if inst.Recipe == rec.Name && inst.Status == types.InstanceStarting {
						alreadyStarting = true
						targetNode = nid
						targetRecipe = rec
						break
					}
				}
				if alreadyStarting {
					break
				}
				for _, res := range n.PendingReservations {
					if res.Recipe == rec.Name {
						alreadyStarting = true
						targetNode = nid
						targetRecipe = rec
						break
					}
				}
				if alreadyStarting {
					break
				}
				placement := findColdPlacement(n, rec, e.state.Now, e.policy)
				if placement.OK {
					targetNode = nid
					targetRecipe = rec
					// Reserve & add to DesiredState.
					for _, vid := range placement.EvictVictims {
						if victim, ok := n.Instances[vid]; ok && victim.InFlight == 0 {
							victim.Status = types.InstanceDraining
							e.removeDesiredInstanceLocked(nid, vid)
						}
					}
					if n.PendingReservations == nil {
						n.PendingReservations = make(map[string]*types.Reservation)
					}
					e.nextResSeq++
					resID := fmt.Sprintf("svc_%d", e.nextResSeq)
					n.PendingReservations[resID] = &types.Reservation{
						ID:             resID,
						NodeID:         nid,
						Recipe:         rec.Name,
						GPUs:           placement.AssignedGPUs,
						RAMGB:          rec.Requires.RAMGB,
						EvictInstances: placement.EvictVictims,
						CreatedAt:      e.state.Now,
					}
					e.addDesiredInstanceLocked(nid, rec.Name, placement.AssignedGPUs, rec.Requires.RAMGB, false)
					alreadyStarting = true
					break
				}
			}
			if alreadyStarting {
				break
			}
		}
		e.mu.Unlock()

		if !alreadyStarting {
			return "", "", "", fmt.Errorf("service %q unavailable (no healthy node with free/evictable capacity)", serviceName)
		}

		// Wait briefly for agent heartbeat to report InstanceReady.
		_ = targetNode
		_ = targetRecipe
		select {
		case <-ctx.Done():
			return "", "", "", ctx.Err()
		case <-time.After(200 * time.Millisecond):
		}
	}
}

func firstNonEmpty(a, b string) string {
	if a != "" {
		return a
	}
	return b
}
