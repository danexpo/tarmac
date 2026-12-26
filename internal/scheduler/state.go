package scheduler

import (
	"math"
	"sort"
	"strings"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

// StickyBinding records the last instance a session successfully ran on.
type StickyBinding struct {
	NodeID     string    `json:"node_id"`
	InstanceID string    `json:"instance_id"`
	Recipe     string    `json:"recipe"`
	LastUsed   time.Time `json:"last_used"`
}

// FleetState is the coordinator's snapshot passed into pure Decide().
type FleetState struct {
	Now            time.Time
	Models         map[string]types.ModelSpec
	Nodes          map[string]*types.NodeState
	Sticky         map[string]StickyBinding // keyed by Request.SessionKey
	SessionOutEWMA map[string]float64       // per-session EWMA of actual output tokens
	WarmupLastAt   map[string]time.Time     // keyed by "nodeID/recipe"
	Pins           map[string]PinOverride   // keyed by logical model ID
}

// PinOverride forces a logical model onto a specific node and/or recipe.
type PinOverride struct {
	NodeID string `json:"node_id,omitempty"`
	Recipe string `json:"recipe,omitempty"`
}

// ResolvedTarget is the resolved logical model + effective recipe eligibility for a request.
type ResolvedTarget struct {
	ModelID          string
	DisplayName      string
	Guaranteed       types.Envelope
	EligibleRecipes  map[string]bool
	QualityRank      map[string]int // lower is better (0 = highest quality)
	PinRecipe        string
	PriorityOverride types.Priority
	RoutingMode      types.RoutingMode
	ContextOverride  int
}

// NewFleetState initializes an empty FleetState.
func NewFleetState(now time.Time) *FleetState {
	return &FleetState{
		Now:            now,
		Models:         make(map[string]types.ModelSpec),
		Nodes:          make(map[string]*types.NodeState),
		Sticky:         make(map[string]StickyBinding),
		SessionOutEWMA: make(map[string]float64),
		WarmupLastAt:   make(map[string]time.Time),
		Pins:           make(map[string]PinOverride),
	}
}

func warmupKey(nodeID, recipe string) string {
	return nodeID + "/" + recipe
}

// ResolveTarget maps a raw model ID or alias to its logical model and eligible recipe set.
func (st *FleetState) ResolveTarget(requested string) (ResolvedTarget, bool) {
	// 1. Direct primary model ID match
	if m, ok := st.Models[requested]; ok {
		return buildResolvedTarget(m, nil), true
	}
	// 2. Alias match across all models
	for _, m := range st.Models {
		if alias, ok := m.Aliases[requested]; ok {
			a := alias
			return buildResolvedTarget(m, &a), true
		}
	}
	return ResolvedTarget{}, false
}

func buildResolvedTarget(m types.ModelSpec, alias *types.AliasSpec) ResolvedTarget {
	rt := ResolvedTarget{
		ModelID:         m.ID,
		DisplayName:     m.DisplayName,
		Guaranteed:      m.Guaranteed,
		EligibleRecipes: make(map[string]bool),
		QualityRank:     make(map[string]int),
		RoutingMode:     m.RoutingMode,
	}
	for idx, r := range m.QualityOrder {
		rt.EligibleRecipes[r] = true
		rt.QualityRank[r] = idx
	}
	if alias != nil {
		rt.PinRecipe = alias.PinRecipe
		rt.PriorityOverride = alias.PriorityOverride
		if alias.RoutingMode != types.RoutingModeUnset {
			rt.RoutingMode = alias.RoutingMode
		}
		rt.ContextOverride = alias.ContextOverride
		for _, r := range alias.ExtraRecipes {
			rt.EligibleRecipes[r] = true
			if _, exists := rt.QualityRank[r]; !exists {
				rt.QualityRank[r] = len(rt.QualityRank)
			}
		}
		if alias.PinRecipe != "" {
			rt.EligibleRecipes[alias.PinRecipe] = true
			if _, exists := rt.QualityRank[alias.PinRecipe]; !exists {
				rt.QualityRank[alias.PinRecipe] = 0
			}
		}
	}
	return rt
}

// effectiveRates returns concurrency-bucketed (prefillTPS, decodeTPS, coldLoadS) for a recipe/instance.
func effectiveRates(recipe types.RecipeSpec, inst *types.InstanceState, activeSlots int) (prefillTPS, decodeTPS, coldLoadS float64) {
	bucket := types.ConcurrencyBucket(activeSlots)

	prefillTPS = recipe.Priors.PrefillTPS
	decodeTPS = recipe.Priors.DecodeTPS
	coldLoadS = recipe.Priors.ColdLoadS

	if inst != nil {
		if inst.Rates.ColdLoadS > 0 {
			coldLoadS = inst.Rates.ColdLoadS
		}
		if v, ok := inst.Rates.PrefillTPS[bucket]; ok && v > 0 {
			prefillTPS = v
		} else if v, ok := inst.Rates.PrefillTPS[1]; ok && v > 0 {
			prefillTPS = v / math.Sqrt(float64(maxInt(1, activeSlots)))
		}
		if v, ok := inst.Rates.DecodeTPS[bucket]; ok && v > 0 {
			decodeTPS = v
		} else if v, ok := inst.Rates.DecodeTPS[1]; ok && v > 0 {
			// Gentle degradation curve when only solo EWMA is observed yet.
			decodeTPS = v / math.Pow(float64(maxInt(1, activeSlots)), 0.55)
		}
	} else if activeSlots > 1 {
		if prefillTPS > 0 {
			prefillTPS = prefillTPS / math.Sqrt(float64(activeSlots))
		}
		if decodeTPS > 0 {
			decodeTPS = decodeTPS / math.Pow(float64(activeSlots), 0.55)
		}
	}

	// Safe non-zero floors so division never NaNs.
	if prefillTPS <= 1 {
		prefillTPS = 500
	}
	if decodeTPS <= 1 {
		decodeTPS = 25
	}
	if coldLoadS <= 0 {
		coldLoadS = 10
	}
	return prefillTPS, decodeTPS, coldLoadS
}

// sessionCacheMatch looks up how many prompt tokens are already warm on inst for req.
func sessionCacheMatch(inst *types.InstanceState, req types.Request) (cachedTokens int, hit bool) {
	if inst == nil || len(inst.SessionLRU) == 0 {
		return 0, false
	}
	// 1. Exact session key match
	if req.SessionKey != "" {
		for _, e := range inst.SessionLRU {
			if e.SessionKey == req.SessionKey {
				ct := e.CachedTokens
				if ct > req.EstPromptTokens {
					ct = req.EstPromptTokens
				}
				return maxInt(0, ct), true
			}
		}
	}
	// 2. Longest cumulative prefix hash match
	if len(req.PrefixHashes) > 0 {
		bestTokens := 0
		for _, e := range inst.SessionLRU {
			if len(e.PrefixHashes) == 0 || e.CachedTokens <= 0 {
				continue
			}
			matched := 0
			limit := minInt(len(req.PrefixHashes), len(e.PrefixHashes))
			for i := 0; i < limit; i++ {
				if req.PrefixHashes[i] == e.PrefixHashes[i] {
					matched++
				} else {
					break
				}
			}
			if matched >= 3 {
				// Require at least [tools, system, msg_0] to match so unrelated
				// system-less chats don't false-match on empty [tools, system] hashes.
				est := int(float64(e.CachedTokens) * float64(matched) / float64(len(e.PrefixHashes)))
				if est > req.EstPromptTokens {
					est = req.EstPromptTokens
				}
				if est > bestTokens {
					bestTokens = est
				}
			}
		}
		if bestTokens > 0 {
			return bestTokens, true
		}
	}
	return 0, false
}

// evictCostForInstance computes the unified cache-value eviction cost in equivalent seconds.
func evictCostForInstance(node *types.NodeState, inst *types.InstanceState, now time.Time, pol Policy) float64 {
	if inst == nil {
		return 0
	}
	recipe, hasRecipe := node.AvailableRecipes[inst.Recipe]
	prefillTPS := 1000.0
	reloadS := 10.0
	maxPool := 131072
	if hasRecipe {
		p, _, load := effectiveRates(recipe, inst, 1)
		prefillTPS = p
		reloadS = load
		maxPool = recipe.Capabilities.EffectiveMaxPoolContext()
	} else if inst.Rates.ColdLoadS > 0 {
		reloadS = inst.Rates.ColdLoadS
	}

	cachedSum := 0
	for _, e := range inst.SessionLRU {
		cachedSum += maxInt(0, e.CachedTokens)
	}
	if cachedSum > maxPool {
		cachedSum = maxPool
	}

	idleS := inst.IdleFor.Seconds()
	if !inst.LastUsed.IsZero() && now.After(inst.LastUsed) {
		d := now.Sub(inst.LastUsed).Seconds()
		if d > idleS {
			idleS = d
		}
	}

	rebuildS := reloadS + float64(cachedSum)/prefillTPS
	isPinnedTTL := hasRecipe && recipe.Lifecycle.TTLS != nil && *recipe.Lifecycle.TTLS == 0
	var cost float64
	if isPinnedTTL {
		// Pinned recipes (ttl_s: 0) keep their cold-load reload cost undecayed so short
		// bursts of other models prefer idle overflow nodes instead of evicting heavy loads;
		// only the cached-KV value decays with idle time.
		cost = reloadS + (float64(cachedSum)/prefillTPS)*pol.decay(idleS)
	} else {
		cost = rebuildS * pol.decay(idleS)
	}

	if inst.SpeculativeUnused {
		return cost * 0.25
	}
	if idleS < 30 && cost < pol.EvictFloorS {
		cost = pol.EvictFloorS
	}
	return cost
}

type placementResult struct {
	OK               bool
	Reason           string
	AssignedGPUs     []string
	EvictVictims     []string
	EvictCostS       float64
	BusyBlocked      bool
	BusyWaitS        float64
	TransientBlocked bool
}

// findColdPlacement checks whether recipe can fit on node using free + idle-evictable whole cards and RAM.
// It never touches active leases, pending reservations, foreign-busy GPUs, or instances with InFlight > 0 / Starting / Draining.
func findColdPlacement(node *types.NodeState, recipe types.RecipeSpec, now time.Time, pol Policy) placementResult {
	lockedGPUs := make(map[string]string) // pci -> reason
	evictableByGPU := make(map[string]*types.InstanceState)
	idleInstances := make(map[string]*types.InstanceState)

	// Active leases are strictly non-preemptible.
	for _, l := range node.Leases {
		if !l.Active {
			continue
		}
		for _, pci := range l.AllocatedGPUs {
			lockedGPUs[pci] = "leased:" + l.Purpose
		}
	}
	// Pending reservations lock their target cards and victims.
	busyWaitByGPU := make(map[string]float64)
	pendingRAM := 0.0
	for _, r := range node.PendingReservations {
		pendingRAM += r.RAMGB
		rem := 10.0
		if rec, ok := node.AvailableRecipes[r.Recipe]; ok {
			_, _, coldS := effectiveRates(rec, nil, 1)
			rem = math.Max(2.0, coldS-math.Max(0, now.Sub(r.CreatedAt).Seconds()))
		}
		for _, pci := range r.GPUs {
			lockedGPUs[pci] = "reserved:" + r.Recipe
			if rem > busyWaitByGPU[pci] {
				busyWaitByGPU[pci] = rem
			}
		}
	}
	// Running instances: in-flight, starting, or draining lock their GPUs; idle ready instances are evictable.
	for _, inst := range node.Instances {
		if inst.Status == types.InstanceFailed {
			continue
		}
		if inst.InFlight > 0 || inst.Status == types.InstanceStarting || inst.Status == types.InstanceDraining {
			rem := 5.0
			if inst.Status == types.InstanceStarting {
				if rec, ok := node.AvailableRecipes[inst.Recipe]; ok {
					_, _, coldS := effectiveRates(rec, nil, 1)
					rem = math.Max(2.0, coldS-math.Max(0, now.Sub(inst.LoadedAt).Seconds()))
				}
			} else if len(inst.InFlightTurns) > 0 {
				var maxRem float64
				for _, turn := range inst.InFlightTurns {
					el := math.Max(0, now.Sub(turn.StartedAt).Seconds())
					tRem := math.Max(2.0, turn.EstTotalS-el)
					if tRem > maxRem {
						maxRem = tRem
					}
				}
				rem = maxRem
			}
			for _, pci := range inst.AllocatedGPUs {
				lockedGPUs[pci] = "busy:" + inst.Recipe
				if rem > busyWaitByGPU[pci] {
					busyWaitByGPU[pci] = rem
				}
			}
			continue
		}
		idleInstances[inst.ID] = inst
		for _, pci := range inst.AllocatedGPUs {
			evictableByGPU[pci] = inst
		}
	}

	gpuByPCI := make(map[string]types.GPUState, len(node.GPUs))
	for _, g := range node.GPUs {
		gpuByPCI[g.PCIAddr] = g
		if g.ForeignBusy {
			if _, locked := lockedGPUs[g.PCIAddr]; !locked {
				lockedGPUs[g.PCIAddr] = "foreign_busy"
			}
		}
	}

	var assigned []string
	victimSet := make(map[string]*types.InstanceState)

	req := recipe.Requires
	if len(req.Devices) > 0 {
		// Explicit ordered PCI devices (multi-GPU recipes).
		for _, pci := range req.Devices {
			g, exists := gpuByPCI[pci]
			if !exists {
				return placementResult{OK: false, Reason: "missing required device " + pci}
			}
			if reason, locked := lockedGPUs[pci]; locked {
				res := placementResult{OK: false, Reason: "device " + pci + " locked (" + reason + ")"}
				if strings.HasPrefix(reason, "busy:") || strings.HasPrefix(reason, "reserved:") {
					res.BusyBlocked = true
					res.BusyWaitS = busyWaitByGPU[pci]
				} else if reason == "foreign_busy" {
					res.TransientBlocked = true
				}
				return res
			}
			if req.Backend != "" && g.Backend != req.Backend {
				return placementResult{OK: false, Reason: "device " + pci + " backend mismatch"}
			}
			if occ, occupied := evictableByGPU[pci]; occupied {
				// Pre-start safety gate: once idle occupant stops, card must have enough VRAM after unmanaged baseline.
				if g.VRAMTotalGB-g.VRAMUnmanagedGB < req.MinFreeVRAMGB {
					return placementResult{OK: false, Reason: "device " + pci + " insufficient VRAM capacity"}
				}
				victimSet[occ.ID] = occ
			} else {
				// Free card: check actual live free VRAM as pre-start safety gate.
				if g.FreeVRAMGB() < req.MinFreeVRAMGB {
					return placementResult{OK: false, Reason: "device " + pci + " below min_free_vram_gb", TransientBlocked: true}
				}
			}
			assigned = append(assigned, pci)
		}
	} else if req.GPUCount > 0 {
		// Whole-card selection: prefer free cards first, then lowest-evict-cost idle cards.
		type cardChoice struct {
			pci       string
			victim    *types.InstanceState
			evictCost float64
			freeVRAM  float64
		}
		var choices []cardChoice
		for _, g := range node.GPUs {
			if _, locked := lockedGPUs[g.PCIAddr]; locked {
				continue
			}
			if req.Backend != "" && g.Backend != req.Backend {
				continue
			}
			if occ, occupied := evictableByGPU[g.PCIAddr]; occupied {
				if g.VRAMTotalGB-g.VRAMUnmanagedGB < req.MinFreeVRAMGB {
					continue
				}
				choices = append(choices, cardChoice{
					pci:       g.PCIAddr,
					victim:    occ,
					evictCost: evictCostForInstance(node, occ, now, pol),
					freeVRAM:  g.VRAMTotalGB - g.VRAMUnmanagedGB,
				})
			} else {
				if g.FreeVRAMGB() < req.MinFreeVRAMGB {
					continue
				}
				choices = append(choices, cardChoice{
					pci:       g.PCIAddr,
					victim:    nil,
					evictCost: 0,
					freeVRAM:  g.FreeVRAMGB(),
				})
			}
		}
		if len(choices) < req.GPUCount {
			busyCount := 0
			transientCount := 0
			minBusyWait := math.Inf(1)
			for _, g := range node.GPUs {
				if req.Backend != "" && g.Backend != req.Backend {
					continue
				}
				if reason, locked := lockedGPUs[g.PCIAddr]; locked {
					if strings.HasPrefix(reason, "busy:") || strings.HasPrefix(reason, "reserved:") {
						busyCount++
						if w := busyWaitByGPU[g.PCIAddr]; w < minBusyWait {
							minBusyWait = w
						}
					} else if reason == "foreign_busy" {
						transientCount++
					}
				}
			}
			res := placementResult{OK: false, Reason: "insufficient free/evictable GPUs"}
			if len(choices)+busyCount >= req.GPUCount {
				res.BusyBlocked = true
				if !math.IsInf(minBusyWait, 1) {
					res.BusyWaitS = minBusyWait
				}
			} else if len(choices)+busyCount+transientCount >= req.GPUCount {
				res.TransientBlocked = true
			}
			return res
		}
		sort.Slice(choices, func(i, j int) bool {
			// Free cards (victim == nil) always beat occupied cards; then lower evict cost; then stable PCI order.
			if (choices[i].victim == nil) != (choices[j].victim == nil) {
				return choices[i].victim == nil
			}
			if choices[i].evictCost != choices[j].evictCost {
				return choices[i].evictCost < choices[j].evictCost
			}
			return choices[i].pci < choices[j].pci
		})
		for i := 0; i < req.GPUCount; i++ {
			assigned = append(assigned, choices[i].pci)
			if choices[i].victim != nil {
				victimSet[choices[i].victim.ID] = choices[i].victim
			}
		}
	}

	// System RAM hard constraint: check if current avail + evicted RAM satisfies recipe + headroom.
	reclaimedRAM := 0.0
	for _, v := range victimSet {
		reclaimedRAM += v.AllocatedRAMGB
	}
	neededRAM := req.RAMGB + node.Host.RAMHeadroomGB
	availRAM := node.Host.RAMAvailGB - pendingRAM + reclaimedRAM

	if availRAM < neededRAM {
		// Try evicting additional idle instances (lowest cost first) to satisfy RAM.
		type extraVictim struct {
			inst *types.InstanceState
			cost float64
		}
		var extras []extraVictim
		for id, inst := range idleInstances {
			if _, already := victimSet[id]; already || inst.AllocatedRAMGB <= 0 {
				continue
			}
			extras = append(extras, extraVictim{
				inst: inst,
				cost: evictCostForInstance(node, inst, now, pol),
			})
		}
		sort.Slice(extras, func(i, j int) bool {
			if extras[i].cost != extras[j].cost {
				return extras[i].cost < extras[j].cost
			}
			return extras[i].inst.ID < extras[j].inst.ID
		})
		for _, ex := range extras {
			victimSet[ex.inst.ID] = ex.inst
			availRAM += ex.inst.AllocatedRAMGB
			if availRAM >= neededRAM {
				break
			}
		}
	}
	if availRAM < neededRAM {
		return placementResult{OK: false, Reason: "insufficient host RAM"}
	}

	var victims []string
	totalEvictCost := 0.0
	for id, v := range victimSet {
		victims = append(victims, id)
		totalEvictCost += evictCostForInstance(node, v, now, pol)
	}
	sort.Strings(victims)

	return placementResult{
		OK:           true,
		AssignedGPUs: assigned,
		EvictVictims: victims,
		EvictCostS:   totalEvictCost,
	}
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
