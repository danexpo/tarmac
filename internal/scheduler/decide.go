package scheduler

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

// Decide is the pure-function core scheduler: Filter -> Score -> Select.
// It performs zero side effects on FleetState and always returns a full ExplainRecord.
func Decide(st *FleetState, req types.Request, pol Policy) types.Plan {
	now := st.Now
	if now.IsZero() {
		now = req.Arrival
	}

	explain := types.ExplainRecord{
		RequestID: req.ID,
		Priority:  req.Priority,
	}

	target, found := st.ResolveTarget(req.RequestedModel)
	if !found {
		explain.Action = types.ActionReject
		explain.Reason = fmt.Sprintf("unknown model or alias %q", req.RequestedModel)
		return types.Plan{
			RequestID:    req.ID,
			Action:       types.ActionReject,
			RejectCode:   404,
			RejectReason: explain.Reason,
			Explain:      explain,
		}
	}
	explain.ResolvedModel = target.ModelID

	// Effective priority: alias can override downward (e.g., xs-agents -> batch).
	effPriority := req.Priority
	if effPriority == types.PriorityUnset {
		effPriority = types.PriorityAgent
	}
	if target.PriorityOverride != types.PriorityUnset && target.PriorityOverride < effPriority {
		effPriority = target.PriorityOverride
	}
	explain.Priority = effPriority

	// Effective routing mode: request header > model/alias > scheduler policy > balanced.
	routingMode := pol.RoutingMode
	if target.RoutingMode != types.RoutingModeUnset {
		routingMode = target.RoutingMode
	}
	if req.RoutingMode != types.RoutingModeUnset {
		routingMode = req.RoutingMode
	}
	if routingMode == types.RoutingModeUnset {
		routingMode = types.RoutingModeBalanced
	}
	explain.RoutingMode = routingMode

	// Effective pin: explicit request pin > alias pin > coordinator model pin.
	pinNode := req.PinNode
	pinRecipe := req.PinRecipe
	if pinRecipe == "" && target.PinRecipe != "" {
		pinRecipe = target.PinRecipe
	}
	if coordPin, ok := st.Pins[target.ModelID]; ok {
		if pinNode == "" {
			pinNode = coordPin.NodeID
		}
		if pinRecipe == "" {
			pinRecipe = coordPin.Recipe
		}
	}

	// Estimate output tokens from per-session EWMA (or request hint, or priority default).
	estOut := req.EstOutputTokens
	if estOut <= 0 {
		if ewma, ok := st.SessionOutEWMA[req.SessionKey]; ok && ewma > 0 {
			estOut = int(math.Round(ewma))
		} else {
			estOut = pol.defaultOutputFor(effPriority)
		}
	}
	if req.MaxTokens > 0 && estOut > req.MaxTokens {
		estOut = req.MaxTokens
	}

	stickyBinding, hasSticky := st.Sticky[req.SessionKey]

	type evaluated struct {
		explain      types.CandidateExplain
		node         *types.NodeState
		recipe       types.RecipeSpec
		inst         *types.InstanceState
		qualityRank  int
		immediate    bool // warm & free slot, OR cold & immediately startable
		warmFallback bool // warm & free slot (eligible for speculative warmup of a better cold option)
	}

	var allEvals []evaluated
	var eligible []evaluated
	var startFailReasons []string
	var transientReasons []string
	hasLeaseBlock := false
	minLeaseWaitS := math.Inf(1)
	hasBusyBlock := false
	minBusyWaitS := math.Inf(1)

	// Deterministic node iteration order.
	nodeIDs := make([]string, 0, len(st.Nodes))
	for id := range st.Nodes {
		nodeIDs = append(nodeIDs, id)
	}
	sort.Strings(nodeIDs)

	maxRank := len(target.QualityRank)

	// In throughput mode, detect whether any eligible warm instance already has active load
	// so multi-turn agent/batch bursts can amortize cold-starting idle nodes to spread T/S.
	anyWarmLoaded := false
	if routingMode == types.RoutingModeThroughput {
		for _, nodeID := range nodeIDs {
			n := st.Nodes[nodeID]
			if n.Health != types.NodeHealthy {
				continue
			}
			for _, inst := range n.Instances {
				if target.EligibleRecipes[inst.Recipe] && inst.Status == types.InstanceReady && inst.InFlight > 0 {
					anyWarmLoaded = true
					break
				}
			}
			if anyWarmLoaded {
				break
			}
		}
	}
	coldAmortize := 1.0
	if routingMode == types.RoutingModeThroughput && anyWarmLoaded && effPriority != types.PriorityInteractive {
		coldAmortize = pol.ThroughputColdAmortize
		if coldAmortize < 1.0 {
			coldAmortize = 3.0
		}
	}

	for _, nodeID := range nodeIDs {
		node := st.Nodes[nodeID]
		if pinNode != "" && node.ID != pinNode {
			continue
		}

		recipeNames := make([]string, 0, len(node.AvailableRecipes))
		for rName := range node.AvailableRecipes {
			recipeNames = append(recipeNames, rName)
		}
		sort.Strings(recipeNames)

		for _, rName := range recipeNames {
			recipe := node.AvailableRecipes[rName]
			if !target.EligibleRecipes[rName] {
				continue
			}
			if pinRecipe != "" && rName != pinRecipe {
				continue
			}

			ce := types.CandidateExplain{
				NodeID: node.ID,
				Recipe: rName,
			}

			// Hard Filter 1: Context grey-zone check & vision check (static request compatibility)
			greyFactor := pol.ContextGreyZoneFactor
			if greyFactor <= 0 {
				greyFactor = 1.15
			}
			if recipe.Capabilities.Context > 0 && float64(req.EstPromptTokens) > float64(recipe.Capabilities.Context)*greyFactor {
				ce.RejectReason = fmt.Sprintf("prompt %d exceeds recipe context %d", req.EstPromptTokens, recipe.Capabilities.Context)
				allEvals = append(allEvals, evaluated{explain: ce})
				continue
			}
			if req.HasImage && !recipe.Capabilities.Vision {
				ce.RejectReason = "recipe lacks vision"
				allEvals = append(allEvals, evaluated{explain: ce})
				continue
			}

			// Hard Filter 2: Node health (transient availability)
			if node.Health != types.NodeHealthy {
				ce.RejectReason = "node " + string(node.Health)
				transientReasons = append(transientReasons, fmt.Sprintf("%s/%s: %s", node.ID, rName, ce.RejectReason))
				allEvals = append(allEvals, evaluated{explain: ce})
				continue
			}

			// Check if an instance of this recipe already exists on this node.
			var warmInst *types.InstanceState
			for _, inst := range node.Instances {
				if inst.Recipe == rName && inst.Status != types.InstanceFailed {
					warmInst = inst
					break
				}
			}

			// Hard Filter 3: Circuit breaker / quarantine
			if warmInst != nil && !warmInst.QuarantinedUntil.IsZero() && now.Before(warmInst.QuarantinedUntil) {
				ce.InstanceID = warmInst.ID
				ce.RejectReason = "instance quarantined"
				transientReasons = append(transientReasons, fmt.Sprintf("%s/%s: %s", node.ID, rName, ce.RejectReason))
				allEvals = append(allEvals, evaluated{explain: ce})
				continue
			}

			// Hard Filter 4: Recent cold-start failure cooldown
			if warmInst == nil {
				if sf, failedRecently := node.StartFailures[rName]; failedRecently && now.Before(sf.Until) {
					detail := firstNonEmpty(sf.Error, "startup error")
					ce.RejectReason = "start failed recently: " + detail
					startFailReasons = append(startFailReasons, fmt.Sprintf("%s/%s: %s", node.ID, rName, detail))
					allEvals = append(allEvals, evaluated{explain: ce})
					continue
				}
			}

			rank, hasRank := target.QualityRank[rName]
			if !hasRank {
				rank = maxRank
			}
			qualityBonus := float64(maxInt(0, maxRank-rank)) * pol.QualityStepS
			if routingMode == types.RoutingModeThroughput {
				qualityBonus = 0
			}

			// --- Branch A: Warm (or Starting) Instance ---
			if warmInst != nil && warmInst.Status != types.InstanceDraining {
				ce.InstanceID = warmInst.ID
				ce.Warm = warmInst.Status == types.InstanceReady

				slotsTotal := warmInst.SlotsTotal
				if slotsTotal <= 0 {
					slotsTotal = recipe.Capabilities.EffectiveSlots()
				}
				reservedForInteractive := warmInst.InteractiveReservedSlots
				if reservedForInteractive <= 0 {
					reservedForInteractive = recipe.Capabilities.InteractiveReservedSlots
				}
				if reservedForInteractive >= slotsTotal {
					reservedForInteractive = maxInt(0, slotsTotal-1)
				}

				allowedSlots := slotsTotal
				if effPriority == types.PriorityBatch && reservedForInteractive > 0 {
					allowedSlots = maxInt(0, slotsTotal-reservedForInteractive)
				}

				poolLimit := recipe.Capabilities.EffectiveMaxPoolContext()
				poolFull := warmInst.InFlight > 0 && (warmInst.InFlightCtxTokens+req.EstPromptTokens+estOut) > poolLimit
				slotsFull := warmInst.InFlight >= allowedSlots
				busy := warmInst.Status == types.InstanceStarting || slotsFull || poolFull

				cachedTokens, cacheHit := sessionCacheMatch(warmInst, req)
				if !cacheHit && hasSticky && stickyBinding.InstanceID == warmInst.ID && stickyBinding.NodeID == node.ID {
					// Sticky binding known even if LRU aged out slightly; don't fabricate cached tokens.
					ce.StickyHit = true
				} else {
					ce.StickyHit = cacheHit
				}
				uncached := maxInt(0, req.EstPromptTokens-cachedTokens)

				estConcurrency := warmInst.InFlight + 1
				if busy && warmInst.InFlight > 0 {
					estConcurrency = warmInst.InFlight
				}
				prefillTPS, decodeTPS, coldLoadS := effectiveRates(recipe, warmInst, estConcurrency)

				queueWaitS := 0.0
				loadS := 0.0
				if warmInst.Status == types.InstanceStarting {
					elapsed := 0.0
					if !warmInst.LoadedAt.IsZero() && now.After(warmInst.LoadedAt) {
						elapsed = now.Sub(warmInst.LoadedAt).Seconds()
					}
					loadS = math.Max(1.0, coldLoadS-elapsed)
				} else if busy {
					if allowedSlots == 0 {
						ce.RejectReason = "all slots reserved for interactive"
						allEvals = append(allEvals, evaluated{explain: ce})
						continue
					}
					queueWaitS = estimateQueueWaitS(warmInst, now, decodeTPS, estOut)
				}

				prefillS := float64(uncached) / prefillTPS
				decodeS := float64(estOut) / decodeTPS
				contentionS := 0.0
				if routingMode == types.RoutingModeThroughput && warmInst.Status == types.InstanceReady && warmInst.InFlight > 0 {
					// Account for marginal slowdown inflicted on already-running turns on this instance.
					// Keep score strictly monotonic across busy transitions so a full instance never scores
					// better than one with free slots.
					curConc := warmInst.InFlight
					if busy && curConc > 1 {
						curConc = warmInst.InFlight - 1
					}
					_, curDecTPS, _ := effectiveRates(recipe, warmInst, curConc)
					if curDecTPS > 1 && decodeTPS > 1 && decodeTPS < curDecTPS {
						deltaPerTurn := float64(estOut) * (1.0/decodeTPS - 1.0/curDecTPS)
						if deltaPerTurn > 0 {
							contentionS += float64(curConc) * deltaPerTurn
						}
					}
					// For fresh uncached turns, spread across idle/less-loaded nodes before stacking slots or queuing.
					if cachedTokens == 0 {
						loadDepth := warmInst.InFlight + warmInst.QueuedWaiting
						contentionS += float64(loadDepth) * 4.0
					}
				}
				total := queueWaitS + loadS + prefillS + decodeS + contentionS - qualityBonus

				ce.Eligible = true
				ce.Busy = busy
				ce.CachedTokens = cachedTokens
				ce.UncachedTokens = uncached
				ce.QueueWaitS = round2(queueWaitS)
				ce.LoadS = round2(loadS)
				ce.PrefillS = round2(prefillS)
				ce.DecodeS = round2(decodeS)
				ce.ContentionS = round2(contentionS)
				ce.QualityBonusS = round2(qualityBonus)
				ce.TotalScoreS = round2(total)
				ce.AssignedGPUs = append([]string(nil), warmInst.AllocatedGPUs...)

				ev := evaluated{
					explain:      ce,
					node:         node,
					recipe:       recipe,
					inst:         warmInst,
					qualityRank:  rank,
					immediate:    !busy,
					warmFallback: !busy,
				}
				allEvals = append(allEvals, ev)
				eligible = append(eligible, ev)
				continue
			}

			// --- Branch B: Cold Recipe ---
			// External recipes are managed outside Tarmac and cannot be cold-started.
			if recipe.Lifecycle.Driver == "external" {
				ce.RejectReason = "external recipe is not running"
				transientReasons = append(transientReasons, fmt.Sprintf("%s/%s: %s", node.ID, rName, ce.RejectReason))
				allEvals = append(allEvals, evaluated{explain: ce})
				continue
			}
			// Check if already reserved by a pending start on this node (singleflight).
			for _, res := range node.PendingReservations {
				if res.Recipe == rName {
					slots := recipe.Capabilities.EffectiveSlots()
					estConc := minInt(slots, res.QueuedWaiting+1)
					prefillTPS, decodeTPS, coldLoadS := effectiveRates(recipe, nil, estConc)
					elapsed := 0.0
					if now.After(res.CreatedAt) {
						elapsed = now.Sub(res.CreatedAt).Seconds()
					}
					loadS := math.Max(1.0, coldLoadS-elapsed)
					effLoadS := loadS / coldAmortize
					queueWaitS := 0.0
					if res.QueuedWaiting >= slots {
						waves := res.QueuedWaiting / slots
						turnS := math.Max(5.0, float64(estOut)/decodeTPS)
						queueWaitS = float64(waves) * turnS
					}
					contentionS := 0.0
					if routingMode == types.RoutingModeThroughput && res.QueuedWaiting > 0 && res.QueuedWaiting < slots {
						_, curDecTPS, _ := effectiveRates(recipe, nil, res.QueuedWaiting)
						if curDecTPS > 1 && decodeTPS > 1 && decodeTPS < curDecTPS {
							if d := float64(estOut) * (1.0/decodeTPS - 1.0/curDecTPS); d > 0 {
								contentionS += float64(res.QueuedWaiting) * d
							}
						}
						contentionS += float64(res.QueuedWaiting) * 4.0
					}
					prefillS := float64(req.EstPromptTokens) / prefillTPS
					decodeS := float64(estOut) / decodeTPS
					total := queueWaitS + effLoadS + prefillS + decodeS + contentionS - qualityBonus

					ce.Eligible = true
					ce.Busy = true
					ce.UncachedTokens = req.EstPromptTokens
					ce.QueueWaitS = round2(queueWaitS)
					ce.LoadS = round2(loadS)
					ce.PrefillS = round2(prefillS)
					ce.DecodeS = round2(decodeS)
					ce.ContentionS = round2(contentionS)
					ce.QualityBonusS = round2(qualityBonus)
					ce.TotalScoreS = round2(total)
					ce.AssignedGPUs = append([]string(nil), res.GPUs...)

					ev := evaluated{
						explain:     ce,
						node:        node,
						recipe:      recipe,
						qualityRank: rank,
						immediate:   false,
					}
					allEvals = append(allEvals, ev)
					eligible = append(eligible, ev)
					goto nextRecipe
				}
			}

			{
				placement := findColdPlacement(node, recipe, now, pol)
				if !placement.OK {
					ce.RejectReason = placement.Reason
					// Track lease wait if blocked by an active lease so we can queue vs fail-fast accurately.
					for _, l := range node.Leases {
						if l.Active {
							hasLeaseBlock = true
							if l.EstRemaining > 0 && l.EstRemaining.Seconds() < minLeaseWaitS {
								minLeaseWaitS = l.EstRemaining.Seconds()
							}
						}
					}
					if placement.BusyBlocked {
						hasBusyBlock = true
						_, _, coldS := effectiveRates(recipe, nil, 1)
						waitEst := placement.BusyWaitS + coldS
						if waitEst < minBusyWaitS {
							minBusyWaitS = waitEst
						}
					} else if placement.TransientBlocked {
						transientReasons = append(transientReasons, fmt.Sprintf("%s/%s: %s", node.ID, rName, placement.Reason))
					}
					allEvals = append(allEvals, evaluated{explain: ce})
					continue
				}

				prefillTPS, decodeTPS, coldLoadS := effectiveRates(recipe, nil, 1)
				prefillS := float64(req.EstPromptTokens) / prefillTPS
				decodeS := float64(estOut) / decodeTPS
				effLoadS := coldLoadS / coldAmortize
				total := effLoadS + prefillS + decodeS + placement.EvictCostS - qualityBonus

				ce.Eligible = true
				ce.Warm = false
				ce.Busy = false
				ce.UncachedTokens = req.EstPromptTokens
				ce.LoadS = round2(coldLoadS)
				ce.PrefillS = round2(prefillS)
				ce.DecodeS = round2(decodeS)
				ce.EvictCostS = round2(placement.EvictCostS)
				ce.QualityBonusS = round2(qualityBonus)
				ce.TotalScoreS = round2(total)
				ce.EvictVictims = placement.EvictVictims
				ce.AssignedGPUs = placement.AssignedGPUs

				ev := evaluated{
					explain:     ce,
					node:        node,
					recipe:      recipe,
					qualityRank: rank,
					immediate:   true,
				}
				allEvals = append(allEvals, ev)
				eligible = append(eligible, ev)
			}
		nextRecipe:
		}
	}

	// Build explain candidate list.
	explain.Candidates = make([]types.CandidateExplain, len(allEvals))
	for i, e := range allEvals {
		explain.Candidates[i] = e.explain
	}

	// No eligible candidates at all.
	if len(eligible) == 0 {
		if hasLeaseBlock {
			if req.MaxWait > 0 && !math.IsInf(minLeaseWaitS, 1) && minLeaseWaitS > req.MaxWait.Seconds() {
				explain.Action = types.ActionReject
				explain.Reason = fmt.Sprintf("all viable nodes leased (min remaining %.0fs > max_wait %.0fs)", minLeaseWaitS, req.MaxWait.Seconds())
				return types.Plan{
					RequestID:    req.ID,
					Action:       types.ActionReject,
					RejectCode:   503,
					RejectReason: explain.Reason,
					Explain:      explain,
				}
			}
			explain.Action = types.ActionQueue
			explain.Reason = "all viable nodes currently leased; queued"
			return types.Plan{
				RequestID: req.ID,
				Action:    types.ActionQueue,
				Explain:   explain,
			}
		}
		if hasBusyBlock {
			if req.MaxWait > 0 && !math.IsInf(minBusyWaitS, 1) && minBusyWaitS > req.MaxWait.Seconds() {
				explain.Action = types.ActionReject
				explain.Reason = fmt.Sprintf("all viable GPUs busy with another recipe (est wait %.0fs > max_wait %.0fs)", minBusyWaitS, req.MaxWait.Seconds())
				return types.Plan{
					RequestID:    req.ID,
					Action:       types.ActionReject,
					RejectCode:   503,
					RejectReason: explain.Reason,
					Explain:      explain,
				}
			}
			explain.Action = types.ActionQueue
			explain.Reason = "all viable GPUs temporarily busy with another model/recipe; queued"
			return types.Plan{
				RequestID: req.ID,
				Action:    types.ActionQueue,
				Explain:   explain,
			}
		}
		if len(startFailReasons) > 0 {
			explain.Action = types.ActionReject
			explain.Reason = "backend start failed: " + strings.Join(startFailReasons, "; ")
			return types.Plan{
				RequestID:    req.ID,
				Action:       types.ActionReject,
				RejectCode:   503,
				RejectReason: explain.Reason,
				Explain:      explain,
			}
		}
		if len(transientReasons) > 0 {
			explain.Action = types.ActionReject
			explain.Reason = "no backend currently available: " + strings.Join(transientReasons, "; ")
			return types.Plan{
				RequestID:    req.ID,
				Action:       types.ActionReject,
				RejectCode:   503,
				RejectReason: explain.Reason,
				Explain:      explain,
			}
		}
		explain.Action = types.ActionReject
		explain.Reason = "no eligible node/recipe satisfies hard constraints"
		if len(allEvals) > 0 {
			var notes []string
			for _, ev := range allEvals {
				if ev.explain.RejectReason != "" {
					notes = append(notes, fmt.Sprintf("%s/%s: %s", ev.explain.NodeID, ev.explain.Recipe, ev.explain.RejectReason))
				}
				if len(notes) >= 3 {
					break
				}
			}
			if len(notes) > 0 {
				explain.Reason += " (" + strings.Join(notes, "; ") + ")"
			}
		}
		return types.Plan{
			RequestID:    req.ID,
			Action:       types.ActionReject,
			RejectCode:   422,
			RejectReason: explain.Reason,
			Explain:      explain,
		}
	}

	// Sort eligible candidates by TotalScoreS ascending (tie-break: warm first, higher quality rank, stable node/recipe).
	sort.Slice(eligible, func(i, j int) bool {
		if eligible[i].explain.TotalScoreS != eligible[j].explain.TotalScoreS {
			return eligible[i].explain.TotalScoreS < eligible[j].explain.TotalScoreS
		}
		if eligible[i].explain.Warm != eligible[j].explain.Warm {
			return eligible[i].explain.Warm
		}
		if eligible[i].qualityRank != eligible[j].qualityRank {
			return eligible[i].qualityRank < eligible[j].qualityRank
		}
		if eligible[i].explain.NodeID != eligible[j].explain.NodeID {
			return eligible[i].explain.NodeID < eligible[j].explain.NodeID
		}
		return eligible[i].explain.Recipe < eligible[j].explain.Recipe
	})

	chosen := eligible[0]

	// Apply sticky hysteresis: if the session's sticky warm instance is eligible and the best alternative
	// does not beat it by BOTH >= StickyHysteresisPct AND >= StickyHysteresisS, keep the sticky instance.
	if hasSticky {
		for _, cand := range eligible {
			if cand.inst != nil && cand.inst.ID == stickyBinding.InstanceID && cand.node.ID == stickyBinding.NodeID {
				if chosen.inst == nil || chosen.inst.ID != cand.inst.ID {
					stickyScore := cand.explain.TotalScoreS
					bestScore := chosen.explain.TotalScoreS
					absGain := stickyScore - bestScore
					relThreshold := stickyScore * (1.0 - pol.StickyHysteresisPct)
					if !(bestScore < relThreshold && absGain >= pol.StickyHysteresisS) {
						chosen = cand
						explain.StickyKept = true
					}
				}
				break
			}
		}
	}

	// Respect MaxWait if chosen requires queuing or waiting longer than allowed.
	if !chosen.immediate && req.MaxWait > 0 {
		waitS := chosen.explain.QueueWaitS + chosen.explain.LoadS
		if waitS > req.MaxWait.Seconds() {
			explain.Action = types.ActionReject
			explain.Reason = fmt.Sprintf("estimated wait %.1fs exceeds max_wait %.1fs", waitS, req.MaxWait.Seconds())
			return types.Plan{
				RequestID:    req.ID,
				Action:       types.ActionReject,
				RejectCode:   503,
				RejectReason: explain.Reason,
				Explain:      explain,
			}
		}
	}

	plan := types.Plan{
		RequestID:     req.ID,
		TargetNodeID:  chosen.node.ID,
		TargetRecipe:  chosen.recipe.Name,
		AssignedGPUs:  chosen.explain.AssignedGPUs,
		AssignedRAMGB: chosen.recipe.Requires.RAMGB,
	}

	if !chosen.immediate {
		// Best overall choice is to wait for a busy warm/starting slot (e.g., 6s queue beats 45s prompt re-read).
		plan.Action = types.ActionQueue
		if chosen.inst != nil {
			plan.TargetInstanceID = chosen.inst.ID
		}
		explain.Action = types.ActionQueue
		explain.ChosenNode = chosen.node.ID
		explain.ChosenRecipe = chosen.recipe.Name
		explain.Reason = fmt.Sprintf("queued for busy optimal candidate %s/%s (score %.1fs)", chosen.node.ID, chosen.recipe.Name, chosen.explain.TotalScoreS)
		plan.Explain = explain
		return plan
	}

	planSpeculativeWarmup := func() *types.WarmupPlan {
		if !pol.SpeculativeWarmup {
			return nil
		}
		for _, cand := range eligible {
			if cand.inst != nil || cand.explain.Warm || !cand.immediate {
				continue
			}
			if cand.node.ID == chosen.node.ID {
				continue // never double-book GPUs on the same node as the chosen placement
			}
			if len(cand.explain.EvictVictims) > 0 {
				continue // free-capacity only, never evicts
			}
			if cand.qualityRank >= chosen.qualityRank {
				continue // only warm strictly higher-ranked optimal placements
			}
			wKey := warmupKey(cand.node.ID, cand.recipe.Name)
			if last, ok := st.WarmupLastAt[wKey]; ok && now.Sub(last).Seconds() < pol.WarmupCooldownS {
				continue
			}
			return &types.WarmupPlan{
				NodeID:       cand.node.ID,
				Recipe:       cand.recipe.Name,
				AssignedGPUs: cand.explain.AssignedGPUs,
				RAMGB:        cand.recipe.Requires.RAMGB,
			}
		}
		return nil
	}

	if chosen.inst != nil && chosen.explain.Warm {
		// Route immediately to warm instance.
		plan.Action = types.ActionRoute
		plan.TargetInstanceID = chosen.inst.ID
		explain.Action = types.ActionRoute
		explain.ChosenNode = chosen.node.ID
		explain.ChosenRecipe = chosen.recipe.Name
		explain.Reason = fmt.Sprintf("routed to warm %s/%s (score %.1fs, cached %d tok)", chosen.node.ID, chosen.recipe.Name, chosen.explain.TotalScoreS, chosen.explain.CachedTokens)
		plan.SpeculativeWarmup = planSpeculativeWarmup()
		plan.Explain = explain
		return plan
	}

	// Cold start (possibly with idle evictions).
	plan.Action = types.ActionStartAndRoute
	plan.EvictInstances = chosen.explain.EvictVictims
	plan.SpeculativeWarmup = planSpeculativeWarmup()
	explain.Action = types.ActionStartAndRoute
	explain.ChosenNode = chosen.node.ID
	explain.ChosenRecipe = chosen.recipe.Name
	if len(plan.EvictInstances) > 0 {
		explain.Reason = fmt.Sprintf("starting %s/%s after evicting %v (score %.1fs)", chosen.node.ID, chosen.recipe.Name, plan.EvictInstances, chosen.explain.TotalScoreS)
	} else {
		explain.Reason = fmt.Sprintf("starting %s/%s on free capacity (score %.1fs)", chosen.node.ID, chosen.recipe.Name, chosen.explain.TotalScoreS)
	}
	plan.Explain = explain
	return plan
}

func estimateQueueWaitS(inst *types.InstanceState, now time.Time, decodeTPS float64, fallbackOut int) float64 {
	if decodeTPS <= 1 {
		decodeTPS = 25
	}
	defaultTurnS := math.Max(5.0, float64(fallbackOut)/decodeTPS)

	var rems []float64
	if len(inst.InFlightTurns) > 0 {
		rems = make([]float64, 0, len(inst.InFlightTurns))
		for _, turn := range inst.InFlightTurns {
			elapsed := 0.0
			if !turn.StartedAt.IsZero() && now.After(turn.StartedAt) {
				elapsed = now.Sub(turn.StartedAt).Seconds()
			}
			var rem float64
			if turn.EstTotalS > 0 && elapsed < turn.EstTotalS {
				rem = math.Max(2.0, turn.EstTotalS-elapsed)
			} else {
				// Turn overran its initial estimate (e.g. long reasoning tail); scale
				// remaining wait with elapsed time instead of assuming 0s.
				rem = math.Min(90.0, math.Max(defaultTurnS, elapsed*0.5))
			}
			rems = append(rems, rem)
		}
	} else if len(inst.InFlightEstRemainingS) > 0 {
		rems = make([]float64, 0, len(inst.InFlightEstRemainingS))
		for _, r := range inst.InFlightEstRemainingS {
			if r > 0 {
				rems = append(rems, r)
			}
		}
	}

	if len(rems) == 0 {
		base := math.Max(2.0, float64(fallbackOut)/decodeTPS*0.5)
		if inst.QueuedWaiting > 0 {
			return base + float64(inst.QueuedWaiting)*defaultTurnS
		}
		return base
	}

	sort.Float64s(rems)
	pos := maxInt(0, inst.QueuedWaiting)
	wave := pos / len(rems)
	idx := pos % len(rems)
	if wave == 0 {
		return rems[idx]
	}
	avgRem := 0.0
	for _, r := range rems {
		avgRem += r
	}
	avgRem /= float64(len(rems))
	return rems[idx] + float64(wave)*math.Max(defaultTurnS, avgRem)
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}
