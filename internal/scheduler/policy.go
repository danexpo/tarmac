package scheduler

import (
	"math"

	"github.com/danexpo/tarmac/internal/types"
)

// Policy controls scheduling thresholds, decay constants, and QoS tuning.
type Policy struct {
	// EvictDecayTauS is the exponential decay time constant (seconds) for cached-KV eviction cost.
	EvictDecayTauS float64
	// EvictFloorS is the minimum eviction penalty (seconds) for recently active (<30s) instances.
	EvictFloorS float64
	// QualityStepS is the equivalent-seconds bonus per quality_order rank step (breaks near-ties toward better quant).
	QualityStepS float64
	// StickyHysteresisPct is the fractional score improvement required to leave a sticky warm instance (e.g. 0.20 = 20%).
	StickyHysteresisPct float64
	// StickyHysteresisS is the absolute score improvement (seconds) required to leave a sticky warm instance.
	StickyHysteresisS float64
	// ContextGreyZoneFactor allows requests up to this factor of recipe.Context through to let the engine decide.
	ContextGreyZoneFactor float64
	// SpeculativeWarmup enables free-capacity-only background warmup of a better cold recipe when serving on a warm fallback.
	SpeculativeWarmup bool
	// WarmupCooldownS is the minimum time between speculative warmup attempts for the same (node, recipe).
	WarmupCooldownS float64
	// WarmupUnusedTTLS is how long an unused speculative warmup stays loaded before unloading.
	WarmupUnusedTTLS float64
	// QueueAgingPerSec adds effective priority points per second waited in the global queue to prevent batch starvation.
	QueueAgingPerSec float64
	// EWMAAlpha controls smoothing of observed prefill/decode/output rates.
	EWMAAlpha float64
	// DefaultOutputTokens seeds T_out when a session has no observed output history yet.
	DefaultOutputTokens map[types.Priority]int
	// RoutingMode controls default scheduling strategy: "balanced" (quality-weighted latency)
	// or "throughput" (maximize aggregate fleet T/S across all eligible quants/nodes).
	RoutingMode types.RoutingMode
	// ThroughputColdAmortize divides cold-start load time by this factor for multi-turn
	// agent/batch sessions in throughput mode when warm nodes already carry load.
	ThroughputColdAmortize float64
	// StartFailureCooldownS is how long a (node, recipe) that just failed to cold-start
	// is skipped by the scheduler so queued requests fail over or fail fast instead of
	// looping on immediate retries. Cleared early if the recipe changes or starts cleanly.
	StartFailureCooldownS float64
}

// DefaultPolicy returns sensible v1 defaults aligned with DESIGN.md v0.2.
func DefaultPolicy() Policy {
	return Policy{
		EvictDecayTauS:         300.0,
		EvictFloorS:            10.0,
		QualityStepS:           3.0,
		StickyHysteresisPct:    0.20,
		StickyHysteresisS:      5.0,
		ContextGreyZoneFactor:  1.15,
		SpeculativeWarmup:      true,
		WarmupCooldownS:        180.0,
		WarmupUnusedTTLS:       300.0,
		QueueAgingPerSec:       0.5,
		EWMAAlpha:              0.30,
		RoutingMode:            types.RoutingModeBalanced,
		ThroughputColdAmortize: 3.0,
		StartFailureCooldownS:  15.0,
		DefaultOutputTokens: map[types.Priority]int{
			types.PriorityInteractive: 400,
			types.PriorityAgent:       700,
			types.PriorityBatch:       600,
		},
	}
}

func (p Policy) defaultOutputFor(prio types.Priority) int {
	if v, ok := p.DefaultOutputTokens[prio]; ok && v > 0 {
		return v
	}
	return 512
}

func (p Policy) decay(idleSeconds float64) float64 {
	if idleSeconds <= 0 {
		return 1.0
	}
	tau := p.EvictDecayTauS
	if tau <= 0 {
		tau = 300.0
	}
	return math.Exp(-idleSeconds / tau)
}
