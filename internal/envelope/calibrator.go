package envelope

import (
	"math"
	"sync"
)

// Byte-to-token ratio bounds (bytes of effective prompt text per engine token).
const (
	DefaultBytesPerToken = 3.6
	MinBytesPerToken     = 1.5
	MaxBytesPerToken     = 6.0

	defaultAlpha       = 0.3
	defaultMaxSessions = 4096
)

// RatioCalibrator tracks a per-session EWMA of effective prompt bytes per actual
// prompt token, so token estimates converge on each session's real tokenizer
// behaviour (code, CJK and JSON-heavy sessions differ a lot from prose).
//
// It is safe for concurrent use, and all methods are safe on a nil receiver
// (which behaves as an empty calibrator). Memory is bounded: once maxSessions
// sessions are tracked, the least recently touched one is dropped.
type RatioCalibrator struct {
	mu          sync.Mutex
	alpha       float64
	maxSessions int
	tick        uint64
	entries     map[string]*ratioEntry
}

type ratioEntry struct {
	ratio float64
	used  uint64
}

// NewRatioCalibrator returns a calibrator with EWMA alpha 0.3 tracking up to 4096 sessions.
func NewRatioCalibrator() *RatioCalibrator {
	return NewRatioCalibratorWith(defaultAlpha, defaultMaxSessions)
}

// NewRatioCalibratorWith returns a calibrator with a custom EWMA weight for new
// samples (clamped to (0, 1]) and session capacity (minimum 1).
func NewRatioCalibratorWith(alpha float64, maxSessions int) *RatioCalibrator {
	if !(alpha > 0) || alpha > 1 {
		alpha = defaultAlpha
	}
	if maxSessions < 1 {
		maxSessions = 1
	}
	return &RatioCalibrator{alpha: alpha, maxSessions: maxSessions, entries: make(map[string]*ratioEntry)}
}

func clampRatio(r float64) float64 {
	switch {
	case math.IsNaN(r):
		return DefaultBytesPerToken
	case r < MinBytesPerToken:
		return MinBytesPerToken
	case r > MaxBytesPerToken:
		return MaxBytesPerToken
	}
	return r
}

// Ratio returns the session's calibrated bytes-per-token ratio, or the default.
func (c *RatioCalibrator) Ratio(sessionKey string) float64 {
	if c == nil || sessionKey == "" {
		return DefaultBytesPerToken
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if e, ok := c.entries[sessionKey]; ok {
		c.tick++
		e.used = c.tick
		return e.ratio
	}
	return DefaultBytesPerToken
}

// Estimate converts effective text bytes into an estimated token count (rounded up).
func (c *RatioCalibrator) Estimate(sessionKey string, effectiveBytes int) int {
	if effectiveBytes <= 0 {
		return 0
	}
	// Small epsilon so float noise in the EWMA does not round an exact result up.
	return int(math.Ceil(float64(effectiveBytes)/c.Ratio(sessionKey) - 1e-9))
}

// Observe feeds one completed turn: effectiveBytes is the Measurement's
// EffectiveBytes and actualPromptTokens the engine's usage.prompt_tokens for the
// text portion (subtract MediaTokens per media part first, or use ObserveMeasured).
// The first observation for a session sets its ratio directly; later ones blend
// in via EWMA. Non-positive inputs are ignored.
func (c *RatioCalibrator) Observe(sessionKey string, effectiveBytes, actualPromptTokens int) {
	if c == nil || sessionKey == "" || effectiveBytes <= 0 || actualPromptTokens <= 0 {
		return
	}
	sample := clampRatio(float64(effectiveBytes) / float64(actualPromptTokens))
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.entries == nil {
		c.entries = make(map[string]*ratioEntry)
	}
	if c.alpha == 0 {
		c.alpha = defaultAlpha
	}
	if c.maxSessions == 0 {
		c.maxSessions = defaultMaxSessions
	}
	c.tick++
	if e, ok := c.entries[sessionKey]; ok {
		e.ratio = clampRatio(c.alpha*sample + (1-c.alpha)*e.ratio)
		e.used = c.tick
		return
	}
	if len(c.entries) >= c.maxSessions {
		c.evictOldestLocked()
	}
	c.entries[sessionKey] = &ratioEntry{ratio: sample, used: c.tick}
}

// ObserveMeasured is Observe for a request's Measurement and the engine's full
// prompt token count, removing the fixed media token allowance first.
func (c *RatioCalibrator) ObserveMeasured(sessionKey string, m Measurement, actualPromptTokens int) {
	c.Observe(sessionKey, m.EffectiveBytes, actualPromptTokens-m.MediaParts*MediaTokens)
}

// Forget drops a session's calibration.
func (c *RatioCalibrator) Forget(sessionKey string) {
	if c == nil {
		return
	}
	c.mu.Lock()
	delete(c.entries, sessionKey)
	c.mu.Unlock()
}

// Len reports how many sessions are tracked.
func (c *RatioCalibrator) Len() int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.entries)
}

func (c *RatioCalibrator) evictOldestLocked() {
	var oldestKey string
	var oldest uint64 = math.MaxUint64
	for k, e := range c.entries {
		if e.used < oldest {
			oldest, oldestKey = e.used, k
		}
	}
	delete(c.entries, oldestKey)
}
