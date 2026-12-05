package proxy

import (
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/danexpo/tarmac/internal/config"
)

// rateWindow is the sliding window used for requests_per_minute and tokens_per_minute.
const rateWindow = time.Minute

// Decision is the outcome of a RateLimiter.Allow check.
type Decision struct {
	Allowed bool
	// RetryAfterS is the number of seconds until the request could be admitted (denials only).
	RetryAfterS int
	// Reason explains a denial.
	Reason string
	// RemainingRPM is the number of requests left in the current window after this one,
	// or -1 when requests_per_minute is unlimited.
	RemainingRPM int
	// RemainingDailyTokens is the token budget left today (UTC), or -1 when unlimited.
	RemainingDailyTokens int
}

type tokenEvent struct {
	at     time.Time
	tokens int
}

type keyUsage struct {
	requests  []time.Time  // admitted request times within the window, oldest first
	tokens    []tokenEvent // recorded token usage within the window, oldest first
	windowTok int          // sum of tokens[].tokens
	day       int64        // UTC day number (Unix days) dayTokens belongs to
	dayTokens int
}

// RateLimiter enforces per-API-key requests/tokens per minute (sliding 60 s window)
// and a daily token budget that resets at 00:00 UTC. It is safe for concurrent use.
//
// Allow admits or denies a request and counts it toward requests_per_minute. Tokens
// are charged only when RecordTokens reports measured usage on completion; Allow
// compares the request's estimated prompt size against what is left so a request
// that clearly cannot fit is refused up front. Because in-flight requests are not
// pre-charged, concurrent requests can overshoot a token limit by at most their own
// usage; the next request then waits until the window or day frees enough room.
type RateLimiter struct {
	// Now supplies the clock when a caller passes a zero time (tests inject a fake clock).
	Now func() time.Time

	mu   sync.Mutex
	keys map[string]*keyUsage
}

// NewRateLimiter returns an empty limiter using the wall clock.
func NewRateLimiter() *RateLimiter {
	return &RateLimiter{Now: time.Now, keys: make(map[string]*keyUsage)}
}

func (l *RateLimiter) now(t time.Time) time.Time {
	if !t.IsZero() {
		return t
	}
	if l.Now != nil {
		return l.Now()
	}
	return time.Now()
}

func utcDay(t time.Time) int64 {
	return t.UTC().Unix() / 86400
}

func secondsUntilUTCMidnight(t time.Time) int {
	u := t.UTC()
	next := time.Date(u.Year(), u.Month(), u.Day()+1, 0, 0, 0, 0, time.UTC)
	return ceilSeconds(next.Sub(u))
}

func ceilSeconds(d time.Duration) int {
	if d <= 0 {
		return 1
	}
	s := int((d + time.Second - 1) / time.Second)
	if s < 1 {
		s = 1
	}
	return s
}

// usageLocked returns the key's state with expired window entries pruned and the
// daily counter rolled over when the UTC day changed. l.mu must be held.
func (l *RateLimiter) usageLocked(keyName string, now time.Time) *keyUsage {
	if l.keys == nil {
		l.keys = make(map[string]*keyUsage)
	}
	u := l.keys[keyName]
	if u == nil {
		u = &keyUsage{day: utcDay(now)}
		l.keys[keyName] = u
	}
	cutoff := now.Add(-rateWindow)
	i := 0
	for i < len(u.requests) && !u.requests[i].After(cutoff) {
		i++
	}
	if i > 0 {
		u.requests = append(u.requests[:0], u.requests[i:]...)
	}
	j := 0
	for j < len(u.tokens) && !u.tokens[j].at.After(cutoff) {
		u.windowTok -= u.tokens[j].tokens
		j++
	}
	if j > 0 {
		u.tokens = append(u.tokens[:0], u.tokens[j:]...)
	}
	if d := utcDay(now); d != u.day {
		u.day = d
		u.dayTokens = 0
	}
	return u
}

// fits reports whether est more tokens fit under limit given used. A request larger
// than the whole limit is still admitted once nothing else is counted, so an
// oversized prompt is throttled instead of being refused forever.
func fits(used, est, limit int) bool {
	if used >= limit {
		return false
	}
	return used == 0 || used+est <= limit
}

// Allow decides whether keyName may start a request estimated at estTokens prompt
// tokens. A nil or all-zero spec always allows (remaining values are -1). An admitted
// request counts toward requests_per_minute immediately. A zero now uses l.Now.
func (l *RateLimiter) Allow(keyName string, spec *config.RateLimitSpec, estTokens int, now time.Time) (Decision, error) {
	if keyName == "" {
		return Decision{}, errors.New("rate limiter: empty key name")
	}
	if err := spec.Validate(); err != nil {
		return Decision{}, fmt.Errorf("rate limiter: key %q: %w", keyName, err)
	}
	unlimited := Decision{Allowed: true, RemainingRPM: -1, RemainingDailyTokens: -1}
	if !spec.Enabled() {
		return unlimited, nil
	}
	if estTokens < 0 {
		estTokens = 0
	}
	now = l.now(now)

	l.mu.Lock()
	defer l.mu.Unlock()
	u := l.usageLocked(keyName, now)

	dec := unlimited
	if spec.RequestsPerMinute > 0 {
		dec.RemainingRPM = max(0, spec.RequestsPerMinute-len(u.requests))
	}
	if spec.DailyTokens > 0 {
		dec.RemainingDailyTokens = max(0, spec.DailyTokens-u.dayTokens)
	}

	// Daily budget first: it has the longest retry horizon, so report it over shorter limits.
	if spec.DailyTokens > 0 && !fits(u.dayTokens, estTokens, spec.DailyTokens) {
		dec.Allowed = false
		dec.RetryAfterS = secondsUntilUTCMidnight(now)
		dec.Reason = fmt.Sprintf("daily token budget exhausted for key %q (%d/%d tokens used today, resets 00:00 UTC)",
			keyName, u.dayTokens, spec.DailyTokens)
		return dec, nil
	}
	if spec.RequestsPerMinute > 0 && len(u.requests) >= spec.RequestsPerMinute {
		dec.Allowed = false
		// The window frees a slot when the oldest request that must expire ages out.
		oldest := u.requests[len(u.requests)-spec.RequestsPerMinute]
		dec.RetryAfterS = ceilSeconds(oldest.Add(rateWindow).Sub(now))
		dec.Reason = fmt.Sprintf("rate limit exceeded for key %q: %d requests per minute", keyName, spec.RequestsPerMinute)
		return dec, nil
	}
	if spec.TokensPerMinute > 0 && !fits(u.windowTok, estTokens, spec.TokensPerMinute) {
		dec.Allowed = false
		used := u.windowTok
		retry := rateWindow
		for _, ev := range u.tokens {
			used -= ev.tokens
			if fits(used, estTokens, spec.TokensPerMinute) {
				retry = ev.at.Add(rateWindow).Sub(now)
				break
			}
		}
		dec.RetryAfterS = ceilSeconds(retry)
		dec.Reason = fmt.Sprintf("rate limit exceeded for key %q: %d tokens per minute (%d used in the last minute)",
			keyName, spec.TokensPerMinute, u.windowTok)
		return dec, nil
	}

	u.requests = append(u.requests, now)
	if spec.RequestsPerMinute > 0 {
		dec.RemainingRPM = max(0, spec.RequestsPerMinute-len(u.requests))
	}
	return dec, nil
}

// RecordTokens charges measured prompt+completion tokens to keyName's per-minute
// window and its UTC daily budget. Non-positive totals are ignored. A zero now uses l.Now.
func (l *RateLimiter) RecordTokens(keyName string, totalTokens int, now time.Time) {
	if keyName == "" || totalTokens <= 0 {
		return
	}
	now = l.now(now)
	l.mu.Lock()
	defer l.mu.Unlock()
	u := l.usageLocked(keyName, now)
	u.tokens = append(u.tokens, tokenEvent{at: now, tokens: totalTokens})
	u.windowTok += totalTokens
	u.dayTokens += totalTokens
}
