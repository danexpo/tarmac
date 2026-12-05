package proxy

import (
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/config"
)

type fakeClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}

func newTestLimiter(start time.Time) (*RateLimiter, *fakeClock) {
	clk := &fakeClock{t: start}
	l := NewRateLimiter()
	l.Now = clk.Now
	return l, clk
}

func mustAllow(t *testing.T, l *RateLimiter, key string, spec *config.RateLimitSpec, est int) Decision {
	t.Helper()
	d, err := l.Allow(key, spec, est, time.Time{})
	if err != nil {
		t.Fatalf("Allow: %v", err)
	}
	return d
}

func TestRateLimiterUnlimited(t *testing.T) {
	l, _ := newTestLimiter(time.Date(2026, 12, 5, 12, 0, 0, 0, time.UTC))
	for _, spec := range []*config.RateLimitSpec{nil, {}} {
		for i := 0; i < 1000; i++ {
			d := mustAllow(t, l, "k", spec, 1_000_000)
			if !d.Allowed || d.RemainingRPM != -1 || d.RemainingDailyTokens != -1 {
				t.Fatalf("unlimited spec %+v denied or reported limits: %+v", spec, d)
			}
		}
	}
	if _, err := l.Allow("", nil, 0, time.Time{}); err == nil {
		t.Fatal("expected error for empty key name")
	}
	if _, err := l.Allow("k", &config.RateLimitSpec{TokensPerMinute: -1}, 0, time.Time{}); err == nil {
		t.Fatal("expected error for negative limit")
	}
}

func TestRateLimiterRPMSlidingWindow(t *testing.T) {
	l, clk := newTestLimiter(time.Date(2026, 12, 5, 12, 0, 0, 0, time.UTC))
	spec := &config.RateLimitSpec{RequestsPerMinute: 3}

	for i := 0; i < 3; i++ {
		d := mustAllow(t, l, "k", spec, 0)
		if !d.Allowed || d.RemainingRPM != 2-i {
			t.Fatalf("request %d: %+v", i, d)
		}
		clk.Advance(10 * time.Second) // requests at t=0,10,20
	}
	// t=30: window full; oldest (t=0) expires at t=60 -> retry in 30s.
	d := mustAllow(t, l, "k", spec, 0)
	if d.Allowed || d.RetryAfterS != 30 || d.RemainingRPM != 0 || !strings.Contains(d.Reason, "requests per minute") {
		t.Fatalf("expected RPM denial with 30s retry, got %+v", d)
	}
	// Other keys are independent.
	if d := mustAllow(t, l, "other", spec, 0); !d.Allowed {
		t.Fatalf("other key should be allowed: %+v", d)
	}
	// Denied requests do not consume the window: at t=60 the t=0 request expires exactly.
	clk.Advance(30 * time.Second)
	if d := mustAllow(t, l, "k", spec, 0); !d.Allowed || d.RemainingRPM != 0 {
		t.Fatalf("expected admission after oldest request expired, got %+v", d)
	}
	if d := mustAllow(t, l, "k", spec, 0); d.Allowed || d.RetryAfterS != 10 {
		t.Fatalf("expected denial until t=10 entry expires (10s), got %+v", d)
	}
	// After a full idle minute the window is empty again.
	clk.Advance(61 * time.Second)
	if d := mustAllow(t, l, "k", spec, 0); !d.Allowed || d.RemainingRPM != 2 {
		t.Fatalf("expected empty window after idle minute, got %+v", d)
	}
}

func TestRateLimiterTPMThrottling(t *testing.T) {
	l, clk := newTestLimiter(time.Date(2026, 12, 5, 12, 0, 0, 0, time.UTC))
	spec := &config.RateLimitSpec{TokensPerMinute: 1000}

	// An oversized first request is admitted into an empty window (never blocked forever).
	if d := mustAllow(t, l, "k", spec, 5000); !d.Allowed {
		t.Fatalf("oversized request into empty window should be allowed: %+v", d)
	}
	l.RecordTokens("k", 600, time.Time{}) // t=0
	clk.Advance(20 * time.Second)
	l.RecordTokens("k", 300, time.Time{}) // t=20, window=900

	if d := mustAllow(t, l, "k", spec, 100); !d.Allowed {
		t.Fatalf("900+100 fits exactly: %+v", d)
	}
	// 900 + 200 > 1000: freeing the t=0 event (600) is enough -> retry at t=60, i.e. 40s.
	d := mustAllow(t, l, "k", spec, 200)
	if d.Allowed || d.RetryAfterS != 40 || !strings.Contains(d.Reason, "tokens per minute") {
		t.Fatalf("expected TPM denial with 40s retry, got %+v", d)
	}
	// Measured usage beyond the limit blocks everything until it ages out.
	l.RecordTokens("k", 200, time.Time{}) // window=1100
	if d := mustAllow(t, l, "k", spec, 0); d.Allowed {
		t.Fatalf("window over limit must deny: %+v", d)
	}
	clk.Advance(41 * time.Second) // t=61: t=0 event gone, window=500
	if d := mustAllow(t, l, "k", spec, 400); !d.Allowed {
		t.Fatalf("expected admission after window slid: %+v", d)
	}
	clk.Advance(time.Minute)
	if d := mustAllow(t, l, "k", spec, 1000); !d.Allowed {
		t.Fatalf("expected admission in empty window: %+v", d)
	}
}

func TestRateLimiterDailyBudgetResetsAtUTCMidnight(t *testing.T) {
	// 23:59:30 UTC; a non-UTC zone must not change the day boundary.
	start := time.Date(2026, 12, 5, 23, 59, 30, 0, time.UTC).In(time.FixedZone("EST", -5*3600))
	l, clk := newTestLimiter(start)
	spec := &config.RateLimitSpec{DailyTokens: 1000}

	d := mustAllow(t, l, "k", spec, 10)
	if !d.Allowed || d.RemainingDailyTokens != 1000 {
		t.Fatalf("first request: %+v", d)
	}
	l.RecordTokens("k", 700, time.Time{})
	if d := mustAllow(t, l, "k", spec, 300); !d.Allowed || d.RemainingDailyTokens != 300 {
		t.Fatalf("700+300 fits: %+v", d)
	}
	l.RecordTokens("k", 350, time.Time{}) // 1050 > budget
	d = mustAllow(t, l, "k", spec, 1)
	if d.Allowed || d.RemainingDailyTokens != 0 || d.RetryAfterS != 30 || !strings.Contains(d.Reason, "daily token budget") {
		t.Fatalf("expected daily denial retrying at midnight (30s), got %+v", d)
	}
	clk.Advance(29 * time.Second) // 23:59:59 still the same UTC day
	if d := mustAllow(t, l, "k", spec, 1); d.Allowed || d.RetryAfterS != 1 {
		t.Fatalf("expected denial 1s before midnight, got %+v", d)
	}
	clk.Advance(time.Second) // 00:00:00 UTC
	if d := mustAllow(t, l, "k", spec, 1); !d.Allowed || d.RemainingDailyTokens != 1000 {
		t.Fatalf("expected budget reset at 00:00 UTC, got %+v", d)
	}
}

func TestRateLimiterExplicitNowOverridesClock(t *testing.T) {
	l, _ := newTestLimiter(time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC))
	spec := &config.RateLimitSpec{RequestsPerMinute: 1}
	t0 := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	if d, _ := l.Allow("k", spec, 0, t0); !d.Allowed {
		t.Fatal("first request should be allowed")
	}
	if d, _ := l.Allow("k", spec, 0, t0.Add(59*time.Second)); d.Allowed || d.RetryAfterS != 1 {
		t.Fatalf("expected 1s retry, got %+v", d)
	}
	if d, _ := l.Allow("k", spec, 0, t0.Add(60*time.Second)); !d.Allowed {
		t.Fatal("expected admission after 60s")
	}
}

func TestRateLimiterConcurrentStress(t *testing.T) {
	l := NewRateLimiter() // wall clock: the whole test runs well within one minute
	const goroutines = 20
	const perG = 50
	spec := &config.RateLimitSpec{RequestsPerMinute: 300, TokensPerMinute: 1 << 30, DailyTokens: 1 << 30}

	var wg sync.WaitGroup
	var mu sync.Mutex
	allowed := 0
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			key := "shared"
			if g%4 == 0 {
				key = "solo"
			}
			for i := 0; i < perG; i++ {
				d, err := l.Allow(key, spec, 10, time.Time{})
				if err != nil {
					t.Error(err)
					return
				}
				if d.Allowed && key == "shared" {
					mu.Lock()
					allowed++
					mu.Unlock()
				}
				l.RecordTokens(key, 7, time.Time{})
			}
		}(g)
	}
	wg.Wait()

	// 15 goroutines x 50 = 750 attempts on "shared"; exactly the RPM limit may pass.
	if allowed != spec.RequestsPerMinute {
		t.Fatalf("shared key admitted %d requests, want exactly %d", allowed, spec.RequestsPerMinute)
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if got := l.keys["shared"].dayTokens; got != 15*perG*7 {
		t.Fatalf("shared daily tokens = %d, want %d", got, 15*perG*7)
	}
	if got := l.keys["solo"].dayTokens; got != 5*perG*7 {
		t.Fatalf("solo daily tokens = %d, want %d", got, 5*perG*7)
	}
	if got := len(l.keys["solo"].requests); got != 5*perG {
		t.Fatalf("solo window requests = %d, want %d", got, 5*perG)
	}
}
