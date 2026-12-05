package gate

import (
	"context"
	"fmt"
	"hash/fnv"
	"math"
	"math/rand/v2"
	"strings"
	"time"
)

// Sizing constants for the context checks.
const (
	// ctxCharsPerToken is a deliberately conservative chars-per-token estimate for the
	// generated English/log text. Real BPE tokenizers usually land at ~3.8-4.5 chars per
	// token on this content, so the estimate errs toward FEWER real tokens than targeted,
	// which keeps the near-ceiling needle below the context limit.
	ctxCharsPerToken = 3.5

	cacheDocTokens        = 3000 // ~3K-token novel prefix for the cache check
	shortNeedleTokens     = 3000 // short needle probe size
	needleHeadroomTokens  = 1024 // headroom kept below the context ceiling
	needleMinCtxForLong   = 6144 // at or below this ceiling the long probe is skipped
	needlePromptOverhead  = 160  // instructions + question + template tokens around the haystack
	defaultNeedleCtx      = 16384
	defaultNeedlePct      = 0.75
	cacheMinTTFTForRatio  = 150.0 // ms; below this a TTFT ratio is noise
	cacheMinSpeedup       = 2.0
	cachePassPct          = 50.0
	cacheWarnPct          = 20.0
	contextCheckMaxTokens = 256
)

// ---------------------------------------------------------------------------
// Check 5: multi-turn prompt-cache reuse

// RunCacheCheck sends a novel ~3K-token prefix, then a second turn on the same sticky
// session, and verifies the backend reused the shared prefix (cached_tokens, or a TTFT
// speedup when the backend does not report cached tokens).
func RunCacheCheck(ctx context.Context, c *Client, opts Options) (res CheckResult) {
	start := time.Now()
	res = CheckResult{Name: CheckCache, Metrics: map[string]any{}}
	defer func() { res.DurationS = ctxRound(time.Since(start).Seconds(), 3) }()

	nonce := Nonce()
	sessionID := "tarmac-gate-cache-" + nonce
	system := fmt.Sprintf("Reference %s. You are an assistant reviewing the internal engineering notes below. "+
		"Follow the user's formatting instructions exactly.\n\n%s", nonce, buildFillerDoc("cache-"+nonce, cacheDocTokens))
	extra := func() map[string]any {
		return map[string]any{
			"temperature":          0,
			"max_tokens":           contextCheckMaxTokens,
			"chat_template_kwargs": map[string]any{"enable_thinking": false},
		}
	}

	msgs := []map[string]any{
		{"role": "system", "content": system},
		{"role": "user", "content": "Reply with the single word READY."},
	}
	r1, err := c.OpenAIChat(ctx, opts.Target, msgs, sessionID, extra())
	if err != nil {
		res.Status = StatusFail
		res.Summary = "turn 1 failed"
		res.Errors = append(res.Errors, "turn 1: "+err.Error())
		return res
	}
	reply := strings.TrimSpace(r1.Content)
	if reply == "" {
		reply = "READY"
	}
	msgs2 := append(append([]map[string]any{}, msgs...),
		map[string]any{"role": "assistant", "content": reply},
		map[string]any{"role": "user", "content": "Reply with the single word CONFIRMED."},
	)
	r2, err := c.OpenAIChat(ctx, opts.Target, msgs2, sessionID, extra())
	if err != nil {
		res.Status = StatusFail
		res.Summary = "turn 2 failed"
		res.Errors = append(res.Errors, "turn 2: "+err.Error())
		return res
	}

	prefill1 := r1.PrefillTPS
	if prefill1 == 0 && r1.PromptTokens > 0 && r1.TTFTMS > 0 {
		prefill1 = float64(r1.PromptTokens) / (r1.TTFTMS / 1000)
	}
	m := res.Metrics
	m["session_id"] = sessionID
	m["prompt_tokens_1"] = r1.PromptTokens
	m["cached_tokens_1"] = r1.CachedTokens
	m["prompt_tokens_2"] = r2.PromptTokens
	m["cached_tokens_2"] = r2.CachedTokens
	m["ttft_1_ms"] = ctxRound(r1.TTFTMS, 1)
	m["ttft_2_ms"] = ctxRound(r2.TTFTMS, 1)
	m["prefill_1_tps"] = ctxRound(prefill1, 1)
	speedup := 0.0
	if r2.TTFTMS > 0 {
		speedup = r1.TTFTMS / r2.TTFTMS
	}
	m["speedup_x"] = ctxRound(speedup, 2)

	if r1.Node != "" && r2.Node != "" && r1.Node != r2.Node {
		res.Warnings = append(res.Warnings, fmt.Sprintf("session stickiness broken: turn 1 ran on %q, turn 2 on %q", r1.Node, r2.Node))
	}
	if r1.PromptTokens > 0 && r1.CachedTokens > r1.PromptTokens/2 {
		res.Warnings = append(res.Warnings, fmt.Sprintf("turn 1 already had %d/%d cached tokens on a novel prefix; cache keying may ignore content", r1.CachedTokens, r1.PromptTokens))
	}

	if r2.CachedTokens > 0 && r1.PromptTokens > 0 {
		pct := math.Min(100, 100*float64(r2.CachedTokens)/float64(r1.PromptTokens))
		m["cache_hit_pct"] = ctxRound(pct, 1)
		m["cache_basis"] = "cached_tokens"
		detail := fmt.Sprintf("turn 2 reused %d/%d prefix tokens (%.1f%%), TTFT %.0f -> %.0f ms",
			r2.CachedTokens, r1.PromptTokens, pct, r1.TTFTMS, r2.TTFTMS)
		switch {
		case pct >= cachePassPct:
			res.Status = StatusPass
			res.Summary = detail
		case pct >= cacheWarnPct:
			res.Status = StatusWarn
			res.Summary = "partial prefix reuse: " + detail
		default:
			res.Status = StatusFail
			res.Summary = "prefix cache mostly missed (shared_prefix regression?): " + detail
		}
		return res
	}

	// Fallback: backend did not report cached tokens (or prompt tokens); judge by TTFT.
	m["cache_basis"] = "ttft"
	if r1.TTFTMS >= cacheMinTTFTForRatio && speedup >= cacheMinSpeedup {
		res.Status = StatusPass
		res.Summary = fmt.Sprintf("cached_tokens not reported; TTFT %.0f -> %.0f ms (%.1fx) indicates prefix reuse",
			r1.TTFTMS, r2.TTFTMS, speedup)
		res.Warnings = append(res.Warnings, "backend omits cached_tokens; verdict based on TTFT ratio")
		return res
	}
	res.Status = StatusFail
	if r1.TTFTMS < cacheMinTTFTForRatio {
		res.Summary = fmt.Sprintf("cached_tokens=0 and no TTFT speedup measurable (turn 1 TTFT %.0f ms < %.0f ms, ratio %.2fx)",
			r1.TTFTMS, cacheMinTTFTForRatio, speedup)
	} else {
		res.Summary = fmt.Sprintf("cached_tokens=0 and no TTFT speedup (%.0f -> %.0f ms, %.2fx < %.1fx): prefix cache not reused",
			r1.TTFTMS, r2.TTFTMS, speedup, cacheMinSpeedup)
	}
	return res
}

// ---------------------------------------------------------------------------
// Check 6: short + near-ceiling needle in a haystack

type needleProbe struct {
	target      int
	tokens      int // reported prompt tokens (estimate when the backend reports none)
	found       bool
	inReasoning bool
	prefillTPS  float64
	ttftMS      float64
	decodeTPS   float64
	depthPct    float64
	key         string
	content     string
	err         error
}

// needleSizes returns the short and long probe sizes and whether the long probe runs.
func needleSizes(opts Options) (short, long int, runLong bool, ctxTokens int) {
	ctxTokens = opts.ContextTokens
	if ctxTokens <= 0 {
		ctxTokens = defaultNeedleCtx
	}
	pct := opts.NeedleCeilingPct
	if pct <= 0 {
		pct = defaultNeedlePct
	}
	short = shortNeedleTokens
	if limit := ctxTokens - needleHeadroomTokens; short > limit {
		short = max(limit, 512)
	}
	long = int(float64(ctxTokens) * pct)
	if opts.MaxNeedleTokens > 0 && long > opts.MaxNeedleTokens {
		long = opts.MaxNeedleTokens
	}
	if limit := ctxTokens - needleHeadroomTokens; long > limit {
		long = limit
	}
	runLong = ctxTokens > needleMinCtxForLong && long > short
	if !runLong {
		long = 0
	}
	return short, long, runLong, ctxTokens
}

// RunNeedleCheck runs a ~3K-token and a near-ceiling needle-in-a-haystack probe on
// novel per-run haystacks and requires exact recall of the passkey in both.
func RunNeedleCheck(ctx context.Context, c *Client, opts Options) (res CheckResult) {
	start := time.Now()
	res = CheckResult{Name: CheckNeedle, Metrics: map[string]any{}}
	defer func() { res.DurationS = ctxRound(time.Since(start).Seconds(), 3) }()

	short, long, runLong, ctxTokens := needleSizes(opts)
	m := res.Metrics
	m["ctx_tokens"] = ctxTokens

	probes := []*needleProbe{runNeedleProbe(ctx, c, opts.Target, short)}
	sp := probes[0]
	m["short_target_tokens"] = short
	m["short_tokens"] = sp.tokens
	m["short_found"] = sp.found
	m["short_prefill_tps"] = ctxRound(sp.prefillTPS, 1)
	m["short_depth_pct"] = ctxRound(sp.depthPct, 1)
	if sp.ttftMS > 0 {
		m["ttft_ms"] = ctxRound(sp.ttftMS, 1)
	}
	if sp.decodeTPS > 0 {
		m["decode_tps"] = ctxRound(sp.decodeTPS, 1)
	}

	if runLong {
		lp := runNeedleProbe(ctx, c, opts.Target, long)
		probes = append(probes, lp)
		m["long_target_tokens"] = long
		m["long_tokens"] = lp.tokens
		m["long_found"] = lp.found
		m["long_prefill_tps"] = ctxRound(lp.prefillTPS, 1)
		m["long_ttft_ms"] = ctxRound(lp.ttftMS, 1)
		m["long_depth_pct"] = ctxRound(lp.depthPct, 1)
	} else {
		m["long_skipped"] = true
		res.Warnings = append(res.Warnings, fmt.Sprintf("near-ceiling probe skipped: context %d too small for a probe larger than the %d-token short probe", ctxTokens, short))
	}

	found := 0
	labels := []string{"short", "long"}
	for i, p := range probes {
		switch {
		case p.err != nil:
			res.Errors = append(res.Errors, fmt.Sprintf("%s needle (%d tokens): %v", labels[i], p.target, p.err))
		case !p.found:
			msg := fmt.Sprintf("%s needle (%d tokens): key %s not in reply %q", labels[i], p.tokens, p.key, oneLineCtx(p.content, 120))
			if p.inReasoning {
				msg += " (key appeared only in reasoning; reply was truncated or empty)"
			}
			res.Errors = append(res.Errors, msg)
		default:
			found++
		}
	}
	recall := 100 * float64(found) / float64(len(probes))
	m["recall_pct"] = recall

	if found == len(probes) {
		res.Status = StatusPass
		if runLong {
			res.Summary = fmt.Sprintf("exact recall at %d and %d tokens (long prefill %.0f tok/s)", sp.tokens, probes[1].tokens, probes[1].prefillTPS)
		} else {
			res.Summary = fmt.Sprintf("exact recall at %d tokens (long probe skipped)", sp.tokens)
		}
		return res
	}
	res.Status = StatusFail
	res.Summary = fmt.Sprintf("needle recall %.0f%% (%d/%d probes)", recall, found, len(probes))
	return res
}

func runNeedleProbe(ctx context.Context, c *Client, target Target, tokens int) *needleProbe {
	p := &needleProbe{target: tokens}
	sector := Nonce()
	p.key = "TARMAC-KEY-" + Nonce()
	needle := fmt.Sprintf("CRITICAL VERIFICATION RECORD: The vault passkey for sector %s is %s.", sector, p.key)
	hay, depth := buildHaystack("needle-"+Nonce(), max(tokens-needlePromptOverhead, 256), needle)
	p.depthPct = depth * 100

	msgs := []map[string]any{
		{"role": "system", "content": "You are a meticulous retrieval assistant. Answer only from the provided document."},
		{"role": "user", "content": "Below is a long operations document.\n\n<document>\n" + hay +
			"\n</document>\n\nQuestion: What is the vault passkey for sector " + sector +
			"? Reply with the passkey only, exactly as written."},
	}
	p.tokens = ctxEstimateTokens(hay) + needlePromptOverhead
	resp, err := c.OpenAIChat(ctx, target, msgs, "", map[string]any{
		"temperature":          0,
		"max_tokens":           contextCheckMaxTokens,
		"chat_template_kwargs": map[string]any{"enable_thinking": false},
	})
	if err != nil {
		p.err = err
		return p
	}
	if resp.PromptTokens > 0 {
		p.tokens = resp.PromptTokens
	}
	p.content = resp.Content
	p.ttftMS = resp.TTFTMS
	p.decodeTPS = resp.DecodeTPS
	p.prefillTPS = resp.PrefillTPS
	if p.prefillTPS == 0 && resp.PromptTokens > 0 && resp.TTFTMS > 0 {
		p.prefillTPS = float64(resp.PromptTokens) / (resp.TTFTMS / 1000)
	}
	upKey := strings.ToUpper(p.key)
	p.found = strings.Contains(strings.ToUpper(resp.Content), upKey)
	p.inReasoning = !p.found && strings.Contains(strings.ToUpper(resp.Reasoning), upKey)
	return p
}

// ---------------------------------------------------------------------------
// Novel per-run filler text

// ctxRNG returns a deterministic PRNG for seed (novelty comes from Nonce()-based seeds).
func ctxRNG(seed string) *rand.Rand {
	h := fnv.New64a()
	h.Write([]byte(seed))
	a := h.Sum64()
	h.Write([]byte{0x9e, 0x37})
	return rand.New(rand.NewPCG(a, h.Sum64()))
}

func ctxEstimateTokens(s string) int {
	return int(math.Ceil(float64(len(s)) / ctxCharsPerToken))
}

// buildFillerDoc returns ~targetTokens (estimated) of varied technical prose and log blocks.
func buildFillerDoc(seed string, targetTokens int) string {
	r := ctxRNG(seed)
	targetChars := int(float64(targetTokens) * ctxCharsPerToken)
	var b strings.Builder
	b.Grow(targetChars + 1024)
	for b.Len() < targetChars {
		if b.Len() > 0 {
			b.WriteString("\n\n")
		}
		if r.IntN(10) < 6 {
			writeProseParagraph(&b, r)
		} else {
			writeLogBlock(&b, r)
		}
	}
	return b.String()
}

// buildHaystack returns filler of ~targetTokens with needle inserted on its own line at a
// sentence/line boundary 45-55% deep. depth is the needle's actual fractional offset.
func buildHaystack(seed string, targetTokens int, needle string) (text string, depth float64) {
	doc := buildFillerDoc(seed, targetTokens)
	if needle == "" {
		return doc, 0
	}
	r := ctxRNG(seed + "#depth")
	want := 0.45 + 0.10*r.Float64()
	off := int(want * float64(len(doc)))
	ins := len(doc)
	for i := off; i < len(doc); i++ {
		if doc[i] == '\n' {
			ins = i + 1
			break
		}
		if doc[i] == '.' && i+1 < len(doc) && doc[i+1] == ' ' {
			ins = i + 2
			break
		}
	}
	text = doc[:ins] + "\n" + needle + "\n" + doc[ins:]
	return text, float64(ins) / float64(len(text))
}

var (
	fillSubsystems = []string{
		"the ingest pipeline", "the shard scheduler", "the replication controller", "the billing reconciler",
		"the edge cache", "the metrics aggregator", "the token bucket limiter", "the snapshot compactor",
		"the job dispatcher", "the schema migrator", "the authentication gateway", "the blob store",
		"the search indexer", "the telemetry exporter", "the config watcher", "the lease manager",
		"the image resizer", "the notification fan-out service", "the feature store", "the payment ledger",
	}
	fillComponents = []string{
		"ingest", "scheduler", "replicator", "reconciler", "edgecache", "aggregator", "limiter", "compactor",
		"dispatcher", "migrator", "authgw", "blobstore", "indexer", "exporter", "cfgwatch", "leasemgr",
	}
	fillRegions  = []string{"us-east", "us-west", "eu-central", "eu-north", "ap-south", "ap-northeast", "sa-east", "ca-central"}
	fillHardware = []string{"NVMe-backed", "ARM Graviton", "dual-socket EPYC", "Xeon Gold", "spinning-disk archive", "bare-metal GPU"}
	fillFlags    = []string{"adaptive_batching", "strict_ordering", "lazy_hydration", "tiered_eviction", "async_commit", "shadow_reads", "fast_failover", "warm_standby"}
	fillEnvVars  = []string{"SVC_TIMEOUT_S", "DRAIN_GRACE_S", "POOL_MAX_CONNS", "RETRY_BUDGET", "LOG_SAMPLE_RATE", "QUEUE_HIGH_WATER"}
	fillTeams    = []string{"the storage on-call rotation", "the platform channel", "the SRE pager", "the data reliability team", "the incident commander"}
	fillLevels   = []string{"INFO", "INFO", "INFO", "DEBUG", "WARN", "ERROR"}
)

func ctxPick(r *rand.Rand, xs []string) string { return xs[r.IntN(len(xs))] }

var fillSentences = []func(r *rand.Rand) string{
	func(r *rand.Rand) string {
		return fmt.Sprintf("During the %s rollout, %s began reporting p99 latency of %d ms, up from a baseline of %d ms.",
			ctxPick(r, fillRegions), ctxPick(r, fillSubsystems), 180+r.IntN(900), 20+r.IntN(140))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("Engineers traced the regression to a lock held across %s while %s flushed its write-ahead log.",
			ctxPick(r, fillSubsystems), ctxPick(r, fillSubsystems))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("A follow-up change capped the retry budget at %d attempts with jittered backoff starting at %d ms.",
			2+r.IntN(9), 25+r.IntN(400))
	},
	func(r *rand.Rand) string {
		s := ctxPick(r, fillSubsystems)
		return fmt.Sprintf("%s%s now batches up to %d records per commit, which cut fsync calls by roughly %d percent.",
			strings.ToUpper(s[:1]), s[1:], 64<<r.IntN(6), 15+r.IntN(70))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("The on-call runbook recommends draining %s before rotating certificates in %s.",
			ctxPick(r, fillSubsystems), ctxPick(r, fillRegions))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("Load tests at %d requests per second showed %s saturating at %d percent CPU on %s nodes.",
			1000*(2+r.IntN(80)), ctxPick(r, fillSubsystems), 55+r.IntN(45), ctxPick(r, fillHardware))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("Memory profiles of %s revealed %d MiB of retained buffers that were released only after compaction.",
			ctxPick(r, fillSubsystems), 32+r.IntN(2000))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("To avoid thundering herds, %s staggers its health probes by up to %d seconds.",
			ctxPick(r, fillSubsystems), 2+r.IntN(40))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("The design review concluded that %s should own idempotency keys instead of %s.",
			ctxPick(r, fillSubsystems), ctxPick(r, fillSubsystems))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("Version %d.%d.%d of %s introduced a feature flag named %s that defaults to off.",
			1+r.IntN(6), r.IntN(30), r.IntN(20), ctxPick(r, fillSubsystems), ctxPick(r, fillFlags))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("Dashboards for %s graph queue depth, consumer lag, and error ratio over %d-minute windows.",
			ctxPick(r, fillSubsystems), []int{1, 5, 10, 15, 30}[r.IntN(5)])
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("When %s loses quorum, it falls back to read-only mode and pages %s.",
			ctxPick(r, fillSubsystems), ctxPick(r, fillTeams))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("Postmortem PM-%d listed %d contributing factors, the largest being an untested failover path in %s.",
			100+r.IntN(900), 2+r.IntN(4), ctxPick(r, fillSubsystems))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("Benchmarks on %s hardware measured %d.%d GB/s sequential reads and %d thousand random IOPS.",
			ctxPick(r, fillHardware), 1+r.IntN(12), r.IntN(10), 50+r.IntN(900))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("Operators can override the default timeout of %d seconds through the %s environment variable.",
			5+r.IntN(300), ctxPick(r, fillEnvVars))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("Canary analysis compared %s against the stable fleet in %s for %d minutes before promoting the build.",
			ctxPick(r, fillSubsystems), ctxPick(r, fillRegions), 10+r.IntN(110))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("Because %s and %s share a connection pool, a slow consumer in one can starve the other.",
			ctxPick(r, fillSubsystems), ctxPick(r, fillSubsystems))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("The migration plan moves %d percent of traffic per day and keeps a rollback window of %d hours.",
			5+r.IntN(30), 6+r.IntN(66))
	},
}

func writeProseParagraph(b *strings.Builder, r *rand.Rand) {
	n := 4 + r.IntN(4)
	for i := 0; i < n; i++ {
		if i > 0 {
			b.WriteByte(' ')
		}
		b.WriteString(fillSentences[r.IntN(len(fillSentences))](r))
	}
}

var fillLogMsgs = []func(r *rand.Rand) string{
	func(r *rand.Rand) string {
		return fmt.Sprintf("shard %d rebalanced in %d ms (queue depth %d)", r.IntN(256), 5+r.IntN(2000), r.IntN(500))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("lease renewed for worker-%d, ttl=%ds", r.IntN(64), 10+r.IntN(110))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("flushed %d entries to segment %06d (%d KiB)", 100+r.IntN(90000), r.IntN(999999), 4+r.IntN(65536))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("retrying upstream call to %s after %d ms (attempt %d/%d)", ctxPick(r, fillComponents), 50+r.IntN(5000), 1+r.IntN(4), 5)
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("checkpoint %d committed, lag=%d records", 1000+r.IntN(900000), r.IntN(20000))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("evicted %d cold keys from tier %d", 10+r.IntN(50000), 1+r.IntN(3))
	},
	func(r *rand.Rand) string {
		return fmt.Sprintf("request %08x completed status=%d bytes=%d dur=%dms", r.Uint32(), []int{200, 200, 200, 201, 204, 404, 429, 503}[r.IntN(8)], r.IntN(400000), 1+r.IntN(3000))
	},
	func(r *rand.Rand) string { return fmt.Sprintf("config reload applied, revision=%d", 100+r.IntN(90000)) },
	func(r *rand.Rand) string {
		return fmt.Sprintf("gc pause %d.%d ms, heap=%d MiB", r.IntN(80), r.IntN(10), 64+r.IntN(16000))
	},
	func(r *rand.Rand) string {
		hi := 16 << r.IntN(4)
		return fmt.Sprintf("connection pool %s at %d/%d", ctxPick(r, fillComponents), r.IntN(hi+1), hi)
	},
}

func writeLogBlock(b *strings.Builder, r *rand.Rand) {
	month, day := 1+r.IntN(12), 1+r.IntN(28)
	h, mi, s := r.IntN(24), r.IntN(60), r.IntN(60)
	n := 5 + r.IntN(5)
	for i := 0; i < n; i++ {
		if i > 0 {
			b.WriteByte('\n')
		}
		s += 1 + r.IntN(20)
		mi += s / 60
		s %= 60
		h += mi / 60
		mi %= 60
		h %= 24
		fmt.Fprintf(b, "2026-%02d-%02dT%02d:%02d:%02d.%03dZ %-5s %s: %s",
			month, day, h, mi, s, r.IntN(1000), ctxPick(r, fillLevels), ctxPick(r, fillComponents),
			fillLogMsgs[r.IntN(len(fillLogMsgs))](r))
	}
}

// ---------------------------------------------------------------------------
// small helpers (ctx-prefixed to avoid collisions with sibling files)

func ctxRound(v float64, places int) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0
	}
	p := math.Pow(10, float64(places))
	return math.Round(v*p) / p
}

func oneLineCtx(s string, maxLen int) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) > maxLen {
		return s[:maxLen] + "..."
	}
	return s
}
