package gate

import (
	"context"
	"fmt"
	"math"
	"strings"
	"time"
)

// Parity thresholds.
const (
	parityKLDPass      = 0.15
	parityKLDWarn      = 0.35
	parityTop1Pass     = 80.0
	parityTop1Warn     = 65.0
	parityExactPass    = 80.0
	parityPrefixPass   = 75.0
	parityAgreeWarn    = 50.0
	parityLogprobFloor = 1e-6
	parityMaxTokens    = 96
	parityTopLogprobs  = 5
)

// parityPrompts is the curated deterministic battery. Each exercises a different
// failure mode: arithmetic, structured output, code repair, extraction, and free-form
// multi-token explanation (sensitive to distribution drift).
var parityPrompts = []string{
	"Compute 47 * 23, then add 119 to the product. Reply in exactly this form: product=<n>; final=<n>",
	`Return only a compact JSON object with keys "name" (the string "orbit"), "version" (the integer 3) and "tags" (an array containing the strings "fast" and "safe"). No prose, no code fences.`,
	"Fix the bug in this Python one-liner so it returns the sum of the even numbers in xs. Reply with only the corrected code.\nsum(x for x in xs if x % 2 == 1)",
	`Classify the sentiment of this review as POSITIVE, NEGATIVE or MIXED and extract the product name. Reply exactly as: <label> | <product>` + "\nReview: \"The Lumetra X2 headphones sound great, but the battery died after a week.\"",
	"In two sentences, explain what this Go code does:\nfor i, v := range s { if v == target { return i } }\nreturn -1",
}

// ComputeLogprobParity compares per-position top-k distributions of a reference and a
// candidate greedy generation. Positions are aligned from 0 and compared up to and
// including the first position where the generated tokens differ (after that the two
// sides condition on different prefixes, so their distributions are not comparable).
// It returns the mean forward KL(P_ref || P_cand) over the union of each position's
// top-k tokens (missing tokens floored at 1e-6, both sides renormalized), the
// percentage of compared positions whose generated (top-1) tokens agree, and the
// number of positions compared.
func ComputeLogprobParity(ref, cand []TokenLogprob) (meanKLD float64, top1AgreePct float64, compared int) {
	n := min(len(ref), len(cand))
	var sum float64
	agree := 0
	for i := 0; i < n; i++ {
		sum += topKKLD(ref[i], cand[i])
		compared++
		if ref[i].Token != cand[i].Token {
			break
		}
		agree++
	}
	if compared == 0 {
		return 0, 0, 0
	}
	return sum / float64(compared), 100 * float64(agree) / float64(compared), compared
}

func topKDist(t TokenLogprob) map[string]float64 {
	d := make(map[string]float64, len(t.Top)+1)
	for tok, lp := range t.Top {
		d[tok] = lp
	}
	if _, ok := d[t.Token]; !ok {
		d[t.Token] = t.Logprob
	}
	return d
}

func topKKLD(ref, cand TokenLogprob) float64 {
	rd, cd := topKDist(ref), topKDist(cand)
	keys := make(map[string]struct{}, len(rd)+len(cd))
	for k := range rd {
		keys[k] = struct{}{}
	}
	for k := range cd {
		keys[k] = struct{}{}
	}
	prob := func(d map[string]float64, k string) float64 {
		lp, ok := d[k]
		if !ok {
			return parityLogprobFloor
		}
		p := math.Exp(lp)
		if math.IsNaN(p) || p < parityLogprobFloor {
			return parityLogprobFloor
		}
		return p
	}
	var ps, qs float64
	p := make(map[string]float64, len(keys))
	q := make(map[string]float64, len(keys))
	for k := range keys {
		p[k], q[k] = prob(rd, k), prob(cd, k)
		ps += p[k]
		qs += q[k]
	}
	var kl float64
	for k := range keys {
		pk, qk := p[k]/ps, q[k]/qs
		kl += pk * math.Log(pk/qk)
	}
	if kl < 0 { // float rounding on identical distributions
		kl = 0
	}
	return kl
}

type parityRun struct {
	resp *ChatResponse
	err  error
}

// RunParityCheck runs a deterministic 5-prompt battery against opts.Target and opts.Ref
// and compares answers, logprob distributions and decode speed.
func RunParityCheck(ctx context.Context, c *Client, opts Options) (res CheckResult) {
	if opts.Ref == nil {
		return CheckResult{Name: CheckParity, Status: StatusSkip, Summary: "no --ref specified"}
	}
	start := time.Now()
	res = CheckResult{Name: CheckParity, Metrics: map[string]any{}}
	defer func() { res.DurationS = ctxRound(time.Since(start).Seconds(), 3) }()

	ref := *opts.Ref
	if ref.Pin() == opts.Target.Pin() && ref.Model == opts.Target.Model {
		res.Warnings = append(res.Warnings, "reference placement equals the target placement; parity is trivially self-comparison")
	}

	lpOff := map[string]bool{}
	call := func(side string, t Target, prompt string) parityRun {
		msgs := []map[string]any{{"role": "user", "content": prompt}}
		extra := func(withLP bool) map[string]any {
			e := map[string]any{
				"temperature":          0,
				"seed":                 42,
				"max_tokens":           parityMaxTokens,
				"chat_template_kwargs": map[string]any{"enable_thinking": false},
			}
			if withLP {
				e["logprobs"] = true
				e["top_logprobs"] = parityTopLogprobs
			}
			return e
		}
		resp, err := c.OpenAIChat(ctx, t, msgs, "", extra(!lpOff[side]))
		if err != nil && !lpOff[side] && resp != nil && resp.StatusCode >= 400 && resp.StatusCode < 500 {
			// Some backends reject logprobs; retry once without and stop asking.
			if r2, err2 := c.OpenAIChat(ctx, t, msgs, "", extra(false)); err2 == nil {
				lpOff[side] = true
				res.Warnings = append(res.Warnings, fmt.Sprintf("%s rejected logprobs (%v); compared answers only", side, err))
				return parityRun{resp: r2}
			}
		}
		return parityRun{resp: resp, err: err}
	}

	var (
		exactAgree, okPrompts      int
		prefixSum                  float64
		kldWeighted, agreeWeighted float64
		compared                   int
		candTPS, refTPS            []float64
		candTTFT                   []float64
		candFailed, refFailed      int
	)
	for i, prompt := range parityPrompts {
		cr := call("candidate", opts.Target, prompt)
		rr := call("reference", ref, prompt)
		if cr.err != nil {
			candFailed++
			res.Errors = append(res.Errors, fmt.Sprintf("prompt %d candidate: %v", i+1, cr.err))
		}
		if rr.err != nil {
			refFailed++
			res.Errors = append(res.Errors, fmt.Sprintf("prompt %d reference: %v", i+1, rr.err))
		}
		if cr.err != nil || rr.err != nil {
			continue // counts as disagreement
		}
		okPrompts++
		ca, ra := parityAnswer(cr.resp), parityAnswer(rr.resp)
		if parityNormalize(ca) == parityNormalize(ra) {
			exactAgree++
		}
		prefixSum += parityPrefixAgree(ca, ra)
		if kld, top1, n := ComputeLogprobParity(rr.resp.Logprobs, cr.resp.Logprobs); n > 0 {
			kldWeighted += kld * float64(n)
			agreeWeighted += top1 / 100 * float64(n)
			compared += n
		}
		if cr.resp.DecodeTPS > 0 {
			candTPS = append(candTPS, cr.resp.DecodeTPS)
		}
		if rr.resp.DecodeTPS > 0 {
			refTPS = append(refTPS, rr.resp.DecodeTPS)
		}
		if cr.resp.TTFTMS > 0 {
			candTTFT = append(candTTFT, cr.resp.TTFTMS)
		}
	}

	total := len(parityPrompts)
	exactPct := 100 * float64(exactAgree) / float64(total)
	prefixPct := 100 * prefixSum / float64(total)
	m := res.Metrics
	m["prompts"] = total
	m["prompts_ok"] = okPrompts
	m["exact_agree_pct"] = ctxRound(exactPct, 1)
	m["prefix_agree_pct"] = ctxRound(prefixPct, 1)
	m["logprobs_compared"] = compared
	var meanKLD, top1Pct float64
	if compared > 0 {
		meanKLD = kldWeighted / float64(compared)
		top1Pct = 100 * agreeWeighted / float64(compared)
		m["mean_kld"] = ctxRound(meanKLD, 4)
		m["top1_agree_pct"] = ctxRound(top1Pct, 1)
	}
	ct, rt := ctxMean(candTPS), ctxMean(refTPS)
	m["cand_decode_tps"] = ctxRound(ct, 1)
	m["ref_decode_tps"] = ctxRound(rt, 1)
	if ct > 0 {
		m["decode_tps"] = ctxRound(ct, 1)
	}
	if t := ctxMean(candTTFT); t > 0 {
		m["ttft_ms"] = ctxRound(t, 1)
	}
	speed := ""
	if ct > 0 && rt > 0 {
		m["decode_speed_ratio"] = ctxRound(ct/rt, 3)
		speed = fmt.Sprintf(", decode %.2fx ref", ct/rt)
	}

	if candFailed == total || refFailed == total {
		res.Status = StatusFail
		side := "candidate"
		if refFailed == total {
			side = "reference"
		}
		res.Summary = fmt.Sprintf("all %d parity prompts failed on the %s", total, side)
		return res
	}

	if compared > 0 {
		detail := fmt.Sprintf("KLD %.3f, top-1 %.0f%% over %d positions, exact %.0f%%%s", meanKLD, top1Pct, compared, exactPct, speed)
		switch {
		case meanKLD <= parityKLDPass && top1Pct >= parityTop1Pass:
			res.Status = StatusPass
			res.Summary = detail
		case meanKLD <= parityKLDWarn && top1Pct >= parityTop1Warn:
			res.Status = StatusWarn
			res.Summary = "drift vs reference: " + detail
		default:
			res.Status = StatusFail
			res.Summary = "diverges from reference: " + detail
		}
		if okPrompts < total && res.Status == StatusPass {
			res.Status = StatusWarn
		}
		return res
	}

	res.Warnings = append(res.Warnings, "logprobs unavailable on one or both sides; judged on answer agreement")
	detail := fmt.Sprintf("exact %.0f%%, prefix %.0f%% (no logprobs)%s", exactPct, prefixPct, speed)
	switch {
	case exactPct >= parityExactPass || prefixPct >= parityPrefixPass:
		res.Status = StatusPass
		res.Summary = detail
	case exactPct >= parityAgreeWarn || prefixPct >= parityAgreeWarn:
		res.Status = StatusWarn
		res.Summary = "drift vs reference: " + detail
	default:
		res.Status = StatusFail
		res.Summary = "diverges from reference: " + detail
	}
	return res
}

// parityAnswer returns the visible answer, falling back to reasoning when a thinking
// model spent the whole budget before answering.
func parityAnswer(r *ChatResponse) string {
	if strings.TrimSpace(r.Content) != "" {
		return r.Content
	}
	return r.Reasoning
}

// parityNormalize lowercases, drops code-fence lines, collapses whitespace and trims
// trailing punctuation so cosmetic differences do not count as disagreement.
func parityNormalize(s string) string {
	var keep []string
	for _, ln := range strings.Split(s, "\n") {
		if strings.HasPrefix(strings.TrimSpace(ln), "```") {
			continue
		}
		keep = append(keep, ln)
	}
	s = strings.ToLower(strings.Join(strings.Fields(strings.Join(keep, " ")), " "))
	return strings.TrimRight(s, ".!;: ")
}

// parityPrefixAgree is the fraction of words in the longer normalized answer covered by
// the common word prefix (1 when both are empty).
func parityPrefixAgree(a, b string) float64 {
	wa, wb := strings.Fields(parityNormalize(a)), strings.Fields(parityNormalize(b))
	longest := max(len(wa), len(wb))
	if longest == 0 {
		return 1
	}
	n := 0
	for n < len(wa) && n < len(wb) && wa[n] == wb[n] {
		n++
	}
	return float64(n) / float64(longest)
}

func ctxMean(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	var s float64
	for _, x := range xs {
		s += x
	}
	return s / float64(len(xs))
}
