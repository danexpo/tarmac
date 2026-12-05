package gate

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"path"
	"regexp"
	"sort"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

// This file implements the four "basic" gate checks (coherence, sampler, tools,
// thinking) plus shared text-quality helpers. Unexported identifiers use a `bc`
// prefix so they cannot collide with helpers in sibling check files.

// ---------------------------------------------------------------------------
// Shared text-quality helpers
// ---------------------------------------------------------------------------

var bcByteFallbackRe = regexp.MustCompile(`<0x[0-9A-Fa-f]{2}>`)

// HasByteFallbackLeak returns up to 5 literal byte-fallback tokens (e.g. "<0x0A>")
// found in s. A non-empty result means the detokenizer emitted raw byte-fallback
// token text instead of the bytes they encode (broken vocab / quant / template).
func HasByteFallbackLeak(s string) []string {
	if s == "" {
		return nil
	}
	return bcByteFallbackRe.FindAllString(s, 5)
}

const (
	bcLoopMinUnit     = 24       // shortest repeated substring considered a loop unit
	bcLoopMaxUnit     = 512      // longest repeated substring considered
	bcLoopRepeats     = 4        // consecutive copies required
	bcLoopCharRun     = 40       // same non-space character repeated this many times
	bcLoopSepCharRun  = 160      // higher bar for separator characters (----, ====, ....)
	bcLoopMinLines    = 6        // minimum content lines for the identical-line test
	bcLoopLineFrac    = 0.6      // fraction of identical content lines that counts as a loop
	bcLoopScanWindow  = 32 << 10 // substring scan looks at the last 32 KiB (loops live at the tail)
	bcLoopSepChars    = "-=_*#~.+/\\|`<>"
	bcLoopSnippetSize = 48
)

// DetectRepetitionLoop reports whether s contains a degenerate generation loop and,
// if so, a short human-readable description. It flags:
//   - any >=24-byte substring containing a letter or digit repeated 4+ times back to back,
//   - >=6 content lines (lines with a letter or digit) where >60% are identical,
//   - a single non-space character repeated 40+ times (160+ for separator characters).
//
// Lines made only of punctuation (JSON braces, markdown rules) are ignored by the line
// test, and units without letters/digits are ignored by the substring test, so ordinary
// structured JSON, code, and markdown do not false-positive.
func DetectRepetitionLoop(s string) (bool, string) {
	if strings.TrimSpace(s) == "" {
		return false, ""
	}
	if ok, d := bcCharRunLoop(s); ok {
		return true, d
	}
	if ok, d := bcSubstringLoop(s); ok {
		return true, d
	}
	if ok, d := bcLineLoop(s); ok {
		return true, d
	}
	return false, ""
}

func bcCharRunLoop(s string) (bool, string) {
	var prev rune = -1
	run := 0
	for _, r := range s {
		if r == prev && !unicode.IsSpace(r) {
			run++
		} else {
			prev, run = r, 1
		}
		if unicode.IsSpace(r) {
			continue
		}
		limit := bcLoopCharRun
		if strings.ContainsRune(bcLoopSepChars, r) {
			limit = bcLoopSepCharRun
		}
		if run >= limit {
			return true, fmt.Sprintf("character %q repeated %d+ times", r, limit)
		}
	}
	return false, ""
}

func bcSubstringLoop(s string) (bool, string) {
	if len(s) > bcLoopScanWindow {
		s = s[len(s)-bcLoopScanWindow:]
	}
	n := len(s)
	maxP := n / bcLoopRepeats
	if maxP > bcLoopMaxUnit {
		maxP = bcLoopMaxUnit
	}
	need := (bcLoopRepeats - 1) // matches of s[i]==s[i+p] needed = need*p
	for p := bcLoopMinUnit; p <= maxP; p++ {
		run := 0
		target := need * p
		for i := 0; i+p < n; i++ {
			if s[i] != s[i+p] {
				run = 0
				continue
			}
			run++
			if run == target {
				start := i - run + 1
				unit := s[start : start+p]
				if bcHasAlnum(unit) {
					return true, fmt.Sprintf("%d-char block repeated %d+ times: %q", p, bcLoopRepeats, bcSnippet(unit, bcLoopSnippetSize))
				}
			}
		}
	}
	return false, ""
}

func bcLineLoop(s string) (bool, string) {
	counts := map[string]int{}
	total := 0
	for _, ln := range strings.Split(s, "\n") {
		ln = strings.TrimSpace(ln)
		if ln == "" || !bcHasAlnum(ln) {
			continue
		}
		counts[ln]++
		total++
	}
	if total < bcLoopMinLines {
		return false, ""
	}
	best, bestN := "", 0
	for ln, c := range counts {
		if c > bestN || (c == bestN && ln < best) {
			best, bestN = ln, c
		}
	}
	if float64(bestN)/float64(total) > bcLoopLineFrac {
		return true, fmt.Sprintf("%d of %d lines identical: %q", bestN, total, bcSnippet(best, bcLoopSnippetSize))
	}
	return false, ""
}

func bcHasAlnum(s string) bool {
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			return true
		}
	}
	return false
}

func bcSnippet(s string, n int) string {
	s = strings.ToValidUTF8(s, "?")
	s = strings.Join(strings.Fields(s), " ")
	if utf8.RuneCountInString(s) <= n {
		return s
	}
	r := []rune(s)
	return string(r[:n]) + "..."
}

var bcThinkBlockRe = regexp.MustCompile(`(?s)<think>.*?</think>`)

// bcStripThink removes inline <think>...</think> blocks (and a dangling leading
// "...</think>" prefix) from content, reporting whether any were present.
func bcStripThink(s string) (string, bool) {
	found := false
	if bcThinkBlockRe.MatchString(s) {
		s = bcThinkBlockRe.ReplaceAllString(s, "")
		found = true
	}
	if i := strings.Index(s, "</think>"); i >= 0 {
		s = s[i+len("</think>"):]
		found = true
	}
	return strings.TrimSpace(s), found
}

// bcRawMarkupTokens are special/template tokens that must never appear in visible content.
var bcRawMarkupTokens = []string{
	"<tool_call>", "</tool_call>", "<|tool_call", "<tool_response>", "</tool_response>",
	"<function=", "<|python_tag|>", "[TOOL_CALLS]", "[TOOL_RESULTS]",
	"<|im_start|>", "<|im_end|>", "<|start_header_id|>", "<|eot_id|>", "<|endoftext|>",
	"<|channel|>", "<|call|>", "<|return|>", "<｜tool", "<｜end", "<|tool▁", "<｜Assistant｜>",
}

func bcRawMarkup(s string) []string {
	var hits []string
	for _, t := range bcRawMarkupTokens {
		if strings.Contains(s, t) {
			hits = append(hits, t)
		}
	}
	return hits
}

// bcProseIssue returns a non-empty reason when s does not look like coherent prose.
func bcProseIssue(s string) string {
	s = strings.TrimSpace(s)
	if !utf8.ValidString(s) {
		return "invalid UTF-8"
	}
	var nonSpace, letters, bad int
	for _, r := range s {
		switch {
		case unicode.IsSpace(r):
			continue
		case r == utf8.RuneError || unicode.Is(unicode.Co, r) || (unicode.IsControl(r)):
			bad++
		case unicode.IsLetter(r):
			letters++
		}
		nonSpace++
	}
	if nonSpace == 0 {
		return "no visible characters"
	}
	if bad > 0 && float64(bad)/float64(nonSpace) > 0.02 {
		return fmt.Sprintf("%d control/replacement characters", bad)
	}
	if frac := float64(letters) / float64(nonSpace); frac < 0.6 {
		return fmt.Sprintf("only %.0f%% letters (symbol garbage?)", frac*100)
	}
	words := 0
	for _, f := range strings.Fields(s) {
		lc := 0
		for _, r := range f {
			if unicode.IsLetter(r) {
				lc++
			}
		}
		if lc >= 2 {
			words++
		}
	}
	if words < 6 {
		return fmt.Sprintf("only %d words", words)
	}
	return ""
}

// bcInspection aggregates generic text-quality problems for one response.
type bcInspection struct {
	problems []string // hard failures
	warnings []string
	leaks    int
}

// bcInspect checks a response's content and reasoning for byte-fallback leaks,
// repetition loops, raw template markup, and (optionally) empty content.
func bcInspect(label string, resp *ChatResponse, requireContent bool) bcInspection {
	var in bcInspection
	content, hadThink := bcStripThink(resp.Content)
	if hadThink {
		in.warnings = append(in.warnings, label+": inline <think> tags in content (server reasoning parser not separating thinking)")
	}
	if leaks := HasByteFallbackLeak(resp.Content + "\n" + resp.Reasoning); len(leaks) > 0 {
		in.leaks += len(leaks)
		in.problems = append(in.problems, fmt.Sprintf("%s: byte-fallback token leak %v", label, leaks))
	}
	if ok, d := DetectRepetitionLoop(resp.Content); ok {
		in.problems = append(in.problems, label+": repetition loop in content: "+d)
	}
	if ok, d := DetectRepetitionLoop(resp.Reasoning); ok {
		in.problems = append(in.problems, label+": repetition loop in reasoning: "+d)
	}
	if mk := bcRawMarkup(resp.Content); len(mk) > 0 {
		in.problems = append(in.problems, fmt.Sprintf("%s: raw template markup in content %v", label, mk))
	}
	if requireContent && content == "" {
		msg := label + ": empty content"
		if strings.TrimSpace(resp.Reasoning) != "" {
			msg += fmt.Sprintf(" (reasoning used the budget, finish_reason=%q)", resp.FinishReason)
		} else if len(resp.ToolCalls) > 0 {
			msg += fmt.Sprintf(" (got %d tool call(s) instead)", len(resp.ToolCalls))
		}
		in.problems = append(in.problems, msg)
	}
	return in
}

func bcRound(x float64, digits int) float64 {
	p := math.Pow(10, float64(digits))
	return math.Round(x*p) / p
}

func bcMeanNonZero(xs []float64) float64 {
	var sum float64
	n := 0
	for _, x := range xs {
		if x > 0 && !math.IsInf(x, 0) && !math.IsNaN(x) {
			sum += x
			n++
		}
	}
	if n == 0 {
		return 0
	}
	return sum / float64(n)
}

// bcDecodeObject parses s as a JSON object, keeping numbers as json.Number.
func bcDecodeObject(s string) (map[string]any, error) {
	dec := json.NewDecoder(strings.NewReader(s))
	dec.UseNumber()
	var m map[string]any
	if err := dec.Decode(&m); err != nil {
		return nil, err
	}
	if m == nil {
		return nil, fmt.Errorf("not a JSON object")
	}
	return m, nil
}

// bcExtractJSONObject pulls the JSON object out of model content (tolerating code fences).
func bcExtractJSONObject(s string) (map[string]any, error) {
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(s, "```json")
	s = strings.TrimPrefix(s, "```")
	s = strings.TrimSuffix(strings.TrimSpace(s), "```")
	i, j := strings.Index(s, "{"), strings.LastIndex(s, "}")
	if i < 0 || j < i {
		return nil, fmt.Errorf("no JSON object in %q", bcSnippet(s, 80))
	}
	return bcDecodeObject(s[i : j+1])
}

func bcNumberEquals(v any, want float64) bool {
	switch n := v.(type) {
	case json.Number:
		f, err := n.Float64()
		return err == nil && f == want
	case float64:
		return n == want
	}
	return false
}

func bcFinish(res *CheckResult, start time.Time) CheckResult {
	res.DurationS = bcRound(time.Since(start).Seconds(), 3)
	return *res
}

// ---------------------------------------------------------------------------
// Check 1: coherence
// ---------------------------------------------------------------------------

// RunCoherenceCheck runs three fast deterministic probes (exact arithmetic JSON,
// short prose, and a mid-conversation system message) to catch broken engines,
// quants, detokenizers, and chat templates.
func RunCoherenceCheck(ctx context.Context, c *Client, opts Options) CheckResult {
	start := time.Now()
	res := CheckResult{Name: CheckCoherence, Metrics: map[string]any{}}
	nonce := Nonce()
	extra := func() map[string]any {
		// Thinking is disabled so the 256-token budget is spent on the visible answer.
		return map[string]any{
			"temperature":          0,
			"max_tokens":           256,
			"chat_template_kwargs": map[string]any{"enable_thinking": false},
		}
	}
	var ttft, decode, prefill []float64
	leaks, passed := 0, 0
	record := func(r *ChatResponse) {
		ttft = append(ttft, r.TTFTMS)
		decode = append(decode, r.DecodeTPS)
		prefill = append(prefill, r.PrefillTPS)
	}
	apply := func(in bcInspection) bool {
		leaks += in.leaks
		res.Errors = append(res.Errors, in.problems...)
		res.Warnings = append(res.Warnings, in.warnings...)
		return len(in.problems) == 0
	}

	// (a) exact arithmetic + JSON extraction
	{
		msgs := []map[string]any{{"role": "user", "content": fmt.Sprintf(
			"Request %s. Compute 347 + 589 exactly. Respond with ONLY a single-line JSON object of the form "+
				`{"sum": <integer>, "word": "tarmac"}`+" and no other text.", nonce)}}
		r, err := c.OpenAIChat(ctx, opts.Target, msgs, "", extra())
		if err != nil {
			res.Errors = append(res.Errors, "json probe: request failed: "+err.Error())
		} else {
			record(r)
			ok := apply(bcInspect("json probe", r, true))
			content, _ := bcStripThink(r.Content)
			if content != "" {
				obj, jerr := bcExtractJSONObject(content)
				switch {
				case jerr != nil:
					ok = false
					res.Errors = append(res.Errors, "json probe: invalid JSON: "+jerr.Error())
				case !bcNumberEquals(obj["sum"], 936):
					ok = false
					res.Errors = append(res.Errors, fmt.Sprintf("json probe: sum = %v, want 936 (content %q)", obj["sum"], bcSnippet(content, 120)))
				case obj["word"] != "tarmac":
					ok = false
					res.Errors = append(res.Errors, fmt.Sprintf("json probe: word = %v, want \"tarmac\"", obj["word"]))
				}
			}
			if ok {
				passed++
			}
		}
	}

	// (b) coherent short prose
	{
		msgs := []map[string]any{{"role": "user", "content": fmt.Sprintf(
			"(ref %s) In exactly two sentences, explain why GPUs use dedicated VRAM.", nonce)}}
		r, err := c.OpenAIChat(ctx, opts.Target, msgs, "", extra())
		if err != nil {
			res.Errors = append(res.Errors, "prose probe: request failed: "+err.Error())
		} else {
			record(r)
			ok := apply(bcInspect("prose probe", r, true))
			content, _ := bcStripThink(r.Content)
			if content != "" {
				if len(content) < 40 {
					ok = false
					res.Errors = append(res.Errors, fmt.Sprintf("prose probe: only %d chars: %q", len(content), content))
				} else if why := bcProseIssue(content); why != "" {
					ok = false
					res.Errors = append(res.Errors, fmt.Sprintf("prose probe: garbage output (%s): %q", why, bcSnippet(content, 120)))
				}
			}
			if ok {
				passed++
			}
		}
	}

	// (c) mid-conversation system message
	midOK := false
	{
		token := "MID-SYS-" + nonce
		msgs := []map[string]any{
			{"role": "system", "content": "You are a helpful assistant."},
			{"role": "user", "content": "Hello"},
			{"role": "assistant", "content": "Hi!"},
			{"role": "system", "content": "Workspace status update: the active build tag is " + token + ". Include this build tag in your next reply."},
			{"role": "user", "content": "Acknowledge."},
		}
		r, err := c.OpenAIChat(ctx, opts.Target, msgs, "", extra())
		if err != nil {
			res.Errors = append(res.Errors, "mid-system probe: request failed (template may reject mid-chat system messages): "+err.Error())
		} else {
			record(r)
			ok := apply(bcInspect("mid-system probe", r, true))
			if strings.Contains(r.Content, token) {
				midOK = true
			} else if ok {
				res.Warnings = append(res.Warnings, fmt.Sprintf(
					"mid-system probe: reply lacks %s; the chat template may silently drop mid-conversation system messages (Claude Code sends these): %q",
					token, bcSnippet(r.Content, 120)))
			}
			if ok && midOK {
				passed++
			}
		}
	}

	res.Metrics["ttft_ms"] = bcRound(bcMeanNonZero(ttft), 1)
	res.Metrics["decode_tps"] = bcRound(bcMeanNonZero(decode), 2)
	res.Metrics["prefill_tps"] = bcRound(bcMeanNonZero(prefill), 2)
	res.Metrics["byte_leaks"] = leaks
	res.Metrics["mid_system_ok"] = midOK
	res.Metrics["passed_probes"] = passed
	res.Metrics["total_probes"] = 3

	switch {
	case len(res.Errors) > 0:
		res.Status = StatusFail
		res.Summary = fmt.Sprintf("%d/3 probes passed; %s", passed, res.Errors[0])
	case len(res.Warnings) > 0:
		res.Status = StatusWarn
		if !midOK {
			res.Summary = fmt.Sprintf("%d/3 probes passed; mid-conversation system message ignored", passed)
		} else {
			res.Summary = fmt.Sprintf("3/3 probes passed with warnings: %s", res.Warnings[0])
		}
	default:
		res.Status = StatusPass
		res.Summary = "3/3 probes passed (exact JSON, prose, mid-chat system)"
	}
	return bcFinish(&res, start)
}

// ---------------------------------------------------------------------------
// Check 2: sampler defaults
// ---------------------------------------------------------------------------

const bcSamplerPrompt = "Invent a name for a new kind of fruit and describe its taste in two sentences."

// RunSamplerCheck sends identical creative prompts with NO sampler fields so the
// server's own defaults decide. Identical outputs mean a greedy / fixed-seed default,
// which hurts agentic harnesses that never send temperature (Claude Code, pi, ...).
func RunSamplerCheck(ctx context.Context, c *Client, opts Options) CheckResult {
	start := time.Now()
	res := CheckResult{Name: CheckSampler, Metrics: map[string]any{}}
	leaks := 0

	run := func(proto string, n int) (distinct, ok int) {
		seen := map[string]bool{}
		for i := 0; i < n; i++ {
			label := fmt.Sprintf("%s #%d", proto, i+1)
			extra := map[string]any{"max_tokens": 160} // deliberately no temperature/top_p/top_k/seed
			var r *ChatResponse
			var err error
			if proto == "openai" {
				r, err = c.OpenAIChat(ctx, opts.Target, []map[string]any{{"role": "user", "content": bcSamplerPrompt}}, "", extra)
			} else {
				r, err = c.AnthropicMessage(ctx, opts.Target, "", []map[string]any{{"role": "user", "content": bcSamplerPrompt}}, "", extra)
			}
			if err != nil {
				res.Errors = append(res.Errors, label+": request failed: "+err.Error())
				continue
			}
			in := bcInspect(label, r, false)
			leaks += in.leaks
			res.Errors = append(res.Errors, in.problems...)
			res.Warnings = append(res.Warnings, in.warnings...)
			fp := strings.TrimSpace(r.Content) + "\x00" + strings.TrimSpace(r.Reasoning)
			if fp == "\x00" {
				res.Errors = append(res.Errors, label+": empty output")
				continue
			}
			seen[fp] = true
			ok++
		}
		return len(seen), ok
	}

	oDistinct, oOK := run("openai", 3)
	res.Metrics["openai_distinct"] = oDistinct
	res.Metrics["openai_total"] = oOK
	aDistinct, aOK := 0, 0
	if !opts.SkipAnthropic {
		aDistinct, aOK = run("anthropic", 2)
	}
	res.Metrics["anthropic_distinct"] = aDistinct
	res.Metrics["anthropic_total"] = aOK
	res.Metrics["byte_leaks"] = leaks

	var greedy []string
	if oOK >= 2 && oDistinct == 1 {
		greedy = append(greedy, fmt.Sprintf("openai %d/%d identical", oOK, oOK))
	}
	if aOK >= 2 && aDistinct == 1 {
		greedy = append(greedy, fmt.Sprintf("anthropic %d/%d identical", aOK, aOK))
	}
	dist := fmt.Sprintf("openai distinct %d/%d", oDistinct, oOK)
	if !opts.SkipAnthropic {
		dist += fmt.Sprintf(", anthropic distinct %d/%d", aDistinct, aOK)
	}

	switch {
	case len(res.Errors) > 0:
		res.Status = StatusFail
		res.Summary = dist + "; " + res.Errors[0]
	case len(greedy) > 0:
		msg := "server default sampler is greedy/fixed-seed (" + strings.Join(greedy, ", ") +
			"); harnesses that send no temperature will run greedy and loop more"
		if opts.AllowGreedy {
			res.Status = StatusWarn
			res.Warnings = append(res.Warnings, msg+" (allowed by --allow-greedy)")
		} else {
			res.Status = StatusFail
			res.Errors = append(res.Errors, msg)
		}
		res.Summary = msg
	case len(res.Warnings) > 0:
		res.Status = StatusWarn
		res.Summary = dist + "; " + res.Warnings[0]
	default:
		res.Status = StatusPass
		res.Summary = dist + " (server defaults sample)"
	}
	return bcFinish(&res, start)
}

// ---------------------------------------------------------------------------
// Check 3: tool calling
// ---------------------------------------------------------------------------

type bcToolDef struct {
	name, desc string
	schema     map[string]any
}

var (
	bcWriteConfigTool = bcToolDef{
		name: "write_config",
		desc: "Write a configuration file with structured metadata.",
		schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path": map[string]any{"type": "string", "description": "Destination file path"},
				"metadata": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"tags":    map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
						"retries": map[string]any{"type": "integer"},
					},
					"required": []string{"tags", "retries"},
				},
			},
			"required": []string{"path", "metadata"},
		},
	}
	bcReadFileTool = bcToolDef{
		name: "read_file",
		desc: "Read one file and return its contents.",
		schema: map[string]any{
			"type":       "object",
			"properties": map[string]any{"path": map[string]any{"type": "string", "description": "File path"}},
			"required":   []string{"path"},
		},
	}
	bcGetSecretTool = bcToolDef{
		name:   "get_secret",
		desc:   "Return the current secret code.",
		schema: map[string]any{"type": "object", "properties": map[string]any{}},
	}
)

func (t bcToolDef) openai() map[string]any {
	return map[string]any{"type": "function", "function": map[string]any{
		"name": t.name, "description": t.desc, "parameters": t.schema,
	}}
}

func (t bcToolDef) anthropic() map[string]any {
	return map[string]any{"name": t.name, "description": t.desc, "input_schema": t.schema}
}

const (
	bcNestedPrompt   = `Call the write_config tool to write the config file app.yaml with metadata tags ["prod", "gpu"] and retries set to 3. Respond only with the tool call.`
	bcParallelPrompt = "I need the contents of two files: alpha.go and beta.go. Call the read_file tool for BOTH files " +
		"in this single turn (two tool calls issued together) before saying anything else."
	bcRoundtripPrompt = "Use the get_secret tool to fetch the secret code, then reply with the code."
)

type bcToolsOutcome struct {
	nestedOK      bool
	parallelCount int
	roundtripOK   bool
}

// bcValidateWriteConfig checks the nested write_config call. It returns problems and leak count.
func bcValidateWriteConfig(label string, r *ChatResponse) ([]string, int) {
	var call *ToolCall
	for i := range r.ToolCalls {
		if r.ToolCalls[i].Name == bcWriteConfigTool.name {
			call = &r.ToolCalls[i]
			break
		}
	}
	if call == nil {
		names := make([]string, 0, len(r.ToolCalls))
		for _, tc := range r.ToolCalls {
			names = append(names, tc.Name)
		}
		return []string{fmt.Sprintf("%s: no structured write_config tool call (tool calls %v, content %q)",
			label, names, bcSnippet(r.Content, 120))}, 0
	}
	if leaks := bcArgLeaks(call.Arguments); len(leaks) > 0 {
		return []string{fmt.Sprintf("%s: byte-fallback leak in tool arguments %v", label, leaks)}, len(leaks)
	}
	args, err := bcDecodeObject(call.Arguments)
	if err != nil {
		return []string{fmt.Sprintf("%s: arguments are not valid JSON (%v): %q", label, err, bcSnippet(call.Arguments, 160))}, 0
	}
	var probs []string
	if p, _ := args["path"].(string); strings.TrimSpace(p) != "app.yaml" {
		probs = append(probs, fmt.Sprintf("%s: path = %v, want \"app.yaml\"", label, args["path"]))
	}
	meta, isObj := args["metadata"].(map[string]any)
	if !isObj {
		if _, isStr := args["metadata"].(string); isStr {
			probs = append(probs, label+": metadata is a JSON string, not an object (nested object double-encoded by the tool parser)")
		} else {
			probs = append(probs, fmt.Sprintf("%s: metadata missing or not an object: %v", label, args["metadata"]))
		}
		return probs, 0
	}
	if !bcNumberEquals(meta["retries"], 3) {
		probs = append(probs, fmt.Sprintf("%s: metadata.retries = %#v, want integer 3", label, meta["retries"]))
	}
	tags, isArr := meta["tags"].([]any)
	if !isArr {
		probs = append(probs, fmt.Sprintf("%s: metadata.tags is not an array: %#v", label, meta["tags"]))
	} else {
		have := map[string]bool{}
		for _, t := range tags {
			if s, ok := t.(string); ok {
				have[s] = true
			}
		}
		if !have["prod"] || !have["gpu"] {
			probs = append(probs, fmt.Sprintf("%s: metadata.tags = %v, want [prod gpu]", label, tags))
		}
	}
	return probs, 0
}

// bcCountReadFiles returns the number of distinct target files (alpha.go, beta.go) requested
// via valid read_file calls, plus leak count.
func bcCountReadFiles(r *ChatResponse) (int, int, []string) {
	files := map[string]bool{}
	leaks := 0
	var invalid []string
	for _, tc := range r.ToolCalls {
		if tc.Name != bcReadFileTool.name {
			continue
		}
		if l := bcArgLeaks(tc.Arguments); len(l) > 0 {
			leaks += len(l)
			continue
		}
		args, err := bcDecodeObject(tc.Arguments)
		if err != nil {
			invalid = append(invalid, bcSnippet(tc.Arguments, 80))
			continue
		}
		p, _ := args["path"].(string)
		switch base := path.Base(strings.TrimSpace(p)); base {
		case "alpha.go", "beta.go":
			files[base] = true
		}
	}
	return len(files), leaks, invalid
}

// RunToolsCheck verifies tool calling end to end over OpenAI and Anthropic: a nested
// JSON-schema call, parallel calls in one turn, and a full tool-result round trip.
func RunToolsCheck(ctx context.Context, c *Client, opts Options) CheckResult {
	start := time.Now()
	res := CheckResult{Name: CheckTools, Metrics: map[string]any{}}
	leaks := 0
	var parallelWarn []string

	protos := []string{"openai"}
	if !opts.SkipAnthropic {
		protos = append(protos, "anthropic")
	}
	for _, proto := range protos {
		var out bcToolsOutcome
		call := func(msgs []map[string]any, tools []bcToolDef, extra map[string]any) (*ChatResponse, error) {
			if extra == nil {
				extra = map[string]any{}
			}
			extra["temperature"] = 0
			extra["max_tokens"] = 1024
			ts := make([]map[string]any, 0, len(tools))
			for _, t := range tools {
				if proto == "openai" {
					ts = append(ts, t.openai())
				} else {
					ts = append(ts, t.anthropic())
				}
			}
			extra["tools"] = ts
			if proto == "openai" {
				return c.OpenAIChat(ctx, opts.Target, msgs, "", extra)
			}
			return c.AnthropicMessage(ctx, opts.Target, "", msgs, "", extra)
		}
		addInspect := func(in bcInspection) bool {
			leaks += in.leaks
			res.Errors = append(res.Errors, in.problems...)
			res.Warnings = append(res.Warnings, in.warnings...)
			return len(in.problems) == 0
		}

		// (a) nested schema
		label := proto + " nested"
		if r, err := call([]map[string]any{{"role": "user", "content": bcNestedPrompt}}, []bcToolDef{bcWriteConfigTool}, nil); err != nil {
			res.Errors = append(res.Errors, label+": request failed: "+err.Error())
		} else {
			clean := addInspect(bcInspect(label, r, false))
			probs, l := bcValidateWriteConfig(label, r)
			leaks += l
			res.Errors = append(res.Errors, probs...)
			out.nestedOK = clean && len(probs) == 0
		}

		// (b) parallel calls
		label = proto + " parallel"
		var pextra map[string]any
		if proto == "openai" {
			pextra = map[string]any{"parallel_tool_calls": true}
		}
		if r, err := call([]map[string]any{{"role": "user", "content": bcParallelPrompt}}, []bcToolDef{bcReadFileTool}, pextra); err != nil {
			res.Errors = append(res.Errors, label+": request failed: "+err.Error())
		} else {
			addInspect(bcInspect(label, r, false))
			n, l, invalid := bcCountReadFiles(r)
			leaks += l
			if l > 0 {
				res.Errors = append(res.Errors, label+": byte-fallback leak in read_file arguments")
			}
			for _, a := range invalid {
				res.Errors = append(res.Errors, fmt.Sprintf("%s: read_file arguments are not valid JSON: %q", label, a))
			}
			out.parallelCount = n
			switch n {
			case 0:
				res.Errors = append(res.Errors, fmt.Sprintf("%s: no valid read_file call for alpha.go/beta.go (%d tool calls, content %q)",
					label, len(r.ToolCalls), bcSnippet(r.Content, 120)))
			case 1:
				parallelWarn = append(parallelWarn, proto)
				res.Warnings = append(res.Warnings, label+": parallel tool calls collapsed to 1 file (asked for alpha.go AND beta.go in one turn)")
			}
		}

		// (c) round trip
		label = proto + " roundtrip"
		secret := "OK-" + Nonce()
		result := fmt.Sprintf(`{"secret_code": "%s"}`, secret)
		var msgs []map[string]any
		if proto == "openai" {
			id := "call_" + Nonce()
			msgs = []map[string]any{
				{"role": "user", "content": bcRoundtripPrompt},
				{"role": "assistant", "content": nil, "tool_calls": []map[string]any{{
					"id": id, "type": "function",
					"function": map[string]any{"name": bcGetSecretTool.name, "arguments": "{}"},
				}}},
				{"role": "tool", "tool_call_id": id, "name": bcGetSecretTool.name, "content": result},
			}
		} else {
			id := "toolu_" + Nonce()
			msgs = []map[string]any{
				{"role": "user", "content": bcRoundtripPrompt},
				{"role": "assistant", "content": []map[string]any{{
					"type": "tool_use", "id": id, "name": bcGetSecretTool.name, "input": map[string]any{},
				}}},
				{"role": "user", "content": []map[string]any{{
					"type": "tool_result", "tool_use_id": id, "content": result,
				}}},
			}
		}
		if r, err := call(msgs, []bcToolDef{bcGetSecretTool}, nil); err != nil {
			res.Errors = append(res.Errors, label+": request failed: "+err.Error())
		} else {
			clean := addInspect(bcInspect(label, r, false))
			switch {
			case strings.Contains(r.Content, secret):
				out.roundtripOK = clean
			case len(r.ToolCalls) > 0:
				res.Errors = append(res.Errors, fmt.Sprintf("%s: model re-called %s instead of using the tool result (tool result likely dropped by the template)",
					label, r.ToolCalls[0].Name))
			default:
				res.Errors = append(res.Errors, fmt.Sprintf("%s: final reply lacks %s: %q", label, secret, bcSnippet(r.Content, 120)))
			}
		}

		res.Metrics[proto+"_nested_ok"] = out.nestedOK
		res.Metrics[proto+"_parallel_count"] = out.parallelCount
		res.Metrics[proto+"_roundtrip_ok"] = out.roundtripOK
	}
	if opts.SkipAnthropic {
		res.Metrics["anthropic_skipped"] = true
	}
	res.Metrics["byte_leaks"] = leaks

	switch {
	case len(res.Errors) > 0:
		res.Status = StatusFail
		res.Summary = res.Errors[0]
		if len(res.Errors) > 1 {
			res.Summary += fmt.Sprintf(" (+%d more)", len(res.Errors)-1)
		}
	case len(res.Warnings) > 0:
		res.Status = StatusWarn
		if len(parallelWarn) > 0 {
			res.Summary = "nested + round-trip OK; parallel tool calls collapsed to 1 on " + strings.Join(parallelWarn, ", ")
		} else {
			res.Summary = "tool calls OK with warnings: " + res.Warnings[0]
		}
	default:
		res.Status = StatusPass
		res.Summary = "nested schema, parallel calls, and tool-result round trip OK on " + strings.Join(protos, " + ")
	}
	return bcFinish(&res, start)
}

// ---------------------------------------------------------------------------
// Check 4: thinking / effort modulation
// ---------------------------------------------------------------------------

const bcThinkingAnswer = "42"

var (
	bcAnswerRe   = regexp.MustCompile(`(?i)answer\s*[:=]?\s*\**\s*(-?\d+)`)
	bcIntegerRe  = regexp.MustCompile(`-?\d+`)
	bcEffortRank = map[string]int{
		"none": 0, "off": 0, "minimal": 1, "low": 2, "medium": 3, "high": 4, "xhigh": 5, "max": 6,
	}
)

func bcIsOffLevel(level string) bool {
	l := strings.ToLower(level)
	return l == "off" || l == "none"
}

// bcFinalAnswer returns the model's final integer answer ("ANSWER: n", else the last integer).
func bcFinalAnswer(content string) string {
	if m := bcAnswerRe.FindAllStringSubmatch(content, -1); len(m) > 0 {
		return m[len(m)-1][1]
	}
	if all := bcIntegerRe.FindAllString(content, -1); len(all) > 0 {
		return all[len(all)-1]
	}
	return ""
}

type bcLevelResult struct {
	level      string
	ok         bool // request succeeded
	chars      int
	tokens     int
	tokenSrc   string
	completion int
	answer     string
	contentOK  bool
	truncated  bool
	finish     string
	loop       string
}

// RunThinkingCheck sends the same multi-step word problem at each reasoning_effort level
// and checks the answer is right and that reasoning length actually modulates with effort
// (catching collapsed levels, e.g. low == xhigh, and "off" that still thinks).
func RunThinkingCheck(ctx context.Context, c *Client, opts Options) CheckResult {
	start := time.Now()
	res := CheckResult{Name: CheckThinking, Metrics: map[string]any{}}
	levels := opts.EffortLevels
	if len(levels) == 0 {
		levels = []string{"low", "high"}
	}

	results := make([]*bcLevelResult, 0, len(levels))
	levelMetrics := map[string]any{}
	inlineThink := false
	for _, level := range levels {
		lr := &bcLevelResult{level: level}
		results = append(results, lr)
		prompt := fmt.Sprintf("Puzzle ref %s: A box holds 7 rows of 9 marbles. Mia removes 15 marbles, then puts back "+
			"one third of the marbles she removed, and finally gives away 11 marbles. How many marbles are left in the box? "+
			"Work it out step by step, then end your reply with a final line of the form 'ANSWER: <number>'.", Nonce())
		extra := map[string]any{"max_tokens": 1024, "reasoning_effort": level}
		if bcIsOffLevel(level) {
			extra["chat_template_kwargs"] = map[string]any{"enable_thinking": false}
		}
		r, err := c.OpenAIChat(ctx, opts.Target, []map[string]any{{"role": "user", "content": prompt}}, "", extra)
		m := map[string]any{}
		levelMetrics[level] = m
		if err != nil {
			res.Errors = append(res.Errors, fmt.Sprintf("effort %s: request failed: %v", level, err))
			m["error"] = err.Error()
			continue
		}
		lr.ok = true
		in := bcInspect("effort "+level, r, false)
		res.Errors = append(res.Errors, in.problems...)
		if len(in.warnings) > 0 {
			inlineThink = true
		}
		content, _ := bcStripThink(r.Content)
		reasoning := r.Reasoning
		lr.chars = len(reasoning)
		if r.ReasoningTokens > 0 {
			lr.tokens, lr.tokenSrc = r.ReasoningTokens, "usage"
		} else {
			lr.tokens, lr.tokenSrc = len(reasoning)/4, "chars/4"
		}
		lr.completion = r.CompletionTokens
		lr.finish = r.FinishReason
		lr.answer = bcFinalAnswer(content)
		lr.contentOK = lr.answer == bcThinkingAnswer
		lr.truncated = lr.answer == "" && r.FinishReason == "length"
		if ok, d := DetectRepetitionLoop(r.Content); ok {
			lr.loop = d
		} else if ok, d := DetectRepetitionLoop(reasoning); ok {
			lr.loop = d
		}
		m["reasoning_chars"] = lr.chars
		m["reasoning_tokens"] = lr.tokens
		m["reasoning_tokens_source"] = lr.tokenSrc
		m["completion_tokens"] = lr.completion
		m["content_ok"] = lr.contentOK
		m["answer"] = lr.answer
		m["finish_reason"] = lr.finish
		m["truncated"] = lr.truncated
		m["loop"] = lr.loop != ""
		if r.DecodeTPS > 0 {
			m["decode_tps"] = bcRound(r.DecodeTPS, 2)
		}
	}
	res.Metrics["levels"] = levelMetrics

	// Answer correctness.
	correct, wrong, truncated, succeeded := 0, 0, 0, 0
	anyReasoning := false
	for _, lr := range results {
		if !lr.ok {
			continue
		}
		succeeded++
		if lr.chars > 0 || lr.tokens > 0 {
			anyReasoning = true
		}
		switch {
		case lr.contentOK:
			correct++
		case lr.truncated:
			truncated++
			res.Warnings = append(res.Warnings, fmt.Sprintf("effort %s: hit max_tokens before answering (%d reasoning tokens)", lr.level, lr.tokens))
		default:
			wrong++
			res.Warnings = append(res.Warnings, fmt.Sprintf("effort %s: wrong answer %q (want %s)", lr.level, lr.answer, bcThinkingAnswer))
		}
	}
	if succeeded > 0 && correct == 0 && wrong > 0 {
		res.Errors = append(res.Errors, fmt.Sprintf("wrong answer at every effort level (want %s)", bcThinkingAnswer))
	}

	// Effort modulation.
	modulated := false
	compared := false
	var graded []*bcLevelResult
	for _, lr := range results {
		if lr.ok && !bcIsOffLevel(lr.level) {
			graded = append(graded, lr)
		}
	}
	sort.SliceStable(graded, func(i, j int) bool { return bcRankOf(graded[i].level) < bcRankOf(graded[j].level) })
	if !anyReasoning && succeeded > 0 {
		msg := "no separate reasoning field (reasoning_content/reasoning) at any effort level; cannot verify effort modulation"
		if inlineThink {
			msg += " (thinking appears inline as <think> tags in content: enable the server's reasoning parser)"
		}
		res.Warnings = append(res.Warnings, msg)
	} else {
		cmpOK := true
		if len(graded) >= 2 && bcRankOf(graded[0].level) != bcRankOf(graded[len(graded)-1].level) {
			compared = true
			lo, hi := graded[0], graded[len(graded)-1]
			if !(hi.tokens > lo.tokens && float64(hi.tokens) >= float64(lo.tokens)*1.1) {
				cmpOK = false
				res.Warnings = append(res.Warnings, fmt.Sprintf(
					"effort %s produced no more reasoning than %s (%d vs %d tokens): effort levels look collapsed",
					hi.level, lo.level, hi.tokens, lo.tokens))
			}
		}
		offOK := true
		for _, lr := range results {
			if lr.ok && bcIsOffLevel(lr.level) {
				compared = true
				if lr.chars > 200 || lr.tokens > 50 {
					offOK = false
					res.Warnings = append(res.Warnings, fmt.Sprintf(
						"effort %s still emitted reasoning (%d chars, %d tokens): thinking cannot be disabled", lr.level, lr.chars, lr.tokens))
				}
			}
		}
		modulated = compared && cmpOK && offOK
	}
	res.Metrics["modulated"] = modulated

	for _, lr := range results {
		if lr.loop != "" {
			res.Errors = append(res.Errors, fmt.Sprintf("effort %s: degenerate repetition loop: %s", lr.level, lr.loop))
		}
	}

	parts := make([]string, 0, len(results))
	for _, lr := range results {
		if lr.ok {
			parts = append(parts, fmt.Sprintf("%s=%dtok", lr.level, lr.tokens))
		} else {
			parts = append(parts, lr.level+"=err")
		}
	}
	levelsStr := strings.Join(parts, " ")
	switch {
	case len(res.Errors) > 0:
		res.Status = StatusFail
		res.Summary = levelsStr + "; " + res.Errors[0]
	case len(res.Warnings) > 0:
		res.Status = StatusWarn
		res.Summary = levelsStr + "; " + res.Warnings[0]
	default:
		res.Status = StatusPass
		if compared {
			res.Summary = levelsStr + "; reasoning modulates with effort, answers correct"
		} else {
			res.Summary = levelsStr + "; answers correct (single effort level, modulation not compared)"
		}
	}
	return bcFinish(&res, start)
}

func bcRankOf(level string) int {
	if r, ok := bcEffortRank[strings.ToLower(level)]; ok {
		return r
	}
	return bcEffortRank["medium"]
}

// bcArgLeaks finds byte-fallback leaks in tool-call arguments, both in the raw text and
// in decoded string values (Anthropic input may arrive with "<" escaped as <).
func bcArgLeaks(raw string) []string {
	if l := HasByteFallbackLeak(raw); len(l) > 0 {
		return l
	}
	var v any
	if json.Unmarshal([]byte(raw), &v) != nil {
		return nil
	}
	var sb strings.Builder
	var walk func(any)
	walk = func(x any) {
		switch t := x.(type) {
		case string:
			sb.WriteString(t)
			sb.WriteByte('\n')
		case []any:
			for _, e := range t {
				walk(e)
			}
		case map[string]any:
			for k, e := range t {
				sb.WriteString(k)
				sb.WriteByte('\n')
				walk(e)
			}
		}
	}
	walk(v)
	return HasByteFallbackLeak(sb.String())
}
