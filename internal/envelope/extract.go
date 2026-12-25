// Package envelope turns an inbound LLM API request into the sanitized
// types.Request metadata the scheduler works on (DESIGN.md §5 Stage 1).
//
// No prompt or message text survives extraction: the Request carries only
// sizes, flags, header-derived routing hints and keyed HMAC digests.
package envelope

import (
	"bytes"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

// MediaTokens is the fixed token allowance per image / document / audio part.
const MediaTokens = 1024

// Request headers understood by Extract.
const (
	HeaderPriority    = "X-Tarmac-Priority"
	HeaderSession     = "X-Tarmac-Session"
	HeaderPin         = "X-Tarmac-Pin"
	HeaderMaxWaitMs   = "X-Tarmac-Max-Wait-Ms"
	HeaderRoutingMode = "X-Tarmac-Routing-Mode"
)

// maxWaitLimit bounds X-Tarmac-Max-Wait-Ms so the duration cannot overflow.
const maxWaitLimit = 7 * 24 * time.Hour

// hashHexLen is how many hex characters of each HMAC are kept (128 bits).
const hashHexLen = 32

var (
	// ErrInvalidRequest marks client errors (map to HTTP 400).
	ErrInvalidRequest = errors.New("invalid request")
	// ErrStatefulResponsesUnsupported is returned for /v1/responses requests that
	// reference server-side state (previous_response_id or conversation). It also
	// matches ErrInvalidRequest via errors.Is.
	ErrStatefulResponsesUnsupported = errors.New("stateful Responses API requests (previous_response_id / conversation) are not supported; resend the full input")
	// ErrUnsupportedProtocol is returned for protocols Extract does not parse.
	ErrUnsupportedProtocol = errors.New("protocol has no request envelope")
	// ErrMissingClusterSecret is returned when no cluster secret is configured.
	ErrMissingClusterSecret = errors.New("cluster secret is required for session hashing")
)

func invalid(format string, args ...any) error {
	return fmt.Errorf("%w: %s", ErrInvalidRequest, fmt.Sprintf(format, args...))
}

// Measurement describes the prompt size inputs behind EstPromptTokens, for
// feeding RatioCalibrator.ObserveMeasured once the engine reports usage.
type Measurement struct {
	// EffectiveBytes counts prompt text bytes (string values, object keys and
	// number literals) with media payloads, cache_control and opaque reasoning
	// signatures removed.
	EffectiveBytes int
	// MediaParts counts image / document / file / audio parts, each estimated at MediaTokens.
	MediaParts int
}

// Extract parses body for the given protocol and returns its sanitized request
// envelope. keyName namespaces all hashes; clusterSecret keys them. cal may be
// nil (default ratio). Errors wrap ErrInvalidRequest (or are one of the other
// exported sentinels).
//
// The returned Request has a fresh ID, Arrival = now, and Priority taken from
// X-Tarmac-Priority as-is (PriorityUnset when absent): capping by the API key
// and alias overrides is the caller's job, as is checking pin permission.
func Extract(protocol types.ProtocolKind, headers http.Header, body []byte, keyName string, clusterSecret []byte, now time.Time, cal *RatioCalibrator) (*types.Request, error) {
	req, _, err := ExtractWithMeasurement(protocol, headers, body, keyName, clusterSecret, now, cal)
	return req, err
}

// ExtractWithMeasurement is Extract that also returns the Measurement used for
// the token estimate.
//
// PrefixHashes layout: [0] tools, [1] system (Anthropic system / Responses
// instructions; empty for chat completions, whose system prompt is a message),
// [2+i] everything through message (or Responses input item) i. Each entry is a
// cumulative keyed hash, so equal entries mean equal prefixes.
//
// SessionKey preference: X-Tarmac-Session header, then a client-supplied
// session id (Anthropic metadata.user_id, OpenAI prompt_cache_key), then the
// prefix through the first user message (or the whole prefix if there is none).
func ExtractWithMeasurement(protocol types.ProtocolKind, headers http.Header, body []byte, keyName string, clusterSecret []byte, now time.Time, cal *RatioCalibrator) (*types.Request, Measurement, error) {
	var m Measurement
	if len(clusterSecret) == 0 {
		return nil, m, ErrMissingClusterSecret
	}
	switch protocol {
	case types.ProtocolOpenAIChat, types.ProtocolOpenAICompletions, types.ProtocolOpenAIEmbeddings, types.ProtocolOpenAIResponses, types.ProtocolAnthropicMessages, types.ProtocolAnthropicCountTokens:
	default:
		return nil, m, fmt.Errorf("%w: %q", ErrUnsupportedProtocol, protocol)
	}

	root, err := decodeObject(body)
	if err != nil {
		return nil, m, err
	}

	req := &types.Request{
		ID:         newRequestID(),
		Arrival:    now,
		Protocol:   protocol,
		APIKeyName: keyName,
	}

	if v, ok := root["model"]; ok && v != nil {
		s, ok := v.(string)
		if !ok {
			return nil, m, invalid("model must be a string")
		}
		req.RequestedModel = s
	}

	if protocol == types.ProtocolOpenAIResponses {
		if present(root["previous_response_id"]) || present(root["conversation"]) {
			return nil, m, fmt.Errorf("%w: %w", ErrInvalidRequest, ErrStatefulResponsesUnsupported)
		}
	}

	if req.MaxTokens, err = maxTokens(root); err != nil {
		return nil, m, err
	}

	if err := applyHeaders(req, headers); err != nil {
		return nil, m, err
	}

	// Prompt segments: tools, system, then one per message / input item.
	tools := root["tools"]
	if tools != nil {
		arr, ok := tools.([]any)
		if !ok {
			return nil, m, invalid("tools must be an array")
		}
		req.HasTools = len(arr) > 0
	}

	var system any
	var msgs []any
	switch protocol {
	case types.ProtocolOpenAIChat:
		if msgs, err = requireArray(root, "messages"); err != nil {
			return nil, m, err
		}
	case types.ProtocolAnthropicMessages, types.ProtocolAnthropicCountTokens:
		system = normalizeSystemBlocks(root["system"])
		if msgs, err = requireArray(root, "messages"); err != nil {
			return nil, m, err
		}
	case types.ProtocolOpenAIResponses:
		system = root["instructions"]
		switch in := root["input"].(type) {
		case string:
			msgs = []any{map[string]any{"role": "user", "content": in}}
		case []any:
			msgs = in
		case nil:
			return nil, m, invalid("input is required")
		default:
			return nil, m, invalid("input must be a string or an array")
		}
	case types.ProtocolOpenAIEmbeddings:
		switch in := root["input"].(type) {
		case string:
			msgs = []any{map[string]any{"role": "user", "content": in}}
		case []any:
			msgs = in
		case nil:
			return nil, m, invalid("input is required")
		default:
			return nil, m, invalid("input must be a string or an array")
		}
	case types.ProtocolOpenAICompletions:
		switch pr := root["prompt"].(type) {
		case string:
			msgs = []any{map[string]any{"role": "user", "content": pr}}
		case []any:
			msgs = pr
		case nil:
			return nil, m, invalid("prompt is required")
		default:
			return nil, m, invalid("prompt must be a string or an array")
		}
	}

	sc := &scanner{}
	segments := make([][]byte, 0, len(msgs)+2)
	for i, seg := range append([]any{tools, system}, msgs...) {
		if i == 0 {
			b, err := canonical(sc.cleanLiteral(seg))
			if err != nil {
				return nil, m, invalid("encode tools: %v", err)
			}
			segments = append(segments, b)
			continue
		}
		if mm, ok := seg.(map[string]any); ok {
			if c, has := mm["content"]; has {
				// Normalize string content to a single text block on a shallow copy so
				// equivalent string/block encodings across turns hash identically.
				cp := make(map[string]any, len(mm))
				for k, v := range mm {
					cp[k] = v
				}
				if role, _ := mm["role"].(string); role == "system" {
					cp["content"] = normalizeSystemBlocks(c)
				} else {
					cp["content"] = normalizeContent(c)
				}
				seg = cp
			}
		}
		b, err := canonical(sc.clean(seg))
		if err != nil {
			return nil, m, invalid("encode prompt segment: %v", err)
		}
		segments = append(segments, b)
	}
	m = Measurement{EffectiveBytes: sc.bytes, MediaParts: sc.media}
	req.HasImage = sc.image

	ns := namespaceKey(clusterSecret, keyName)
	states := prefixChain(ns, segments)
	req.PrefixHashes = make([]string, len(states))
	for i, st := range states {
		req.PrefixHashes[i] = hex.EncodeToString(st[:])[:hashHexLen]
	}

	req.SessionKey = sessionKey(ns, headers, root, protocol, msgs, states)
	req.EstPromptTokens = cal.Estimate(req.SessionKey, m.EffectiveBytes) + m.MediaParts*MediaTokens
	return req, m, nil
}

func decodeObject(body []byte) (map[string]any, error) {
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, invalid("body is not valid JSON: %v", err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, invalid("body has trailing data after the JSON object")
	}
	root, ok := v.(map[string]any)
	if !ok {
		return nil, invalid("body must be a JSON object")
	}
	return root, nil
}

func present(v any) bool {
	switch x := v.(type) {
	case nil:
		return false
	case string:
		return x != ""
	}
	return true
}

func requireArray(root map[string]any, key string) ([]any, error) {
	v, ok := root[key]
	if !ok || v == nil {
		return nil, invalid("%s is required", key)
	}
	arr, ok := v.([]any)
	if !ok {
		return nil, invalid("%s must be an array", key)
	}
	return arr, nil
}

// normalizeContent turns string content into a single text block; other values pass through.
func normalizeContent(v any) any {
	if s, ok := v.(string); ok {
		return []any{map[string]any{"type": "text", "text": s}}
	}
	return v
}

const anthropicBillingHeaderPrefix = "x-anthropic-billing-header:"

// normalizeAnthropicBillingHeader masks the per-request cch=<hex> fingerprint
// inside a Claude Code billing header line so prefix hashes stay stable across
// turns and subagents, matching llama.cpp's server-side normalization.
func normalizeAnthropicBillingHeader(s string) string {
	if !strings.HasPrefix(s, anthropicBillingHeaderPrefix) {
		return s
	}
	lineEnd := strings.IndexAny(s, "\r\n")
	if lineEnd < 0 {
		lineEnd = len(s)
	}
	idx := strings.Index(s[len(anthropicBillingHeaderPrefix):lineEnd], "cch=")
	if idx < 0 {
		return s
	}
	valStart := len(anthropicBillingHeaderPrefix) + idx + len("cch=")
	valEnd := valStart
	for valEnd < lineEnd && s[valEnd] != ';' && s[valEnd] != ' ' && s[valEnd] != '\t' {
		valEnd++
	}
	if valEnd == valStart {
		return s
	}
	return s[:valStart] + "00000" + s[valEnd:]
}

// normalizeSystemBlocks normalizes string/block system content and masks any
// volatile Anthropic billing header cch= fingerprint in text blocks.
func normalizeSystemBlocks(v any) any {
	blocks, ok := normalizeContent(v).([]any)
	if !ok {
		return v
	}
	var out []any
	for i, item := range blocks {
		mm, ok := item.(map[string]any)
		if !ok {
			continue
		}
		if typ, _ := mm["type"].(string); typ != "text" {
			continue
		}
		txt, ok := mm["text"].(string)
		if !ok {
			continue
		}
		norm := normalizeAnthropicBillingHeader(txt)
		if norm == txt {
			continue
		}
		if out == nil {
			out = make([]any, len(blocks))
			copy(out, blocks)
		}
		cp := make(map[string]any, len(mm))
		for k, val := range mm {
			cp[k] = val
		}
		cp["text"] = norm
		out[i] = cp
	}
	if out != nil {
		return out
	}
	return blocks
}

func maxTokens(root map[string]any) (int, error) {
	for _, k := range []string{"max_tokens", "max_completion_tokens", "max_output_tokens"} {
		v, ok := root[k]
		if !ok || v == nil {
			continue
		}
		n, ok := v.(json.Number)
		if !ok {
			return 0, invalid("%s must be a number", k)
		}
		i, err := strconv.ParseInt(n.String(), 10, 64)
		if err != nil || i < 0 || i > math.MaxInt32 {
			return 0, invalid("%s must be a non-negative integer", k)
		}
		return int(i), nil
	}
	return 0, nil
}

func applyHeaders(req *types.Request, h http.Header) error {
	if h == nil {
		return nil
	}
	if v := strings.TrimSpace(h.Get(HeaderPriority)); v != "" {
		p, err := types.ParsePriority(v)
		if err != nil {
			return invalid("%s: %v", HeaderPriority, err)
		}
		req.Priority = p
	}
	if v := strings.TrimSpace(h.Get(HeaderPin)); v != "" {
		node, recipe, err := ParsePin(v)
		if err != nil {
			return err
		}
		req.PinNode, req.PinRecipe = node, recipe
	}
	if v := strings.TrimSpace(h.Get(HeaderRoutingMode)); v != "" {
		rm, err := types.ParseRoutingMode(v)
		if err != nil {
			return invalid("%s: %v", HeaderRoutingMode, err)
		}
		req.RoutingMode = rm
	}
	if v := strings.TrimSpace(h.Get(HeaderMaxWaitMs)); v != "" {
		ms, err := strconv.ParseInt(v, 10, 64)
		if err != nil || ms < 0 {
			return invalid("%s must be a non-negative integer", HeaderMaxWaitMs)
		}
		d := time.Duration(ms) * time.Millisecond
		if ms > int64(maxWaitLimit/time.Millisecond) {
			d = maxWaitLimit
		}
		if d == 0 {
			// 0 means "do not queue"; MaxWait == 0 means "no limit", so use the smallest wait.
			d = time.Millisecond
		}
		req.MaxWait = d
	}
	return nil
}

// ParsePin parses an X-Tarmac-Pin value of the form "recipe", "recipe@node" or
// "@node" (node only). The explicit prefixes "node:<id>" and "recipe:<name>"
// are also accepted. A bare value without "@" or a prefix is a recipe name.
func ParsePin(v string) (node, recipe string, err error) {
	v = strings.TrimSpace(v)
	switch {
	case strings.HasPrefix(v, "node:"):
		node = strings.TrimSpace(strings.TrimPrefix(v, "node:"))
	case strings.HasPrefix(v, "recipe:"):
		recipe = strings.TrimSpace(strings.TrimPrefix(v, "recipe:"))
	default:
		r, n, hasAt := strings.Cut(v, "@")
		recipe, node = strings.TrimSpace(r), strings.TrimSpace(n)
		if hasAt && node == "" {
			return "", "", invalid("%s %q: node after @ is empty", HeaderPin, v)
		}
	}
	if node == "" && recipe == "" {
		return "", "", invalid("%s %q names neither a node nor a recipe", HeaderPin, v)
	}
	if strings.ContainsAny(node+recipe, "@ \t,") {
		return "", "", invalid("%s %q is malformed (want recipe, recipe@node, or @node)", HeaderPin, v)
	}
	return node, recipe, nil
}

func newRequestID() string {
	return "req_" + strings.ToLower(rand.Text())
}

// canonical encodes v as compact JSON with sorted object keys and no HTML escaping.
func canonical(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}

// scanner strips media payloads and volatile fields while counting effective bytes.
type scanner struct {
	bytes int
	media int
	image bool
	// literal > 0 while inside tool schemas or tool_use inputs: arbitrary user
	// JSON there is never treated as a media part.
	literal int
}

var mediaTypes = map[string]bool{
	"image_url":   true, // OpenAI chat
	"input_image": true, // OpenAI Responses
	"image":       true, // Anthropic
	"document":    true, // Anthropic (unless a plain-text source)
	"file":        true, // OpenAI chat file part
	"input_file":  true, // OpenAI Responses
	"input_audio": true, // OpenAI audio
}

var imageTypes = map[string]bool{"image_url": true, "input_image": true, "image": true}

// clean returns a copy of v suitable for hashing: media parts become a small
// digest placeholder, cache_control and opaque reasoning payloads are dropped,
// and every other string / key / number counts toward the effective bytes.
func (s *scanner) clean(v any) any {
	switch x := v.(type) {
	case map[string]any:
		typ, _ := x["type"].(string)
		if s.literal == 0 && s.isMedia(typ, x) {
			s.media++
			if imageTypes[typ] || typ == "" {
				s.image = true
			}
			if typ == "" {
				typ = "image_url"
			}
			sum := sha256.New()
			if b, err := canonical(x); err == nil {
				sum.Write(b)
			}
			return map[string]any{"type": typ, "media_sha256": hex.EncodeToString(sum.Sum(nil))}
		}
		out := make(map[string]any, len(x))
		for k, val := range x {
			if skipField(typ, k, val) {
				continue
			}
			s.bytes += len(k)
			if k == "input" && (typ == "tool_use" || typ == "server_tool_use") {
				out[k] = s.cleanLiteral(val)
				continue
			}
			out[k] = s.clean(val)
		}
		return out
	case []any:
		out := make([]any, len(x))
		for i, val := range x {
			out[i] = s.clean(val)
		}
		return out
	case string:
		s.bytes += len(x)
		return x
	case json.Number:
		s.bytes += len(x)
		return x
	default:
		return v
	}
}

// cleanLiteral cleans v with media detection disabled.
func (s *scanner) cleanLiteral(v any) any {
	s.literal++
	defer func() { s.literal-- }()
	return s.clean(v)
}

func (s *scanner) isMedia(typ string, x map[string]any) bool {
	if typ == "" {
		// Some clients omit "type" on OpenAI image parts.
		_, ok := x["image_url"]
		return ok
	}
	if !mediaTypes[typ] {
		return false
	}
	if typ == "document" {
		// Anthropic plain-text / content-block documents are text: count them normally.
		if src, ok := x["source"].(map[string]any); ok {
			if st, _ := src["type"].(string); st == "text" || st == "content" {
				return false
			}
		}
	}
	return true
}

// skipField reports fields that are not prompt text and must not affect hashes:
// cache_control moves between turns (Claude Code re-marks the latest message),
// and reasoning signatures / encrypted payloads are opaque to local engines.
func skipField(typ, key string, val any) bool {
	switch key {
	case "cache_control":
		_, isObj := val.(map[string]any)
		return isObj
	case "signature":
		return typ == "thinking"
	case "data":
		return typ == "redacted_thinking"
	case "encrypted_content":
		return typ == "reasoning"
	}
	return false
}

func hmacSum(key []byte, parts ...[]byte) [32]byte {
	mac := hmac.New(sha256.New, key)
	for _, p := range parts {
		mac.Write(p)
	}
	var out [32]byte
	copy(out[:], mac.Sum(nil))
	return out
}

// namespaceKey derives the per-API-key HMAC key from the cluster secret.
func namespaceKey(clusterSecret []byte, keyName string) []byte {
	k := hmacSum(clusterSecret, []byte("tarmac/v1/namespace\x00"), []byte(keyName))
	return k[:]
}

var segmentTags = [...]byte{'T', 'S'}

// prefixChain returns the cumulative HMAC state after each segment.
func prefixChain(ns []byte, segments [][]byte) [][32]byte {
	states := make([][32]byte, len(segments))
	var prev [32]byte
	var lenBuf [8]byte
	for i, seg := range segments {
		tag := byte('M')
		if i < len(segmentTags) {
			tag = segmentTags[i]
		}
		binary.BigEndian.PutUint64(lenBuf[:], uint64(len(seg)))
		prev = hmacSum(ns, []byte("tarmac/v1/prefix\x00"), prev[:], []byte{tag}, lenBuf[:], seg)
		states[i] = prev
	}
	return states
}

func sessionKey(ns []byte, h http.Header, root map[string]any, protocol types.ProtocolKind, msgs []any, states [][32]byte) string {
	derive := func(kind, v string) string {
		sum := hmacSum(ns, []byte("tarmac/v1/session\x00"), []byte(kind), []byte{0}, []byte(v))
		return hex.EncodeToString(sum[:])[:hashHexLen]
	}
	if h != nil {
		if v := strings.TrimSpace(h.Get(HeaderSession)); v != "" {
			return derive("header", v)
		}
	}
	switch protocol {
	case types.ProtocolAnthropicMessages, types.ProtocolAnthropicCountTokens:
		if md, ok := root["metadata"].(map[string]any); ok {
			if uid, _ := md["user_id"].(string); uid != "" {
				return derive("anthropic-user", uid)
			}
		}
	case types.ProtocolOpenAIChat, types.ProtocolOpenAICompletions, types.ProtocolOpenAIEmbeddings, types.ProtocolOpenAIResponses:
		if k, _ := root["prompt_cache_key"].(string); k != "" {
			return derive("prompt-cache-key", k)
		}
	}
	// Fall back to the prefix through the first user message: stable for the
	// whole conversation while it grows.
	anchor := len(states) - 1
	for i, msg := range msgs {
		if mm, ok := msg.(map[string]any); ok && mm["role"] == "user" {
			anchor = 2 + i
			break
		}
	}
	return derive("prefix", hex.EncodeToString(states[anchor][:]))
}
