// Package telemetry turns the live metrics that inference engines expose into one
// uniform Snapshot, and polls external backends for liveness and telemetry.
//
// Three engine formats are understood:
//   - the JSON /metrics document served by Maya, Strata, sFNX and FNFL
//     ("json-metrics" adapter),
//   - llama-server Prometheus text plus its optional /slots JSON ("llamacpp"),
//   - the ComfyUI /queue JSON ("comfyui-queue").
//
// The parsers mirror localai/webchat/monitor.py so the coordinator and the bar
// monitor agree on what "generating" or "reading" means.
package telemetry

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

// Adapter names, matching types.TelemetrySpec.Adapter.
const (
	AdapterLlamaCpp     = "llamacpp"
	AdapterJSONMetrics  = "json-metrics"
	AdapterComfyUIQueue = "comfyui-queue"
	AdapterProxyOnly    = "proxy-only"
)

// Snapshot states.
const (
	StateIdle       = "idle"
	StateReading    = "reading"
	StateGenerating = "generating"
	StateBusy       = "busy"
	StateDown       = "down"
)

// Snapshot is the uniform live view of one engine.
type Snapshot struct {
	Healthy    bool   `json:"healthy"`
	State      string `json:"state"` // idle | reading | generating | busy | down
	SlotsTotal int    `json:"slots_total"`
	SlotsBusy  int    `json:"slots_busy"`
	Queued     int    `json:"queued"`

	// DecodeTPS is the current aggregate output speed (tokens/s) across slots.
	DecodeTPS float64 `json:"decode_tps"`
	// PrefillTPS is the current aggregate prompt-read speed (tokens/s); 0 when not reading.
	PrefillTPS float64 `json:"prefill_tps"`

	// Last completed request, where the engine reports it (json-metrics only).
	LastPromptTokens int     `json:"last_prompt_tokens"`
	LastReusedTokens int     `json:"last_reused_tokens"`
	LastPrefillMS    float64 `json:"last_prefill_ms"`

	GPUs []types.GPUState `json:"gpus,omitempty"`
}

// JSONDelta carries state between consecutive ParseJSONMetrics calls for one
// engine, used to derive a prompt-read speed from prompt_read progress when the
// engine reports no speed directly. The zero value is ready to use.
type JSONDelta struct {
	At      time.Time
	ReadSum float64
	Valid   bool
}

// LlamaCppDelta carries the previous counter readings for one llama-server so
// decode/prefill speeds can be computed from counter deltas. The zero value is
// ready to use.
type LlamaCppDelta struct {
	At             time.Time
	PredictedTotal float64
	PromptTotal    float64
	Valid          bool
}

// minDeltaWindow guards against division by tiny intervals (monitor.py uses 0.1 s).
const minDeltaWindow = 100 * time.Millisecond

// ParseJSONMetrics parses the Maya/Strata/sFNX/FNFL /metrics JSON document.
// prev may be nil; when non-nil it is read and updated in place so a prompt-read
// speed can be derived from prompt_read progress across polls.
func ParseJSONMetrics(data []byte, prev *JSONDelta) (Snapshot, error) {
	return parseJSONMetricsAt(data, prev, time.Now())
}

func parseJSONMetricsAt(data []byte, prev *JSONDelta, now time.Time) (Snapshot, error) {
	var doc map[string]any
	if err := json.Unmarshal(data, &doc); err != nil {
		return Snapshot{}, fmt.Errorf("json-metrics: %w", err)
	}
	if doc == nil {
		return Snapshot{}, errors.New("json-metrics: document is not an object")
	}
	live := asObject(doc["live"])
	eng := asObject(doc["engine"])
	slotList := asObjects(live["slots"])

	rawState := strings.ToLower(asString(live["state"]))
	if rawState == "" {
		rawState = StateIdle
	}

	var decoding, reading []map[string]any
	busySlots := 0
	for _, s := range slotList {
		st := strings.ToLower(asString(s["state"]))
		switch st {
		case "decoding", "generating":
			decoding = append(decoding, s)
		case "reading", "prefill":
			reading = append(reading, s)
		}
		if st != "" && st != StateIdle {
			busySlots++
		}
	}
	isGenerating := rawState == "generating" || rawState == "decoding" || len(decoding) > 0
	isReading := rawState == "reading" || rawState == "prefill" || len(reading) > 0

	// Output speed.
	var decodeTPS float64
	if isGenerating || isReading {
		if v, ok := asFloat(live["tok_s"]); ok && v > 0 {
			decodeTPS = v
		}
		if decodeTPS <= 0 {
			for _, s := range decoding {
				if v, ok := asFloat(s["tok_s"]); ok && v > 0 {
					decodeTPS += v
				}
			}
		}
	}

	// Active slots: sFNX/Strata expose live.running + live.slots; Maya exposes live.active.
	active := asInt(live["running"])
	if active == 0 {
		active = asInt(live["active"])
	}
	if active == 0 {
		active = busySlots
	}
	if active == 0 && (isGenerating || isReading) {
		active = 1
	}

	slotsTotal := asInt(live["parallel"])
	if slotsTotal == 0 {
		slotsTotal = asInt(eng["batch_slots"])
	}
	if slotsTotal == 0 {
		slotsTotal = asInt(eng["parallel"])
	}
	if slotsTotal == 0 {
		slotsTotal = len(slotList)
	}
	if slotsTotal > 0 && active > slotsTotal {
		active = slotsTotal
	}

	// Prompt-read speed: per-slot read_tok_s, then prefill_tok_s_mean, then prompt_read delta.
	var prefillTPS float64
	for _, s := range reading {
		if v, ok := asFloat(s["read_tok_s"]); ok && v > 0 {
			prefillTPS += v
		}
	}
	if prefillTPS <= 0 && isReading {
		if v, ok := asFloat(live["prefill_tok_s_mean"]); ok && v > 0 {
			prefillTPS = v
		}
	}
	var readSum float64
	if len(reading) > 0 {
		for _, s := range reading {
			if v, ok := asFloat(s["prompt_read"]); ok {
				readSum += v
			}
		}
	} else if rawState == "reading" {
		if v, ok := asFloat(live["prompt_read"]); ok {
			readSum = v
		}
	}
	if prev != nil {
		if isReading && readSum > 0 {
			if prefillTPS <= 0 && prev.Valid {
				dt := now.Sub(prev.At)
				dr := readSum - prev.ReadSum
				if dt > minDeltaWindow && dr > 0 {
					prefillTPS = dr / dt.Seconds()
				}
			}
			*prev = JSONDelta{At: now, ReadSum: readSum, Valid: true}
		} else {
			*prev = JSONDelta{}
		}
	}

	snap := Snapshot{
		Healthy:    true,
		SlotsTotal: slotsTotal,
		SlotsBusy:  active,
		Queued:     asInt(live["queued"]),
		DecodeTPS:  round1(decodeTPS),
		PrefillTPS: round1(prefillTPS),
	}
	switch {
	case rawState == "down" || rawState == "error":
		snap.Healthy = false
		snap.State = StateDown
	case isGenerating:
		snap.State = StateGenerating
	case isReading:
		snap.State = StateReading
	case active > 0:
		snap.State = StateBusy
	default:
		snap.State = StateIdle
	}

	if reqs, ok := doc["requests"].([]any); ok && len(reqs) > 0 {
		if last := asObject(reqs[0]); last != nil {
			snap.LastPromptTokens = asInt(last["prompt_tokens"])
			snap.LastReusedTokens = asInt(last["reused"])
			if v, ok := asFloat(last["prompt_ms"]); ok && v > 0 {
				snap.LastPrefillMS = v
			}
		}
	}

	hw := asObject(doc["hardware"])
	for _, g := range asObjects(hw["gpus"]) {
		snap.GPUs = append(snap.GPUs, parseJSONGPU(g))
	}
	return snap, nil
}

const bytesPerGiB = 1024 * 1024 * 1024

func parseJSONGPU(g map[string]any) types.GPUState {
	name := asString(g["name"])
	if name == "" {
		name = "GPU"
	}
	name = strings.ReplaceAll(name, "Tesla PG500-216", "V100 32GB")
	used, _ := asFloat(g["mem_used"])
	total, _ := asFloat(g["mem_total"])
	gs := types.GPUState{
		BackendIndex: asInt(g["index"]),
		Name:         name,
		UtilPct:      asInt(g["util"]),
		VRAMUsedGB:   round2(used / bytesPerGiB),
		VRAMTotalGB:  round2(total / bytesPerGiB),
		UUID:         asString(g["uuid"]),
		PCIAddr:      firstString(g, "pci_addr", "pci_bus_id", "pci"),
		Backend:      asString(g["backend"]),
	}
	if v, ok := asFloat(g["temp"]); ok {
		gs.TempC = round1(v)
	}
	if v, ok := asFloat(g["power"]); ok {
		gs.PowerW = round1(v)
	}
	return gs
}

// ParseLlamaCppMetrics parses llama-server Prometheus text (/metrics) and, when
// slotsJSON is non-empty, its /slots array. prev may be nil; when non-nil it is
// read and updated in place so decode/prefill speeds come from counter deltas
// between polls. now should be the coordinator's monotonic clock (time.Now()).
func ParseLlamaCppMetrics(promText string, slotsJSON []byte, prev *LlamaCppDelta, now time.Time) (Snapshot, error) {
	m := parsePrometheus(promText)
	predicted, hasPred := m["llamacpp:tokens_predicted_total"]
	prompt, hasPrompt := m["llamacpp:prompt_tokens_total"]
	processingF, hasProc := m["llamacpp:requests_processing"]
	deferredF := m["llamacpp:requests_deferred"]
	if !hasPred && !hasPrompt && !hasProc {
		return Snapshot{}, errors.New("llamacpp: no llamacpp:* metrics found")
	}
	processing := int(processingF)
	deferred := int(deferredF)

	var decodeTPS, prefillTPS float64
	if prev != nil {
		if prev.Valid && processing > 0 {
			dt := now.Sub(prev.At)
			dTok := predicted - prev.PredictedTotal
			dPrompt := prompt - prev.PromptTotal
			if dt > minDeltaWindow && dTok > 0 {
				decodeTPS = dTok / dt.Seconds()
			}
			if dt > minDeltaWindow && dPrompt > 0 {
				prefillTPS = dPrompt / dt.Seconds()
			}
		}
		*prev = LlamaCppDelta{At: now, PredictedTotal: predicted, PromptTotal: prompt, Valid: true}
	}

	snap := Snapshot{
		Healthy:    true,
		SlotsBusy:  processing,
		Queued:     deferred,
		DecodeTPS:  round1(decodeTPS),
		PrefillTPS: round1(prefillTPS),
	}

	if len(strings.TrimSpace(string(slotsJSON))) > 0 {
		total, busy, ok, err := parseLlamaSlots(slotsJSON)
		if err != nil {
			return Snapshot{}, err
		}
		if ok {
			snap.SlotsTotal = total
			snap.SlotsBusy = busy
		}
	}
	if snap.SlotsTotal > 0 && snap.SlotsBusy > snap.SlotsTotal {
		snap.SlotsBusy = snap.SlotsTotal
	}

	switch {
	case snap.SlotsBusy > 0 && decodeTPS > 0.1:
		snap.State = StateGenerating
	case snap.SlotsBusy > 0:
		snap.State = StateReading
	default:
		snap.State = StateIdle
	}
	return snap, nil
}

// parseLlamaSlots reads llama-server /slots. ok is false (with no error) when the
// body is valid JSON but not an array, e.g. the error object returned when the
// endpoint is disabled.
func parseLlamaSlots(data []byte) (total, busy int, ok bool, err error) {
	var raw any
	if err := json.Unmarshal(data, &raw); err != nil {
		return 0, 0, false, fmt.Errorf("llamacpp /slots: %w", err)
	}
	arr, isArr := raw.([]any)
	if !isArr {
		return 0, 0, false, nil
	}
	for _, item := range arr {
		s := asObject(item)
		if s == nil {
			continue
		}
		total++
		if b, isBool := s["is_processing"].(bool); isBool {
			if b {
				busy++
			}
			continue
		}
		// Older llama-server: state 0 = idle, anything else = processing.
		if st, hasState := asFloat(s["state"]); hasState && st != 0 {
			busy++
		}
	}
	return total, busy, true, nil
}

// parsePrometheus sums sample values per metric name (labels ignored).
func parsePrometheus(text string) map[string]float64 {
	out := make(map[string]float64)
	sc := bufio.NewScanner(strings.NewReader(text))
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		var name, rest string
		if i := strings.IndexByte(line, '{'); i >= 0 {
			j := strings.LastIndexByte(line, '}')
			if j < i {
				continue
			}
			name, rest = line[:i], line[j+1:]
		} else {
			fields := strings.Fields(line)
			if len(fields) < 2 {
				continue
			}
			name, rest = fields[0], strings.Join(fields[1:], " ")
		}
		fields := strings.Fields(rest)
		if len(fields) == 0 {
			continue
		}
		v, err := strconv.ParseFloat(fields[0], 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			continue
		}
		out[strings.TrimSpace(name)] += v
	}
	return out
}

// ParseComfyUIQueue parses ComfyUI /queue: one slot, busy while a prompt runs.
func ParseComfyUIQueue(data []byte) (Snapshot, error) {
	var q struct {
		Running []json.RawMessage `json:"queue_running"`
		Pending []json.RawMessage `json:"queue_pending"`
	}
	if err := json.Unmarshal(data, &q); err != nil {
		return Snapshot{}, fmt.Errorf("comfyui-queue: %w", err)
	}
	snap := Snapshot{
		Healthy:    true,
		State:      StateIdle,
		SlotsTotal: 1,
		SlotsBusy:  min(1, len(q.Running)),
		Queued:     len(q.Pending),
	}
	if snap.SlotsBusy > 0 {
		snap.State = StateBusy
	}
	return snap, nil
}

// --- loose JSON helpers (engines emit nulls, ints, floats and numeric strings) ---

func asObject(v any) map[string]any {
	m, _ := v.(map[string]any)
	return m
}

func asObjects(v any) []map[string]any {
	arr, _ := v.([]any)
	out := make([]map[string]any, 0, len(arr))
	for _, it := range arr {
		if m, ok := it.(map[string]any); ok {
			out = append(out, m)
		}
	}
	return out
}

func asString(v any) string {
	switch t := v.(type) {
	case string:
		return t
	case float64:
		return strconv.FormatFloat(t, 'f', -1, 64)
	default:
		return ""
	}
}

func firstString(m map[string]any, keys ...string) string {
	for _, k := range keys {
		if s := asString(m[k]); s != "" {
			return s
		}
	}
	return ""
}

func asFloat(v any) (float64, bool) {
	switch t := v.(type) {
	case float64:
		if math.IsNaN(t) || math.IsInf(t, 0) {
			return 0, false
		}
		return t, true
	case string:
		f, err := strconv.ParseFloat(strings.TrimSpace(t), 64)
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
			return 0, false
		}
		return f, true
	case bool:
		if t {
			return 1, true
		}
		return 0, true
	default:
		return 0, false
	}
}

func asInt(v any) int {
	f, ok := asFloat(v)
	if !ok {
		return 0
	}
	return int(f)
}

func round1(v float64) float64 { return math.Round(v*10) / 10 }
func round2(v float64) float64 { return math.Round(v*100) / 100 }
