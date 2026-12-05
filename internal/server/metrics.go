package server

import (
	"bytes"
	"math"
	"net/http"
	"sort"
	"strconv"
	"strings"

	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/types"
)

// Prometheus text exposition format 0.0.4, written by hand (no client library).
const metricsContentType = "text/plain; version=0.0.4; charset=utf-8"

// hwprobe reports sizes in GiB (named "GB" in the shared types).
const bytesPerGiB = 1 << 30

// nodeHealthStates lists every NodeHealth value so tarmac_nodes_total always
// exposes the same series, including zeros.
var nodeHealthStates = []types.NodeHealth{
	types.NodeHealthy,
	types.NodeSuspect,
	types.NodeOffline,
	types.NodeDraining,
}

// handleMetrics serves fleet state in the Prometheus text format. Output is
// deterministic: families in a fixed order, series sorted by label values.
func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		w.WriteHeader(http.StatusMethodNotAllowed)
		_, _ = w.Write([]byte("method not allowed\n"))
		return
	}
	body := renderMetrics(s.Engine.DashboardSnapshot())
	w.Header().Set("Content-Type", metricsContentType)
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Content-Length", strconv.Itoa(len(body)))
	w.WriteHeader(http.StatusOK)
	if r.Method == http.MethodHead {
		return
	}
	_, _ = w.Write(body)
}

// handleAdminMetrics serves handleMetrics behind an admin-scope API key, for
// exposing /metrics on the main (data-plane) listener.
func (s *Server) handleAdminMetrics(w http.ResponseWriter, r *http.Request) {
	if _, ok := s.requireAuth(w, r, true); !ok {
		return
	}
	s.handleMetrics(w, r)
}

// metricSeries is one sample: label pairs in declaration order plus a value.
type metricSeries struct {
	labels []string // name, value, name, value, ...
	value  float64
}

// metricFamily collects samples for one metric name.
type metricFamily struct {
	name, help, typ string
	series          []metricSeries
}

func (f *metricFamily) add(value float64, labels ...string) {
	f.series = append(f.series, metricSeries{labels: labels, value: value})
}

func (f *metricFamily) write(b *bytes.Buffer) {
	b.WriteString("# HELP ")
	b.WriteString(f.name)
	b.WriteByte(' ')
	b.WriteString(escapeHelp(f.help))
	b.WriteString("\n# TYPE ")
	b.WriteString(f.name)
	b.WriteByte(' ')
	b.WriteString(f.typ)
	b.WriteByte('\n')
	sort.SliceStable(f.series, func(i, j int) bool {
		return lessLabels(f.series[i].labels, f.series[j].labels)
	})
	for _, s := range f.series {
		b.WriteString(f.name)
		if len(s.labels) > 0 {
			b.WriteByte('{')
			for i := 0; i+1 < len(s.labels); i += 2 {
				if i > 0 {
					b.WriteByte(',')
				}
				b.WriteString(s.labels[i])
				b.WriteString(`="`)
				b.WriteString(escapeLabelValue(s.labels[i+1]))
				b.WriteByte('"')
			}
			b.WriteByte('}')
		}
		b.WriteByte(' ')
		b.WriteString(formatFloat(s.value))
		b.WriteByte('\n')
	}
}

func lessLabels(a, b []string) bool {
	for i := 1; i < len(a) && i < len(b); i += 2 {
		if a[i] != b[i] {
			return a[i] < b[i]
		}
	}
	return len(a) < len(b)
}

var (
	labelEscaper = strings.NewReplacer(`\`, `\\`, `"`, `\"`, "\n", `\n`)
	helpEscaper  = strings.NewReplacer(`\`, `\\`, "\n", `\n`)
)

func escapeLabelValue(v string) string { return labelEscaper.Replace(v) }
func escapeHelp(v string) string       { return helpEscaper.Replace(v) }

func formatFloat(v float64) string {
	switch {
	case math.IsNaN(v):
		return "NaN"
	case math.IsInf(v, 1):
		return "+Inf"
	case math.IsInf(v, -1):
		return "-Inf"
	}
	return strconv.FormatFloat(v, 'g', -1, 64)
}

func boolFloat(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

// gpuVendor derives a stable vendor label from the probe backend and board name.
func gpuVendor(g types.GPUState) string {
	switch strings.ToLower(g.Backend) {
	case "cuda":
		return "nvidia"
	case "rocm", "hip":
		return "amd"
	case "metal":
		return "apple"
	case "sycl", "level-zero", "oneapi":
		return "intel"
	}
	name := strings.ToLower(g.Name)
	switch {
	case strings.Contains(name, "nvidia"), strings.Contains(name, "geforce"),
		strings.Contains(name, "tesla"), strings.Contains(name, "quadro"):
		return "nvidia"
	case strings.Contains(name, "amd"), strings.Contains(name, "radeon"), strings.Contains(name, "instinct"):
		return "amd"
	case strings.Contains(name, "intel"), strings.Contains(name, "arc"):
		return "intel"
	case strings.Contains(name, "apple"):
		return "apple"
	}
	return "unknown"
}

// instanceKey identifies one {node,recipe,model} series. Two instances of the
// same recipe on one node are summed so label sets stay unique.
type instanceKey struct{ node, recipe, model string }

type instanceAgg struct {
	busy, total, prefill, decode float64
	up                           map[string]float64 // status -> 1 if any ready
}

// renderMetrics turns one dashboard snapshot into a Prometheus text payload.
func renderMetrics(snap scheduler.DashboardSnapshot) []byte {
	nodesTotal := &metricFamily{name: "tarmac_nodes_total", typ: "gauge", help: "Number of known nodes by heartbeat health state."}
	nodeHealthy := &metricFamily{name: "tarmac_node_healthy", typ: "gauge", help: "1 if the node is healthy (admitting work), else 0."}
	nodeDraining := &metricFamily{name: "tarmac_node_draining", typ: "gauge", help: "1 if the node is draining, else 0."}
	ramTotal := &metricFamily{name: "tarmac_host_ram_total_bytes", typ: "gauge", help: "Host physical RAM in bytes."}
	ramAvail := &metricFamily{name: "tarmac_host_ram_available_bytes", typ: "gauge", help: "Host available RAM in bytes."}
	load1 := &metricFamily{name: "tarmac_host_load1m", typ: "gauge", help: "Host 1-minute load average."}
	vramUsed := &metricFamily{name: "tarmac_gpu_vram_used_bytes", typ: "gauge", help: "GPU VRAM in use in bytes. The model label is the GPU board name."}
	vramTotal := &metricFamily{name: "tarmac_gpu_vram_total_bytes", typ: "gauge", help: "GPU VRAM capacity in bytes. The model label is the GPU board name."}
	gpuTemp := &metricFamily{name: "tarmac_gpu_temp_celsius", typ: "gauge", help: "GPU temperature in degrees Celsius (omitted when the probe reports none)."}
	gpuPower := &metricFamily{name: "tarmac_gpu_power_watts", typ: "gauge", help: "GPU board power draw in watts (omitted when the probe reports none)."}
	gpuUtil := &metricFamily{name: "tarmac_gpu_utilization_ratio", typ: "gauge", help: "GPU busy ratio from 0 to 1."}
	gpuForeign := &metricFamily{name: "tarmac_gpu_foreign_busy", typ: "gauge", help: "1 if VRAM on the GPU is held by a process Tarmac does not manage, else 0."}
	instUp := &metricFamily{name: "tarmac_instance_up", typ: "gauge", help: "1 if the engine instance is ready, else 0; status carries the lifecycle state."}
	instBusy := &metricFamily{name: "tarmac_instance_slots_busy", typ: "gauge", help: "Requests in flight on the instance."}
	instTotal := &metricFamily{name: "tarmac_instance_slots_total", typ: "gauge", help: "Parallel request slots on the instance."}
	instPrefill := &metricFamily{name: "tarmac_instance_prefill_tps", typ: "gauge", help: "Effective prompt read rate in tokens per second at current concurrency."}
	instDecode := &metricFamily{name: "tarmac_instance_decode_tps", typ: "gauge", help: "Effective decode rate in tokens per second at current concurrency."}
	reqActive := &metricFamily{name: "tarmac_requests_active", typ: "gauge", help: "Requests currently streaming from an engine."}
	queueDepth := &metricFamily{name: "tarmac_queue_depth", typ: "gauge", help: "Requests waiting for a slot or a cold start."}
	leasesActive := &metricFamily{name: "tarmac_leases_active", typ: "gauge", help: "Active whole-card hardware leases across the fleet."}

	healthCounts := make(map[types.NodeHealth]int, len(nodeHealthStates))
	leaseCount := 0
	insts := make(map[instanceKey]*instanceAgg)

	for _, n := range snap.Nodes {
		healthCounts[n.Health]++
		node := n.ID
		nodeHealthy.add(boolFloat(n.Health == types.NodeHealthy), "node", node)
		nodeDraining.add(boolFloat(n.Health == types.NodeDraining), "node", node)
		ramTotal.add(n.Host.RAMTotalGB*bytesPerGiB, "node", node)
		ramAvail.add(n.Host.RAMAvailGB*bytesPerGiB, "node", node)
		load1.add(n.Host.Load1m, "node", node)

		for _, g := range n.GPUs {
			vendor := gpuVendor(g)
			vramUsed.add(g.VRAMUsedGB*bytesPerGiB, "node", node, "pci", g.PCIAddr, "vendor", vendor, "backend", g.Backend, "model", g.Name)
			vramTotal.add(g.VRAMTotalGB*bytesPerGiB, "node", node, "pci", g.PCIAddr, "vendor", vendor, "backend", g.Backend, "model", g.Name)
			if g.TempC > 0 {
				gpuTemp.add(g.TempC, "node", node, "pci", g.PCIAddr, "vendor", vendor)
			}
			if g.PowerW > 0 {
				gpuPower.add(g.PowerW, "node", node, "pci", g.PCIAddr, "vendor", vendor)
			}
			util := float64(g.UtilPct) / 100
			util = math.Max(0, math.Min(1, util))
			gpuUtil.add(util, "node", node, "pci", g.PCIAddr, "vendor", vendor)
			gpuForeign.add(boolFloat(g.ForeignBusy), "node", node, "pci", g.PCIAddr, "vendor", vendor)
		}

		for _, inst := range n.Instances {
			k := instanceKey{node: node, recipe: inst.Recipe, model: inst.Model}
			a := insts[k]
			if a == nil {
				a = &instanceAgg{up: make(map[string]float64)}
				insts[k] = a
			}
			a.busy += float64(inst.InFlight)
			a.total += float64(inst.SlotsTotal)
			a.prefill += inst.PrefillTPS
			a.decode += inst.DecodeTPS
			status := string(inst.Status)
			a.up[status] = math.Max(a.up[status], boolFloat(inst.Status == types.InstanceReady))
		}

		leaseCount += len(n.Leases)
	}

	for _, h := range nodeHealthStates {
		nodesTotal.add(float64(healthCounts[h]), "health", string(h))
		delete(healthCounts, h)
	}
	for h, c := range healthCounts { // unexpected states still get counted
		nodesTotal.add(float64(c), "health", string(h))
	}

	for k, a := range insts {
		for status, up := range a.up {
			instUp.add(up, "node", k.node, "recipe", k.recipe, "model", k.model, "status", status)
		}
		instBusy.add(a.busy, "node", k.node, "recipe", k.recipe, "model", k.model)
		instTotal.add(a.total, "node", k.node, "recipe", k.recipe, "model", k.model)
		instPrefill.add(a.prefill, "node", k.node, "recipe", k.recipe, "model", k.model)
		instDecode.add(a.decode, "node", k.node, "recipe", k.recipe, "model", k.model)
	}

	reqActive.add(float64(snap.Summary.ActiveRequests))
	queueDepth.add(float64(snap.Summary.QueuedRequests))
	leasesActive.add(float64(leaseCount))

	var b bytes.Buffer
	for _, f := range []*metricFamily{
		nodesTotal, nodeHealthy, nodeDraining,
		ramTotal, ramAvail, load1,
		vramUsed, vramTotal, gpuTemp, gpuPower, gpuUtil, gpuForeign,
		instUp, instBusy, instTotal, instPrefill, instDecode,
		reqActive, queueDepth, leasesActive,
	} {
		f.write(&b)
	}
	return b.Bytes()
}
