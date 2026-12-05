package hwprobe

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"

	"github.com/danexpo/tarmac/internal/types"
)

var (
	drmCardRe = regexp.MustCompile(`^card[0-9]+$`)
	pciAddrRe = regexp.MustCompile(`^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$`)
)

// ProbeAMDGPU reads every amdgpu card under <SysfsRoot>/class/drm (Linux; on
// other OSes it returns ErrVendorAbsent unless SysfsRoot is set). Cards
// without mem_info_vram_total (connectors, non-amdgpu devices) are skipped.
// BackendIndex is the ROCm device index (ROCR_VISIBLE_DEVICES) from the KFD
// topology, or the card's rank in PCI order when KFD is absent; -1 when KFD
// is present but has no node for the card.
func ProbeAMDGPU(cfg ProbeConfig) ([]types.GPUState, error) {
	if sysfsAbsent(cfg) {
		return nil, fmt.Errorf("%w: no DRM sysfs on %s", ErrVendorAbsent, runtime.GOOS)
	}
	cfg = cfg.withDefaults()
	drmDir := filepath.Join(cfg.SysfsRoot, "class", "drm")
	entries, err := os.ReadDir(drmDir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, fmt.Errorf("%w: no %s", ErrVendorAbsent, drmDir)
		}
		return nil, fmt.Errorf("hwprobe: read %s: %w", drmDir, err)
	}

	seen := map[string]bool{}
	var gpus []types.GPUState
	for _, e := range entries {
		if !drmCardRe.MatchString(e.Name()) {
			continue
		}
		dev := filepath.Join(drmDir, e.Name(), "device")
		if _, err := os.Stat(filepath.Join(dev, "mem_info_vram_total")); err != nil {
			continue
		}
		pci := resolvePCIAddr(dev)
		if pci == "" || seen[pci] {
			continue
		}
		seen[pci] = true
		gpus = append(gpus, readAMDCard(dev, pci))
	}
	if len(gpus) == 0 {
		return nil, fmt.Errorf("%w: no amdgpu cards in %s", ErrVendorAbsent, drmDir)
	}
	sort.Slice(gpus, func(i, j int) bool { return gpus[i].PCIAddr < gpus[j].PCIAddr })

	kfd, kfdOK := readKFDIndices(cfg.SysfsRoot)
	for i := range gpus {
		if kfdOK {
			idx, ok := kfd[gpus[i].PCIAddr]
			if !ok {
				idx = -1
			}
			gpus[i].BackendIndex = idx
		} else {
			gpus[i].BackendIndex = i
		}
	}
	return gpus, nil
}

// resolvePCIAddr returns the PCI address a DRM device symlink points at,
// falling back to PCI_SLOT_NAME in its uevent file.
func resolvePCIAddr(dev string) string {
	if real, err := filepath.EvalSymlinks(dev); err == nil {
		if base := strings.ToLower(filepath.Base(real)); pciAddrRe.MatchString(base) {
			return base
		}
	}
	raw, err := os.ReadFile(filepath.Join(dev, "uevent"))
	if err != nil {
		return ""
	}
	for _, line := range strings.Split(string(raw), "\n") {
		if v, ok := strings.CutPrefix(line, "PCI_SLOT_NAME="); ok {
			return normalizePCI(v)
		}
	}
	return ""
}

func readAMDCard(dev, pci string) types.GPUState {
	g := types.GPUState{PCIAddr: pci, Backend: "rocm", Name: "AMD GPU"}
	if name := readTrim(filepath.Join(dev, "product_name")); name != "" {
		g.Name = name
	}
	g.VRAMTotalGB = readFloat(filepath.Join(dev, "mem_info_vram_total")) / gib
	g.VRAMUsedGB = readFloat(filepath.Join(dev, "mem_info_vram_used")) / gib
	g.UtilPct = int(readFloat(filepath.Join(dev, "gpu_busy_percent")))
	g.PCIeGen = pcieGenFromSpeed(readTrim(filepath.Join(dev, "current_link_speed")))
	g.PCIeMaxGen = pcieGenFromSpeed(readTrim(filepath.Join(dev, "max_link_speed")))

	hwmons, _ := filepath.Glob(filepath.Join(dev, "hwmon", "hwmon*"))
	sort.Strings(hwmons)
	for _, h := range hwmons {
		// amdgpu: temp1 = edge, temp2 = junction (hotspot), temp3 = memory.
		if t, ok := readFloatOK(filepath.Join(h, "temp2_input")); ok {
			g.TempC = t / 1000
		} else if t, ok := readFloatOK(filepath.Join(h, "temp1_input")); ok {
			g.TempC = t / 1000
		}
		// microwatts; some kernels/cards only expose power1_input.
		if p, ok := readFloatOK(filepath.Join(h, "power1_average")); ok {
			g.PowerW = p / 1e6
		} else if p, ok := readFloatOK(filepath.Join(h, "power1_input")); ok {
			g.PowerW = p / 1e6
		}
		if g.TempC != 0 || g.PowerW != 0 {
			break
		}
	}
	return g
}

// readKFDIndices maps PCI address -> ROCm device index. ROCm numbers GPU
// agents in KFD node order, skipping CPU nodes (simd_count 0). ok is false
// when the KFD topology is missing.
func readKFDIndices(sysfsRoot string) (map[string]int, bool) {
	nodesDir := filepath.Join(sysfsRoot, "class", "kfd", "kfd", "topology", "nodes")
	entries, err := os.ReadDir(nodesDir)
	if err != nil {
		return nil, false
	}
	type node struct {
		id   int
		path string
	}
	var nodes []node
	for _, e := range entries {
		id, err := strconv.Atoi(e.Name())
		if err != nil {
			continue
		}
		nodes = append(nodes, node{id, filepath.Join(nodesDir, e.Name(), "properties")})
	}
	if len(nodes) == 0 {
		return nil, false
	}
	sort.Slice(nodes, func(i, j int) bool { return nodes[i].id < nodes[j].id })

	out := map[string]int{}
	next := 0
	for _, n := range nodes {
		props := readProperties(n.path)
		if props["simd_count"] == 0 {
			continue
		}
		// location_id = bus<<8 | device<<3 | function (decimal in sysfs).
		loc := props["location_id"]
		pci := fmt.Sprintf("%04x:%02x:%02x.%x", props["domain"], (loc>>8)&0xff, (loc>>3)&0x1f, loc&0x7)
		out[pci] = next
		next++
	}
	return out, true
}

func readProperties(path string) map[string]uint64 {
	out := map[string]uint64{}
	raw, err := os.ReadFile(path)
	if err != nil {
		return out
	}
	for _, line := range strings.Split(string(raw), "\n") {
		f := strings.Fields(line)
		if len(f) != 2 {
			continue
		}
		if v, err := strconv.ParseUint(f[1], 10, 64); err == nil {
			out[f[0]] = v
		}
	}
	return out
}

func readTrim(path string) string {
	raw, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(raw))
}

func readFloatOK(path string) (float64, bool) {
	s := readTrim(path)
	if s == "" {
		return 0, false
	}
	v, err := strconv.ParseFloat(s, 64)
	return v, err == nil
}

func readFloat(path string) float64 {
	v, _ := readFloatOK(path)
	return v
}
