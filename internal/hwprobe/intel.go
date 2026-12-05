package hwprobe

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

type intelEnergySample struct {
	uj uint64
	at time.Time
}

var (
	intelEnergyMu   sync.Mutex
	intelEnergyPrev = map[string]intelEnergySample{}
)

// ProbeIntelGPU reads discrete Intel Arc GPUs (vendor 0x8086, i915 or xe) under
// <SysfsRoot>/class/drm (Linux; elsewhere ErrVendorAbsent unless SysfsRoot
// is set). Integrated GPUs without a >=1 GiB local VRAM BAR
// (resource2) are skipped. Backend is reported as "vulkan".
func ProbeIntelGPU(cfg ProbeConfig) ([]types.GPUState, error) {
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
		cardDir := filepath.Join(drmDir, e.Name())
		dev := filepath.Join(cardDir, "device")
		vendor := strings.ToLower(readTrim(filepath.Join(dev, "vendor")))
		if vendor != "0x8086" {
			continue
		}
		vramBytes := readIntelVRAMTotal(dev)
		if vramBytes < gib {
			continue // skip integrated GPUs without dedicated VRAM BAR
		}
		pci := resolvePCIAddr(dev)
		if pci == "" || seen[pci] {
			continue
		}
		seen[pci] = true
		gpus = append(gpus, readIntelCard(cardDir, dev, pci, vramBytes))
	}
	if len(gpus) == 0 {
		return nil, fmt.Errorf("%w: no discrete intel gpus in %s", ErrVendorAbsent, drmDir)
	}
	sort.Slice(gpus, func(i, j int) bool { return gpus[i].PCIAddr < gpus[j].PCIAddr })
	for i := range gpus {
		gpus[i].BackendIndex = i
	}
	return gpus, nil
}

func readIntelVRAMTotal(dev string) int64 {
	// xe driver exposes explicit VRAM total on some kernels; i915 exposes the full
	// local memory BAR size via PCI resource2 (16 GiB on Arc A770 16GB).
	if st, err := os.Stat(filepath.Join(dev, "resource2")); err == nil && st.Size() >= gib {
		return st.Size()
	}
	if v, ok := readFloatOK(filepath.Join(dev, "tile0", "memory", "total")); ok && v >= gib {
		return int64(v)
	}
	return 0
}

func intelDeviceName(devID string) string {
	switch strings.ToLower(strings.TrimSpace(devID)) {
	case "0x56a0":
		return "Intel Arc A770"
	case "0x56a1":
		return "Intel Arc A750"
	case "0x56a5":
		return "Intel Arc A580"
	case "0x56a6":
		return "Intel Arc A380"
	case "0xe20b":
		return "Intel Arc B580"
	case "0xe20c":
		return "Intel Arc B570"
	default:
		return "Intel Arc GPU"
	}
}

func readIntelCard(cardDir, dev, pci string, vramBytes int64) types.GPUState {
	devID := readTrim(filepath.Join(dev, "device"))
	g := types.GPUState{
		PCIAddr:     pci,
		Backend:     "vulkan",
		Name:        intelDeviceName(devID),
		VRAMTotalGB: float64(vramBytes) / gib,
		PCIeGen:     pcieGenFromSpeed(readTrim(filepath.Join(dev, "current_link_speed"))),
		PCIeMaxGen:  pcieGenFromSpeed(readTrim(filepath.Join(dev, "max_link_speed"))),
	}

	// Estimate active GPU busy % from current GT frequency vs RP0 boost clock when available.
	actMHz, okAct := readFloatOK(filepath.Join(cardDir, "gt_act_freq_mhz"))
	maxMHz, okMax := readFloatOK(filepath.Join(cardDir, "gt_RP0_freq_mhz"))
	if okAct && okMax && maxMHz > 0 && actMHz > 0 {
		pct := int(actMHz / maxMHz * 100.0)
		if pct > 100 {
			pct = 100
		}
		g.UtilPct = pct
	}

	hwmons, _ := filepath.Glob(filepath.Join(dev, "hwmon", "hwmon*"))
	sort.Strings(hwmons)
	for _, h := range hwmons {
		if t, ok := readFloatOK(filepath.Join(h, "temp1_input")); ok && t > 0 {
			g.TempC = t / 1000.0
		}
		if p, ok := readFloatOK(filepath.Join(h, "power1_average")); ok && p > 0 {
			g.PowerW = p / 1e6
		} else if p, ok := readFloatOK(filepath.Join(h, "power1_input")); ok && p > 0 {
			g.PowerW = p / 1e6
		} else if e, ok := readFloatOK(filepath.Join(h, "energy1_input")); ok && e > 0 {
			g.PowerW = sampleIntelEnergyW(pci, uint64(e), time.Now())
		}
		if g.TempC != 0 || g.PowerW != 0 {
			break
		}
	}
	return g
}

func sampleIntelEnergyW(pci string, uj uint64, now time.Time) float64 {
	intelEnergyMu.Lock()
	defer intelEnergyMu.Unlock()
	prev, ok := intelEnergyPrev[pci]
	intelEnergyPrev[pci] = intelEnergySample{uj: uj, at: now}
	if !ok || uj < prev.uj {
		return 0
	}
	dt := now.Sub(prev.at).Seconds()
	if dt < 0.2 || dt > 120 {
		return 0
	}
	w := float64(uj-prev.uj) / 1e6 / dt
	if w < 0 || w > 600 {
		return 0
	}
	return w
}
