package hwprobe

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/danexpo/tarmac/internal/types"
)

// Apple Silicon GPU identity. There is one GPU, sharing unified memory with
// the CPU, so it gets a fixed pseudo PCI address.
const (
	ApplePCIAddr = "apple:0"
	AppleVendor  = "apple"
	AppleBackend = "metal"
)

// AppleGPUInfo is what the macOS tools report about the Apple Silicon GPU.
type AppleGPUInfo struct {
	Name            string // "Apple M2 Max"
	Cores           int    // GPU cores, 0 if unknown
	UnifiedMemBytes uint64 // hw.memsize
	WiredLimitMB    uint64 // iogpu.wired_limit_mb; 0 = macOS default
	InUseBytes      uint64 // IOAccelerator "In use system memory"
	UtilPct         int    // IOAccelerator "Device Utilization %"
}

// IsAppleSiliconBrand reports whether a machdep.cpu.brand_string names an
// Apple Silicon chip ("Apple M1", "Apple M4 Pro", ...).
func IsAppleSiliconBrand(brand string) bool {
	return strings.HasPrefix(strings.TrimSpace(brand), "Apple ")
}

// AppleUsableVRAMBytes is how much unified memory Metal lets the GPU wire.
// An explicit iogpu.wired_limit_mb wins (capped at total). Otherwise macOS's
// default recommendedMaxWorkingSetSize applies: about 2/3 of RAM up to 36 GiB
// and 3/4 above it.
func AppleUsableVRAMBytes(total, wiredLimitMB uint64) uint64 {
	if wiredLimitMB > 0 {
		return min(wiredLimitMB*1024*1024, total)
	}
	if total <= 36*gib {
		return total / 3 * 2
	}
	return total / 4 * 3
}

// AppleGPUState converts AppleGPUInfo to the GPU the agent reports.
func AppleGPUState(info AppleGPUInfo) types.GPUState {
	name := strings.TrimSpace(info.Name)
	if name == "" {
		name = "Apple GPU"
	}
	if info.Cores > 0 {
		name = fmt.Sprintf("%s (%d-core GPU)", name, info.Cores)
	}
	return types.GPUState{
		PCIAddr:      ApplePCIAddr,
		BackendIndex: 0,
		Name:         name,
		Backend:      AppleBackend,
		VRAMTotalGB:  float64(AppleUsableVRAMBytes(info.UnifiedMemBytes, info.WiredLimitMB)) / gib,
		VRAMUsedGB:   float64(info.InUseBytes) / gib,
		UtilPct:      info.UtilPct,
	}
}

// SPDisplay is one entry of `system_profiler SPDisplaysDataType -json`.
type SPDisplay struct {
	Name   string `json:"_name"`
	Model  string `json:"sppci_model"`
	Vendor string `json:"sppci_vendor"`
	Cores  string `json:"sppci_cores"`
	Bus    string `json:"sppci_bus"`
	VRAM   string `json:"spdisplays_vram"`
}

// IsApple reports whether the entry is the built-in Apple GPU.
func (d SPDisplay) IsApple() bool {
	v := strings.ToLower(d.Vendor)
	return strings.Contains(v, "apple") || (v == "" && strings.HasPrefix(d.Model, "Apple "))
}

// ParseSPDisplaysJSON parses `system_profiler SPDisplaysDataType -json`.
func ParseSPDisplaysJSON(raw []byte) ([]SPDisplay, error) {
	var doc struct {
		Displays []SPDisplay `json:"SPDisplaysDataType"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, fmt.Errorf("hwprobe: parse SPDisplaysDataType: %w", err)
	}
	return doc.Displays, nil
}

// AppleInfoFromSPDisplays fills Name and Cores from the first Apple GPU in
// the system_profiler entries. It reports false when there is none.
func AppleInfoFromSPDisplays(ds []SPDisplay, info *AppleGPUInfo) bool {
	for _, d := range ds {
		if !d.IsApple() {
			continue
		}
		info.Name = d.Model
		if info.Name == "" {
			info.Name = d.Name
		}
		if n, err := strconv.Atoi(strings.TrimSpace(d.Cores)); err == nil {
			info.Cores = n
		}
		return true
	}
	return false
}

var (
	ioregModelRe = regexp.MustCompile(`"model" = "([^"]+)"`)
	ioregCoresRe = regexp.MustCompile(`"gpu-core-count" = (\d+)`)
	ioregInUseRe = regexp.MustCompile(`"In use system memory"=(\d+)`)
	ioregUtilRe  = regexp.MustCompile(`"Device Utilization %"=(\d+)`)
)

// ParseIORegAccelerator reads model, core count, in-use memory and
// utilization from `ioreg -r -d 1 -w 0 -c IOAccelerator`. It reports false
// when the output has no accelerator statistics.
func ParseIORegAccelerator(out string, info *AppleGPUInfo) bool {
	found := false
	if m := ioregModelRe.FindStringSubmatch(out); m != nil {
		info.Name, found = m[1], true
	}
	if m := ioregCoresRe.FindStringSubmatch(out); m != nil {
		info.Cores, _ = strconv.Atoi(m[1])
		found = true
	}
	if m := ioregInUseRe.FindStringSubmatch(out); m != nil {
		info.InUseBytes, _ = strconv.ParseUint(m[1], 10, 64)
		found = true
	}
	if m := ioregUtilRe.FindStringSubmatch(out); m != nil {
		info.UtilPct, _ = strconv.Atoi(m[1])
		found = true
	}
	return found
}
