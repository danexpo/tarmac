//go:build darwin

package hwprobe

import (
	"context"
	"fmt"
	"os/exec"
	"strings"
	"sync"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

var (
	appleStaticOnce  sync.Once
	appleStaticName  string
	appleStaticCores int
)

// ProbeAppleGPU reports the Apple Silicon GPU: one unified-memory device with
// Backend "metal" and PCIAddr "apple:0". VRAMTotalGB is the memory Metal may
// wire (iogpu.wired_limit_mb, or the macOS default share of RAM); used memory
// and utilization come from ioreg's IOAccelerator statistics. Intel Macs
// return ErrVendorAbsent.
func ProbeAppleGPU(ctx context.Context, cfg ProbeConfig) ([]types.GPUState, error) {
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	run := func(name string, args ...string) (string, error) {
		out, err := exec.CommandContext(ctx, name, args...).Output()
		return string(out), err
	}

	brand, err := run("sysctl", "-n", "machdep.cpu.brand_string")
	if err != nil {
		return nil, fmt.Errorf("%w: sysctl machdep.cpu.brand_string: %v", ErrVendorAbsent, err)
	}
	if !IsAppleSiliconBrand(brand) {
		return nil, fmt.Errorf("%w: not Apple Silicon (%s)", ErrVendorAbsent, strings.TrimSpace(brand))
	}
	info := AppleGPUInfo{Name: strings.TrimSpace(brand)}

	mem, err := run("sysctl", "-n", "hw.memsize")
	if err != nil {
		return nil, fmt.Errorf("hwprobe: sysctl hw.memsize: %w", err)
	}
	if info.UnifiedMemBytes, err = parseSysctlUint(mem); err != nil {
		return nil, err
	}
	// Absent on older macOS; 0 means "default".
	if out, err := run("sysctl", "-n", "iogpu.wired_limit_mb"); err == nil {
		info.WiredLimitMB, _ = parseSysctlUint(out)
	}

	if out, err := run("ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"); err == nil {
		ParseIORegAccelerator(out, &info)
	}
	if info.Cores == 0 {
		// system_profiler is slow (~1 s); probe static GPU name/cores at most once per process.
		appleStaticOnce.Do(func() {
			var sp AppleGPUInfo
			if out, err := run("system_profiler", "SPDisplaysDataType", "-json"); err == nil {
				if ds, err := ParseSPDisplaysJSON([]byte(out)); err == nil {
					AppleInfoFromSPDisplays(ds, &sp)
					appleStaticName = sp.Name
					appleStaticCores = sp.Cores
				}
			}
		})
		if appleStaticName != "" {
			info.Name = appleStaticName
		}
		if appleStaticCores > 0 {
			info.Cores = appleStaticCores
		}
	}
	return []types.GPUState{AppleGPUState(info)}, nil
}
