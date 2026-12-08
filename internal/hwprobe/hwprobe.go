// Package hwprobe reads node hardware state for the tarmac agent: host RAM and
// load (from /proc on Linux, sysctl + vm_stat on macOS, GlobalMemoryStatusEx
// on Windows), AMD and Intel GPUs from DRM sysfs (Linux; AMD mapped to ROCm
// device indices via the KFD topology), NVIDIA GPUs from nvidia-smi (Linux and
// Windows), and the Apple Silicon unified-memory GPU (macOS).
//
// Every GPU is keyed by its stable PCI bus address ("0000:0f:00.0"), never by
// DRM card number: card0 is not necessarily ROCm device 0.
//
// Sizes are reported in GiB (named "GB" in the shared types).
package hwprobe

import (
	"context"
	"errors"
	"fmt"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"

	"github.com/danexpo/tarmac/internal/types"
)

const gib = 1024 * 1024 * 1024

// ErrVendorAbsent marks a probe that found no devices (or no driver/tool) for
// one GPU vendor. ProbeAllGPUs treats it as "nothing to report", not a fault.
var ErrVendorAbsent = errors.New("hwprobe: no devices for this vendor")

// ProbeConfig points the probes at the host's (or a test's) sysfs and procfs.
// Zero values take the defaults below.
type ProbeConfig struct {
	SysfsRoot              string  // default "/sys"
	ProcRoot               string  // default "/proc"
	NvidiaSMIPath          string  // default: "nvidia-smi" found on PATH
	RAMHeadroomGB          float64 // default 8.0
	ForeignBusyThresholdGB float64 // default 2.0
}

// DefaultRAMHeadroomGB and DefaultForeignBusyThresholdGB are the ProbeConfig defaults.
const (
	DefaultRAMHeadroomGB          = 8.0
	DefaultForeignBusyThresholdGB = 2.0
)

func (c ProbeConfig) withDefaults() ProbeConfig {
	if c.SysfsRoot == "" {
		c.SysfsRoot = "/sys"
	}
	if c.ProcRoot == "" {
		c.ProcRoot = "/proc"
	}
	if c.RAMHeadroomGB <= 0 {
		c.RAMHeadroomGB = DefaultRAMHeadroomGB
	}
	if c.ForeignBusyThresholdGB <= 0 {
		c.ForeignBusyThresholdGB = DefaultForeignBusyThresholdGB
	}
	return c
}

// sysfsAbsent reports whether the sysfs GPU probes have nothing to read: a
// non-Linux host with no explicit (test) SysfsRoot.
func sysfsAbsent(cfg ProbeConfig) bool {
	return runtime.GOOS != "linux" && cfg.SysfsRoot == ""
}

// ProbeAllGPUs combines the AMD, NVIDIA, Intel and Apple probes, sorted by
// PCI address. A vendor
// with no devices is skipped silently. Other failures are returned joined,
// together with whatever GPUs the working probes found.
func ProbeAllGPUs(ctx context.Context, cfg ProbeConfig) ([]types.GPUState, error) {
	var all []types.GPUState
	var errs []error

	amd, err := ProbeAMDGPU(cfg)
	if err != nil && !errors.Is(err, ErrVendorAbsent) {
		errs = append(errs, err)
	}
	all = append(all, amd...)

	nv, err := ProbeNvidiaGPU(ctx, cfg)
	if err != nil && !errors.Is(err, ErrVendorAbsent) {
		errs = append(errs, err)
	}
	all = append(all, nv...)

	intel, err := ProbeIntelGPU(cfg)
	if err != nil && !errors.Is(err, ErrVendorAbsent) {
		errs = append(errs, err)
	}
	all = append(all, intel...)

	apple, err := ProbeAppleGPU(ctx, cfg)
	if err != nil && !errors.Is(err, ErrVendorAbsent) {
		errs = append(errs, err)
	}
	all = append(all, apple...)

	sort.SliceStable(all, func(i, j int) bool { return all[i].PCIAddr < all[j].PCIAddr })
	return all, errors.Join(errs...)
}

// ApplyForeignBusy marks VRAM on GPUs the agent does not manage as unmanaged
// and flags a card foreign_busy once that use reaches thresholdGB (<= 0 means
// the 2 GB default). Managed cards are reset to no unmanaged use. It returns a
// copy; the input slice is not changed.
func ApplyForeignBusy(gpus []types.GPUState, managedPCI map[string]bool, thresholdGB float64) []types.GPUState {
	if thresholdGB <= 0 {
		thresholdGB = DefaultForeignBusyThresholdGB
	}
	out := make([]types.GPUState, len(gpus))
	copy(out, gpus)
	for i := range out {
		if managedPCI[out[i].PCIAddr] {
			out[i].VRAMUnmanagedGB = 0
			out[i].ForeignBusy = false
			continue
		}
		out[i].VRAMUnmanagedGB = out[i].VRAMUsedGB
		limit := thresholdGB
		if out[i].Backend == "metal" && out[i].VRAMTotalGB > 0 {
			// Apple Silicon unified memory always carries macOS WindowServer/app GPU allocations;
			// only flag foreign_busy when unmanaged GPU use exceeds 35% of the wired Metal budget.
			if metalLimit := out[i].VRAMTotalGB * 0.35; metalLimit > limit {
				limit = metalLimit
			}
		}
		out[i].ForeignBusy = out[i].VRAMUsedGB >= limit
	}
	return out
}

// FilterAvailableRecipes keeps the recipes whose required files and working_dir exist.
func FilterAvailableRecipes(recipes map[string]types.RecipeSpec) map[string]types.RecipeSpec {
	out := make(map[string]types.RecipeSpec, len(recipes))
	for name, r := range recipes {
		ok := true
		for _, f := range r.Requires.Files {
			if _, err := os.Stat(f); err != nil {
				ok = false
				break
			}
		}
		if ok && r.Lifecycle.WorkingDir != "" {
			info, err := os.Stat(r.Lifecycle.WorkingDir)
			if err != nil || !info.IsDir() {
				ok = false
			}
		}
		if ok {
			out[name] = r
		}
	}
	return out
}

// pcieGenFromSpeed converts a sysfs link speed ("16.0 GT/s PCIe") to a PCIe
// generation, or 0 when unknown.
func pcieGenFromSpeed(s string) int {
	fields := strings.Fields(s)
	if len(fields) == 0 {
		return 0
	}
	v, err := strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return 0
	}
	switch v {
	case 2.5:
		return 1
	case 5:
		return 2
	case 8:
		return 3
	case 16:
		return 4
	case 32:
		return 5
	case 64:
		return 6
	}
	return 0
}

// normalizePCI turns "00000000:1A:00.0" or "0000:1a:00.0" into "0000:1a:00.0".
func normalizePCI(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	dom, rest, ok := strings.Cut(s, ":")
	if !ok {
		return s
	}
	if d, err := strconv.ParseUint(dom, 16, 32); err == nil {
		return fmt.Sprintf("%04x:%s", d, rest)
	}
	return s
}
