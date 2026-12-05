//go:build darwin

package hwprobe

import (
	"context"
	"fmt"
	"os/exec"
	"runtime"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

// ProbeHost reads RAM from `sysctl -n hw.memsize` and `vm_stat`, and the
// 1-minute load average from `sysctl -n vm.loadavg`. With an explicit
// cfg.ProcRoot it reads that procfs tree instead (tests).
func ProbeHost(cfg ProbeConfig) (types.HostState, error) {
	if cfg.ProcRoot != "" {
		return probeHostProc(cfg)
	}
	cfg = cfg.withDefaults()
	hs := types.HostState{RAMHeadroomGB: cfg.RAMHeadroomGB, CPUCores: runtime.NumCPU()}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	out, err := exec.CommandContext(ctx, "sysctl", "-n", "hw.memsize").Output()
	if err != nil {
		return hs, fmt.Errorf("hwprobe: sysctl hw.memsize: %w", err)
	}
	total, err := parseSysctlUint(string(out))
	if err != nil {
		return hs, err
	}
	out, err = exec.CommandContext(ctx, "vm_stat").Output()
	if err != nil {
		return hs, fmt.Errorf("hwprobe: vm_stat: %w", err)
	}
	vm, err := ParseVMStat(string(out))
	if err != nil {
		return hs, err
	}
	hs.RAMTotalGB = float64(total) / gib
	hs.RAMAvailGB = min(float64(vm.AvailableBytes()), float64(total)) / gib

	out, err = exec.CommandContext(ctx, "sysctl", "-n", "vm.loadavg").Output()
	if err != nil {
		return hs, fmt.Errorf("hwprobe: sysctl vm.loadavg: %w", err)
	}
	if hs.Load1m, err = ParseDarwinLoadavg(string(out)); err != nil {
		return hs, err
	}
	return hs, nil
}
