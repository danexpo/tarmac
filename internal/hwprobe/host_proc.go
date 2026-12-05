package hwprobe

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"

	"github.com/danexpo/tarmac/internal/types"
)

// probeHostProc reads RAM from <ProcRoot>/meminfo and the 1-minute load
// average from <ProcRoot>/loadavg. It is ProbeHost on Linux, and on any OS
// when the config names a ProcRoot explicitly (tests).
func probeHostProc(cfg ProbeConfig) (types.HostState, error) {
	cfg = cfg.withDefaults()
	hs := types.HostState{RAMHeadroomGB: cfg.RAMHeadroomGB, CPUCores: runtime.NumCPU()}

	raw, err := os.ReadFile(filepath.Join(cfg.ProcRoot, "meminfo"))
	if err != nil {
		return hs, fmt.Errorf("hwprobe: read meminfo: %w", err)
	}
	var haveTotal, haveAvail bool
	for _, line := range strings.Split(string(raw), "\n") {
		key, rest, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		fields := strings.Fields(rest)
		if len(fields) == 0 {
			continue
		}
		kb, err := strconv.ParseFloat(fields[0], 64)
		if err != nil {
			continue
		}
		switch key {
		case "MemTotal":
			hs.RAMTotalGB, haveTotal = kb/(1024*1024), true
		case "MemAvailable":
			hs.RAMAvailGB, haveAvail = kb/(1024*1024), true
		}
	}
	if !haveTotal || !haveAvail {
		return hs, fmt.Errorf("hwprobe: meminfo lacks MemTotal/MemAvailable")
	}

	raw, err = os.ReadFile(filepath.Join(cfg.ProcRoot, "loadavg"))
	if err != nil {
		return hs, fmt.Errorf("hwprobe: read loadavg: %w", err)
	}
	fields := strings.Fields(string(raw))
	if len(fields) == 0 {
		return hs, fmt.Errorf("hwprobe: empty loadavg")
	}
	if hs.Load1m, err = strconv.ParseFloat(fields[0], 64); err != nil {
		return hs, fmt.Errorf("hwprobe: parse loadavg %q: %w", fields[0], err)
	}
	return hs, nil
}
