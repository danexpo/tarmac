package hwprobe

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// VMStat holds the page counts `vm_stat` (macOS) reports.
type VMStat struct {
	PageSize    uint64
	Free        uint64
	Active      uint64
	Inactive    uint64
	Speculative uint64
	Wired       uint64
	Purgeable   uint64
	Compressed  uint64 // "Pages occupied by compressor"
}

// AvailableBytes approximates memory available to new allocations without
// swapping: free + inactive + speculative pages (purgeable pages are already
// counted inside those).
func (v VMStat) AvailableBytes() uint64 {
	return (v.Free + v.Inactive + v.Speculative) * v.PageSize
}

var vmStatPageSizeRe = regexp.MustCompile(`page size of (\d+) bytes`)

// ParseVMStat parses `vm_stat` output:
//
//	Mach Virtual Memory Statistics: (page size of 16384 bytes)
//	Pages free:                               12345.
//	...
func ParseVMStat(out string) (VMStat, error) {
	var v VMStat
	m := vmStatPageSizeRe.FindStringSubmatch(out)
	if m == nil {
		return v, fmt.Errorf("hwprobe: vm_stat: no page size header")
	}
	v.PageSize, _ = strconv.ParseUint(m[1], 10, 64)
	if v.PageSize == 0 {
		return v, fmt.Errorf("hwprobe: vm_stat: bad page size %q", m[1])
	}
	seenFree := false
	for _, line := range strings.Split(out, "\n") {
		key, val, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		n, err := strconv.ParseUint(strings.TrimSuffix(strings.TrimSpace(val), "."), 10, 64)
		if err != nil {
			continue
		}
		switch strings.TrimSpace(key) {
		case "Pages free":
			v.Free, seenFree = n, true
		case "Pages active":
			v.Active = n
		case "Pages inactive":
			v.Inactive = n
		case "Pages speculative":
			v.Speculative = n
		case "Pages wired down":
			v.Wired = n
		case "Pages purgeable":
			v.Purgeable = n
		case "Pages occupied by compressor":
			v.Compressed = n
		}
	}
	if !seenFree {
		return v, fmt.Errorf("hwprobe: vm_stat: no \"Pages free\" line")
	}
	return v, nil
}

// ParseDarwinLoadavg parses `sysctl -n vm.loadavg` ("{ 1.23 1.45 1.67 }")
// and returns the 1-minute load.
func ParseDarwinLoadavg(out string) (float64, error) {
	f := strings.Fields(strings.NewReplacer("{", " ", "}", " ").Replace(out))
	if len(f) == 0 {
		return 0, fmt.Errorf("hwprobe: empty vm.loadavg")
	}
	v, err := strconv.ParseFloat(f[0], 64)
	if err != nil {
		return 0, fmt.Errorf("hwprobe: parse vm.loadavg %q: %w", f[0], err)
	}
	return v, nil
}

// parseSysctlUint parses a numeric `sysctl -n` value.
func parseSysctlUint(out string) (uint64, error) {
	s := strings.TrimSpace(out)
	v, err := strconv.ParseUint(s, 10, 64)
	if err != nil {
		return 0, fmt.Errorf("hwprobe: parse sysctl value %q: %w", s, err)
	}
	return v, nil
}
