//go:build linux

package hwprobe

import "github.com/danexpo/tarmac/internal/types"

// ProbeHost reads RAM from <ProcRoot>/meminfo and the 1-minute load average
// from <ProcRoot>/loadavg.
func ProbeHost(cfg ProbeConfig) (types.HostState, error) {
	return probeHostProc(cfg)
}
