//go:build windows

package hwprobe

import (
	"fmt"
	"runtime"
	"syscall"
	"unsafe"

	"github.com/danexpo/tarmac/internal/types"
)

// memoryStatusEx mirrors the Win32 MEMORYSTATUSEX struct.
type memoryStatusEx struct {
	Length               uint32
	MemoryLoad           uint32
	TotalPhys            uint64
	AvailPhys            uint64
	TotalPageFile        uint64
	AvailPageFile        uint64
	TotalVirtual         uint64
	AvailVirtual         uint64
	AvailExtendedVirtual uint64
}

var procGlobalMemoryStatusEx = syscall.NewLazyDLL("kernel32.dll").NewProc("GlobalMemoryStatusEx")

// ProbeHost reads RAM via kernel32 GlobalMemoryStatusEx (no cgo). Windows has
// no load average, so Load1m stays 0. With an explicit cfg.ProcRoot it reads
// that procfs tree instead (tests).
func ProbeHost(cfg ProbeConfig) (types.HostState, error) {
	if cfg.ProcRoot != "" {
		return probeHostProc(cfg)
	}
	cfg = cfg.withDefaults()
	hs := types.HostState{RAMHeadroomGB: cfg.RAMHeadroomGB, CPUCores: runtime.NumCPU()}
	if err := procGlobalMemoryStatusEx.Find(); err != nil {
		return hs, fmt.Errorf("hwprobe: GlobalMemoryStatusEx: %w", err)
	}
	ms := memoryStatusEx{Length: uint32(unsafe.Sizeof(memoryStatusEx{}))}
	ok, _, callErr := procGlobalMemoryStatusEx.Call(uintptr(unsafe.Pointer(&ms)))
	if ok == 0 {
		return hs, fmt.Errorf("hwprobe: GlobalMemoryStatusEx: %v", callErr)
	}
	hs.RAMTotalGB = float64(ms.TotalPhys) / gib
	hs.RAMAvailGB = float64(ms.AvailPhys) / gib
	return hs, nil
}
