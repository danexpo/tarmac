package hwprobe

import (
	"bufio"
	"bytes"
	"context"
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"

	"github.com/danexpo/tarmac/internal/types"
)

// NvidiaSMIArgs are the arguments ProbeNvidiaGPU passes to nvidia-smi. The
// field order matches ParseNvidiaSMICSV.
var NvidiaSMIArgs = []string{
	"--query-gpu=index,pci.bus_id,uuid,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw,pcie.link.gen.current,pcie.link.gen.max",
	"--format=csv,noheader,nounits",
}

const nvidiaFields = 11

// nvidiaNames maps board names nvidia-smi reports to friendlier ones.
var nvidiaNames = map[string]string{
	"Tesla PG500-216": "V100 32GB",
}

// nvidiaFallbackVRAMGB provides known VRAM sizes when falling back to /proc/driver/nvidia
// (e.g. during an NVML library/driver version mismatch prior to reboot).
var nvidiaFallbackVRAMGB = map[string]float64{
	"V100 32GB": 32.0,
}

// ProbeNvidiaGPU runs nvidia-smi and parses its output. A missing binary, an
// unloaded driver or "No devices were found" returns ErrVendorAbsent.
// When nvidia-smi fails with a driver/library version mismatch, it falls back
// to /proc/driver/nvidia/gpus/*/information so GPU discovery continues working.
// BackendIndex is nvidia-smi's index, which is PCI bus order; engines must run
// with CUDA_DEVICE_ORDER=PCI_BUS_ID for CUDA_VISIBLE_DEVICES to agree.
func ProbeNvidiaGPU(ctx context.Context, cfg ProbeConfig) ([]types.GPUState, error) {
	cfg = cfg.withDefaults()
	bin := cfg.NvidiaSMIPath
	if bin == "" {
		p, err := findNvidiaSMI()
		if err != nil {
			if fallback, ferr := probeProcNvidiaGPUs(cfg); ferr == nil && len(fallback) > 0 {
				return fallback, nil
			}
			return nil, fmt.Errorf("%w: nvidia-smi not on PATH", ErrVendorAbsent)
		}
		bin = p
	}
	var stdout, stderr bytes.Buffer
	cmd := exec.CommandContext(ctx, bin, NvidiaSMIArgs...)
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stdout.String() + " " + stderr.String())
		var ee *exec.ExitError
		if errors.Is(err, exec.ErrNotFound) || errors.Is(err, fs.ErrNotExist) {
			return nil, fmt.Errorf("%w: %v", ErrVendorAbsent, err)
		}
		if strings.Contains(msg, "Driver/library version mismatch") || strings.Contains(msg, "NVML") {
			if fallback, ferr := probeProcNvidiaGPUs(cfg); ferr == nil && len(fallback) > 0 {
				return fallback, nil
			}
		}
		if errors.As(err, &ee) && (strings.Contains(msg, "couldn't communicate with the NVIDIA driver") ||
			strings.Contains(msg, "No devices were found")) {
			return nil, fmt.Errorf("%w: %s", ErrVendorAbsent, msg)
		}
		return nil, fmt.Errorf("hwprobe: nvidia-smi: %v: %s", err, msg)
	}
	gpus, err := ParseNvidiaSMICSV(stdout.String())
	if err != nil {
		return nil, err
	}
	if len(gpus) == 0 {
		return nil, fmt.Errorf("%w: nvidia-smi listed no GPUs", ErrVendorAbsent)
	}
	return gpus, nil
}

// findNvidiaSMI looks nvidia-smi up on PATH (nvidia-smi.exe via PATHEXT on
// Windows), then in the Windows driver's install locations, which are often
// not on PATH.
func findNvidiaSMI() (string, error) {
	p, err := exec.LookPath("nvidia-smi")
	if err == nil || runtime.GOOS != "windows" {
		return p, err
	}
	for _, c := range windowsNvidiaSMICandidates(os.Getenv) {
		if st, serr := os.Stat(c); serr == nil && !st.IsDir() {
			return c, nil
		}
	}
	return "", err
}

// windowsNvidiaSMICandidates lists where NVIDIA's Windows driver installs
// nvidia-smi.exe: System32 (DCH drivers) and the legacy NVSMI folder.
func windowsNvidiaSMICandidates(getenv func(string) string) []string {
	var out []string
	if root := getenv("SystemRoot"); root != "" {
		out = append(out, root+`\System32\nvidia-smi.exe`)
	}
	if pf := getenv("ProgramFiles"); pf != "" {
		out = append(out, pf+`\NVIDIA Corporation\NVSMI\nvidia-smi.exe`)
	}
	return out
}

// probeProcNvidiaGPUs reads /proc/driver/nvidia/gpus/*/information as a fallback
// when userspace NVML cannot talk to the running kernel module.
func probeProcNvidiaGPUs(cfg ProbeConfig) ([]types.GPUState, error) {
	dir := filepath.Join(cfg.ProcRoot, "driver", "nvidia", "gpus")
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var out []types.GPUState
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		infoPath := filepath.Join(dir, e.Name(), "information")
		f, err := os.Open(infoPath)
		if err != nil {
			continue
		}
		var model, uuid, busLoc string
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			line := sc.Text()
			k, v, ok := strings.Cut(line, ":")
			if !ok {
				continue
			}
			k = strings.TrimSpace(k)
			v = strings.TrimSpace(v)
			switch k {
			case "Model":
				model = v
			case "GPU UUID":
				uuid = v
			case "Bus Location":
				busLoc = v
			}
		}
		_ = f.Close()
		pci := normalizePCI(busLoc)
		if pci == "" {
			pci = normalizePCI(e.Name())
		}
		if friendly, ok := nvidiaNames[model]; ok {
			model = friendly
		}
		if model == "" {
			model = "NVIDIA GPU"
		}
		out = append(out, types.GPUState{
			PCIAddr:     pci,
			UUID:        uuid,
			Name:        model,
			Backend:     "cuda",
			VRAMTotalGB: nvidiaFallbackVRAMGB[model],
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].PCIAddr < out[j].PCIAddr })
	for i := range out {
		out[i].BackendIndex = i
	}
	return out, nil
}

// ParseNvidiaSMICSV parses `nvidia-smi --format=csv,noheader,nounits` output
// for the fields in NvidiaSMIArgs. "[N/A]" and "[Not Supported]" read as 0.
func ParseNvidiaSMICSV(csvText string) ([]types.GPUState, error) {
	r := csv.NewReader(strings.NewReader(csvText))
	r.TrimLeadingSpace = true
	r.FieldsPerRecord = -1
	var out []types.GPUState
	line := 0
	for {
		rec, err := r.Read()
		if err == io.EOF {
			break
		}
		line++
		if err != nil {
			return nil, fmt.Errorf("hwprobe: nvidia-smi csv line %d: %w", line, err)
		}
		if len(rec) == 1 && strings.TrimSpace(rec[0]) == "" {
			continue
		}
		if len(rec) != nvidiaFields {
			return nil, fmt.Errorf("hwprobe: nvidia-smi csv line %d: %d fields, want %d", line, len(rec), nvidiaFields)
		}
		for i := range rec {
			rec[i] = strings.TrimSpace(rec[i])
		}
		idx, err := strconv.Atoi(rec[0])
		if err != nil {
			return nil, fmt.Errorf("hwprobe: nvidia-smi csv line %d: bad index %q", line, rec[0])
		}
		name := rec[3]
		if friendly, ok := nvidiaNames[name]; ok {
			name = friendly
		}
		out = append(out, types.GPUState{
			PCIAddr:      normalizePCI(rec[1]),
			UUID:         rec[2],
			BackendIndex: idx,
			Name:         name,
			Backend:      "cuda",
			VRAMTotalGB:  smiNum(rec[4]) / 1024, // MiB -> GiB
			VRAMUsedGB:   smiNum(rec[5]) / 1024,
			UtilPct:      int(smiNum(rec[6])),
			TempC:        smiNum(rec[7]),
			PowerW:       smiNum(rec[8]),
			PCIeGen:      int(smiNum(rec[9])),
			PCIeMaxGen:   int(smiNum(rec[10])),
		})
	}
	return out, nil
}

func smiNum(s string) float64 {
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0
	}
	return v
}
