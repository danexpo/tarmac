package hwprobe

import (
	"bytes"
	"context"
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os/exec"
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

// ProbeNvidiaGPU runs nvidia-smi and parses its output. A missing binary, an
// unloaded driver or "No devices were found" returns ErrVendorAbsent.
// BackendIndex is nvidia-smi's index, which is PCI bus order; engines must run
// with CUDA_DEVICE_ORDER=PCI_BUS_ID for CUDA_VISIBLE_DEVICES to agree.
func ProbeNvidiaGPU(ctx context.Context, cfg ProbeConfig) ([]types.GPUState, error) {
	cfg = cfg.withDefaults()
	bin := cfg.NvidiaSMIPath
	if bin == "" {
		p, err := exec.LookPath("nvidia-smi")
		if err != nil {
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
