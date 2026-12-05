package hwprobe

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/danexpo/tarmac/internal/types"
)

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func approx(a, b float64) bool { return math.Abs(a-b) < 1e-6 }

type fakeCard struct {
	card    string // "card0"
	pci     string // "0000:0f:00.0"
	files   map[string]string
	hwmon   map[string]string
	noSlink bool // device is a plain dir with uevent instead of a symlink
}

// buildSysfs lays out <root>/devices/.../<pci> plus class/drm/cardN/device
// symlinks, the way the kernel does.
func buildSysfs(t *testing.T, root string, cards []fakeCard) {
	t.Helper()
	for _, c := range cards {
		cardDir := filepath.Join(root, "class", "drm", c.card)
		if err := os.MkdirAll(cardDir, 0o755); err != nil {
			t.Fatal(err)
		}
		var devDir string
		if c.noSlink {
			devDir = filepath.Join(cardDir, "device")
			writeFile(t, filepath.Join(devDir, "uevent"), "DRIVER=amdgpu\nPCI_SLOT_NAME="+c.pci+"\n")
		} else {
			devDir = filepath.Join(root, "devices", "pci0000:00", "0000:00:03.1", c.pci)
			if err := os.MkdirAll(devDir, 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(devDir, filepath.Join(cardDir, "device")); err != nil {
				t.Fatal(err)
			}
		}
		for name, v := range c.files {
			writeFile(t, filepath.Join(devDir, name), v)
		}
		for name, v := range c.hwmon {
			writeFile(t, filepath.Join(devDir, "hwmon", "hwmon3", name), v)
		}
	}
}

func rx6900(used string) map[string]string {
	return map[string]string{
		"mem_info_vram_total": "17163091968\n",
		"mem_info_vram_used":  used + "\n",
		"gpu_busy_percent":    "37\n",
		"current_link_speed":  "8.0 GT/s PCIe\n",
		"max_link_speed":      "16.0 GT/s PCIe\n",
	}
}

func writeKFDNode(t *testing.T, root string, id, simd, loc int) {
	t.Helper()
	props := "cpu_cores_count 0\nsimd_count " + strconv.Itoa(simd) + "\nlocation_id " + strconv.Itoa(loc) + "\ndomain 0\n"
	writeFile(t, filepath.Join(root, "class", "kfd", "kfd", "topology", "nodes", strconv.Itoa(id), "properties"), props)
}

func TestProbeHost(t *testing.T) {
	root := t.TempDir()
	writeFile(t, filepath.Join(root, "meminfo"), "MemTotal:       131072000 kB\nMemFree:         1000 kB\nMemAvailable:   65536000 kB\n")
	writeFile(t, filepath.Join(root, "loadavg"), "3.25 2.10 1.00 2/1234 5678\n")

	hs, err := ProbeHost(ProbeConfig{ProcRoot: root})
	if err != nil {
		t.Fatal(err)
	}
	if !approx(hs.RAMTotalGB, 125) || !approx(hs.RAMAvailGB, 62.5) {
		t.Errorf("ram total/avail = %v/%v, want 125/62.5", hs.RAMTotalGB, hs.RAMAvailGB)
	}
	if hs.Load1m != 3.25 || hs.RAMHeadroomGB != 8 || hs.CPUCores != runtime.NumCPU() {
		t.Errorf("got %+v", hs)
	}

	hs, err = ProbeHost(ProbeConfig{ProcRoot: root, RAMHeadroomGB: 16})
	if err != nil || hs.RAMHeadroomGB != 16 {
		t.Errorf("headroom override: %+v %v", hs, err)
	}

	bad := t.TempDir()
	writeFile(t, filepath.Join(bad, "meminfo"), "MemTotal: 10 kB\n")
	writeFile(t, filepath.Join(bad, "loadavg"), "0.1 0.1 0.1 1/1 1\n")
	if _, err := ProbeHost(ProbeConfig{ProcRoot: bad}); err == nil {
		t.Error("want error without MemAvailable")
	}
	if _, err := ProbeHost(ProbeConfig{ProcRoot: t.TempDir()}); err == nil {
		t.Error("want error with missing files")
	}
}

// The real node-rocm layout: DRM card0 = 0000:0f:00.0 but KFD lists 0c first,
// so card0 is ROCm device 1.
func TestProbeAMDGPU_KFDMapping(t *testing.T) {
	root := t.TempDir()
	buildSysfs(t, root, []fakeCard{
		{card: "card0", pci: "0000:0f:00.0", files: rx6900("3221225472"),
			hwmon: map[string]string{"temp1_input": "30000\n", "temp2_input": "33000\n", "power1_average": "6000000\n"}},
		{card: "card1", pci: "0000:0c:00.0", files: rx6900("17178624"),
			hwmon: map[string]string{"temp1_input": "36000\n", "power1_input": "7500000\n"}},
	})
	// Connector entries and render nodes must be ignored.
	if err := os.MkdirAll(filepath.Join(root, "class", "drm", "card0-DP-1", "device"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(root, "class", "drm", "renderD128"), 0o755); err != nil {
		t.Fatal(err)
	}
	// A non-amdgpu card without mem_info_vram_total is skipped.
	buildSysfs(t, root, []fakeCard{{card: "card2", pci: "0000:03:00.0", files: map[string]string{"vendor": "0x10de\n"}}})

	writeKFDNode(t, root, 0, 0, 0)      // CPU node
	writeKFDNode(t, root, 1, 160, 3072) // 0x0c00 -> 0000:0c:00.0
	writeKFDNode(t, root, 2, 160, 3840) // 0x0f00 -> 0000:0f:00.0

	gpus, err := ProbeAMDGPU(ProbeConfig{SysfsRoot: root})
	if err != nil {
		t.Fatal(err)
	}
	if len(gpus) != 2 {
		t.Fatalf("got %d gpus: %+v", len(gpus), gpus)
	}
	c, f := gpus[0], gpus[1]
	if c.PCIAddr != "0000:0c:00.0" || f.PCIAddr != "0000:0f:00.0" {
		t.Fatalf("order: %s %s", c.PCIAddr, f.PCIAddr)
	}
	if c.BackendIndex != 0 || f.BackendIndex != 1 {
		t.Errorf("ROCm indices: 0c=%d 0f=%d, want 0 and 1 (card0 is ROCm 1)", c.BackendIndex, f.BackendIndex)
	}
	if f.Backend != "rocm" || f.Name != "AMD GPU" {
		t.Errorf("backend/name: %+v", f)
	}
	if !approx(f.VRAMTotalGB, 17163091968.0/gib) || !approx(f.VRAMUsedGB, 3) {
		t.Errorf("vram: %v/%v", f.VRAMTotalGB, f.VRAMUsedGB)
	}
	if f.TempC != 33 || f.PowerW != 6 || f.UtilPct != 37 {
		t.Errorf("0f temp/power/util: %v %v %v", f.TempC, f.PowerW, f.UtilPct)
	}
	if c.TempC != 36 || c.PowerW != 7.5 {
		t.Errorf("0c temp1 / power1_input fallbacks: %v %v", c.TempC, c.PowerW)
	}
	if f.PCIeGen != 3 || f.PCIeMaxGen != 4 {
		t.Errorf("pcie gen: %d/%d", f.PCIeGen, f.PCIeMaxGen)
	}
}

func TestProbeAMDGPU_NoKFDFallsBackToPCIOrder(t *testing.T) {
	root := t.TempDir()
	files := rx6900("0")
	files["product_name"] = "Radeon RX 6900 XT\n"
	buildSysfs(t, root, []fakeCard{
		{card: "card0", pci: "0000:0f:00.0", files: files},
		{card: "card1", pci: "0000:0c:00.0", files: rx6900("0"), noSlink: true},
	})
	gpus, err := ProbeAMDGPU(ProbeConfig{SysfsRoot: root})
	if err != nil {
		t.Fatal(err)
	}
	if len(gpus) != 2 || gpus[0].PCIAddr != "0000:0c:00.0" || gpus[0].BackendIndex != 0 ||
		gpus[1].PCIAddr != "0000:0f:00.0" || gpus[1].BackendIndex != 1 {
		t.Fatalf("fallback mapping: %+v", gpus)
	}
	if gpus[1].Name != "Radeon RX 6900 XT" {
		t.Errorf("product name: %q", gpus[1].Name)
	}
}

func TestProbeAMDGPU_KFDMissingCardIsMinusOne(t *testing.T) {
	root := t.TempDir()
	buildSysfs(t, root, []fakeCard{{card: "card0", pci: "0000:0f:00.0", files: rx6900("0")}})
	writeKFDNode(t, root, 0, 0, 0)
	writeKFDNode(t, root, 1, 160, 3072) // only 0c, which DRM does not show
	gpus, err := ProbeAMDGPU(ProbeConfig{SysfsRoot: root})
	if err != nil {
		t.Fatal(err)
	}
	if gpus[0].BackendIndex != -1 {
		t.Errorf("index = %d, want -1", gpus[0].BackendIndex)
	}
}

func TestProbeAMDGPU_Absent(t *testing.T) {
	if _, err := ProbeAMDGPU(ProbeConfig{SysfsRoot: t.TempDir()}); !errors.Is(err, ErrVendorAbsent) {
		t.Errorf("no drm dir: %v", err)
	}
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "class", "drm", "card0", "device"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := ProbeAMDGPU(ProbeConfig{SysfsRoot: root}); !errors.Is(err, ErrVendorAbsent) {
		t.Errorf("no amdgpu cards: %v", err)
	}
}

func TestPCIeGenFromSpeed(t *testing.T) {
	for in, want := range map[string]int{
		"2.5 GT/s PCIe": 1, "5.0 GT/s PCIe": 2, "8.0 GT/s": 3, "16.0 GT/s PCIe": 4,
		"32.0 GT/s PCIe": 5, "64.0 GT/s PCIe": 6, "Unknown": 0, "": 0, "4.0 GT/s": 0,
	} {
		if got := pcieGenFromSpeed(in); got != want {
			t.Errorf("%q -> %d, want %d", in, got, want)
		}
	}
}

// Real output from the node-cuda V100 box (two PG500-216 boards), plus an A770-era
// consumer card with unsupported fields.
const smiFixture = `0, 00000000:1A:00.0, GPU-8d2a1f3c-0b5e-4e1a-9c7d-1f2e3d4c5b6a, Tesla PG500-216, 32768, 29541, 87, 61, 212.43, 3, 3
1, 00000000:3B:00.0, GPU-11223344-5566-7788-99aa-bbccddeeff00, Tesla PG500-216, 32768, 4, 0, 34, 24.91, 1, 3
2, 00000000:5E:00.0, GPU-00000000-0000-0000-0000-000000000002, NVIDIA GeForce RTX 3060, 12288, [N/A], [Not Supported], 40, [N/A], 4, 4
`

func TestParseNvidiaSMICSV(t *testing.T) {
	gpus, err := ParseNvidiaSMICSV(smiFixture)
	if err != nil {
		t.Fatal(err)
	}
	if len(gpus) != 3 {
		t.Fatalf("got %d", len(gpus))
	}
	g := gpus[0]
	want := types.GPUState{
		PCIAddr: "0000:1a:00.0", UUID: "GPU-8d2a1f3c-0b5e-4e1a-9c7d-1f2e3d4c5b6a", BackendIndex: 0,
		Name: "V100 32GB", Backend: "cuda", VRAMTotalGB: 32, VRAMUsedGB: 29541.0 / 1024,
		UtilPct: 87, TempC: 61, PowerW: 212.43, PCIeGen: 3, PCIeMaxGen: 3,
	}
	if g != want {
		t.Errorf("gpu0:\n got %+v\nwant %+v", g, want)
	}
	if gpus[1].PCIAddr != "0000:3b:00.0" || gpus[1].BackendIndex != 1 || gpus[1].PCIeGen != 1 || gpus[1].Name != "V100 32GB" {
		t.Errorf("gpu1: %+v", gpus[1])
	}
	if g := gpus[2]; g.Name != "NVIDIA GeForce RTX 3060" || g.VRAMUsedGB != 0 || g.UtilPct != 0 || g.PowerW != 0 || g.VRAMTotalGB != 12 {
		t.Errorf("gpu2 N/A handling: %+v", g)
	}

	if gpus, err := ParseNvidiaSMICSV("\n"); err != nil || len(gpus) != 0 {
		t.Errorf("empty: %v %v", gpus, err)
	}
	if _, err := ParseNvidiaSMICSV("0, 00000000:1A:00.0, x\n"); err == nil {
		t.Error("want field-count error")
	}
	if _, err := ParseNvidiaSMICSV("x, 00000000:1A:00.0, u, n, 1, 1, 1, 1, 1, 1, 1\n"); err == nil {
		t.Error("want bad-index error")
	}
}

func fakeSMI(t *testing.T, script string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "nvidia-smi")
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"+script), 0o755); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestProbeNvidiaGPU(t *testing.T) {
	dir := t.TempDir()
	argsFile := filepath.Join(dir, "args")
	bin := fakeSMI(t, "echo \"$@\" > "+argsFile+"\ncat <<'EOF'\n"+smiFixture+"EOF\n")
	gpus, err := ProbeNvidiaGPU(context.Background(), ProbeConfig{NvidiaSMIPath: bin})
	if err != nil {
		t.Fatal(err)
	}
	if len(gpus) != 3 || gpus[0].Name != "V100 32GB" {
		t.Fatalf("%+v", gpus)
	}
	args, _ := os.ReadFile(argsFile)
	if strings.TrimSpace(string(args)) != strings.Join(NvidiaSMIArgs, " ") {
		t.Errorf("args = %q", args)
	}

	noDriver := fakeSMI(t, "echo \"NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\"\nexit 9\n")
	if _, err := ProbeNvidiaGPU(context.Background(), ProbeConfig{NvidiaSMIPath: noDriver}); !errors.Is(err, ErrVendorAbsent) {
		t.Errorf("driver not loaded: %v", err)
	}
	if _, err := ProbeNvidiaGPU(context.Background(), ProbeConfig{NvidiaSMIPath: filepath.Join(dir, "missing")}); !errors.Is(err, ErrVendorAbsent) {
		t.Errorf("missing binary: %v", err)
	}
	broken := fakeSMI(t, "echo 'Unable to determine the device handle for GPU0000:1A:00.0: Unknown Error' >&2\nexit 15\n")
	if _, err := ProbeNvidiaGPU(context.Background(), ProbeConfig{NvidiaSMIPath: broken}); err == nil || errors.Is(err, ErrVendorAbsent) {
		t.Errorf("real failure must be reported: %v", err)
	}
}

func TestProbeAllGPUs(t *testing.T) {
	root := t.TempDir()
	buildSysfs(t, root, []fakeCard{
		{card: "card0", pci: "0000:0f:00.0", files: rx6900("0")},
		{card: "card1", pci: "0000:0c:00.0", files: rx6900("0")},
	})
	bin := fakeSMI(t, "cat <<'EOF'\n"+smiFixture+"EOF\n")
	gpus, err := ProbeAllGPUs(context.Background(), ProbeConfig{SysfsRoot: root, NvidiaSMIPath: bin})
	if err != nil {
		t.Fatal(err)
	}
	var order []string
	for _, g := range gpus {
		order = append(order, g.PCIAddr+"/"+g.Backend)
	}
	want := "0000:0c:00.0/rocm 0000:0f:00.0/rocm 0000:1a:00.0/cuda 0000:3b:00.0/cuda 0000:5e:00.0/cuda"
	if strings.Join(order, " ") != want {
		t.Errorf("order = %v", order)
	}

	// AMD-only host whose nvidia-smi exists but has no driver: no error.
	noDriver := fakeSMI(t, "echo \"NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\"\nexit 9\n")
	gpus, err = ProbeAllGPUs(context.Background(), ProbeConfig{SysfsRoot: root, NvidiaSMIPath: noDriver})
	if err != nil || len(gpus) != 2 {
		t.Errorf("amd-only: %d gpus, %v", len(gpus), err)
	}

	// NVIDIA-only host.
	gpus, err = ProbeAllGPUs(context.Background(), ProbeConfig{SysfsRoot: t.TempDir(), NvidiaSMIPath: bin})
	if err != nil || len(gpus) != 3 {
		t.Errorf("nvidia-only: %d gpus, %v", len(gpus), err)
	}

	// A genuine nvidia failure is reported but AMD results still come back.
	broken := fakeSMI(t, "echo boom >&2\nexit 15\n")
	gpus, err = ProbeAllGPUs(context.Background(), ProbeConfig{SysfsRoot: root, NvidiaSMIPath: broken})
	if err == nil || len(gpus) != 2 {
		t.Errorf("partial: %d gpus, %v", len(gpus), err)
	}
}

func TestApplyForeignBusy(t *testing.T) {
	in := []types.GPUState{
		{PCIAddr: "0000:0c:00.0", VRAMUsedGB: 11},                                       // managed engine
		{PCIAddr: "0000:0f:00.0", VRAMUsedGB: 2.5},                                      // desktop game
		{PCIAddr: "0000:1a:00.0", VRAMUsedGB: 0.4},                                      // compositor only
		{PCIAddr: "0000:3b:00.0", VRAMUsedGB: 0, VRAMUnmanagedGB: 9, ForeignBusy: true}, // stale flags
	}
	managed := map[string]bool{"0000:0c:00.0": true, "0000:3b:00.0": true}
	out := ApplyForeignBusy(in, managed, 2.0)

	if out[0].ForeignBusy || out[0].VRAMUnmanagedGB != 0 {
		t.Errorf("managed card flagged: %+v", out[0])
	}
	if !out[1].ForeignBusy || out[1].VRAMUnmanagedGB != 2.5 {
		t.Errorf("foreign card not flagged: %+v", out[1])
	}
	if out[2].ForeignBusy || out[2].VRAMUnmanagedGB != 0.4 {
		t.Errorf("below threshold: %+v", out[2])
	}
	if out[3].ForeignBusy || out[3].VRAMUnmanagedGB != 0 {
		t.Errorf("managed stale flags not reset: %+v", out[3])
	}
	if in[1].ForeignBusy || in[1].VRAMUnmanagedGB != 0 {
		t.Error("input slice was modified")
	}
	// Exactly at threshold counts as busy; <= 0 threshold uses the 2 GB default.
	if o := ApplyForeignBusy([]types.GPUState{{PCIAddr: "x", VRAMUsedGB: 2}}, nil, 0); !o[0].ForeignBusy {
		t.Error("2 GB at default threshold should be busy")
	}
	if o := ApplyForeignBusy([]types.GPUState{{PCIAddr: "x", VRAMUsedGB: 1.9}}, nil, -1); o[0].ForeignBusy {
		t.Error("1.9 GB at default threshold should not be busy")
	}
}

func TestFilterAvailableRecipes(t *testing.T) {
	dir := t.TempDir()
	have := filepath.Join(dir, "model-00001-of-00002.gguf")
	have2 := filepath.Join(dir, "model-00002-of-00002.gguf")
	writeFile(t, have, "x")
	writeFile(t, have2, "x")
	recipes := map[string]types.RecipeSpec{
		"split-ok":     {Name: "split-ok", Requires: types.RecipeRequires{Files: []string{have, have2}}},
		"split-broken": {Name: "split-broken", Requires: types.RecipeRequires{Files: []string{have, filepath.Join(dir, "missing.gguf")}}},
		"no-files":     {Name: "no-files"},
	}
	out := FilterAvailableRecipes(recipes)
	if len(out) != 2 {
		t.Fatalf("got %v", out)
	}
	if _, ok := out["split-ok"]; !ok {
		t.Error("split-ok dropped")
	}
	if _, ok := out["no-files"]; !ok {
		t.Error("no-files dropped")
	}
	if _, ok := out["split-broken"]; ok {
		t.Error("split-broken kept")
	}
	if len(recipes) != 3 {
		t.Error("input map modified")
	}
	if out := FilterAvailableRecipes(nil); out == nil || len(out) != 0 {
		t.Errorf("nil input: %v", out)
	}
}

func TestNormalizePCI(t *testing.T) {
	for in, want := range map[string]string{
		"00000000:1A:00.0":  "0000:1a:00.0",
		"0000:0f:00.0":      "0000:0f:00.0",
		" 00000001:3B:00.1": "0001:3b:00.1",
	} {
		if got := normalizePCI(in); got != want {
			t.Errorf("%q -> %q, want %q", in, got, want)
		}
	}
}

func TestProbeIntelGPU(t *testing.T) {
	sys := t.TempDir()
	// Card 0: Intel iGPU (small resource2 < 1 GiB) -> must be skipped.
	igpuDev := filepath.Join(sys, "class", "drm", "card0", "device")
	writeFile(t, filepath.Join(igpuDev, "vendor"), "0x8086\n")
	writeFile(t, filepath.Join(igpuDev, "device"), "0x4680\n")
	writeFile(t, filepath.Join(igpuDev, "uevent"), "PCI_SLOT_NAME=0000:00:02.0\n")
	writeFile(t, filepath.Join(igpuDev, "resource2"), "tiny")

	// Card 1: Intel Arc A770 16GB (0x56a0, 16 GiB sparse resource2 BAR).
	arcCard := filepath.Join(sys, "class", "drm", "card1")
	arcDev := filepath.Join(arcCard, "device")
	writeFile(t, filepath.Join(arcDev, "vendor"), "0x8086\n")
	writeFile(t, filepath.Join(arcDev, "device"), "0x56a0\n")
	writeFile(t, filepath.Join(arcDev, "uevent"), "DRIVER=i915\nPCI_SLOT_NAME=0000:08:00.0\n")
	writeFile(t, filepath.Join(arcCard, "gt_act_freq_mhz"), "1200\n")
	writeFile(t, filepath.Join(arcCard, "gt_RP0_freq_mhz"), "2400\n")
	writeFile(t, filepath.Join(arcDev, "hwmon", "hwmon1", "temp1_input"), "48000\n")
	writeFile(t, filepath.Join(arcDev, "hwmon", "hwmon1", "power1_average"), "38000000\n")
	res2 := filepath.Join(arcDev, "resource2")
	f, err := os.Create(res2)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(16 * gib); err != nil {
		f.Close()
		t.Fatal(err)
	}
	f.Close()

	gpus, err := ProbeIntelGPU(ProbeConfig{SysfsRoot: sys})
	if err != nil {
		t.Fatalf("ProbeIntelGPU: %v", err)
	}
	if len(gpus) != 1 {
		t.Fatalf("expected 1 discrete Intel GPU, got %+v", gpus)
	}
	g := gpus[0]
	if g.PCIAddr != "0000:08:00.0" || g.Name != "Intel Arc A770" || g.Backend != "vulkan" || g.BackendIndex != 0 {
		t.Fatalf("unexpected Intel GPU metadata: %+v", g)
	}
	if g.VRAMTotalGB != 16 || g.TempC != 48 || g.PowerW != 38 || g.UtilPct != 50 {
		t.Fatalf("unexpected Intel GPU telemetry: %+v", g)
	}
}
