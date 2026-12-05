package hwprobe

import (
	"context"
	"errors"
	"math"
	"runtime"
	"strings"
	"testing"

	"github.com/danexpo/tarmac/internal/types"
)

// Captured from an M2 Max (macOS 14).
const vmStatM2 = `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               81234.
Pages active:                            901234.
Pages inactive:                          876543.
Pages speculative:                        12345.
Pages throttled:                              0.
Pages wired down:                        234567.
Pages purgeable:                          45678.
"Translation faults":                 123456789.
Pages copy-on-write:                    9876543.
Pages zero filled:                     87654321.
Pages reactivated:                       123456.
Pages purged:                             65432.
File-backed pages:                       543210.
Anonymous pages:                        1247802.
Pages stored in compressor:              345678.
Pages occupied by compressor:            123456.
Decompressions:                          234567.
Compressions:                            456789.
Pageins:                                3456789.
Pageouts:                                  1234.
Swapins:                                      0.
Swapouts:                                     0.
`

// Intel Macs use 4 KiB pages.
const vmStatIntel = `Mach Virtual Memory Statistics: (page size of 4096 bytes)
Pages free:                                1000.
Pages active:                              2000.
Pages inactive:                            3000.
Pages speculative:                          500.
Pages wired down:                           700.
`

func TestParseVMStat(t *testing.T) {
	v, err := ParseVMStat(vmStatM2)
	if err != nil {
		t.Fatal(err)
	}
	want := VMStat{PageSize: 16384, Free: 81234, Active: 901234, Inactive: 876543, Speculative: 12345,
		Wired: 234567, Purgeable: 45678, Compressed: 123456}
	if v != want {
		t.Fatalf("got %+v\nwant %+v", v, want)
	}
	if got, want := v.AvailableBytes(), uint64(81234+876543+12345)*16384; got != want {
		t.Errorf("AvailableBytes = %d, want %d", got, want)
	}

	v, err = ParseVMStat(vmStatIntel)
	if err != nil || v.PageSize != 4096 || v.AvailableBytes() != 4500*4096 {
		t.Errorf("intel: %+v %v", v, err)
	}

	for name, bad := range map[string]string{
		"empty":     "",
		"no header": "Pages free: 10.\n",
		"no free":   "Mach Virtual Memory Statistics: (page size of 4096 bytes)\nPages active: 5.\n",
		"zero page": "Mach Virtual Memory Statistics: (page size of 0 bytes)\nPages free: 5.\n",
	} {
		if _, err := ParseVMStat(bad); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestParseDarwinLoadavg(t *testing.T) {
	for in, want := range map[string]float64{
		"{ 1.23 1.45 1.67 }\n": 1.23,
		"{ 0.00 0.01 0.05 }":   0,
		"{ 12,5 3 4 }":         -1, // locale-formatted: must fail, not misparse
		"2.5 1 1":              2.5,
	} {
		got, err := ParseDarwinLoadavg(in)
		if want < 0 {
			if err == nil {
				t.Errorf("%q: no error (got %v)", in, got)
			}
			continue
		}
		if err != nil || got != want {
			t.Errorf("%q = %v, %v; want %v", in, got, err, want)
		}
	}
	for _, bad := range []string{"", "{ }", "{ x 1 2 }"} {
		if _, err := ParseDarwinLoadavg(bad); err == nil {
			t.Errorf("%q: no error", bad)
		}
	}
}

func TestParseSysctlUint(t *testing.T) {
	if v, err := parseSysctlUint("68719476736\n"); err != nil || v != 64*gib {
		t.Errorf("got %d %v", v, err)
	}
	if _, err := parseSysctlUint("sysctl: unknown oid 'iogpu.wired_limit_mb'"); err == nil {
		t.Error("no error for text")
	}
}

// Trimmed from `system_profiler SPDisplaysDataType -json` on an M2 Max.
const spDisplaysM2 = `{
  "SPDisplaysDataType" : [
    {
      "_name" : "Apple M2 Max",
      "spdisplays_mtlgpufamilysupport" : "spdisplays_metal3",
      "spdisplays_ndrvs" : [
        {
          "_name" : "Color LCD",
          "spdisplays_main" : "spdisplays_yes",
          "spdisplays_pixelresolution" : "spdisplays_3456x2234Retina"
        }
      ],
      "sppci_bus" : "spdisplays_builtin",
      "sppci_cores" : "38",
      "sppci_device_type" : "spdisplays_gpu",
      "sppci_model" : "Apple M2 Max",
      "sppci_vendor" : "sppci_vendor_Apple"
    }
  ]
}`

// An Intel MacBook Pro with integrated + discrete AMD graphics.
const spDisplaysIntel = `{
  "SPDisplaysDataType" : [
    { "_name" : "Intel UHD Graphics 630", "sppci_model" : "Intel UHD Graphics 630",
      "sppci_vendor" : "sppci_vendor_intel", "spdisplays_vram" : "1536 MB", "sppci_bus" : "spdisplays_builtin" },
    { "_name" : "AMD Radeon Pro 5500M", "sppci_model" : "AMD Radeon Pro 5500M",
      "sppci_vendor" : "sppci_vendor_amd", "spdisplays_vram" : "8 GB", "sppci_bus" : "spdisplays_pcie_device" }
  ]
}`

func TestParseSPDisplaysJSON(t *testing.T) {
	ds, err := ParseSPDisplaysJSON([]byte(spDisplaysM2))
	if err != nil || len(ds) != 1 {
		t.Fatalf("got %+v %v", ds, err)
	}
	d := ds[0]
	if d.Model != "Apple M2 Max" || d.Cores != "38" || d.Bus != "spdisplays_builtin" || !d.IsApple() {
		t.Errorf("entry = %+v", d)
	}
	var info AppleGPUInfo
	if !AppleInfoFromSPDisplays(ds, &info) || info.Name != "Apple M2 Max" || info.Cores != 38 {
		t.Errorf("info = %+v", info)
	}

	ds, err = ParseSPDisplaysJSON([]byte(spDisplaysIntel))
	if err != nil || len(ds) != 2 {
		t.Fatalf("intel: %+v %v", ds, err)
	}
	info = AppleGPUInfo{}
	if AppleInfoFromSPDisplays(ds, &info) {
		t.Errorf("Intel Mac reported an Apple GPU: %+v", info)
	}
	if ds[1].VRAM != "8 GB" {
		t.Errorf("vram = %q", ds[1].VRAM)
	}

	// Name falls back to _name; vendor-less entries count when the model is Apple.
	ds = []SPDisplay{{Name: "Apple M1", Cores: " 8 "}}
	ds[0].Model = ""
	if ds[0].IsApple() {
		t.Error("no vendor and no model should not be Apple")
	}
	ds[0].Vendor = "sppci_vendor_Apple"
	info = AppleGPUInfo{}
	if !AppleInfoFromSPDisplays(ds, &info) || info.Name != "Apple M1" || info.Cores != 8 {
		t.Errorf("fallback info = %+v", info)
	}
	if !(SPDisplay{Model: "Apple M3"}).IsApple() {
		t.Error("vendor-less Apple model not recognised")
	}

	for _, bad := range []string{"", "{", `{"SPDisplaysDataType": 5}`} {
		if _, err := ParseSPDisplaysJSON([]byte(bad)); err == nil {
			t.Errorf("%q: no error", bad)
		}
	}
	if ds, err := ParseSPDisplaysJSON([]byte(`{}`)); err != nil || len(ds) != 0 {
		t.Errorf("empty doc: %v %v", ds, err)
	}
}

// Trimmed from `ioreg -r -d 1 -w 0 -c IOAccelerator` on an M2 Max.
const ioregM2 = `+-o AGXAcceleratorG14X  <class AGXAcceleratorG14X, id 0x1000003a5, registered, matched, active, busy 0 (0 ms), retain 52>
    {
      "IOClass" = "AGXAcceleratorG14X"
      "gpu-core-count" = 38
      "model" = "Apple M2 Max"
      "PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=2147483648,"Tiler Utilization %"=3,"recoveryCount"=0,"Renderer Utilization %"=11,"In use system memory"=1610612736,"Device Utilization %"=12}
      "AGXParameterBufferMaxSize" = 1006632960
    }
`

func TestParseIORegAccelerator(t *testing.T) {
	var info AppleGPUInfo
	if !ParseIORegAccelerator(ioregM2, &info) {
		t.Fatal("no stats found")
	}
	want := AppleGPUInfo{Name: "Apple M2 Max", Cores: 38, InUseBytes: 1610612736, UtilPct: 12}
	if info != want {
		t.Errorf("got %+v, want %+v", info, want)
	}
	// "In use system memory (driver)" must not be taken for the total.
	if info.InUseBytes == 0 {
		t.Error("in-use memory read from the (driver) key")
	}
	info = AppleGPUInfo{Name: "keep"}
	if ParseIORegAccelerator("+-o IOAcceleratorES  <class ...>\n{}\n", &info) || info.Name != "keep" {
		t.Errorf("empty ioreg changed info: %+v", info)
	}
}

func TestIsAppleSiliconBrand(t *testing.T) {
	for brand, want := range map[string]bool{
		"Apple M1\n":   true,
		"Apple M4 Max": true,
		"Intel(R) Core(TM) i9-9980HK CPU @ 2.40GHz": false,
		"":        false,
		"AppleM1": false,
	} {
		if got := IsAppleSiliconBrand(brand); got != want {
			t.Errorf("IsAppleSiliconBrand(%q) = %v", brand, got)
		}
	}
}

func TestAppleUsableVRAM(t *testing.T) {
	cases := []struct {
		total, wired uint64
		wantGB       float64
	}{
		{16 * gib, 0, 16.0 * 2 / 3},
		{36 * gib, 0, 24},
		{64 * gib, 0, 48},
		{128 * gib, 0, 96},
		{128 * gib, 120 * 1024, 120}, // raised limit
		{16 * gib, 64 * 1024, 16},    // limit above RAM is capped
		{192 * gib, 180 * 1024, 180}, // M2 Ultra tuned
	}
	for _, c := range cases {
		got := float64(AppleUsableVRAMBytes(c.total, c.wired)) / gib
		if math.Abs(got-c.wantGB) > 0.01 {
			t.Errorf("total %d GiB wired %d MB: got %.2f GiB, want %.2f", c.total/gib, c.wired, got, c.wantGB)
		}
	}
}

func TestAppleGPUState(t *testing.T) {
	g := AppleGPUState(AppleGPUInfo{Name: "Apple M2 Max", Cores: 38, UnifiedMemBytes: 64 * gib, InUseBytes: 3 * gib / 2, UtilPct: 12})
	if g.PCIAddr != "apple:0" || g.Backend != "metal" || g.BackendIndex != 0 || g.Name != "Apple M2 Max (38-core GPU)" {
		t.Errorf("identity = %+v", g)
	}
	if g.VRAMTotalGB != 48 || g.VRAMUsedGB != 1.5 || g.UtilPct != 12 || g.FreeVRAMGB() != 46.5 {
		t.Errorf("memory = %+v", g)
	}
	g = AppleGPUState(AppleGPUInfo{UnifiedMemBytes: 8 * gib, WiredLimitMB: 6144})
	if g.Name != "Apple GPU" || g.VRAMTotalGB != 6 {
		t.Errorf("defaults = %+v", g)
	}
	// ApplyForeignBusy keys on the pseudo PCI address like any other card.
	out := ApplyForeignBusy([]types.GPUState{g}, map[string]bool{"apple:0": true}, 0)
	if out[0].ForeignBusy || out[0].VRAMUnmanagedGB != 0 {
		t.Errorf("managed apple gpu = %+v", out[0])
	}
}

func TestProbeAppleGPUOffDarwin(t *testing.T) {
	if runtime.GOOS == "darwin" {
		t.Skip("real probe on macOS: see TestRealHost")
	}
	gpus, err := ProbeAppleGPU(context.Background(), ProbeConfig{})
	if !errors.Is(err, ErrVendorAbsent) || len(gpus) != 0 || !strings.Contains(err.Error(), runtime.GOOS) {
		t.Errorf("got %v, %v", gpus, err)
	}
}

func TestSysfsAbsent(t *testing.T) {
	if sysfsAbsent(ProbeConfig{SysfsRoot: t.TempDir()}) {
		t.Error("explicit SysfsRoot must always be probed")
	}
	if got, want := sysfsAbsent(ProbeConfig{}), runtime.GOOS != "linux"; got != want {
		t.Errorf("default root on %s: absent = %v, want %v", runtime.GOOS, got, want)
	}
}

func TestWindowsNvidiaSMICandidates(t *testing.T) {
	env := map[string]string{"SystemRoot": `C:\Windows`, "ProgramFiles": `C:\Program Files`}
	got := windowsNvidiaSMICandidates(func(k string) string { return env[k] })
	want := []string{`C:\Windows\System32\nvidia-smi.exe`, `C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe`}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Errorf("got %q, want %q", got, want)
	}
	if got := windowsNvidiaSMICandidates(func(string) string { return "" }); len(got) != 0 {
		t.Errorf("no env: %q", got)
	}
}
