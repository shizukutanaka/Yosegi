package vendor

import (
	"math"
	"strings"
	"testing"
)

// The feasibility and occupancy cases are ported from Tsugi's
// tests/correctness/test_feasibility.py and test_occupancy.py; the
// expected values follow from the primary-source hardware constants.

func TestSmallConfigLaunchableEverywhere(t *testing.T) {
	cfg := KernelConfig{BlockM: 32, BlockN: 32, BlockK: 32, NumStages: 2, NumWarps: 4}
	for _, v := range All {
		rep, err := Check(cfg, v, Options{})
		if err != nil {
			t.Fatalf("Check(%s): %v", v, err)
		}
		if !rep.Launchable() {
			t.Errorf("%s should launch the small config, blockers: %v", v, rep.Blockers())
		}
	}
}

func TestLargeSmemBreaksAMDNotNVIDIA(t *testing.T) {
	// (128*64 + 64*128)*2*4 = 131072 bytes = 128KB of shared memory:
	// NVIDIA Hopper allows 227KB/block (launches), AMD CDNA's LDS is
	// 64KiB/workgroup (does not launch).
	cfg := KernelConfig{BlockM: 128, BlockN: 128, BlockK: 64, NumStages: 4, NumWarps: 8}
	if got := cfg.SharedMemBytes(2); got != 131072 {
		t.Fatalf("SharedMemBytes = %d, want 131072", got)
	}
	nv, err := Check(cfg, NVIDIA, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if !nv.Launchable() {
		t.Errorf("nvidia (227KB) should launch, blockers: %v", nv.Blockers())
	}
	amd, err := Check(cfg, AMDCDNA, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if amd.Launchable() {
		t.Fatal("amd_cdna (64KiB LDS) must NOT launch this config")
	}
	found := false
	for _, b := range amd.Blockers() {
		if b.Resource == "shared_mem" {
			found = true
		}
	}
	if !found {
		t.Errorf("amd_cdna blockers should include shared_mem, got %v", amd.Blockers())
	}
}

func TestFirstVendorOnlyFlagsSingleSourceBreak(t *testing.T) {
	cfg := KernelConfig{BlockM: 128, BlockN: 128, BlockK: 64, NumStages: 4, NumWarps: 8}
	only, err := FirstVendorOnly(cfg, NVIDIA, AMDCDNA, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if len(only) == 0 {
		t.Fatal("should flag a vendor-asymmetric launch failure")
	}
	joined := strings.Join(only, "\n")
	if !strings.Contains(joined, "shared_mem") {
		t.Errorf("asymmetry should name shared_mem, got: %s", joined)
	}
}

func TestUnknownVendorRaises(t *testing.T) {
	cfg := KernelConfig{BlockM: 32, BlockN: 32, BlockK: 32, NumStages: 2, NumWarps: 4}
	if _, err := Lookup("intel"); err == nil {
		t.Error("Lookup(intel) should error")
	}
	if _, err := Check(cfg, "intel", Options{}); err == nil {
		t.Error("Check(intel) should error")
	}
	if _, err := Estimate(cfg, "intel", Options{}); err == nil {
		t.Error("Estimate(intel) should error")
	}
}

func TestOccupancyInRange(t *testing.T) {
	cfg := KernelConfig{BlockM: 64, BlockN: 64, BlockK: 32, NumStages: 3, NumWarps: 4}
	for _, v := range All {
		e, err := Estimate(cfg, v, Options{})
		if err != nil {
			t.Fatalf("Estimate(%s): %v", v, err)
		}
		if e.Occupancy < 0.0 || e.Occupancy > 1.0 {
			t.Errorf("%s: occupancy %v out of [0,1]", v, e.Occupancy)
		}
	}
}

func TestOccupancyValuesPinned(t *testing.T) {
	// Hand-derived from the hardware constants for
	// cfg(64,64,32,stages=3,warps=4), smem=24576B, regs/thread=64:
	//   nvidia:  blocks = min(warps 16, regs 8, smem 9) = 8 → 8*4/64 = 0.50 (registers)
	//   amd_cdna: blocks = min(warps 8, regs 8, smem 2) = 2 → 2*4/32 = 0.25 (shared_mem)
	//   amd_rdna: blocks = min(warps 8, regs 12, smem 2) = 2 → 2*4/32 = 0.25 (shared_mem)
	cfg := KernelConfig{BlockM: 64, BlockN: 64, BlockK: 32, NumStages: 3, NumWarps: 4}
	want := map[ID]struct {
		occ     float64
		limited string
	}{
		NVIDIA:  {0.50, "registers"},
		AMDCDNA: {0.25, "shared_mem"},
		AMDRDNA: {0.25, "shared_mem"},
	}
	for v, w := range want {
		e, err := Estimate(cfg, v, Options{})
		if err != nil {
			t.Fatalf("Estimate(%s): %v", v, err)
		}
		if math.Abs(e.Occupancy-w.occ) > 1e-9 {
			t.Errorf("%s occupancy = %v, want %v", v, e.Occupancy, w.occ)
		}
		if e.LimitedBy != w.limited {
			t.Errorf("%s limited_by = %q, want %q", v, e.LimitedBy, w.limited)
		}
	}
	gap, err := OccupancyGap(cfg, NVIDIA, AMDCDNA, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(gap-0.25) > 1e-9 {
		t.Errorf("occupancy gap nvidia/amd_cdna = %v, want 0.25", gap)
	}
}

func TestLargeTileDropsOccupancy(t *testing.T) {
	small, err := Estimate(KernelConfig{BlockM: 32, BlockN: 32, BlockK: 32, NumStages: 2, NumWarps: 4}, AMDCDNA, Options{})
	if err != nil {
		t.Fatal(err)
	}
	large, err := Estimate(KernelConfig{BlockM: 128, BlockN: 128, BlockK: 64, NumStages: 4, NumWarps: 8}, AMDCDNA, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if large.Occupancy > small.Occupancy {
		t.Errorf("large tile occupancy %v should not exceed small %v", large.Occupancy, small.Occupancy)
	}
}

func TestCrossVendorDifferenceExists(t *testing.T) {
	cfg := KernelConfig{BlockM: 64, BlockN: 64, BlockK: 32, NumStages: 3, NumWarps: 4}
	occ, err := CrossVendorOccupancy(cfg, Options{})
	if err != nil {
		t.Fatal(err)
	}
	seen := map[float64]bool{}
	for _, e := range occ {
		seen[e.Occupancy] = true
	}
	if len(seen) <= 1 {
		t.Errorf("expected a cross-vendor occupancy difference, got %v", occ)
	}
}

func TestBlockDimWarnings(t *testing.T) {
	// BlockN=32 is a multiple of NVIDIA's warp (32) but not of CDNA's
	// wavefront (64).
	cfg := KernelConfig{BlockM: 64, BlockN: 32, BlockK: 32, NumStages: 2, NumWarps: 4}
	nv, err := BlockDimWarnings(cfg, NVIDIA)
	if err != nil {
		t.Fatal(err)
	}
	if len(nv) != 0 {
		t.Errorf("nvidia should have no block-dim warnings, got %v", nv)
	}
	amd, err := BlockDimWarnings(cfg, AMDCDNA)
	if err != nil {
		t.Fatal(err)
	}
	if len(amd) != 1 {
		t.Errorf("amd_cdna should warn once (block dim 32 vs wavefront 64), got %v", amd)
	}
}

func TestBlockDimWarningsNegativeDimsRejected(t *testing.T) {
	cases := []struct {
		name  string
		cfg   KernelConfig
		field string
		value string
	}{
		{"negative multiple BlockM", KernelConfig{BlockM: -64, BlockN: 32, BlockK: 32, NumStages: 2, NumWarps: 4}, "BlockM", "-64"},
		{"negative non-multiple BlockM", KernelConfig{BlockM: -33, BlockN: 32, BlockK: 32, NumStages: 2, NumWarps: 4}, "BlockM", "-33"},
		{"negative BlockN", KernelConfig{BlockM: 32, BlockN: -32, BlockK: 32, NumStages: 2, NumWarps: 4}, "BlockN", "-32"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			for _, v := range All {
				warnings, err := BlockDimWarnings(tc.cfg, v)
				if err == nil {
					t.Errorf("BlockDimWarnings(%s) should reject %s=%s, got warnings %v", v, tc.field, tc.value, warnings)
				} else if !strings.Contains(err.Error(), tc.field) || !strings.Contains(err.Error(), tc.value) {
					t.Errorf("BlockDimWarnings(%s) error should name %s and %s, got: %v", v, tc.field, tc.value, err)
				}
				if len(warnings) != 0 {
					t.Errorf("BlockDimWarnings(%s) should not return warnings for invalid negative dims, got %v", v, warnings)
				}
			}
		})
	}
}

func TestBlockDimWarningsZeroDimsRejected(t *testing.T) {
	cases := []struct {
		name  string
		cfg   KernelConfig
		field string
	}{
		{"zero BlockM", KernelConfig{BlockM: 0, BlockN: 64, BlockK: 32, NumStages: 2, NumWarps: 4}, "BlockM"},
		{"zero BlockN", KernelConfig{BlockM: 64, BlockN: 0, BlockK: 32, NumStages: 2, NumWarps: 4}, "BlockN"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			for _, v := range All {
				warnings, err := BlockDimWarnings(tc.cfg, v)
				if err == nil {
					t.Errorf("BlockDimWarnings(%s) should reject %s=0, got warnings %v", v, tc.field, warnings)
				} else if !strings.Contains(err.Error(), tc.field) || !strings.Contains(err.Error(), "0") {
					t.Errorf("BlockDimWarnings(%s) error should name %s and 0, got: %v", v, tc.field, err)
				}
				if len(warnings) != 0 {
					t.Errorf("BlockDimWarnings(%s) should not return warnings for invalid zero dims, got %v", v, warnings)
				}
			}
		})
	}
}

func TestInvalidBlockDimsRejectedAcrossPublicEntries(t *testing.T) {
	cases := []struct {
		name  string
		cfg   KernelConfig
		field string
		value string
	}{
		{"negative BlockM", KernelConfig{BlockM: -64, BlockN: 32, BlockK: 32, NumStages: 2, NumWarps: 4}, "BlockM", "-64"},
		{"zero BlockM", KernelConfig{BlockM: 0, BlockN: 32, BlockK: 32, NumStages: 2, NumWarps: 4}, "BlockM", "0"},
		{"negative BlockN", KernelConfig{BlockM: 32, BlockN: -32, BlockK: 32, NumStages: 2, NumWarps: 4}, "BlockN", "-32"},
		{"zero BlockN", KernelConfig{BlockM: 32, BlockN: 0, BlockK: 32, NumStages: 2, NumWarps: 4}, "BlockN", "0"},
		{"negative BlockK", KernelConfig{BlockM: 32, BlockN: 32, BlockK: -32, NumStages: 2, NumWarps: 4}, "BlockK", "-32"},
		{"zero BlockK", KernelConfig{BlockM: 32, BlockN: 32, BlockK: 0, NumStages: 2, NumWarps: 4}, "BlockK", "0"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			entries := []struct {
				name  string
				check func() error
			}{
				{"Check", func() error { _, err := Check(tc.cfg, NVIDIA, Options{}); return err }},
				{"Estimate", func() error { _, err := Estimate(tc.cfg, NVIDIA, Options{}); return err }},
				{"CrossVendorFeasibility", func() error { _, err := CrossVendorFeasibility(tc.cfg, Options{}); return err }},
				{"CrossVendorOccupancy", func() error { _, err := CrossVendorOccupancy(tc.cfg, Options{}); return err }},
				{"FirstVendorOnly", func() error { _, err := FirstVendorOnly(tc.cfg, NVIDIA, AMDCDNA, Options{}); return err }},
				{"OccupancyGap", func() error { _, err := OccupancyGap(tc.cfg, NVIDIA, AMDCDNA, Options{}); return err }},
				{"BlockDimWarnings", func() error { _, err := BlockDimWarnings(tc.cfg, NVIDIA); return err }},
			}
			for _, entry := range entries {
				err := entry.check()
				if err == nil {
					t.Errorf("%s should reject %s=%s", entry.name, tc.field, tc.value)
				} else if !strings.Contains(err.Error(), tc.field) || !strings.Contains(err.Error(), tc.value) {
					t.Errorf("%s error should name %s and %s, got: %v", entry.name, tc.field, tc.value, err)
				}
			}
		})
	}
}

func TestBlockDimWarningsRejectsOtherInvalidConfigFields(t *testing.T) {
	cfg := KernelConfig{BlockM: 32, BlockN: 32, BlockK: 32, NumStages: 0, NumWarps: 4}
	if warnings, err := BlockDimWarnings(cfg, NVIDIA); err == nil {
		t.Errorf("BlockDimWarnings should reject zero NumStages, got warnings %v", warnings)
	} else if !strings.Contains(err.Error(), "NumStages") {
		t.Errorf("BlockDimWarnings error should name NumStages, got: %v", err)
	}
}

func TestZeroConfigRejected(t *testing.T) {
	// An all-zero KernelConfig is not launchable: threads 0 and
	// shared_mem 0 must not silently pass the hard-limit gate.
	cfg := KernelConfig{}
	for _, v := range All {
		if rep, err := Check(cfg, v, Options{}); err == nil {
			t.Errorf("Check(%s) on zero config should error, got launchable=%v", v, rep.Launchable())
		} else if !strings.Contains(err.Error(), "BlockM") {
			t.Errorf("Check(%s) error should name the field, got: %v", v, err)
		}
		if _, err := Estimate(cfg, v, Options{}); err == nil {
			t.Errorf("Estimate(%s) on zero config should error", v)
		}
	}
}

func TestNonPositiveConfigRejected(t *testing.T) {
	cases := []struct {
		name  string
		cfg   KernelConfig
		field string
	}{
		{"negative NumWarps", KernelConfig{BlockM: 32, BlockN: 32, BlockK: 32, NumStages: 2, NumWarps: -4}, "NumWarps"},
		{"negative tile dim", KernelConfig{BlockM: -64, BlockN: 32, BlockK: 32, NumStages: 2, NumWarps: 4}, "BlockM"},
		{"zero NumStages", KernelConfig{BlockM: 32, BlockN: 32, BlockK: 32, NumStages: 0, NumWarps: 4}, "NumStages"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			for _, v := range All {
				if _, err := Check(tc.cfg, v, Options{}); err == nil {
					t.Errorf("Check(%s) should error", v)
				} else if !strings.Contains(err.Error(), tc.field) {
					t.Errorf("Check(%s) error should name %s, got: %v", v, tc.field, err)
				}
				if _, err := Estimate(tc.cfg, v, Options{}); err == nil {
					t.Errorf("Estimate(%s) should error", v)
				}
			}
		})
	}
}

func TestSmemOverflowConfigRejected(t *testing.T) {
	// Positive fields whose shared-memory product overflows int must
	// not wrap to 0 and pass the gate as "0 bytes of shared memory".
	cfg := KernelConfig{BlockM: 1 << 40, BlockN: 1 << 40, BlockK: 1 << 40, NumStages: 4, NumWarps: 4}
	for _, v := range All {
		if rep, err := Check(cfg, v, Options{}); err == nil {
			t.Errorf("Check(%s) on overflowing config should error, got launchable=%v", v, rep.Launchable())
		} else if !strings.Contains(err.Error(), "overflow") {
			t.Errorf("Check(%s) error should mention overflow, got: %v", v, err)
		}
		if _, err := Estimate(cfg, v, Options{}); err == nil {
			t.Errorf("Estimate(%s) on overflowing config should error", v)
		}
	}
	if _, err := CrossVendorFeasibility(cfg, Options{}); err == nil {
		t.Error("CrossVendorFeasibility should propagate the validation error")
	}
}

func TestNegativeOptionsRejected(t *testing.T) {
	cfg := KernelConfig{BlockM: 32, BlockN: 32, BlockK: 32, NumStages: 2, NumWarps: 4}
	for _, tc := range []struct {
		name  string
		opts  Options
		field string
		value string
	}{
		{"negative RegsPerThread", Options{RegsPerThread: -500}, "RegsPerThread", "-500"},
		{"negative DTypeBytes", Options{DTypeBytes: -7}, "DTypeBytes", "-7"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, v := range All {
				if _, err := Check(cfg, v, tc.opts); err == nil {
					t.Errorf("Check(%s) should reject %+v", v, tc.opts)
				} else {
					if !strings.Contains(err.Error(), tc.field) || !strings.Contains(err.Error(), tc.value) {
						t.Errorf("Check(%s) error should name %s and %s, got: %v", v, tc.field, tc.value, err)
					}
				}
				if _, err := Estimate(cfg, v, tc.opts); err == nil {
					t.Errorf("Estimate(%s) should reject %+v", v, tc.opts)
				} else {
					if !strings.Contains(err.Error(), tc.field) || !strings.Contains(err.Error(), tc.value) {
						t.Errorf("Estimate(%s) error should name %s and %s, got: %v", v, tc.field, tc.value, err)
					}
				}
			}
		})
	}
}

func TestZeroOptionsStillUseDefaults(t *testing.T) {
	cfg := KernelConfig{BlockM: 32, BlockN: 32, BlockK: 32, NumStages: 2, NumWarps: 4}
	for _, v := range All {
		rep, err := Check(cfg, v, Options{})
		if err != nil {
			t.Fatalf("Check(%s) with zero Options should remain accepted: %v", v, err)
		}
		if !rep.Launchable() {
			t.Errorf("%s should launch with default options, blockers: %v", v, rep.Blockers())
		}
		if _, err := Estimate(cfg, v, Options{}); err != nil {
			t.Errorf("Estimate(%s) with zero Options should remain accepted: %v", v, err)
		}
	}
}

func TestLargePositiveRegsPerThreadStillExceedsLimit(t *testing.T) {
	cfg := KernelConfig{BlockM: 32, BlockN: 32, BlockK: 32, NumStages: 2, NumWarps: 4}
	for _, v := range All {
		rep, err := Check(cfg, v, Options{RegsPerThread: 300})
		if err != nil {
			t.Fatalf("Check(%s): %v", v, err)
		}
		if rep.Launchable() {
			t.Errorf("%s should reject RegsPerThread=300 as over the hardware limit", v)
		}
		found := false
		for _, b := range rep.Blockers() {
			if b.Resource == "registers" && b.Required == 300 {
				found = true
			}
		}
		if !found {
			t.Errorf("%s blockers should include registers required=300, got %v", v, rep.Blockers())
		}
	}
}

func TestNegativeOptionsPropagateThroughCrossVendorEntries(t *testing.T) {
	cfg := KernelConfig{BlockM: 32, BlockN: 32, BlockK: 32, NumStages: 2, NumWarps: 4}
	opts := Options{RegsPerThread: -1}
	if _, err := CrossVendorFeasibility(cfg, opts); err == nil {
		t.Error("CrossVendorFeasibility should propagate invalid Options")
	}
	if _, err := CrossVendorOccupancy(cfg, opts); err == nil {
		t.Error("CrossVendorOccupancy should propagate invalid Options")
	}
	if _, err := FirstVendorOnly(cfg, NVIDIA, AMDCDNA, opts); err == nil {
		t.Error("FirstVendorOnly should propagate invalid Options")
	}
	if _, err := OccupancyGap(cfg, NVIDIA, AMDCDNA, opts); err == nil {
		t.Error("OccupancyGap should propagate invalid Options")
	}
}

func TestMatrixCoreFacts(t *testing.T) {
	for _, v := range All {
		ok, err := SupportsMMA(v, 16, 16, 16)
		if err != nil {
			t.Fatal(err)
		}
		if !ok {
			t.Errorf("%s should directly support MMA 16x16x16", v)
		}
	}
	// 32x32x8 MFMA is CDNA-only in the table.
	ok, err := SupportsMMA(AMDCDNA, 32, 32, 8)
	if err != nil || !ok {
		t.Errorf("amd_cdna should support MMA 32x32x8 (ok=%v err=%v)", ok, err)
	}
	ok, err = SupportsMMA(NVIDIA, 32, 32, 8)
	if err != nil || ok {
		t.Errorf("nvidia should not list MMA 32x32x8 (ok=%v err=%v)", ok, err)
	}
	// RDNA3 WMMA has no bf16 matrix path; the other two do.
	rdna, err := Lookup(AMDRDNA)
	if err != nil {
		t.Fatal(err)
	}
	if rdna.BF16Matrix {
		t.Error("amd_rdna BF16Matrix should be false")
	}
	for _, v := range []ID{NVIDIA, AMDCDNA} {
		p, err := Lookup(v)
		if err != nil {
			t.Fatal(err)
		}
		if !p.BF16Matrix {
			t.Errorf("%s BF16Matrix should be true", v)
		}
	}
}
