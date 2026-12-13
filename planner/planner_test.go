package planner

import (
	"strings"
	"testing"

	"github.com/shizukutanaka/Yosegi/cost"
	"github.com/shizukutanaka/Yosegi/device"
	"github.com/shizukutanaka/Yosegi/profiles"
	"github.com/shizukutanaka/Yosegi/workload"
)

func unitsUsed(p cost.Plan) map[string]bool {
	used := map[string]bool{}
	for _, pl := range p.Placements {
		for _, u := range pl.Units {
			used[u] = true
		}
		if pl.Tier != "" {
			used["tier:"+pl.Tier] = true
		}
	}
	return used
}

// The Alloy investigation's central finding, pinned as a test: a
// model that fits on the fastest card must be planned onto that card
// alone — splitting is a capacity tool, not a speed tool.
func TestAlloyRig14BGoesToA2000Alone(t *testing.T) {
	m := profiles.AlloyRig()
	task := profiles.LLM14B().DecodeTask(128)
	out := Solve(&m, task, Options{TopK: 3})
	if out.NoFit != nil || len(out.Top) == 0 {
		t.Fatalf("14B must fit: %+v", out.NoFit)
	}
	top := out.Top[0]
	used := unitsUsed(top.Plan)
	if len(used) != 1 || !used["a2000"] {
		t.Fatalf("14B top plan must use a2000 alone, used %v", used)
	}
	for _, pl := range top.Plan.Placements {
		if len(pl.Units) != 1 || pl.Tier != "" {
			t.Fatalf("14B top plan must be plain single-unit placements: %+v", pl)
		}
	}
}

// A 32B model cannot fit the A2000's 12GB, so the planner must split
// it across cards (and still return a feasible plan).
func TestAlloyRig32BSplits(t *testing.T) {
	m := profiles.AlloyRig()
	task := profiles.LLM32B().DecodeTask(128)
	out := Solve(&m, task, Options{TopK: 3})
	if out.NoFit != nil || len(out.Top) == 0 {
		t.Fatalf("32B must fit split: %+v", out.NoFit)
	}
	top := out.Top[0]
	if !top.Result.Feasible {
		t.Fatalf("top plan must be feasible: %v", top.Result.Reasons)
	}
	used := unitsUsed(top.Plan)
	gpus := 0
	for _, id := range []string{"a2000", "rx6400", "a310"} {
		if used[id] {
			gpus++
		}
	}
	if gpus < 2 {
		t.Fatalf("32B must use at least 2 GPUs, used %v", used)
	}
}

// The MoE model's experts must make it fit the rig (offload or
// split), at a feasible top plan.
func TestAlloyRigMoEFits(t *testing.T) {
	m := profiles.AlloyRig()
	task := profiles.MoE35B().DecodeTask(128)
	out := Solve(&m, task, Options{TopK: 3})
	if out.NoFit != nil || len(out.Top) == 0 {
		t.Fatalf("MoE 35B must fit somehow: %+v", out.NoFit)
	}
	if !out.Top[0].Result.Feasible {
		t.Fatalf("top MoE plan infeasible: %v", out.Top[0].Result.Reasons)
	}
}

// No-fit honesty: a model far beyond total capacity returns reasons
// and — where a declared reduction would fit — a tested suggestion.
func TestNoFitHonesty(t *testing.T) {
	m := profiles.AlloyRig()
	huge := workload.ModelSpec{Name: "huge", Params: 400e9, Layers: 80, HiddenSize: 8192, KVHeads: 8, HeadDim: 128, Quant: "Q8_0", KVType: "q8_0", ContextLen: 4096}
	out := Solve(&m, huge.DecodeTask(16), Options{TopK: 3})
	if out.NoFit == nil {
		t.Fatal("400B Q8_0 cannot fit this rig; NoFit required")
	}
	if len(out.NoFit.Reasons) == 0 {
		t.Fatal("NoFit must carry reasons")
	}
	if len(out.NoFit.Suggestions) == 0 {
		t.Fatal("NoFit must carry suggestions")
	}
	// A 60B at Q8_0 does not fit, but its quant ladder reaches sizes
	// that do — the suggestion must name a reduction that was tested.
	mid := workload.ModelSpec{Name: "mid", Params: 60e9, Layers: 80, HiddenSize: 8192, KVHeads: 8, HeadDim: 128, Quant: "Q8_0", KVType: "q8_0", ContextLen: 4096}
	out2 := Solve(&m, mid.DecodeTask(16), Options{TopK: 3})
	if out2.NoFit == nil {
		t.Fatal("60B Q8_0 must not fit unreduced")
	}
	found := false
	for _, s := range out2.NoFit.Suggestions {
		if strings.Contains(s, "quant:") && strings.Contains(s, "fits") {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected a tested quant suggestion, got %v", out2.NoFit.Suggestions)
	}
}

// Split shares follow measured throughput, not VRAM size: on the
// Alloy rig the A2000 (288GB/s) must receive the largest share of a
// bandwidth-bound stage, more than the 4GB cards despite the split
// being over the same stage.
func TestSplitSharesFollowThroughput(t *testing.T) {
	m := profiles.AlloyRig()
	st := workload.Stage{Name: "s", Compute: 1e9, MemBytes: 8 << 30, Footprint: 8 << 30, Splittable: true}
	pl, ok := SplitPlacement(&m, st, 8<<30, m.Units)
	if !ok || len(pl.Units) < 2 {
		t.Fatalf("split must succeed across units: %+v ok=%v", pl, ok)
	}
	shares := map[string]float64{}
	sum := 0.0
	for i, id := range pl.Units {
		shares[id] = pl.Shares[i]
		sum += pl.Shares[i]
	}
	if sum < 0.999 || sum > 1.001 {
		t.Fatalf("shares must sum to 1, got %v", sum)
	}
	if !(shares["a2000"] > shares["rx6400"] && shares["a2000"] > shares["a310"]) {
		t.Fatalf("fastest unit must get the largest share: %v", shares)
	}
}

// Whole-PC profiles: a build's CPU-only stages must stay on CPU
// units (kind affinity), and the I/O-bound scan must report the I/O
// bottleneck.
func TestWholePCAffinityAndBottleneck(t *testing.T) {
	m := profiles.WholePC()
	out := Solve(&m, profiles.CompileTask(), Options{TopK: 3})
	if len(out.Top) == 0 {
		t.Fatalf("compile task must fit: %+v", out.NoFit)
	}
	for _, pl := range out.Top[0].Plan.Placements {
		for _, uid := range pl.Units {
			u, _ := m.Unit(uid)
			if u.Kind == device.KindGPU {
				t.Fatalf("compile stage placed on GPU %s", uid)
			}
		}
	}
	scan := Solve(&m, profiles.ScanTask(), Options{TopK: 1})
	if len(scan.Top) == 0 {
		t.Fatalf("scan must fit: %+v", scan.NoFit)
	}
	if scan.Top[0].Result.Bottleneck != "io" {
		t.Fatalf("scan bottleneck must be io, got %q", scan.Top[0].Result.Bottleneck)
	}
}

func TestHugeFootprintNoFitDoesNotWrap(t *testing.T) {
	m := &device.Machine{
		Name:     "tiny-pc",
		Memories: []device.Memory{{ID: "ram", CapacityBytes: 1 << 30, BandwidthBytesSec: 100e9}},
		Units:    []device.Unit{{ID: "cpu", Kind: device.KindCPU, ComputeRate: 1e12, MemoryID: "ram"}},
	}
	task := workload.Task{Name: "huge", Repeats: 1, Stages: []workload.Stage{
		{Name: "s1", Compute: 1, Footprint: 5e18},
		{Name: "s2", Compute: 1, Footprint: 5e18},
	}}
	if problems := m.Validate(); len(problems) != 0 {
		t.Fatalf("machine must be valid: %v", problems)
	}
	if problems := task.Validate(); len(problems) != 0 {
		t.Fatalf("task must be valid: %v", problems)
	}
	out := Solve(m, task, Options{TopK: 1})
	if len(out.Top) != 0 {
		t.Fatalf("wrapped residency accounting produced a feasible top plan: %+v", out.Top[0])
	}
	if out.NoFit == nil || len(out.NoFit.Reasons) == 0 {
		t.Fatalf("huge valid task must produce an honest no-fit report: %+v", out.NoFit)
	}
}

// Regression for brute-only (sim seed 42 case 5): tight capacity
// across two domains where no whole-stage assignment fits, only a
// mixed whole+split plan fits, and repairing an overflowing split
// candidate requires accurate residency deltas rather than charging
// the full stage footprint to the target domain.
func TestTightMixedWholeAndSplitFits(t *testing.T) {
	m := device.Machine{
		Name: "tight-2dom",
		Memories: []device.Memory{
			{ID: "mem-a", Name: "A", CapacityBytes: 9 << 30, BandwidthBytesSec: 230e9},
			{ID: "mem-b", Name: "B", CapacityBytes: 9 << 30, BandwidthBytesSec: 50e9},
		},
		Links: []device.Link{
			{FromMemory: "mem-a", ToMemory: "mem-b", BandwidthBytesSec: 21e9, LatencySec: 1e-6},
		},
		Units: []device.Unit{
			{ID: "u0", Name: "u0", Kind: device.KindGPU, ComputeRate: 2.040e12, MemoryID: "mem-a", PowerActiveW: 240.6},
			{ID: "u1", Name: "u1", Kind: device.KindGPU, ComputeRate: 1.434e12, MemoryID: "mem-a", PowerActiveW: 81.9},
			{ID: "u2", Name: "u2", Kind: device.KindGPU, ComputeRate: 2.990e12, MemoryID: "mem-b", PowerActiveW: 85.4},
		},
		Storages: []device.Storage{{ID: "ssd", Name: "SSD", ReadBytesSec: 1.72e9}},
	}
	task := workload.Task{
		Name:    "tight-mixed",
		Repeats: 5,
		Stages: []workload.Stage{
			{Name: "s0", Compute: 1.753e12, MemBytes: 3888000000, Footprint: 1794821803, Activation: 320000, Splittable: true, SplitSyncCost: 0.046},
			{Name: "s1", Compute: 0.465e12, MemBytes: 1612000000, Footprint: 5522988551, Activation: 838000, Splittable: true, SplitSyncCost: 0.029, IOBytes: 228000000},
			{Name: "s2", Compute: 1.136e12, MemBytes: 239000000, Footprint: 821803218, Activation: 513000, Splittable: false},
			{Name: "s3", Compute: 1.662e12, MemBytes: 3505000000, Footprint: 5701604183, Activation: 857000, Splittable: false},
			{Name: "s4", Compute: 1.945e12, MemBytes: 1943000000, Footprint: 3143060894, Activation: 976000, Splittable: true, SplitSyncCost: 0.103},
			{Name: "s5", Compute: 0.380e12, MemBytes: 2837000000, Footprint: 2168717954, Activation: 638000, Splittable: true, SplitSyncCost: 0.055},
		},
	}
	out := Solve(&m, task, Options{TopK: 1})
	if len(out.Top) == 0 || !out.Top[0].Result.Feasible {
		t.Fatalf("expected feasible mixed whole+split plan, got NoFit=%+v", out.NoFit)
	}

	// Second tight mixed case (sim seed 7 case 28): one splittable
	// stage must be split (or collapsed with accurate delta) to pack
	// 18.65 GiB into 5 GiB + 14 GiB.
	m2 := device.Machine{
		Name: "tight-asym",
		Memories: []device.Memory{
			{ID: "mem-a", Name: "A", CapacityBytes: 5 << 30, BandwidthBytesSec: 193e9},
			{ID: "mem-b", Name: "B", CapacityBytes: 14 << 30, BandwidthBytesSec: 36e9},
		},
		Links: []device.Link{
			{FromMemory: "mem-a", ToMemory: "mem-b", BandwidthBytesSec: 19e9, LatencySec: 1e-6},
		},
		Units: []device.Unit{
			{ID: "u0", Name: "u0", Kind: device.KindGPU, ComputeRate: 3.972e12, MemoryID: "mem-a", PowerActiveW: 142.4},
			{ID: "u1", Name: "u1", Kind: device.KindGPU, ComputeRate: 1.682e12, MemoryID: "mem-a", PowerActiveW: 151.2},
			{ID: "u2", Name: "u2", Kind: device.KindGPU, ComputeRate: 0.479e12, MemoryID: "mem-b", PowerActiveW: 217.8},
		},
		Storages: []device.Storage{{ID: "ssd", Name: "SSD", ReadBytesSec: 1.78e9}},
	}
	task2 := workload.Task{
		Name:    "tight-asym-task",
		Repeats: 15,
		Stages: []workload.Stage{
			{Name: "s0", Compute: 1.523e12, MemBytes: 291000000, Footprint: 4756945973, Activation: 714000, Splittable: false},
			{Name: "s1", Compute: 0.383e12, MemBytes: 1201000000, Footprint: 2498499646, Activation: 831000, Splittable: true, SplitSyncCost: 0.052},
			{Name: "s2", Compute: 1.129e12, MemBytes: 329000000, Footprint: 2914477016, Activation: 839000, Splittable: false},
			{Name: "s3", Compute: 1.870e12, MemBytes: 3297000000, Footprint: 5866706066, Activation: 463000, Splittable: true, SplitSyncCost: 0.094, IOBytes: 1017000000},
			{Name: "s4", Compute: 1.014e12, MemBytes: 2666000000, Footprint: 3992475108, Activation: 110000, Splittable: true, SplitSyncCost: 0.061},
		},
	}
	out2 := Solve(&m2, task2, Options{TopK: 1})
	if len(out2.Top) == 0 || !out2.Top[0].Result.Feasible {
		t.Fatalf("expected feasible asymmetric mixed plan, got NoFit=%+v", out2.NoFit)
	}
}

// Regression for max-gap (sim seed 42 case 46, previously 69.4% gap):
// when a fast small-memory unit pairs with a slow large-memory unit
// under tight total capacity, high-compute-per-byte stages belong on
// the fast unit while large lower-density stages spill or split onto
// the slow unit.
func TestTightCapacityPrefersHighDensityStagesOnFastUnit(t *testing.T) {
	m := device.Machine{
		Name: "fast-small-vs-slow-large",
		Memories: []device.Memory{
			{ID: "mem-a", Name: "A", CapacityBytes: 9 << 30, BandwidthBytesSec: 168e9},
			{ID: "mem-b", Name: "B", CapacityBytes: 6 << 30, BandwidthBytesSec: 95e9},
		},
		Links: []device.Link{
			{FromMemory: "mem-a", ToMemory: "mem-b", BandwidthBytesSec: 10e9, LatencySec: 1e-6},
		},
		Units: []device.Unit{
			{ID: "u0", Name: "slow", Kind: device.KindGPU, ComputeRate: 0.428e12, MemoryID: "mem-a", PowerActiveW: 132.3},
			{ID: "u1", Name: "fast", Kind: device.KindGPU, ComputeRate: 2.490e12, MemoryID: "mem-b", PowerActiveW: 84.8},
		},
		Storages: []device.Storage{{ID: "ssd", Name: "SSD", ReadBytesSec: 4.49e9}},
	}
	task := workload.Task{
		Name:    "dense-vs-bulky",
		Repeats: 19,
		Stages: []workload.Stage{
			{Name: "s0", Compute: 1.095e12, MemBytes: 1800000000, Footprint: 4964844730, Activation: 478000, Splittable: true, SplitSyncCost: 0.047},
			{Name: "s1", Compute: 1.254e12, MemBytes: 486000000, Footprint: 5785518477, Activation: 573000, Splittable: true, SplitSyncCost: 0.113},
			{Name: "s2", Compute: 1.816e12, MemBytes: 1200000000, Footprint: 1858588406, Activation: 906000, Splittable: false, IOBytes: 1660000000},
			{Name: "s3", Compute: 1.903e12, MemBytes: 2187000000, Footprint: 2246457646, Activation: 604000, Splittable: true, SplitSyncCost: 0.073},
			{Name: "s4", Compute: 0.109e12, MemBytes: 2642000000, Footprint: 836987717, Activation: 618000, Splittable: false},
		},
	}
	out := Solve(&m, task, Options{TopK: 1})
	if len(out.Top) == 0 || !out.Top[0].Result.Feasible {
		t.Fatalf("expected feasible plan, got NoFit=%+v", out.NoFit)
	}
	// Reference optimal plan [split, u0, u1, u1, u0] runs in ~118.8s
	// (vs ~201.3s when s2/s3 are displaced from u1).
	split0, ok := SplitPlacement(&m, task.Stages[0], task.TotalFootprint(), m.Units)
	if !ok {
		t.Fatal("expected s0 split placement")
	}
	ref := cost.Evaluate(&m, task, cost.Plan{Placements: []cost.Placement{
		split0,
		{Units: []string{"u0"}, Shares: []float64{1}},
		{Units: []string{"u1"}, Shares: []float64{1}},
		{Units: []string{"u1"}, Shares: []float64{1}},
		{Units: []string{"u0"}, Shares: []float64{1}},
	}})
	if !ref.Feasible {
		t.Fatalf("reference plan must be feasible: %v", ref.Reasons)
	}
	gap := (out.Top[0].Result.TotalTime - ref.TotalTime) / ref.TotalTime
	if gap > 0.05 {
		t.Fatalf("planner time %.3fs vs optimal %.3fs (gap %.1f%% > 5%%), plan=%s",
			out.Top[0].Result.TotalTime, ref.TotalTime, gap*100, out.Top[0].Plan.ID())
	}
}

// Direct unit regression for repair: collapsing an already-split
// stage onto a target domain must charge only the incremental bytes,
// and splitting a whole stage out of an overflowing domain must be
// considered when no whole-stage move fits.
func TestRepairResidencyDeltaAndSplit(t *testing.T) {
	m := &device.Machine{
		Name: "2dom",
		Memories: []device.Memory{
			{ID: "mem-a", CapacityBytes: 6 << 30, BandwidthBytesSec: 200e9},
			{ID: "mem-b", CapacityBytes: 6 << 30, BandwidthBytesSec: 200e9},
		},
		Units: []device.Unit{
			{ID: "u0", Kind: device.KindGPU, ComputeRate: 1e12, MemoryID: "mem-a"},
			{ID: "u1", Kind: device.KindGPU, ComputeRate: 1e12, MemoryID: "mem-b"},
		},
	}
	// Case 1: s0 (4 GiB) is split 50/50 (2 GiB in each domain); s1 (5 GiB)
	// is on mem-a -> mem-a has 7/6 GiB (overflow 1 GiB), mem-b has 2/6 GiB
	// (4 GiB free) — add s2 (1 GiB) on mem-b so mem-b has only 3 GiB free.
	// Collapsing s0 (4 GiB > 3 GiB free) onto mem-b only adds 2 GiB (<= 3 GiB).
	task1 := workload.Task{
		Name:    "collapse-delta",
		Repeats: 1,
		Stages: []workload.Stage{
			{Name: "s0", Compute: 1e12, MemBytes: 1e9, Footprint: 4 << 30, Splittable: true},
			{Name: "s1", Compute: 1e12, MemBytes: 1e9, Footprint: 5 << 30, Splittable: false},
			{Name: "s2", Compute: 1e12, MemBytes: 1e9, Footprint: 1 << 30, Splittable: false},
		},
	}
	infeasible1 := cost.Plan{Placements: []cost.Placement{
		{Units: []string{"u0", "u1"}, Shares: []float64{0.5, 0.5}},
		{Units: []string{"u0"}, Shares: []float64{1}},
		{Units: []string{"u1"}, Shares: []float64{1}},
	}}
	rp1, ok := repair(m, task1, infeasible1)
	if !ok || !cost.Evaluate(m, task1, rp1).Feasible {
		t.Fatalf("expected repair to collapse split stage using delta residency, got ok=%v plan=%s", ok, rp1.ID())
	}

	// Case 2: mem-a has s0 (4 GiB, splittable) + s1 (4 GiB, non-splittable) = 8/6 GiB;
	// mem-b has s2 (3.5 GiB, non-splittable) -> only 2.5 GiB free, so neither
	// 4 GiB stage fits whole in mem-b, but splitting s0 50/50 fits (6/6 and 5.5/6).
	task2 := workload.Task{
		Name:    "split-out",
		Repeats: 1,
		Stages: []workload.Stage{
			{Name: "s0", Compute: 1e12, MemBytes: 1e9, Footprint: 4 << 30, Splittable: true},
			{Name: "s1", Compute: 1e12, MemBytes: 1e9, Footprint: 4 << 30, Splittable: false},
			{Name: "s2", Compute: 1e12, MemBytes: 1e9, Footprint: 3500 << 20, Splittable: false},
		},
	}
	infeasible2 := cost.Plan{Placements: []cost.Placement{
		{Units: []string{"u0"}, Shares: []float64{1}},
		{Units: []string{"u0"}, Shares: []float64{1}},
		{Units: []string{"u1"}, Shares: []float64{1}},
	}}
	rp2, ok := repair(m, task2, infeasible2)
	if !ok || !cost.Evaluate(m, task2, rp2).Feasible {
		t.Fatalf("expected repair to split whole stage out of overflowing domain, got ok=%v plan=%s", ok, rp2.ID())
	}
}

func TestNoAllowedUnitReturnsNoFit(t *testing.T) {
	m := &device.Machine{
		Name:     "gpu-only",
		Memories: []device.Memory{{ID: "vram", CapacityBytes: 8 << 30, BandwidthBytesSec: 200e9}},
		Units:    []device.Unit{{ID: "gpu0", Kind: device.KindGPU, ComputeRate: 1e12, MemoryID: "vram"}},
	}
	task := workload.Task{
		Name:    "cpu-only-stage",
		Repeats: 1,
		Stages: []workload.Stage{
			{Name: "compile", Compute: 1e9, Footprint: 1 << 20, AllowedKinds: []device.UnitKind{device.KindCPU}},
		},
	}
	out := Solve(m, task, Options{TopK: 1})
	if len(out.Top) != 0 || out.NoFit == nil {
		t.Fatalf("expected NoFit when stage allows no machine unit, got Top=%+v NoFit=%+v", out.Top, out.NoFit)
	}
}
