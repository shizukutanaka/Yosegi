package cost

import (
	"math"
	"strings"
	"testing"

	"github.com/shizukutanaka/Yosegi/device"
	"github.com/shizukutanaka/Yosegi/workload"
)

func twoGPU() *device.Machine {
	return &device.Machine{
		Name: "t",
		Memories: []device.Memory{
			{ID: "va", CapacityBytes: 16 << 30, BandwidthBytesSec: 400e9},
			{ID: "vb", CapacityBytes: 16 << 30, BandwidthBytesSec: 100e9},
		},
		Units: []device.Unit{
			{ID: "fast", Kind: device.KindGPU, ComputeRate: 40e12, MemoryID: "va"},
			{ID: "slow", Kind: device.KindGPU, ComputeRate: 10e12, MemoryID: "vb"},
		},
	}
}

func oneStage(st workload.Stage) workload.Task {
	st.Name = "s"
	return workload.Task{Name: "t", Stages: []workload.Stage{st}, Repeats: 1}
}

func whole(unit string) Plan {
	return Plan{Placements: []Placement{{Units: []string{unit}, Shares: []float64{1}}}}
}

func TestPlanValidate(t *testing.T) {
	valid := Plan{Placements: []Placement{{Units: []string{"a", "b"}, Shares: []float64{0.25, 0.75}}}}
	if problems := valid.Validate(); len(problems) != 0 {
		t.Fatalf("valid split plan rejected: %v", problems)
	}
	missingShare := Plan{Placements: []Placement{{Units: []string{"a"}}}}
	if problems := missingShare.Validate(); len(problems) != 0 {
		t.Fatalf("single-unit plan may omit its implicit share: %v", problems)
	}

	cases := []struct {
		name string
		plan Plan
		want string
	}{
		{name: "no placements", plan: Plan{}, want: "no placements"},
		{name: "no units", plan: Plan{Placements: []Placement{{}}}, want: "no units"},
		{name: "empty unit ID", plan: Plan{Placements: []Placement{{Units: []string{""}, Shares: []float64{1}}}}, want: "empty unit ID"},
		{name: "duplicate unit ID", plan: Plan{Placements: []Placement{{Units: []string{"a", "a"}, Shares: []float64{0.5, 0.5}}}}, want: "duplicate unit ID"},
		{name: "share length mismatch", plan: Plan{Placements: []Placement{{Units: []string{"a", "b"}, Shares: []float64{1}}}}, want: "shares length"},
		{name: "negative share", plan: Plan{Placements: []Placement{{Units: []string{"a", "b"}, Shares: []float64{-0.5, 1.5}}}}, want: "must be >= 0"},
		{name: "NaN share", plan: Plan{Placements: []Placement{{Units: []string{"a"}, Shares: []float64{math.NaN()}}}}, want: "must be finite"},
		{name: "infinite share", plan: Plan{Placements: []Placement{{Units: []string{"a"}, Shares: []float64{math.Inf(1)}}}}, want: "must be finite"},
		{name: "shares do not sum to one", plan: Plan{Placements: []Placement{{Units: []string{"a", "b"}, Shares: []float64{0.5, 0.4}}}}, want: "sum to 1"},
		{name: "empty draft unit", plan: Plan{Placements: valid.Placements, Spec: &SpecChoice{Depth: 2}}, want: "empty draft unit ID"},
		{name: "zero spec depth", plan: Plan{Placements: valid.Placements, Spec: &SpecChoice{Depth: 0, DraftUnit: "a"}}, want: "depth"},
		{name: "negative spec depth", plan: Plan{Placements: valid.Placements, Spec: &SpecChoice{Depth: -1, DraftUnit: "a"}}, want: "depth"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			problems := tc.plan.Validate()
			found := false
			for _, problem := range problems {
				if strings.Contains(problem, tc.want) {
					found = true
				}
			}
			if !found {
				t.Fatalf("missing %q problem in %v", tc.want, problems)
			}
		})
	}
}

func TestMonotonicityFasterUnitWins(t *testing.T) {
	m := twoGPU()
	computeBound := oneStage(workload.Stage{Compute: 4e13, MemBytes: 1e8, Footprint: 1 << 30})
	memBound := oneStage(workload.Stage{Compute: 1e9, MemBytes: 4e10, Footprint: 1 << 30})
	for name, task := range map[string]workload.Task{"compute": computeBound, "memory": memBound} {
		f := Evaluate(m, task, whole("fast"))
		s := Evaluate(m, task, whole("slow"))
		if !f.Feasible || !s.Feasible {
			t.Fatalf("%s: both placements must be feasible", name)
		}
		if !(f.TotalTime < s.TotalTime) {
			t.Fatalf("%s: fast unit must be faster (%v vs %v)", name, f.TotalTime, s.TotalTime)
		}
	}
}

func TestSplitShareMonotonicity(t *testing.T) {
	m := twoGPU()
	task := oneStage(workload.Stage{Compute: 4e13, MemBytes: 1e8, Footprint: 1 << 30, Splittable: true})
	split := func(fastShare float64) Plan {
		return Plan{Placements: []Placement{{
			Units:  []string{"fast", "slow"},
			Shares: []float64{fastShare, 1 - fastShare},
		}}}
	}
	balanced := Evaluate(m, task, split(0.5))
	skewed := Evaluate(m, task, split(0.8)) // proportional-ish: fast is 4x
	if !(skewed.TotalTime < balanced.TotalTime) {
		t.Fatalf("giving the faster unit more share must help: %v vs %v", skewed.TotalTime, balanced.TotalTime)
	}
	// And the proportional split must beat the worst single placement.
	worst := Evaluate(m, task, whole("slow"))
	if !(skewed.TotalTime < worst.TotalTime) {
		t.Fatalf("split must beat the slow unit alone: %v vs %v", skewed.TotalTime, worst.TotalTime)
	}
}

func TestFeasibilityBoundary(t *testing.T) {
	m := twoGPU()
	fits := oneStage(workload.Stage{Compute: 1e9, Footprint: 16 << 30})
	if r := Evaluate(m, fits, whole("fast")); !r.Feasible {
		t.Fatalf("footprint == capacity must fit: %v", r.Reasons)
	}
	over := oneStage(workload.Stage{Compute: 1e9, Footprint: (16 << 30) + 1})
	r := Evaluate(m, over, whole("fast"))
	if r.Feasible {
		t.Fatal("footprint == capacity+1 must not fit")
	}
	joined := strings.Join(r.Reasons, " ")
	if !strings.Contains(joined, "over capacity") {
		t.Fatalf("reason must name the overflow, got: %s", joined)
	}
}

func TestSpecBreakEvenInCostModel(t *testing.T) {
	m := twoGPU()
	base := workload.Task{Name: "spec", Repeats: 40, Stages: []workload.Stage{
		{Name: "s", Compute: 4e13, MemBytes: 1e8, Footprint: 1 << 30},
	}}
	plain := Evaluate(m, base, whole("fast"))
	if !plain.Feasible {
		t.Fatal("plain plan must be feasible")
	}
	withSpec := func(alpha float64) Result {
		tk := base
		tk.Spec = &workload.SpecCapability{DraftWorkRatio: 0.1, Acceptance: alpha}
		p := whole("fast")
		p.Spec = &SpecChoice{Depth: 3, DraftUnit: "fast"}
		return Evaluate(m, tk, p)
	}
	if r := withSpec(0.85); !(r.TotalTime < plain.TotalTime*0.7) {
		t.Fatalf("high acceptance must clearly win: spec %v vs plain %v", r.TotalTime, plain.TotalTime)
	}
	if r := withSpec(0.10); !(r.TotalTime > plain.TotalTime) {
		t.Fatalf("low acceptance must lose: spec %v vs plain %v", r.TotalTime, plain.TotalTime)
	}
}

func TestPrefixCacheEffect(t *testing.T) {
	m := twoGPU()
	mk := func(hit float64) workload.Task {
		return workload.Task{Name: "c", Repeats: 10, CacheHitRate: hit, Stages: []workload.Stage{
			{Name: "s", Compute: 4e13, MemBytes: 1e8, Footprint: 1 << 30, Cacheable: 1},
		}}
	}
	cold := Evaluate(m, mk(0), whole("fast"))
	warm := Evaluate(m, mk(0.9), whole("fast"))
	if !(warm.TotalTime < cold.TotalTime*0.5) {
		t.Fatalf("90%% cache hits on fully cacheable work must roughly halve+ time: %v vs %v", warm.TotalTime, cold.TotalTime)
	}
}

func TestThermalDerating(t *testing.T) {
	mk := func(sustained float64) *device.Machine {
		return &device.Machine{
			Name:     "th",
			Memories: []device.Memory{{ID: "v", CapacityBytes: 16 << 30, BandwidthBytesSec: 400e9}},
			Units:    []device.Unit{{ID: "g", Kind: device.KindGPU, ComputeRate: 40e12, SustainedRate: sustained, ThermalTauSec: 1, MemoryID: "v"}},
		}
	}
	task := workload.Task{Name: "long", Repeats: 100, Stages: []workload.Stage{
		{Name: "s", Compute: 4e13, MemBytes: 1e8, Footprint: 1 << 30},
	}}
	peak := Evaluate(mk(0), task, whole("g"))
	derated := Evaluate(mk(20e12), task, whole("g"))
	if !(derated.TotalTime > peak.TotalTime*1.2) {
		t.Fatalf("a long job on a throttling unit must be predicted slower: %v vs %v", derated.TotalTime, peak.TotalTime)
	}
}

func TestInterferenceSharedBandwidth(t *testing.T) {
	m := twoGPU()
	mkTask := func() workload.Task {
		return workload.Task{Name: "stream", Repeats: 10, Stages: []workload.Stage{
			{Name: "s", Compute: 1e9, MemBytes: 1e10, Footprint: 1 << 30},
		}}
	}
	same := EvaluateConcurrent(m, []Instance{
		{Task: mkTask(), Plan: whole("fast")},
		{Task: mkTask(), Plan: whole("fast")},
	})
	diff := EvaluateConcurrent(m, []Instance{
		{Task: mkTask(), Plan: whole("fast")},
		{Task: mkTask(), Plan: whole("slow")},
	})
	// Two bandwidth hogs on one domain must finish later than when
	// spread — even though "slow" alone is 4x slower, sharing 400GB/s
	// hurts less than... (assert direction only via the fast task's
	// own adjusted time).
	if !(same.Adjusted[0].TotalTime > diff.Adjusted[0].TotalTime) {
		t.Fatalf("sharing a domain must slow the fast task: same %v vs diff %v",
			same.Adjusted[0].TotalTime, diff.Adjusted[0].TotalTime)
	}
}

func TestResidentAccountingOverflowAndRounding(t *testing.T) {
	t.Run("footprint sum overflow", func(t *testing.T) {
		m := &device.Machine{
			Name:     "t",
			Memories: []device.Memory{{ID: "v", CapacityBytes: 1 << 30, BandwidthBytesSec: 100e9}},
			Units:    []device.Unit{{ID: "u", Kind: device.KindGPU, ComputeRate: 1e12, MemoryID: "v"}},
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
		plan := Plan{Placements: []Placement{
			{Units: []string{"u"}, Shares: []float64{1}},
			{Units: []string{"u"}, Shares: []float64{1}},
		}}
		r := Evaluate(m, task, plan)
		if r.Feasible {
			t.Fatal("resident footprint sum beyond int64 must not wrap and become feasible")
		}
		if !strings.Contains(strings.Join(r.Reasons, " "), "over capacity") {
			t.Fatalf("overflowing footprint must be reported as over capacity, got %v", r.Reasons)
		}
	})

	t.Run("single maximum footprint", func(t *testing.T) {
		m := &device.Machine{
			Name:     "t",
			Memories: []device.Memory{{ID: "v", CapacityBytes: 1 << 30, BandwidthBytesSec: 100e9}},
			Units:    []device.Unit{{ID: "u", Kind: device.KindGPU, ComputeRate: 1e12, MemoryID: "v"}},
		}
		task := oneStage(workload.Stage{Compute: 1, Footprint: math.MaxInt64})
		r := Evaluate(m, task, whole("u"))
		if r.Feasible {
			t.Fatal("MaxInt64 footprint must not convert negative and become feasible")
		}
	})

	t.Run("fractional split shares do not round away", func(t *testing.T) {
		m := &device.Machine{
			Name:     "t",
			Memories: []device.Memory{{ID: "v", CapacityBytes: 1, BandwidthBytesSec: 100e9}},
			Units: []device.Unit{
				{ID: "u1", Kind: device.KindCPU, ComputeRate: 1e12, MemoryID: "v"},
				{ID: "u2", Kind: device.KindCPU, ComputeRate: 1e12, MemoryID: "v"},
			},
		}
		task := workload.Task{Name: "tiny", Repeats: 1, Stages: []workload.Stage{
			{Name: "s1", Compute: 1, Footprint: 1, Splittable: true},
			{Name: "s2", Compute: 1, Footprint: 1, Splittable: true},
		}}
		plan := Plan{Placements: []Placement{
			{Units: []string{"u1", "u2"}, Shares: []float64{0.5, 0.5}},
			{Units: []string{"u1", "u2"}, Shares: []float64{0.5, 0.5}},
		}}
		if problems := task.Validate(); len(problems) != 0 {
			t.Fatalf("task must be valid: %v", problems)
		}
		r := Evaluate(m, task, plan)
		if r.Feasible {
			t.Fatal("two 1-byte stages must not round down to zero resident bytes")
		}
	})

	t.Run("zero capacity is not unlimited", func(t *testing.T) {
		m := &device.Machine{
			Name:     "t",
			Memories: []device.Memory{{ID: "v", CapacityBytes: 0, BandwidthBytesSec: 100e9}},
			Units:    []device.Unit{{ID: "u", Kind: device.KindGPU, ComputeRate: 1e12, MemoryID: "v"}},
		}
		task := oneStage(workload.Stage{Compute: 1, Footprint: 1})
		if problems := m.Validate(); len(problems) != 0 {
			t.Fatalf("machine must be valid: %v", problems)
		}
		if r := Evaluate(m, task, whole("u")); r.Feasible {
			t.Fatal("a zero-capacity memory domain must not accept resident bytes")
		}
	})
}
