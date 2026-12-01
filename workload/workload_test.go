package workload

import (
	"strings"
	"testing"
)

func hasProblem(problems []string, want string) bool {
	for _, p := range problems {
		if strings.Contains(p, want) {
			return true
		}
	}
	return false
}

func TestValidateAcceptsSoundTask(t *testing.T) {
	task := Task{
		Name:    "ok",
		Repeats: 10,
		Stages: []Stage{
			{Name: "a", Compute: 1e9, MemBytes: 1024, Footprint: 2048, Activation: 16, Cacheable: 0.5},
			{Compute: 2e9, MemBytes: 2048, Footprint: 4096, ExpertBytes: 1024, ActiveExpertRatio: 0.25, Splittable: true, SplitSyncCost: 0.1},
		},
		CacheHitRate: 0.3,
		Spec:         &SpecCapability{DraftWorkRatio: 0.1, DraftFootprint: 512, Acceptance: 0.7, MaxDepth: 4},
		Reductions:   []Reduction{{Name: "q4", FootprintScale: 0.5, ComputeScale: 1.0}},
	}
	if problems := task.Validate(); len(problems) != 0 {
		t.Fatalf("sound task rejected: %v", problems)
	}
}

func TestValidateNegativeCompute(t *testing.T) {
	task := Task{Repeats: 1, Stages: []Stage{{Name: "layer0", Compute: -1, MemBytes: 1, Footprint: 1}}}
	problems := task.Validate()
	if !hasProblem(problems, `stage "layer0"`) || !hasProblem(problems, "compute") {
		t.Fatalf("missing stage-labelled compute problem: %v", problems)
	}
}

func TestValidateNegativeFootprint(t *testing.T) {
	task := Task{Repeats: 1, Stages: []Stage{{Compute: 1, MemBytes: 1, Footprint: -5}}}
	problems := task.Validate()
	if !hasProblem(problems, "negative footprint") || !hasProblem(problems, "stage 0") {
		t.Fatalf("missing index-labelled footprint problem: %v", problems)
	}
}

func TestValidateOutOfRangeRatios(t *testing.T) {
	task := Task{
		Repeats:      1,
		Stages:       []Stage{{Name: "s", Compute: 1, MemBytes: 1, Footprint: 1, ActiveExpertRatio: 1.5, Cacheable: -0.1}},
		CacheHitRate: 2.0,
	}
	problems := task.Validate()
	for _, want := range []string{"active_expert_ratio", "cacheable", "cache_hit_rate"} {
		if !hasProblem(problems, want) {
			t.Errorf("missing %q problem in %v", want, problems)
		}
	}
}

func TestValidateSpecAcceptance(t *testing.T) {
	task := Task{
		Repeats: 1,
		Stages:  []Stage{{Compute: 1, MemBytes: 1, Footprint: 1}},
		Spec:    &SpecCapability{DraftWorkRatio: 0.1, Acceptance: 1.2, MaxDepth: 2},
	}
	problems := task.Validate()
	if !hasProblem(problems, "acceptance") {
		t.Fatalf("missing acceptance problem: %v", problems)
	}
}
