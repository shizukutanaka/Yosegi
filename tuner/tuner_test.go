package tuner

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shizukutanaka/Yosegi/cost"
	"github.com/shizukutanaka/Yosegi/device"
	"github.com/shizukutanaka/Yosegi/workload"
)

func planFor(unit string, stages int) cost.Plan {
	p := cost.Plan{}
	for i := 0; i < stages; i++ {
		p.Placements = append(p.Placements, cost.Placement{Units: []string{unit}, Shares: []float64{1}})
	}
	return p
}

func measured(p cost.Plan, tps float64) Candidate {
	return Candidate{Plan: p, Measurement: &Measurement{PlanID: p.ID(), Throughput: tps, State: "done"}}
}

func TestPickWinner(t *testing.T) {
	a := measured(planFor("a", 1), 10)
	b := measured(planFor("b", 1), 12)
	if got := PickWinner([]Candidate{a, b}); got != 1 {
		t.Fatalf("highest measured throughput must win, got %d", got)
	}
	// Failed measurements never win.
	f := Candidate{Plan: planFor("c", 1), Measurement: &Measurement{PlanID: "x", State: "failed"}}
	if got := PickWinner([]Candidate{f, a}); got != 1 {
		t.Fatalf("failed candidate must be skipped, got %d", got)
	}
	// Nothing measured: no winner (caller falls back to estimates).
	if got := PickWinner([]Candidate{{Plan: planFor("a", 1)}}); got != -1 {
		t.Fatalf("unmeasured candidates must yield -1, got %d", got)
	}
	// Tie within 1%: the simpler plan wins.
	simple := measured(planFor("a", 1), 10)
	split := cost.Plan{Placements: []cost.Placement{{Units: []string{"a", "b"}, Shares: []float64{0.5, 0.5}}}}
	complex := measured(split, 10.05)
	if got := PickWinner([]Candidate{complex, simple}); got != 1 {
		t.Fatalf("near-tie must prefer the simpler plan, got %d", got)
	}
}

func machineAndTask() (*device.Machine, workload.Task) {
	m := &device.Machine{
		Name:     "t",
		Memories: []device.Memory{{ID: "v", CapacityBytes: 16 << 30, BandwidthBytesSec: 400e9}},
		Units: []device.Unit{
			{ID: "a", Kind: device.KindGPU, ComputeRate: 40e12, MemoryID: "v"},
			{ID: "b", Kind: device.KindGPU, ComputeRate: 10e12, MemoryID: "v"},
		},
	}
	task := workload.Task{Name: "job", Repeats: 1, Stages: []workload.Stage{
		{Name: "s", Compute: 1e12, Footprint: 1 << 30},
	}}
	return m, task
}

func TestLoadStoreRejectsTopLevelNull(t *testing.T) {
	for _, tc := range []struct {
		name    string
		content string
	}{
		{name: "bare null", content: "null"},
		{name: "null with whitespace", content: " \n\tnull\r\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "tuned.json")
			if err := os.WriteFile(path, []byte(tc.content), 0o644); err != nil {
				t.Fatal(err)
			}
			_, err := LoadStore(path)
			if err == nil {
				t.Fatal("top-level null must be rejected")
			}
			if !strings.Contains(err.Error(), "parse tuner store: top-level null is not valid input") {
				t.Fatalf("error must identify top-level null, got %v", err)
			}
		})
	}
}

func TestLoadStoreEmptyInputsRemainValid(t *testing.T) {
	dir := t.TempDir()
	for _, tc := range []struct {
		name    string
		path    string
		content string
	}{
		{name: "missing file", path: filepath.Join(dir, "missing.json")},
		{name: "empty file", path: filepath.Join(dir, "empty.json")},
		{name: "empty object", path: filepath.Join(dir, "object.json"), content: "{}"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.name != "missing file" {
				if err := os.WriteFile(tc.path, []byte(tc.content), 0o644); err != nil {
					t.Fatal(err)
				}
			}
			st, err := LoadStore(tc.path)
			if err != nil {
				t.Fatalf("empty store input must remain valid: %v", err)
			}
			if st == nil || len(st.Records) != 0 {
				t.Fatalf("empty store input must yield an empty store, got %#v", st)
			}
		})
	}
}

func TestStoreRoundTripAndSignatureFallback(t *testing.T) {
	m, task := machineAndTask()
	path := filepath.Join(t.TempDir(), "tuned.json")
	st, err := LoadStore(path)
	if err != nil {
		t.Fatal(err)
	}
	cands := []Candidate{measured(planFor("a", 1), 10), measured(planFor("b", 1), 25)}
	if w := st.Commit(m, task, cands); w != 1 {
		t.Fatalf("commit winner: got %d", w)
	}
	if err := st.Save(); err != nil {
		t.Fatal(err)
	}
	st2, err := LoadStore(path)
	if err != nil {
		t.Fatal(err)
	}
	rec, ok := st2.Lookup(m, task)
	if !ok {
		t.Fatal("lookup after reload must hit")
	}
	if rec.WinnerID != planFor("b", 1).ID() {
		t.Fatalf("winner must persist, got %s", rec.WinnerID)
	}
	// Machine changed (a unit added): the record must NOT apply —
	// the planner falls back to estimates and re-tunes.
	m2 := *m
	m2.Units = append(append([]device.Unit{}, m.Units...),
		device.Unit{ID: "c", Kind: device.KindGPU, ComputeRate: 1e12, MemoryID: "v"})
	if _, ok := st2.Lookup(&m2, task); ok {
		t.Fatal("signature mismatch must miss (fallback to estimates)")
	}
	// Task changed: also a miss.
	task2 := task
	task2.Repeats = 99
	if _, ok := st2.Lookup(m, task2); ok {
		t.Fatal("task signature mismatch must miss")
	}
}

func TestLookupMissesAfterMemoryBandwidthRemeasurement(t *testing.T) {
	m, task := machineAndTask()
	path := filepath.Join(t.TempDir(), "tuned.json")
	st, err := LoadStore(path)
	if err != nil {
		t.Fatal(err)
	}
	cands := []Candidate{measured(planFor("a", 1), 10)}
	if w := st.Commit(m, task, cands); w != 0 {
		t.Fatalf("commit winner: got %d", w)
	}
	if err := st.Save(); err != nil {
		t.Fatal(err)
	}
	st2, err := LoadStore(path)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := st2.Lookup(m, task); !ok {
		t.Fatal("baseline lookup must hit before re-measurement")
	}

	remeasured := m.ApplyMicrobench([]device.Microbench{{UnitID: "a", MemoryBandwidth: 300e9}})
	if _, ok := st2.Lookup(&remeasured, task); ok {
		t.Fatal("memory-bandwidth re-measurement must invalidate the persisted winner")
	}
}

func writeStoreFile(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "tuned.json")
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestLoadStoreRejectsUnknownTopLevelField(t *testing.T) {
	path := writeStoreFile(t, `{"records": {}, "bogus_field": 1}`)
	if _, err := LoadStore(path); err == nil {
		t.Fatal("unknown top-level field must be rejected")
	} else if !strings.Contains(err.Error(), "parse tuner store: ") {
		t.Fatalf("error must carry the parse tuner store prefix, got %v", err)
	}
}

func TestLoadStoreRejectsUnknownRecordField(t *testing.T) {
	path := writeStoreFile(t, `{"records": {"sig": {"machine_signature": "m", "task_signature": "sig", "task_name": "t", "winner_id": "w", "tuned_at": "2024-01-01T00:00:00Z", "winner": {}, "measurements": [], "winner_typo": 1}}}`)
	if _, err := LoadStore(path); err == nil {
		t.Fatal("unknown field inside a record must be rejected")
	} else if !strings.Contains(err.Error(), "parse tuner store: ") {
		t.Fatalf("error must carry the parse tuner store prefix, got %v", err)
	}
}

func TestLoadStoreRejectsTrailingData(t *testing.T) {
	path := writeStoreFile(t, `{"records": {}} {}`)
	if _, err := LoadStore(path); err == nil {
		t.Fatal("trailing data after the JSON value must be rejected")
	} else if !strings.Contains(err.Error(), "parse tuner store: ") {
		t.Fatalf("error must carry the parse tuner store prefix, got %v", err)
	}
}

func TestLoadStoreRejectsSemanticallyInvalidRecords(t *testing.T) {
	valid := `{"records":{"sig":{"machine_signature":"m","task_signature":"sig","task_name":"t","winner_id":"cpu:1.000","winner":{"placements":[{"units":["cpu"],"shares":[1]}]},"measurements":[{"plan_id":"cpu:1.000","seconds":1,"throughput":2,"state":"done","acceptance":0.7}],"tuned_at":"2026-01-01T00:00:00Z"}}}`
	if st, err := LoadStore(writeStoreFile(t, valid)); err != nil || len(st.Records) != 1 {
		t.Fatalf("valid record rejected: store=%v err=%v", st, err)
	}

	cases := []struct {
		name string
		old  string
		new  string
		want string
	}{
		{name: "unknown measurement state", old: `"state":"done"`, new: `"state":"bogus"`, want: "unknown state"},
		{name: "negative seconds", old: `"seconds":1`, new: `"seconds":-1`, want: "seconds"},
		{name: "negative throughput", old: `"throughput":2`, new: `"throughput":-2`, want: "throughput"},
		{name: "acceptance above one", old: `"acceptance":0.7`, new: `"acceptance":1.5`, want: "acceptance"},
		{name: "empty measurement plan ID", old: `"plan_id":"cpu:1.000"`, new: `"plan_id":""`, want: "empty plan ID"},
		{name: "empty winner ID", old: `"winner_id":"cpu:1.000"`, new: `"winner_id":""`, want: "empty winner ID"},
		{name: "empty machine signature", old: `"machine_signature":"m"`, new: `"machine_signature":""`, want: "empty machine signature"},
		{name: "empty task signature", old: `"task_signature":"sig"`, new: `"task_signature":""`, want: "empty task signature"},
		{name: "negative winner share", old: `"shares":[1]`, new: `"shares":[-1]`, want: "share 0"},
		{name: "winner shares do not sum", old: `"shares":[1]`, new: `"shares":[0.5]`, want: "sum to 1"},
		{name: "empty winner unit", old: `"units":["cpu"]`, new: `"units":[""]`, want: "empty unit ID"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			body := strings.Replace(valid, tc.old, tc.new, 1)
			if body == valid {
				t.Fatalf("replacement target %q missing", tc.old)
			}
			_, err := LoadStore(writeStoreFile(t, body))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want containing %q", err, tc.want)
			}
		})
	}
}

func TestLoadStoreRejectsInternallyInconsistentRecords(t *testing.T) {
	valid := `{"records":{"sig":{"machine_signature":"m","task_signature":"sig","task_name":"t","winner_id":"cpu:1.000","winner":{"placements":[{"units":["cpu"],"shares":[1]}]},"measurements":[{"plan_id":"cpu:1.000","seconds":1,"throughput":2,"state":"done","acceptance":0.7}],"tuned_at":"2026-01-01T00:00:00Z"}}}`
	cases := []struct {
		name string
		old  string
		new  string
		want string
	}{
		{name: "winner ID does not match winner plan", old: `"winner_id":"cpu:1.000"`, new: `"winner_id":"FORGED-ID"`, want: `winner ID "FORGED-ID" does not match winner plan ID "cpu:1.000"`},
		{name: "record key does not match task signature", old: `"records":{"sig"`, new: `"records":{"other-sig"`, want: `task signature "sig" does not match record key "other-sig"`},
		{name: "winner has no measurements", old: `"measurements":[{"plan_id":"cpu:1.000","seconds":1,"throughput":2,"state":"done","acceptance":0.7}]`, new: `"measurements":[]`, want: `winner ID "cpu:1.000" has no matching measurement`},
		{name: "winner measurement plan ID missing", old: `"plan_id":"cpu:1.000"`, new: `"plan_id":"cpu:2.000"`, want: `winner ID "cpu:1.000" has no matching measurement`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			body := strings.Replace(valid, tc.old, tc.new, 1)
			if body == valid {
				t.Fatalf("replacement target %q missing", tc.old)
			}
			_, err := LoadStore(writeStoreFile(t, body))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want containing %q", err, tc.want)
			}
		})
	}
}

func TestLoadStoreAcceptsNullRecords(t *testing.T) {
	path := writeStoreFile(t, `{"records": null}`)
	st, err := LoadStore(path)
	if err != nil {
		t.Fatalf("records:null must remain valid input: %v", err)
	}
	if st.Records == nil || len(st.Records) != 0 {
		t.Fatalf("records:null must yield an empty records map, got %#v", st.Records)
	}
}

func TestStoreSaveLoadRoundTripStrict(t *testing.T) {
	m, task := machineAndTask()
	path := filepath.Join(t.TempDir(), "tuned.json")
	st, err := LoadStore(path)
	if err != nil {
		t.Fatal(err)
	}
	cands := []Candidate{measured(planFor("a", 1), 10)}
	if w := st.Commit(m, task, cands); w != 0 {
		t.Fatalf("commit winner: got %d", w)
	}
	if err := st.Save(); err != nil {
		t.Fatal(err)
	}
	// Save's own output must survive the strict decoder, "Path" included.
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), `"Path"`) {
		t.Fatal("Save output must contain the Path field")
	}
	st2, err := LoadStore(path)
	if err != nil {
		t.Fatalf("Save output must round-trip through LoadStore: %v", err)
	}
	if st2.Path != path {
		t.Fatalf("Path must be restored, got %q", st2.Path)
	}
	if _, ok := st2.Lookup(m, task); !ok {
		t.Fatal("lookup after strict reload must hit")
	}
}

type runnerFunc func(m *device.Machine, task workload.Task, p cost.Plan) Measurement

func (f runnerFunc) Measure(m *device.Machine, task workload.Task, p cost.Plan) Measurement {
	return f(m, task, p)
}

func TestPickWinnerSkipsCorruptMeasurements(t *testing.T) {
	valid := measured(planFor("b", 1), 2)
	corrupt := []struct {
		name string
		ms   Measurement
	}{
		{name: "NaN throughput", ms: Measurement{State: "done", Throughput: math.NaN()}},
		{name: "infinite throughput", ms: Measurement{State: "done", Throughput: math.Inf(1)}},
		{name: "negative throughput", ms: Measurement{State: "done", Throughput: -1}},
		{name: "negative seconds", ms: Measurement{State: "done", Seconds: -1}},
		{name: "no usable time or rate", ms: Measurement{State: "done"}},
	}
	for _, tc := range corrupt {
		t.Run(tc.name, func(t *testing.T) {
			bad := Candidate{Plan: planFor("a", 1), Measurement: &tc.ms}
			if got := PickWinner([]Candidate{bad, valid}); got != 1 {
				t.Fatalf("corrupt measurement must not win, got %d", got)
			}
		})
	}

	secondsOnly := Candidate{Plan: planFor("a", 1), Measurement: &Measurement{State: "done", Seconds: 0.25}}
	if got := PickWinner([]Candidate{secondsOnly, valid}); got != 0 {
		t.Fatalf("seconds-only measurement must remain valid, got %d", got)
	}
}

func TestTuneRejectsCorruptMeasurementsAtEntry(t *testing.T) {
	badAcceptance := math.NaN()
	cases := []struct {
		name string
		ms   Measurement
		want string
	}{
		{name: "infinite throughput", ms: Measurement{State: "done", Throughput: math.Inf(1)}, want: "throughput must be finite"},
		{name: "NaN seconds", ms: Measurement{State: "done", Seconds: math.NaN(), Throughput: 10}, want: "seconds must be finite"},
		{name: "negative throughput", ms: Measurement{State: "done", Throughput: -1}, want: "throughput must be finite"},
		{name: "no usable time or rate", ms: Measurement{State: "done"}, want: "positive finite seconds or throughput"},
		{name: "unknown state", ms: Measurement{State: "bogus", Throughput: 10}, want: "unknown state"},
		{name: "invalid acceptance", ms: Measurement{State: "done", Throughput: 10, Acceptance: &badAcceptance}, want: "acceptance must be in [0,1]"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m, task := machineAndTask()
			plans := []cost.Plan{planFor("a", 1), planFor("b", 1)}
			path := filepath.Join(t.TempDir(), "tuned.json")
			st, err := LoadStore(path)
			if err != nil {
				t.Fatal(err)
			}
			runner := runnerFunc(func(_ *device.Machine, _ workload.Task, p cost.Plan) Measurement {
				if p.ID() == plans[0].ID() {
					return tc.ms
				}
				return Measurement{State: "done", Throughput: 2}
			})
			rec, wi := Tune(st, runner, m, task, plans)
			if wi != 1 {
				t.Fatalf("valid candidate must win after corrupt measurement is rejected, got %d", wi)
			}
			if rec.WinnerID != plans[1].ID() {
				t.Fatalf("winner ID = %q, want %q", rec.WinnerID, plans[1].ID())
			}
			if len(rec.Measurements) != 2 {
				t.Fatalf("measurement count = %d, want 2", len(rec.Measurements))
			}
			bad := rec.Measurements[0]
			if bad.State != "failed" {
				t.Fatalf("corrupt measurement state = %q, want failed", bad.State)
			}
			if !strings.Contains(bad.Note, "invalid measurement rejected") || !strings.Contains(bad.Note, tc.want) {
				t.Fatalf("rejection note %q must contain the reason %q", bad.Note, tc.want)
			}
			if bad.Seconds != 0 || bad.Throughput != 0 || bad.Acceptance != nil {
				t.Fatalf("corrupt numeric fields must be cleared before persistence, got %#v", bad)
			}
			if err := st.Save(); err != nil {
				t.Fatalf("rejected measurement must remain persistable: %v", err)
			}
			if _, err := LoadStore(path); err != nil {
				t.Fatalf("saved record must pass strict reload: %v", err)
			}
		})
	}
}

func TestTuneStoreRoundTripPreservesWinnerMeasurement(t *testing.T) {
	m, task := machineAndTask()
	plans := []cost.Plan{planFor("a", 1), planFor("b", 1)}
	path := filepath.Join(t.TempDir(), "tuned.json")
	st, err := LoadStore(path)
	if err != nil {
		t.Fatal(err)
	}
	runner := runnerFunc(func(_ *device.Machine, _ workload.Task, p cost.Plan) Measurement {
		if p.ID() == plans[1].ID() {
			return Measurement{State: "done", Throughput: 3}
		}
		return Measurement{State: "done", Throughput: 1}
	})
	rec, wi := Tune(st, runner, m, task, plans)
	if wi != 1 {
		t.Fatalf("faster measured candidate must win, got %d", wi)
	}
	if rec.WinnerID != plans[1].ID() {
		t.Fatalf("winner ID = %q, want %q", rec.WinnerID, plans[1].ID())
	}
	hasWinnerMeasurement := false
	for _, ms := range rec.Measurements {
		if ms.PlanID == rec.WinnerID && ms.State == "done" {
			hasWinnerMeasurement = true
		}
	}
	if !hasWinnerMeasurement {
		t.Fatalf("official writer omitted the winning measurement: %#v", rec.Measurements)
	}
	if err := st.Save(); err != nil {
		t.Fatal(err)
	}
	st2, err := LoadStore(path)
	if err != nil {
		t.Fatalf("official writer output must remain loadable: %v", err)
	}
	reloaded, ok := st2.Lookup(m, task)
	if !ok {
		t.Fatal("official writer output must remain lookup-able after reload")
	}
	if reloaded.WinnerID != rec.WinnerID {
		t.Fatalf("reloaded winner ID = %q, want %q", reloaded.WinnerID, rec.WinnerID)
	}
}

func TestCommitNormalizesMeasurementPlanIDs(t *testing.T) {
	for _, tc := range []struct {
		name   string
		planID string
	}{
		{name: "mismatched plan ID", planID: "bogus-id"},
		{name: "empty plan ID", planID: ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, task := machineAndTask()
			path := filepath.Join(t.TempDir(), "tuned.json")
			st, err := LoadStore(path)
			if err != nil {
				t.Fatal(err)
			}

			loserPlan := planFor("a", 1)
			winnerPlan := planFor("b", 1)
			cands := []Candidate{
				{Plan: loserPlan, Measurement: &Measurement{PlanID: tc.planID, Throughput: 1, State: "done"}},
				{Plan: winnerPlan, Measurement: &Measurement{PlanID: tc.planID, Throughput: 3, State: "done"}},
			}
			if w := st.Commit(m, task, cands); w != 1 {
				t.Fatalf("commit winner: got %d", w)
			}
			if err := st.Save(); err != nil {
				t.Fatal(err)
			}
			st2, err := LoadStore(path)
			if err != nil {
				t.Fatalf("committed record must survive Save and LoadStore: %v", err)
			}
			rec, ok := st2.Lookup(m, task)
			if !ok {
				t.Fatal("lookup after reload must hit")
			}
			if len(rec.Measurements) != len(cands) {
				t.Fatalf("measurement count = %d, want %d", len(rec.Measurements), len(cands))
			}
			for i, c := range cands {
				if rec.Measurements[i].PlanID != c.Plan.ID() {
					t.Fatalf("measurement %d plan ID = %q, want candidate plan ID %q", i, rec.Measurements[i].PlanID, c.Plan.ID())
				}
			}
			if rec.Measurements[1].PlanID != rec.WinnerID || rec.WinnerID != winnerPlan.ID() {
				t.Fatalf("winner measurement plan ID = %q, winner ID = %q, want %q", rec.Measurements[1].PlanID, rec.WinnerID, winnerPlan.ID())
			}
		})
	}
}
