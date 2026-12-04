package tuner

import (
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
