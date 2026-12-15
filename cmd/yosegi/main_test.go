package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shizukutanaka/Yosegi/device"
	"github.com/shizukutanaka/Yosegi/planner"
	"github.com/shizukutanaka/Yosegi/profiles"
)

func writeFile(t *testing.T, dir, name, body string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

func templateFiles(t *testing.T) (dir, machine, task string) {
	t.Helper()
	dir = t.TempDir()
	var mb, tb bytes.Buffer
	if err := writeTemplate(&mb, "machine"); err != nil {
		t.Fatal(err)
	}
	if err := writeTemplate(&tb, "task"); err != nil {
		t.Fatal(err)
	}
	return dir, writeFile(t, dir, "m.json", mb.String()), writeFile(t, dir, "t.json", tb.String())
}

func TestPlanFromTemplateFilesMatchesInMemoryProfile(t *testing.T) {
	_, mp, tp := templateFiles(t)
	var got bytes.Buffer
	if err := runPlanCmd(&got, []string{"-machine", mp, "-task", tp}); err != nil {
		t.Fatal(err)
	}
	m := profiles.WholePC()
	var want bytes.Buffer
	showTo(&want, &m, "whole-pc", profiles.TranscodeTask(), planner.Options{TopK: 3})
	if got.String() != want.String() {
		t.Fatalf("file round-trip changed the plan:\n got: %s\nwant: %s", got.String(), want.String())
	}
}

func TestPlanBenchReplacesEstimates(t *testing.T) {
	dir, mp, tp := templateFiles(t)
	var before, after bytes.Buffer
	if err := runPlanCmd(&before, []string{"-machine", mp, "-task", tp, "-top", "1"}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(before.String(), "plan: gpu0:1.000;gpu0:1.000") {
		t.Fatalf("expected the discrete GPU alone without measurements, got:\n%s", before.String())
	}
	// A measured discrete GPU far slower than its spec sheet must move work off it.
	bp := writeFile(t, dir, "b.json", `[{"unit_id":"gpu0","compute_rate":1e12,"sustained_rate":1e12,"source":"test"}]`)
	if err := runPlanCmd(&after, []string{"-machine", mp, "-task", tp, "-bench", bp, "-top", "1"}); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(after.String(), "plan: gpu0:1.000;gpu0:1.000") || !strings.Contains(after.String(), "igpu:") {
		t.Fatalf("measured rates did not change the decision:\n%s", after.String())
	}
}

func TestPlanNotesUnappliedStorageRead(t *testing.T) {
	dir, mp, tp := templateFiles(t)
	// The template machine with its storages stripped: a bench
	// storage measurement then has nowhere to land.
	nostor := writeFile(t, dir, "nostor.json",
		`{"name":"nostor","units":[{"id":"c","kind":"cpu","compute_rate":1000000000000,"memory_id":"ram"}],`+
			`"memories":[{"id":"ram","capacity_bytes":68719476736,"bandwidth_bytes_sec":90000000000}]}`)
	bench := writeFile(t, dir, "bstor.json", `[{"unit_id":"c","storage_read_bytes_sec":7000000000,"source":"test"}]`)

	var withBench, withoutBench bytes.Buffer
	if err := runPlanCmd(&withBench, []string{"-machine", nostor, "-task", tp, "-bench", bench, "-top", "1"}); err != nil {
		t.Fatal(err)
	}
	if err := runPlanCmd(&withoutBench, []string{"-machine", nostor, "-task", tp, "-top", "1"}); err != nil {
		t.Fatal(err)
	}
	note, plan, found := strings.Cut(withBench.String(), "\n")
	if !found || !strings.Contains(note, "storage_read_bytes_sec 7.00 GB/s") || !strings.Contains(note, "not applied") {
		t.Fatalf("expected an unapplied-measurement note first, got:\n%s", withBench.String())
	}
	// The measurement changed nothing else: the plan itself is the
	// unmeasured one (the fallback rate), byte for byte.
	if plan != withoutBench.String() {
		t.Fatalf("unapplied measurement must leave the plan untouched:\n got: %s\nwant: %s", plan, withoutBench.String())
	}

	// A modelled storage gives the measurement a target: no note.
	var modelled bytes.Buffer
	gpuBench := writeFile(t, dir, "bgpu.json", `[{"unit_id":"gpu0","storage_read_bytes_sec":7000000000,"source":"test"}]`)
	if err := runPlanCmd(&modelled, []string{"-machine", mp, "-task", tp, "-bench", gpuBench, "-top", "1"}); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(modelled.String(), "not applied") {
		t.Fatalf("applied measurement must not be reported as unapplied:\n%s", modelled.String())
	}

	// No storage measurement in the bench file: no note.
	var computeOnly bytes.Buffer
	computeBench := writeFile(t, dir, "bcompute.json", `[{"unit_id":"c","compute_rate":2000000000000,"source":"test"}]`)
	if err := runPlanCmd(&computeOnly, []string{"-machine", nostor, "-task", tp, "-bench", computeBench, "-top", "1"}); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(computeOnly.String(), "not applied") {
		t.Fatalf("no storage measurement, no note expected:\n%s", computeOnly.String())
	}

	// Several records: the last StorageRead is the one that would
	// have won, so it is the one reported.
	var multi bytes.Buffer
	multiBench := writeFile(t, dir, "bmulti.json",
		`[{"unit_id":"c","storage_read_bytes_sec":1000000000},{"unit_id":"c","storage_read_bytes_sec":2500000000}]`)
	if err := runPlanCmd(&multi, []string{"-machine", nostor, "-task", tp, "-bench", multiBench, "-top", "1"}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(multi.String(), "storage_read_bytes_sec 2.50 GB/s") {
		t.Fatalf("expected the last record's value in the note, got:\n%s", multi.String())
	}
}

func TestReadJSONAcceptsLegacyMicrobenchStorageRecord(t *testing.T) {
	dir := t.TempDir()
	path := writeFile(t, dir, "legacy-bench.json",
		`[{"unit_id":"gpu0","storage_read_bytes_sec":2800000000,"measured_at":"2026-12-15T00:00:00Z","source":"fio"}]`)
	var records []device.Microbench
	if err := readJSON(path, &records); err != nil {
		t.Fatalf("legacy bench record rejected by the CLI reader: %v", err)
	}
	if len(records) != 1 || records[0].UnitID != "gpu0" || records[0].StorageRead != 2.8e9 || records[0].StorageID != "" {
		t.Fatalf("legacy bench record did not retain its original meaning: %+v", records)
	}
}

func TestPlanAcceptsExplicitNonFastestStorageTarget(t *testing.T) {
	dir, _, tp := templateFiles(t)
	machine := writeFile(t, dir, "multi-storage.json",
		`{"name":"multi","units":[{"id":"c","kind":"cpu","compute_rate":1000000000000,"memory_id":"ram"}],`+
			`"memories":[{"id":"ram","capacity_bytes":68719476736,"bandwidth_bytes_sec":90000000000}],`+
			`"storages":[{"id":"nvme","read_bytes_sec":3500000000,"write_bytes_sec":3000000000},`+
			`{"id":"hdd","read_bytes_sec":200000000,"write_bytes_sec":180000000}]}`)
	bench := writeFile(t, dir, "btarget.json",
		`[{"unit_id":"c","storage_id":"hdd","storage_read_bytes_sec":150000000,"source":"test"}]`)

	var targeted, baseline bytes.Buffer
	if err := runPlanCmd(&targeted, []string{"-machine", machine, "-task", tp, "-bench", bench, "-top", "1"}); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(targeted.String(), "not applied") {
		t.Fatalf("known explicit storage target reported as unapplied:\n%s", targeted.String())
	}
	if err := runPlanCmd(&baseline, []string{"-machine", machine, "-task", tp, "-top", "1"}); err != nil {
		t.Fatal(err)
	}
	// hdd is not the fastest storage, so this measurement must not
	// change the plan through the legacy fastest-storage path.
	if targeted.String() != baseline.String() {
		t.Fatalf("slow-target measurement leaked into fastest-storage planning:\n got: %s\nwant: %s", targeted.String(), baseline.String())
	}
}

func TestPlanRejectsBadInputWithFileName(t *testing.T) {
	dir, mp, tp := templateFiles(t)
	cases := []struct {
		name string
		args []string
		want string
	}{
		{"missing task", []string{"-machine", mp}, "-machine and -task are required"},
		{"typo field", []string{"-machine", writeFile(t, dir, "typo.json", `{"name":"x","unitz":[]}`), "-task", tp}, `typo.json: json: unknown field "unitz"`},
		{"dangling memory", []string{"-machine", writeFile(t, dir, "bad.json",
			`{"name":"x","units":[{"id":"c","kind":"cpu","compute_rate":1,"memory_id":"nope"}],"memories":[]}`), "-task", tp},
			`bad.json: invalid machine: unit c: unknown memory domain "nope"`},
		{"unknown bench unit", []string{"-machine", mp, "-task", tp, "-bench", writeFile(t, dir, "b.json", `[{"unit_id":"gpu9","compute_rate":1}]`)},
			`b.json: unknown unit_id "gpu9"`},
		{"unknown bench storage", []string{"-machine", mp, "-task", tp, "-bench", writeFile(t, dir, "bsid.json", `[{"unit_id":"gpu0","storage_id":"missing","storage_read_bytes_sec":1}]`)},
			`bsid.json: unknown storage_id "missing"`},
		{"negative bench rate", []string{"-machine", mp, "-task", tp, "-bench", writeFile(t, dir, "bneg.json", `[{"unit_id":"gpu0","compute_rate":-1}]`)},
			`bneg.json: invalid bench record 0: microbench gpu0: compute_rate must be finite and >= 0`},
		{"negative power cap", []string{"-machine", writeFile(t, dir, "negcap.json",
			`{"name":"x","units":[{"id":"c","kind":"cpu","compute_rate":1,"memory_id":"ram"}],"memories":[{"id":"ram","capacity_bytes":1024,"bandwidth_bytes_sec":1}],"power_cap_w":-1}`), "-task", tp},
			`negcap.json: invalid machine: power cap must be finite and >= 0`},
		{"unknown task allowed kind", []string{"-machine", mp, "-task", writeFile(t, dir, "badkind.json",
			`{"name":"badkind","stages":[{"name":"s0","compute":1,"mem_bytes":1,"footprint":1,"allowed_kinds":["accelerator"]}],"repeats":1}`)},
			`badkind.json: invalid task: stage "s0": unknown allowed kind "accelerator"`},
		{"null machine", []string{"-machine", writeFile(t, dir, "null-machine.json", `null`), "-task", tp},
			`null-machine.json: top-level null is not valid input`},
		{"null bench", []string{"-machine", mp, "-task", tp, "-bench", writeFile(t, dir, "null-bench.json", `null`)},
			`null-bench.json: top-level null is not valid input`},
		{"null task", []string{"-machine", mp, "-task", writeFile(t, dir, "null-task.json", `null`)},
			`null-task.json: top-level null is not valid input`},
		{"trailing machine data", []string{"-machine", writeFile(t, dir, "trailing-machine.json", `{"name":"x","units":[],"memories":[]} {}`), "-task", tp},
			`trailing-machine.json: trailing data after JSON value`},
		{"trailing bench data", []string{"-machine", mp, "-task", tp, "-bench", writeFile(t, dir, "trailing-bench.json", `[] {}`)},
			`trailing-bench.json: trailing data after JSON value`},
		{"empty task", []string{"-machine", mp, "-task", writeFile(t, dir, "e.json", `{"name":"e","stages":[],"repeats":1}`)},
			"e.json: task needs at least one stage"},
		{"negative compute task", []string{"-machine", mp, "-task", writeFile(t, dir, "negc.json",
			`{"name":"neg","stages":[{"name":"s0","compute":-5,"mem_bytes":1,"footprint":1}],"repeats":1}`)},
			`negc.json: invalid task: stage "s0": compute must be finite and >= 0`},
	}
	for _, c := range cases {
		err := runPlanCmd(&bytes.Buffer{}, c.args)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: err = %v, want containing %q", c.name, err, c.want)
		}
	}
}

func TestTemplateRejectsUnknownKind(t *testing.T) {
	if err := writeTemplate(&bytes.Buffer{}, "gpu"); err == nil {
		t.Fatal("expected error for unknown template kind")
	}
}
