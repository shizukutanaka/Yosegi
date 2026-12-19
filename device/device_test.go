package device

import (
	"bytes"
	"encoding/json"
	"math"
	"testing"
)

func testMachine() Machine {
	return Machine{
		Name:     "t",
		Memories: []Memory{{ID: "vram", CapacityBytes: 12 << 30, BandwidthBytesSec: 288e9}},
		Units:    []Unit{{ID: "gpu", Kind: KindGPU, ComputeRate: 30e12, MemoryID: "vram"}},
	}
}

func TestSignatureStableAndSensitive(t *testing.T) {
	a := testMachine()
	b := testMachine()
	if a.Signature() != b.Signature() {
		t.Fatal("identical machines must share a signature")
	}
	b.Units = append(b.Units, Unit{ID: "gpu2", Kind: KindGPU, ComputeRate: 5e12, MemoryID: "vram"})
	if a.Signature() == b.Signature() {
		t.Fatal("adding a unit must change the signature (tuned plans must not carry over)")
	}
	c := testMachine()
	c.Units[0].ComputeRate = 31e12
	if a.Signature() == c.Signature() {
		t.Fatal("changing a measured rate must change the signature")
	}
}

func TestSignatureCoversFullMachineModel(t *testing.T) {
	base := testMachine()
	base.Memories = append(base.Memories,
		Memory{ID: "ram", CapacityBytes: 16 << 30, BandwidthBytesSec: 45e9},
		Memory{ID: "spare", CapacityBytes: 8 << 30, BandwidthBytesSec: 20e9},
	)
	base.Units = append(base.Units, Unit{ID: "cpu", Kind: KindCPU, ComputeRate: 1e12, MemoryID: "ram"})
	base.Links = []Link{{FromMemory: "vram", ToMemory: "ram", BandwidthBytesSec: 25e9, LatencySec: 2e-6}}
	base.Storages = []Storage{{ID: "nvme", ReadBytesSec: 3.5e9, WriteBytesSec: 3e9}}

	cases := []struct {
		name string
		mut  func(*Machine)
	}{
		{name: "unit sustained rate", mut: func(m *Machine) { m.Units[0].SustainedRate = 20e12 }},
		{name: "unit thermal tau", mut: func(m *Machine) { m.Units[0].ThermalTauSec = 10 }},
		{name: "unit active power", mut: func(m *Machine) { m.Units[0].PowerActiveW = 250 }},
		{name: "memory bandwidth", mut: func(m *Machine) { m.Memories[0].BandwidthBytesSec = 300e9 }},
		{name: "memory latency", mut: func(m *Machine) { m.Memories[0].LatencySec = 1e-7 }},
		{name: "spare memory capacity", mut: func(m *Machine) { m.Memories[2].CapacityBytes++ }},
		{name: "storage read rate", mut: func(m *Machine) { m.Storages[0].ReadBytesSec = 4e9 }},
		{name: "link bandwidth", mut: func(m *Machine) { m.Links[0].BandwidthBytesSec = 30e9 }},
		{name: "link latency", mut: func(m *Machine) { m.Links[0].LatencySec = 3e-6 }},
	}
	clone := func() Machine {
		changed := base
		changed.Units = append([]Unit(nil), base.Units...)
		changed.Memories = append([]Memory(nil), base.Memories...)
		changed.Links = append([]Link(nil), base.Links...)
		changed.Storages = append([]Storage(nil), base.Storages...)
		changed.units, changed.memories, changed.links = nil, nil, nil
		return changed
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			changed := clone()
			tc.mut(&changed)
			if base.Signature() == changed.Signature() {
				t.Fatalf("%s must change the machine signature", tc.name)
			}
		})
	}

	reordered := clone()
	for i, j := 0, len(reordered.Units)-1; i < j; i, j = i+1, j-1 {
		reordered.Units[i], reordered.Units[j] = reordered.Units[j], reordered.Units[i]
	}
	for i, j := 0, len(reordered.Memories)-1; i < j; i, j = i+1, j-1 {
		reordered.Memories[i], reordered.Memories[j] = reordered.Memories[j], reordered.Memories[i]
	}
	reordered.Links[0].FromMemory, reordered.Links[0].ToMemory = reordered.Links[0].ToMemory, reordered.Links[0].FromMemory
	if base.Signature() != reordered.Signature() {
		t.Fatal("semantically irrelevant slice order and link direction must not change the machine signature")
	}
}

func TestApplyMicrobench(t *testing.T) {
	m := testMachine()
	out := m.ApplyMicrobench([]Microbench{
		{UnitID: "gpu", ComputeRate: 28e12, MemoryBandwidth: 270e9},
		{UnitID: "missing", ComputeRate: 1},
	})
	u, _ := out.Unit("gpu")
	if u.ComputeRate != 28e12 {
		t.Fatalf("compute rate not applied: %v", u.ComputeRate)
	}
	mem, _ := out.Memory("vram")
	if mem.BandwidthBytesSec != 270e9 {
		t.Fatalf("bandwidth not applied: %v", mem.BandwidthBytesSec)
	}
	// The receiver is not mutated (a measured profile is a new machine).
	u0, _ := m.Unit("gpu")
	if u0.ComputeRate == 28e12 {
		t.Fatal("ApplyMicrobench must not mutate the receiver")
	}
}

func TestApplyMicrobenchStorageRead(t *testing.T) {
	withStorage := func() Machine {
		m := testMachine()
		m.Storages = []Storage{{ID: "nvme", Name: "NVMe", ReadBytesSec: 3.5e9, WriteBytesSec: 3e9}}
		return m
	}

	// A measurement replaces the modelled rate of the fastest storage,
	// in both directions (an optimistic estimate is corrected down).
	m := withStorage()
	out := m.ApplyMicrobench([]Microbench{{UnitID: "gpu", StorageRead: 2.8e9}})
	if got := out.FastestStorageRead(); got != 2.8e9 {
		t.Fatalf("measured storage read not applied: %v", got)
	}
	if out.Storages[0].WriteBytesSec != 3e9 {
		t.Fatalf("a read measurement must not touch the write rate: %v", out.Storages[0].WriteBytesSec)
	}
	if m.Storages[0].ReadBytesSec != 3.5e9 {
		t.Fatal("ApplyMicrobench must not mutate the receiver's storages")
	}

	// Only the fastest entry is the target; slower entries keep their
	// modelled rates, and a faster measurement raises the fastest.
	m2 := withStorage()
	m2.Storages = append(m2.Storages, Storage{ID: "hdd", Name: "HDD", ReadBytesSec: 2e8, WriteBytesSec: 1.8e8})
	out2 := m2.ApplyMicrobench([]Microbench{{UnitID: "gpu", StorageRead: 7e9}})
	if out2.Storages[0].ReadBytesSec != 7e9 {
		t.Fatalf("fastest storage not updated: %v", out2.Storages[0].ReadBytesSec)
	}
	if out2.Storages[1].ReadBytesSec != 2e8 {
		t.Fatalf("slower storage must keep its modelled rate: %v", out2.Storages[1].ReadBytesSec)
	}

	// Zero means "not measured": the modelled rate stands.
	out3 := withStorage().ApplyMicrobench([]Microbench{{UnitID: "gpu", ComputeRate: 28e12}})
	if got := out3.FastestStorageRead(); got != 3.5e9 {
		t.Fatalf("zero storage_read must keep the modelled rate: %v", got)
	}

	// An unknown unit's record is ignored, storage included.
	out4 := withStorage().ApplyMicrobench([]Microbench{{UnitID: "missing", StorageRead: 9e9}})
	if got := out4.FastestStorageRead(); got != 3.5e9 {
		t.Fatalf("unknown unit's storage read must be ignored: %v", got)
	}

	// No modelled storage: no target exists (a storage entry also
	// carries a write rate the measurement says nothing about), so no
	// entry is invented and the machine is unchanged.
	out5 := testMachine().ApplyMicrobench([]Microbench{{UnitID: "gpu", StorageRead: 7e9}})
	if len(out5.Storages) != 0 {
		t.Fatalf("no storage entry may be invented: %+v", out5.Storages)
	}
	if got := out5.FastestStorageRead(); got != 0 {
		t.Fatalf("storage-less machine must stay storage-less: %v", got)
	}

	// Several records carrying StorageRead all measure the SAME
	// physical device — the fastest storage of the machine as
	// surveyed — so the last one wins on that entry. Re-picking the
	// target after each record would write a later measurement onto
	// a slower, never-measured device once the first record lowered
	// the fastest entry's rate below it.
	m3 := withStorage()
	m3.Storages = append(m3.Storages, Storage{ID: "sata", Name: "SATA", ReadBytesSec: 3e9, WriteBytesSec: 2.5e9})
	out6 := m3.ApplyMicrobench([]Microbench{
		{UnitID: "gpu", StorageRead: 1e9},
		{UnitID: "gpu", StorageRead: 2e9},
	})
	if out6.Storages[0].ReadBytesSec != 2e9 {
		t.Fatalf("latest storage measurement must land on the fastest storage: %v", out6.Storages[0].ReadBytesSec)
	}
	if out6.Storages[1].ReadBytesSec != 3e9 {
		t.Fatalf("never-measured storage must keep its modelled rate: %v", out6.Storages[1].ReadBytesSec)
	}
	if got := out6.FastestStorageRead(); got != 3e9 {
		t.Fatalf("fastest read after repeated measurement: %v", got)
	}
}

func TestApplyMicrobenchStorageTargetID(t *testing.T) {
	m := testMachine()
	m.Storages = []Storage{
		{ID: "nvme", Name: "NVMe", ReadBytesSec: 3.5e9, WriteBytesSec: 3e9},
		{ID: "hdd", Name: "HDD", ReadBytesSec: 2e8, WriteBytesSec: 1.8e8},
	}

	// An explicit target can be the slower device. The measurement is
	// retained there and never redirected to the fastest device.
	out := m.ApplyMicrobench([]Microbench{{UnitID: "gpu", StorageRead: 1.5e8, StorageID: "hdd"}})
	if out.Storages[0].ReadBytesSec != 3.5e9 {
		t.Fatalf("targeted slow-storage measurement must not touch nvme: %v", out.Storages[0].ReadBytesSec)
	}
	if out.Storages[1].ReadBytesSec != 1.5e8 {
		t.Fatalf("targeted slow-storage measurement not retained on hdd: %v", out.Storages[1].ReadBytesSec)
	}
	if got := out.FastestStorageRead(); got != 3.5e9 {
		t.Fatalf("fastest read must still come from nvme: %v", got)
	}

	// Distinct targets can be measured in one bench file; neither
	// measurement overwrites or discards the other's target.
	out2 := m.ApplyMicrobench([]Microbench{
		{UnitID: "gpu", StorageRead: 4e9, StorageID: "nvme"},
		{UnitID: "gpu", StorageRead: 1.7e8, StorageID: "hdd"},
	})
	if out2.Storages[0].ReadBytesSec != 4e9 || out2.Storages[1].ReadBytesSec != 1.7e8 {
		t.Fatalf("distinct storage targets not preserved: %+v", out2.Storages)
	}

	// An unknown explicit target is not a silent fastest-storage
	// measurement: both devices keep their modelled rates.
	out3 := m.ApplyMicrobench([]Microbench{{UnitID: "gpu", StorageRead: 9e9, StorageID: "missing"}})
	if out3.Storages[0].ReadBytesSec != 3.5e9 || out3.Storages[1].ReadBytesSec != 2e8 {
		t.Fatalf("unknown storage target must not fall back to fastest: %+v", out3.Storages)
	}
}

func TestMicrobenchStorageJSONCompatibility(t *testing.T) {
	// The pre-extension format had no storage_id. It still loads, with
	// an empty target, and keeps its original fastest-storage meaning.
	legacyJSON := `[{"unit_id":"gpu","storage_read_bytes_sec":2800000000,"measured_at":"2026-12-15T00:00:00Z","source":"fio"}]`
	var legacy []Microbench
	if err := json.Unmarshal([]byte(legacyJSON), &legacy); err != nil {
		t.Fatalf("legacy microbench record rejected: %v", err)
	}
	if len(legacy) != 1 || legacy[0].StorageID != "" {
		t.Fatalf("legacy record must decode with an empty storage target: %+v", legacy)
	}
	m := testMachine()
	m.Storages = []Storage{
		{ID: "nvme", Name: "NVMe", ReadBytesSec: 3.5e9, WriteBytesSec: 3e9},
		{ID: "hdd", Name: "HDD", ReadBytesSec: 2e8, WriteBytesSec: 1.8e8},
	}
	out := m.ApplyMicrobench(legacy)
	if out.Storages[0].ReadBytesSec != 2.8e9 || out.Storages[1].ReadBytesSec != 2e8 {
		t.Fatalf("legacy fastest-storage semantics changed: %+v", out.Storages)
	}

	// The extended format round-trips the explicit target.
	targeted := Microbench{UnitID: "gpu", StorageRead: 1.5e8, StorageID: "hdd", MeasuredAt: "2026-12-15T00:00:00Z", Source: "fio"}
	data, err := json.Marshal([]Microbench{targeted})
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(data, []byte(`"storage_id":"hdd"`)) {
		t.Fatalf("extended record did not write storage_id: %s", data)
	}
	var decoded []Microbench
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("extended microbench record rejected: %v", err)
	}
	if len(decoded) != 1 || decoded[0] != targeted {
		t.Fatalf("extended record did not round-trip: %+v", decoded)
	}
	out2 := m.ApplyMicrobench(decoded)
	if out2.Storages[1].ReadBytesSec != 1.5e8 {
		t.Fatalf("decoded explicit target did not retain the measurement on hdd: %+v", out2.Storages)
	}
}

func TestEffectiveRateThermalBlend(t *testing.T) {
	u := Unit{ComputeRate: 100, SustainedRate: 50, ThermalTauSec: 10}
	if got := u.EffectiveRate(0); got != 100 {
		t.Fatalf("zero horizon must be peak: %v", got)
	}
	// Up to tau the unit holds peak; beyond it the rate blends
	// toward sustained as peak - (peak-sust)*(1 - tau/horizon).
	if got := u.EffectiveRate(10); got != 100 {
		t.Fatalf("at tau the unit still holds peak: %v", got)
	}
	if got := u.EffectiveRate(20); got != 75 {
		t.Fatalf("at 2*tau the blend is the midpoint: %v", got)
	}
	if got := u.EffectiveRate(1e9); got < 49.9 || got > 50.1 {
		t.Fatalf("very long horizon must approach sustained: %v", got)
	}
	u2 := Unit{ComputeRate: 100}
	if got := u2.EffectiveRate(1000); got != 100 {
		t.Fatalf("no sustained rate means no derating: %v", got)
	}
}

func TestValidateUnits(t *testing.T) {
	cases := []struct {
		name string
		mut  func(*Machine)
	}{
		{name: "empty ID", mut: func(m *Machine) { m.Units[0].ID = "" }},
		{name: "empty kind", mut: func(m *Machine) { m.Units[0].Kind = "" }},
		{name: "unknown kind", mut: func(m *Machine) { m.Units[0].Kind = "accelerator" }},
		{name: "zero compute rate", mut: func(m *Machine) { m.Units[0].ComputeRate = 0 }},
		{name: "negative compute rate", mut: func(m *Machine) { m.Units[0].ComputeRate = -1 }},
		{name: "NaN compute rate", mut: func(m *Machine) { m.Units[0].ComputeRate = math.NaN() }},
		{name: "infinite compute rate", mut: func(m *Machine) { m.Units[0].ComputeRate = math.Inf(1) }},
		{name: "negative sustained rate", mut: func(m *Machine) { m.Units[0].SustainedRate = -1 }},
		{name: "NaN sustained rate", mut: func(m *Machine) { m.Units[0].SustainedRate = math.NaN() }},
		{name: "infinite sustained rate", mut: func(m *Machine) { m.Units[0].SustainedRate = math.Inf(1) }},
		{name: "negative thermal tau", mut: func(m *Machine) { m.Units[0].ThermalTauSec = -1 }},
		{name: "NaN thermal tau", mut: func(m *Machine) { m.Units[0].ThermalTauSec = math.NaN() }},
		{name: "infinite thermal tau", mut: func(m *Machine) { m.Units[0].ThermalTauSec = math.Inf(1) }},
		{name: "negative active power", mut: func(m *Machine) { m.Units[0].PowerActiveW = -1 }},
		{name: "NaN active power", mut: func(m *Machine) { m.Units[0].PowerActiveW = math.NaN() }},
		{name: "negative idle power", mut: func(m *Machine) { m.Units[0].PowerIdleW = -1 }},
		{name: "NaN idle power", mut: func(m *Machine) { m.Units[0].PowerIdleW = math.NaN() }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := testMachine()
			tc.mut(&m)
			if errs := m.Validate(); len(errs) == 0 {
				t.Fatalf("invalid unit passed validation: %+v", m.Units[0])
			}
		})
	}
}

func TestValidateMemories(t *testing.T) {
	cases := []struct {
		name string
		mut  func(*Machine)
	}{
		{name: "empty ID", mut: func(m *Machine) { m.Memories[0].ID = ""; m.Units[0].MemoryID = "" }},
		{name: "negative capacity", mut: func(m *Machine) { m.Memories[0].CapacityBytes = -1 }},
		{name: "zero bandwidth", mut: func(m *Machine) { m.Memories[0].BandwidthBytesSec = 0 }},
		{name: "negative bandwidth", mut: func(m *Machine) { m.Memories[0].BandwidthBytesSec = -1 }},
		{name: "NaN bandwidth", mut: func(m *Machine) { m.Memories[0].BandwidthBytesSec = math.NaN() }},
		{name: "infinite bandwidth", mut: func(m *Machine) { m.Memories[0].BandwidthBytesSec = math.Inf(1) }},
		{name: "negative latency", mut: func(m *Machine) { m.Memories[0].LatencySec = -1 }},
		{name: "NaN latency", mut: func(m *Machine) { m.Memories[0].LatencySec = math.NaN() }},
		{name: "infinite latency", mut: func(m *Machine) { m.Memories[0].LatencySec = math.Inf(1) }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := testMachine()
			tc.mut(&m)
			if errs := m.Validate(); len(errs) == 0 {
				t.Fatalf("invalid memory passed validation: %+v", m.Memories[0])
			}
		})
	}
}

func TestValidateLinks(t *testing.T) {
	valid := testMachine()
	valid.Memories = append(valid.Memories, Memory{ID: "ram", CapacityBytes: 16 << 30, BandwidthBytesSec: 45e9})
	valid.Links = []Link{{FromMemory: "vram", ToMemory: "ram", BandwidthBytesSec: 25e9, LatencySec: 2e-6}}
	if errs := valid.Validate(); len(errs) != 0 {
		t.Fatalf("valid link rejected: %v", errs)
	}

	distinctPairs := testMachine()
	distinctPairs.Memories = append(distinctPairs.Memories,
		Memory{ID: "ram", CapacityBytes: 16 << 30, BandwidthBytesSec: 45e9},
		Memory{ID: "vram2", CapacityBytes: 8 << 30, BandwidthBytesSec: 200e9},
	)
	distinctPairs.Links = []Link{
		{FromMemory: "vram", ToMemory: "ram", BandwidthBytesSec: 25e9, LatencySec: 2e-6},
		{FromMemory: "vram2", ToMemory: "ram", BandwidthBytesSec: 12e9, LatencySec: 2e-6},
	}
	if errs := distinctPairs.Validate(); len(errs) != 0 {
		t.Fatalf("distinct memory pairs rejected: %v", errs)
	}

	duplicateCases := []struct {
		name  string
		links []Link
	}{
		{name: "same direction", links: []Link{
			{FromMemory: "vram", ToMemory: "ram", BandwidthBytesSec: 25e9},
			{FromMemory: "vram", ToMemory: "ram", BandwidthBytesSec: 25e9},
		}},
		{name: "reverse direction with conflicting bandwidth", links: []Link{
			{FromMemory: "ram", ToMemory: "vram", BandwidthBytesSec: 10e9},
			{FromMemory: "vram", ToMemory: "ram", BandwidthBytesSec: 99e9},
		}},
		{name: "self-link", links: []Link{
			{FromMemory: "ram", ToMemory: "ram", BandwidthBytesSec: 10e9},
			{FromMemory: "ram", ToMemory: "ram", BandwidthBytesSec: 10e9},
		}},
	}
	for _, tc := range duplicateCases {
		t.Run("duplicate "+tc.name, func(t *testing.T) {
			m := valid
			m.Links = tc.links
			if errs := m.Validate(); len(errs) == 0 {
				t.Fatalf("duplicate link passed validation: %+v", tc.links)
			}
		})
	}

	cases := []struct {
		name string
		link Link
	}{
		{name: "unknown source", link: Link{FromMemory: "vram-typo", ToMemory: "ram", BandwidthBytesSec: 25e9}},
		{name: "unknown destination", link: Link{FromMemory: "vram", ToMemory: "ram-typo", BandwidthBytesSec: 25e9}},
		{name: "both endpoints unknown", link: Link{FromMemory: "vram-typo", ToMemory: "ram-typo", BandwidthBytesSec: 25e9}},
		{name: "zero bandwidth", link: Link{FromMemory: "vram", ToMemory: "ram", BandwidthBytesSec: 0}},
		{name: "negative bandwidth", link: Link{FromMemory: "vram", ToMemory: "ram", BandwidthBytesSec: -5e9}},
		{name: "negative latency", link: Link{FromMemory: "vram", ToMemory: "ram", BandwidthBytesSec: 25e9, LatencySec: -1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := valid
			m.Links = []Link{tc.link}
			if errs := m.Validate(); len(errs) == 0 {
				t.Fatalf("invalid link passed validation: %+v", tc.link)
			}
		})
	}
}

func TestValidateStorage(t *testing.T) {
	validStorage := Storage{ID: "nvme", ReadBytesSec: 7e9, WriteBytesSec: 5e9, CapacityBytes: 1 << 40}
	valid := testMachine()
	valid.Storages = []Storage{validStorage}
	if errs := valid.Validate(); len(errs) != 0 {
		t.Fatalf("valid storage rejected: %v", errs)
	}

	withStorage := func(mut func(*Storage)) []Storage {
		s := validStorage
		mut(&s)
		return []Storage{s}
	}
	cases := []struct {
		name     string
		storages []Storage
	}{
		{name: "empty ID", storages: withStorage(func(s *Storage) { s.ID = "" })},
		{name: "duplicate ID", storages: []Storage{validStorage, validStorage}},
		{name: "zero read bandwidth", storages: withStorage(func(s *Storage) { s.ReadBytesSec = 0 })},
		{name: "negative read bandwidth", storages: withStorage(func(s *Storage) { s.ReadBytesSec = -1 })},
		{name: "NaN read bandwidth", storages: withStorage(func(s *Storage) { s.ReadBytesSec = math.NaN() })},
		{name: "infinite read bandwidth", storages: withStorage(func(s *Storage) { s.ReadBytesSec = math.Inf(1) })},
		{name: "zero write bandwidth", storages: withStorage(func(s *Storage) { s.WriteBytesSec = 0 })},
		{name: "negative write bandwidth", storages: withStorage(func(s *Storage) { s.WriteBytesSec = -1 })},
		{name: "NaN write bandwidth", storages: withStorage(func(s *Storage) { s.WriteBytesSec = math.NaN() })},
		{name: "infinite write bandwidth", storages: withStorage(func(s *Storage) { s.WriteBytesSec = math.Inf(1) })},
		{name: "negative capacity", storages: withStorage(func(s *Storage) { s.CapacityBytes = -1 })},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := valid
			m.Storages = tc.storages
			if errs := m.Validate(); len(errs) == 0 {
				t.Fatalf("invalid storage passed validation: %+v", tc.storages)
			}
		})
	}
}

func TestValidatePowerCap(t *testing.T) {
	valid := testMachine()
	if errs := valid.Validate(); len(errs) != 0 {
		t.Fatalf("zero power cap must mean unconstrained: %v", errs)
	}
	valid.PowerCapW = 450
	if errs := valid.Validate(); len(errs) != 0 {
		t.Fatalf("positive power cap must be valid: %v", errs)
	}
	for _, tc := range []struct {
		name string
		cap  float64
	}{
		{name: "negative", cap: -1},
		{name: "NaN", cap: math.NaN()},
		{name: "infinite", cap: math.Inf(1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := testMachine()
			m.PowerCapW = tc.cap
			if errs := m.Validate(); len(errs) == 0 {
				t.Fatalf("invalid power cap passed validation: %v", tc.cap)
			}
		})
	}
}

func TestValidateMicrobench(t *testing.T) {
	valid := Microbench{UnitID: "gpu", ComputeRate: 1e12, SustainedRate: 9e11, MemoryBandwidth: 250e9, StorageRead: 3e9}
	if errs := valid.Validate(); len(errs) != 0 {
		t.Fatalf("valid microbench rejected: %v", errs)
	}
	zero := Microbench{UnitID: "gpu"}
	if errs := zero.Validate(); len(errs) != 0 {
		t.Fatalf("zero rates mean unspecified and must be valid: %v", errs)
	}
	cases := []struct {
		name string
		mut  func(*Microbench)
	}{
		{name: "empty unit ID", mut: func(r *Microbench) { r.UnitID = "" }},
		{name: "negative compute rate", mut: func(r *Microbench) { r.ComputeRate = -1 }},
		{name: "NaN compute rate", mut: func(r *Microbench) { r.ComputeRate = math.NaN() }},
		{name: "infinite compute rate", mut: func(r *Microbench) { r.ComputeRate = math.Inf(1) }},
		{name: "negative sustained rate", mut: func(r *Microbench) { r.SustainedRate = -1 }},
		{name: "negative memory bandwidth", mut: func(r *Microbench) { r.MemoryBandwidth = -1 }},
		{name: "negative storage read", mut: func(r *Microbench) { r.StorageRead = -1 }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := valid
			tc.mut(&r)
			if errs := r.Validate(); len(errs) == 0 {
				t.Fatalf("invalid microbench passed validation: %+v", r)
			}
		})
	}
}

func TestValidate(t *testing.T) {
	m := testMachine()
	m.Units = append(m.Units, Unit{ID: "gpu", Kind: KindGPU, ComputeRate: 1, MemoryID: "vram"})
	if errs := m.Validate(); len(errs) == 0 {
		t.Fatal("duplicate unit ID must fail validation")
	}
	m2 := testMachine()
	m2.Units[0].MemoryID = "nope"
	if errs := m2.Validate(); len(errs) == 0 {
		t.Fatal("unknown memory reference must fail validation")
	}
	m3 := testMachine()
	if errs := m3.Validate(); len(errs) != 0 {
		t.Fatalf("valid machine rejected: %v", errs)
	}
}

func linkedMachine() Machine {
	return Machine{
		Name: "linked",
		Memories: []Memory{
			{ID: "a", CapacityBytes: 1 << 30, BandwidthBytesSec: 100e9},
			{ID: "b", CapacityBytes: 1 << 30, BandwidthBytesSec: 100e9},
			{ID: "c", CapacityBytes: 1 << 30, BandwidthBytesSec: 100e9},
		},
		Links: []Link{
			{FromMemory: "a", ToMemory: "b", BandwidthBytesSec: 20e9, LatencySec: 1e-6},
		},
	}
}

// The index caches pointers into the slices and rebuilds when a slice
// length disagrees. Links must take part in that check: a copied
// Machine whose Links alone grew or shrank used to keep serving the
// previous machine's transfers.
func TestIndexRebuildsWhenLinksChange(t *testing.T) {
	m := linkedMachine()
	if bw, _ := m.Transfer("a", "b"); bw != 20e9 {
		t.Fatalf("baseline transfer must use the link: %v", bw)
	}

	added := m
	added.Links = append(append([]Link(nil), m.Links...),
		Link{FromMemory: "b", ToMemory: "c", BandwidthBytesSec: 33e9})
	if bw, _ := added.Transfer("b", "c"); bw != 33e9 {
		t.Fatalf("added link must be served, got fallback/other: %v", bw)
	}
	if bw, _ := added.Transfer("c", "b"); bw != 33e9 {
		t.Fatalf("added link must be served in reverse too: %v", bw)
	}
	if bw, _ := added.Transfer("a", "b"); bw != 20e9 {
		t.Fatalf("original link must survive the rebuild: %v", bw)
	}

	removed := m
	removed.Links = nil
	if bw, _ := removed.Transfer("a", "b"); bw != DefaultLinkRate {
		t.Fatalf("removed link must fall back to the default rate: %v", bw)
	}
}

// Like Units and Memories, a link edited in place on the indexed
// slice must be reflected in transfers (the maps hold pointers, not
// copies).
func TestIndexSeesInPlaceLinkEdit(t *testing.T) {
	m := linkedMachine()
	if bw, _ := m.Transfer("a", "b"); bw != 20e9 {
		t.Fatalf("baseline transfer must use the link: %v", bw)
	}
	m.Links[0].BandwidthBytesSec = 55e9
	m.Links[0].LatencySec = 2e-6
	bw, lat := m.Transfer("a", "b")
	if bw != 55e9 || lat != 2e-6 {
		t.Fatalf("in-place link edit must be served: bw=%v lat=%v", bw, lat)
	}
}
