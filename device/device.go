// Package device models a whole PC as measured resources: processing
// units (CPU performance/efficiency core clusters, GPUs of any vendor),
// memory domains (per-GPU VRAM, system RAM), storage devices and the
// links between memory domains.
//
// Every performance number in this package is meant to be a MEASUREMENT
// (microbenchmark result), never a spec-sheet guess: estimates may be
// used to order candidates, but the tuner (package tuner) replaces them
// with measurements on the real machine. This is the central lesson of
// the Alloy heterogeneous-GPU investigation (see docs/ALGORITHM.md).
package device

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
)

// UnitKind classifies a processing unit.
type UnitKind string

const (
	KindCPUPerf UnitKind = "cpu-performance" // performance cores (cluster)
	KindCPUEff  UnitKind = "cpu-efficiency"  // efficiency cores (cluster)
	KindCPU     UnitKind = "cpu"             // undifferentiated CPU
	KindGPU     UnitKind = "gpu"
)

// Unit is one processing unit (a core cluster counts as one unit; the
// planner assigns work to clusters, not individual cores).
type Unit struct {
	ID   string   `json:"id"`
	Name string   `json:"name"`
	Kind UnitKind `json:"kind"`

	// ComputeRate is the measured sustained-peak throughput in abstract
	// work units per second (workload.Compute is expressed in the same
	// units; FLOPs are the natural choice). Measured, per phase class if
	// the machine profile distinguishes phases — see Rates.
	ComputeRate float64 `json:"compute_rate"`
	// SustainedRate is the compute rate once the unit is thermally
	// soaked (<= ComputeRate). 0 means "same as ComputeRate".
	SustainedRate float64 `json:"sustained_rate,omitempty"`
	// ThermalTauSec is the thermal time constant: a workload shorter
	// than this runs at peak rate; a much longer one runs at the
	// sustained rate. The cost model blends between the two.
	ThermalTauSec float64 `json:"thermal_tau_sec,omitempty"`

	// MemoryID is the unit's local memory domain (VRAM for a GPU, RAM
	// for a CPU). Data resident elsewhere is streamed over a link.
	MemoryID string `json:"memory_id"`

	PowerActiveW float64 `json:"power_active_w,omitempty"`
	PowerIdleW   float64 `json:"power_idle_w,omitempty"`
}

// EffectiveRate returns the compute rate to charge for a run whose
// total duration is horizonSec: peak for short bursts, blending toward
// the sustained (thermally soaked) rate as the horizon grows past the
// thermal time constant.
func (u Unit) EffectiveRate(horizonSec float64) float64 {
	peak := u.ComputeRate
	sust := u.SustainedRate
	if sust <= 0 || sust >= peak {
		return peak
	}
	if u.ThermalTauSec <= 0 || horizonSec <= u.ThermalTauSec {
		return peak
	}
	// Fraction of the run spent soaked grows toward 1 as horizon >> tau.
	soak := 1 - u.ThermalTauSec/horizonSec
	return peak - (peak-sust)*soak
}

// Memory is one memory domain: a capacity plus a shared bandwidth.
// Bandwidth is shared by every unit and task using the domain — that
// sharing is the machine's main interference channel.
type Memory struct {
	ID                string  `json:"id"`
	Name              string  `json:"name"`
	CapacityBytes     int64   `json:"capacity_bytes"`
	BandwidthBytesSec float64 `json:"bandwidth_bytes_sec"`
	LatencySec        float64 `json:"latency_sec,omitempty"`
}

// Storage is one storage device (NVMe, SATA SSD, HDD).
type Storage struct {
	ID            string  `json:"id"`
	Name          string  `json:"name"`
	ReadBytesSec  float64 `json:"read_bytes_sec"`
	WriteBytesSec float64 `json:"write_bytes_sec"`
	CapacityBytes int64   `json:"capacity_bytes,omitempty"`
}

// Link is a data path between two memory domains (PCIe, Infinity
// Fabric, a memory-bus hop). Transfers between domains with no link
// fall back to host staging through RAM at DefaultLinkRate.
type Link struct {
	FromMemory        string  `json:"from_memory"`
	ToMemory          string  `json:"to_memory"`
	BandwidthBytesSec float64 `json:"bandwidth_bytes_sec"`
	LatencySec        float64 `json:"latency_sec,omitempty"`
}

// DefaultLinkRate is the fallback transfer bandwidth (bytes/sec) for
// domain pairs without an explicit link: host-staged PCIe-class copies.
const DefaultLinkRate = 8e9

// Machine is a whole PC.
type Machine struct {
	Name     string    `json:"name"`
	Units    []Unit    `json:"units"`
	Memories []Memory  `json:"memories"`
	Storages []Storage `json:"storages,omitempty"`
	Links    []Link    `json:"links,omitempty"`
	// PowerCapW is the whole-machine sustained power budget (PSU /
	// chassis / user-set cap). 0 means unconstrained.
	PowerCapW float64 `json:"power_cap_w,omitempty"`

	units    map[string]*Unit
	memories map[string]*Memory
	links    map[[2]string]*Link
}

func (m *Machine) index() {
	// The maps cache pointers into the slices. A copied Machine whose
	// slices were then extended (the natural way to model "same PC,
	// one more device") must not keep serving the stale index, so
	// rebuild whenever the lengths disagree. The links map holds both
	// directions of every link, hence the factor of two.
	if m.units != nil && len(m.units) == len(m.Units) && len(m.memories) == len(m.Memories) && len(m.links) == 2*len(m.Links) {
		return
	}
	m.units = map[string]*Unit{}
	for i := range m.Units {
		m.units[m.Units[i].ID] = &m.Units[i]
	}
	m.memories = map[string]*Memory{}
	for i := range m.Memories {
		m.memories[m.Memories[i].ID] = &m.Memories[i]
	}
	m.links = map[[2]string]*Link{}
	for i := range m.Links {
		l := &m.Links[i]
		m.links[[2]string{l.FromMemory, l.ToMemory}] = l
		m.links[[2]string{l.ToMemory, l.FromMemory}] = l
	}
}

// Unit returns the unit with the given ID.
func (m *Machine) Unit(id string) (Unit, bool) {
	m.index()
	u, ok := m.units[id]
	if !ok {
		return Unit{}, false
	}
	return *u, true
}

// Memory returns the memory domain with the given ID.
func (m *Machine) Memory(id string) (Memory, bool) {
	m.index()
	mem, ok := m.memories[id]
	if !ok {
		return Memory{}, false
	}
	return *mem, true
}

// Storage returns the storage device with the given ID.
func (m *Machine) Storage(id string) (Storage, bool) {
	for _, s := range m.Storages {
		if s.ID == id {
			return s, true
		}
	}
	return Storage{}, false
}

// Transfer returns (bandwidth, latency) for moving data between two
// memory domains. Same domain: effectively free (bandwidth = +Inf is
// reported as 0 with ok flag semantics handled by callers via
// SameDomain).
func (m *Machine) Transfer(fromMem, toMem string) (bw float64, latency float64) {
	if fromMem == toMem {
		return math.Inf(1), 0
	}
	m.index()
	if l, ok := m.links[[2]string{fromMem, toMem}]; ok {
		return l.BandwidthBytesSec, l.LatencySec
	}
	return DefaultLinkRate, 0
}

// FastestStorageRead is the best storage read bandwidth (bytes/sec),
// 0 when the machine has no storage model.
func (m *Machine) FastestStorageRead() float64 {
	best := 0.0
	for _, s := range m.Storages {
		if s.ReadBytesSec > best {
			best = s.ReadBytesSec
		}
	}
	return best
}

// ActivePower sums the active power draw of the given unit IDs.
func (m *Machine) ActivePower(unitIDs []string) float64 {
	m.index()
	sum := 0.0
	seen := map[string]bool{}
	for _, id := range unitIDs {
		if seen[id] {
			continue
		}
		seen[id] = true
		if u, ok := m.units[id]; ok {
			sum += u.PowerActiveW
		}
	}
	return sum
}

// Signature identifies a machine configuration for tuner records: the
// sorted unit, memory, storage, and link facts with capacities and
// (rounded) measured rates, plus the power cap. A tuned winner measured
// on one signature must never be applied to another — when hardware or
// its measured profile changes, planning falls back to estimates.
func (m *Machine) Signature() string {
	number := func(v float64) string {
		if v == 0 {
			return "0"
		}
		return strconv.FormatFloat(v, 'g', 12, 64)
	}
	unitParts := make([]string, 0, len(m.Units))
	for _, u := range m.Units {
		unitParts = append(unitParts, fmt.Sprintf("unit(id=%q,kind=%q,mem=%q,rate=%s,sust=%s,tau=%s,activeW=%s,idleW=%s)",
			u.ID, u.Kind, u.MemoryID, number(u.ComputeRate), number(u.SustainedRate), number(u.ThermalTauSec), number(u.PowerActiveW), number(u.PowerIdleW)))
	}
	sort.Strings(unitParts)
	memoryParts := make([]string, 0, len(m.Memories))
	for _, mem := range m.Memories {
		memoryParts = append(memoryParts, fmt.Sprintf("memory(id=%q,cap=%d,bw=%s,lat=%s)",
			mem.ID, mem.CapacityBytes, number(mem.BandwidthBytesSec), number(mem.LatencySec)))
	}
	sort.Strings(memoryParts)
	storageParts := make([]string, 0, len(m.Storages))
	for _, storage := range m.Storages {
		storageParts = append(storageParts, fmt.Sprintf("storage(id=%q,read=%s,write=%s,cap=%d)",
			storage.ID, number(storage.ReadBytesSec), number(storage.WriteBytesSec), storage.CapacityBytes))
	}
	sort.Strings(storageParts)
	linkParts := make([]string, 0, len(m.Links))
	for _, link := range m.Links {
		from, to := link.FromMemory, link.ToMemory
		if from > to {
			from, to = to, from
		}
		linkParts = append(linkParts, fmt.Sprintf("link(from=%q,to=%q,bw=%s,lat=%s)",
			from, to, number(link.BandwidthBytesSec), number(link.LatencySec)))
	}
	sort.Strings(linkParts)
	return "units={" + strings.Join(unitParts, ";") +
		"}|memories={" + strings.Join(memoryParts, ";") +
		"}|storages={" + strings.Join(storageParts, ";") +
		"}|links={" + strings.Join(linkParts, ";") +
		"}|capW=" + number(m.PowerCapW)
}

// Microbench is one measured device profile: the import format for
// benchmark results (e.g. from llama-bench-style sweeps, STREAM,
// fio, or a custom harness). Fields left at zero keep the unit's
// existing values when applied with ApplyMicrobench.
type Microbench struct {
	UnitID          string  `json:"unit_id"`
	ComputeRate     float64 `json:"compute_rate,omitempty"`
	SustainedRate   float64 `json:"sustained_rate,omitempty"`
	MemoryBandwidth float64 `json:"memory_bandwidth_bytes_sec,omitempty"` // of the unit's local domain
	StorageRead     float64 `json:"storage_read_bytes_sec,omitempty"`     // of StorageID, or the machine's fastest storage when StorageID is empty
	StorageID       string  `json:"storage_id,omitempty"`                 // exact storage device measured; empty keeps the legacy fastest-storage target
	MeasuredAt      string  `json:"measured_at,omitempty"`                // RFC3339, informational
	Source          string  `json:"source,omitempty"`                     // harness that produced it
}

// Validate reports intrinsic problems in one measurement record. A
// zero rate means "not measured" and leaves the existing machine value
// untouched; negative or non-finite rates are never valid measurements.
// Whether UnitID exists is machine-dependent and checked by callers.
func (r Microbench) Validate() []string {
	var problems []string
	label := r.UnitID
	if label == "" {
		label = "(empty unit_id)"
		problems = append(problems, "microbench: empty unit ID")
	}
	if math.IsNaN(r.ComputeRate) || math.IsInf(r.ComputeRate, 0) || r.ComputeRate < 0 {
		problems = append(problems, fmt.Sprintf("microbench %s: compute_rate must be finite and >= 0", label))
	}
	if math.IsNaN(r.SustainedRate) || math.IsInf(r.SustainedRate, 0) || r.SustainedRate < 0 {
		problems = append(problems, fmt.Sprintf("microbench %s: sustained_rate must be finite and >= 0", label))
	}
	if math.IsNaN(r.MemoryBandwidth) || math.IsInf(r.MemoryBandwidth, 0) || r.MemoryBandwidth < 0 {
		problems = append(problems, fmt.Sprintf("microbench %s: memory_bandwidth_bytes_sec must be finite and >= 0", label))
	}
	if math.IsNaN(r.StorageRead) || math.IsInf(r.StorageRead, 0) || r.StorageRead < 0 {
		problems = append(problems, fmt.Sprintf("microbench %s: storage_read_bytes_sec must be finite and >= 0", label))
	}
	return problems
}

// ApplyMicrobench folds measured values into the machine, returning a
// copy (the receiver is not mutated). Unknown unit IDs are ignored.
// A record still names a unit because every measurement record does;
// StorageID optionally names the exact storage device StorageRead
// measured. A named target is never redirected: if it is absent from
// the machine, the value is left unapplied rather than written to the
// fastest storage. An empty StorageID keeps the original format's
// meaning: the measured read rate of the machine's fastest storage —
// the only storage rate the cost model ever reads (FastestStorageRead),
// and in practice the machine's one data drive. Like the other fields
// a measurement replaces the modelled value outright: a measurement
// beats an estimate in both directions. The legacy target entry is
// fixed once, from the machine as surveyed, before any record is
// applied: every untargeted record's StorageRead measures that same
// physical device, so when several records carry one, the last wins —
// a record must never land on a different device just because an
// earlier record already replaced the fastest entry's rate. A machine
// with no modelled storage has nothing to attach the measurement to
// (a storage entry also carries a write rate, which a read measurement
// says nothing about), so the value is left unapplied there.
func (m Machine) ApplyMicrobench(results []Microbench) Machine {
	out := m
	out.units, out.memories, out.links = nil, nil, nil
	out.Units = append([]Unit(nil), m.Units...)
	out.Memories = append([]Memory(nil), m.Memories...)
	out.Storages = append([]Storage(nil), m.Storages...)
	byUnit := map[string]*Unit{}
	for i := range out.Units {
		byUnit[out.Units[i].ID] = &out.Units[i]
	}
	memByID := map[string]*Memory{}
	for i := range out.Memories {
		memByID[out.Memories[i].ID] = &out.Memories[i]
	}
	storageTarget := fastestStorageIndex(m.Storages)
	storageIndexByID := map[string]int{}
	for i := range out.Storages {
		storageIndexByID[out.Storages[i].ID] = i
	}
	for _, r := range results {
		u, ok := byUnit[r.UnitID]
		if !ok {
			continue
		}
		if r.ComputeRate > 0 {
			u.ComputeRate = r.ComputeRate
		}
		if r.SustainedRate > 0 {
			u.SustainedRate = r.SustainedRate
		}
		if r.MemoryBandwidth > 0 {
			if mem, ok := memByID[u.MemoryID]; ok {
				mem.BandwidthBytesSec = r.MemoryBandwidth
			}
		}
		if r.StorageRead > 0 {
			target := storageTarget
			if r.StorageID != "" {
				var ok bool
				target, ok = storageIndexByID[r.StorageID]
				if !ok {
					target = -1
				}
			}
			if target >= 0 {
				out.Storages[target].ReadBytesSec = r.StorageRead
			}
		}
	}
	return out
}

// fastestStorageIndex returns the index of the fastest storage by
// modelled read rate (the first one, on ties), or -1 when the machine
// models no storage.
func fastestStorageIndex(storages []Storage) int {
	fastest := -1
	for i := range storages {
		if fastest < 0 || storages[i].ReadBytesSec > storages[fastest].ReadBytesSec {
			fastest = i
		}
	}
	return fastest
}

// Validate reports structural problems (dangling references, negative
// values). Planning on an invalid machine is meaningless, so callers
// should surface these rather than plan around them.
func (m *Machine) Validate() []string {
	m.index()
	var problems []string
	seenUnits := map[string]bool{}
	for i, u := range m.Units {
		if seenUnits[u.ID] {
			problems = append(problems, fmt.Sprintf("duplicate unit ID %q", u.ID))
		}
		seenUnits[u.ID] = true
		label := u.ID
		if label == "" {
			label = fmt.Sprintf("#%d", i)
			problems = append(problems, fmt.Sprintf("unit %s: empty ID", label))
		}
		switch u.Kind {
		case KindCPUPerf, KindCPUEff, KindCPU, KindGPU:
		default:
			problems = append(problems, fmt.Sprintf("unit %s: unknown kind %q", label, u.Kind))
		}
		if math.IsNaN(u.ComputeRate) || math.IsInf(u.ComputeRate, 0) || u.ComputeRate <= 0 {
			problems = append(problems, fmt.Sprintf("unit %s: compute rate must be finite and > 0", label))
		}
		if math.IsNaN(u.SustainedRate) || math.IsInf(u.SustainedRate, 0) || u.SustainedRate < 0 {
			problems = append(problems, fmt.Sprintf("unit %s: sustained rate must be finite and >= 0", label))
		}
		if math.IsNaN(u.ThermalTauSec) || math.IsInf(u.ThermalTauSec, 0) || u.ThermalTauSec < 0 {
			problems = append(problems, fmt.Sprintf("unit %s: thermal tau must be finite and >= 0", label))
		}
		if math.IsNaN(u.PowerActiveW) || math.IsInf(u.PowerActiveW, 0) || u.PowerActiveW < 0 {
			problems = append(problems, fmt.Sprintf("unit %s: active power must be finite and >= 0", label))
		}
		if math.IsNaN(u.PowerIdleW) || math.IsInf(u.PowerIdleW, 0) || u.PowerIdleW < 0 {
			problems = append(problems, fmt.Sprintf("unit %s: idle power must be finite and >= 0", label))
		}
		if _, ok := m.memories[u.MemoryID]; !ok {
			problems = append(problems, fmt.Sprintf("unit %s: unknown memory domain %q", label, u.MemoryID))
		}
	}
	seenMems := map[string]bool{}
	for i, mem := range m.Memories {
		if seenMems[mem.ID] {
			problems = append(problems, fmt.Sprintf("duplicate memory ID %q", mem.ID))
		}
		seenMems[mem.ID] = true
		label := mem.ID
		if label == "" {
			label = fmt.Sprintf("#%d", i)
			problems = append(problems, fmt.Sprintf("memory %s: empty ID", label))
		}
		if mem.CapacityBytes < 0 {
			problems = append(problems, fmt.Sprintf("memory %s: negative capacity", label))
		}
		if math.IsNaN(mem.BandwidthBytesSec) || math.IsInf(mem.BandwidthBytesSec, 0) || mem.BandwidthBytesSec <= 0 {
			problems = append(problems, fmt.Sprintf("memory %s: bandwidth must be finite and > 0", label))
		}
		if math.IsNaN(mem.LatencySec) || math.IsInf(mem.LatencySec, 0) || mem.LatencySec < 0 {
			problems = append(problems, fmt.Sprintf("memory %s: latency must be finite and >= 0", label))
		}
	}
	seenStorages := map[string]bool{}
	for i, s := range m.Storages {
		if seenStorages[s.ID] {
			problems = append(problems, fmt.Sprintf("duplicate storage ID %q", s.ID))
		}
		seenStorages[s.ID] = true
		label := s.ID
		if label == "" {
			label = fmt.Sprintf("#%d", i)
			problems = append(problems, fmt.Sprintf("storage %s: empty ID", label))
		}
		if math.IsNaN(s.ReadBytesSec) || math.IsInf(s.ReadBytesSec, 0) || s.ReadBytesSec <= 0 {
			problems = append(problems, fmt.Sprintf("storage %s: read bandwidth must be finite and > 0", label))
		}
		if math.IsNaN(s.WriteBytesSec) || math.IsInf(s.WriteBytesSec, 0) || s.WriteBytesSec <= 0 {
			problems = append(problems, fmt.Sprintf("storage %s: write bandwidth must be finite and > 0", label))
		}
		if s.CapacityBytes < 0 {
			problems = append(problems, fmt.Sprintf("storage %s: negative capacity", label))
		}
	}
	if math.IsNaN(m.PowerCapW) || math.IsInf(m.PowerCapW, 0) || m.PowerCapW < 0 {
		problems = append(problems, "power cap must be finite and >= 0")
	}
	seenLinks := map[[2]string]bool{}
	for _, l := range m.Links {
		pair := [2]string{l.FromMemory, l.ToMemory}
		if pair[0] > pair[1] {
			pair[0], pair[1] = pair[1], pair[0]
		}
		if seenLinks[pair] {
			problems = append(problems, fmt.Sprintf("link %s -> %s: duplicate link for memory pair %q <-> %q", l.FromMemory, l.ToMemory, pair[0], pair[1]))
		}
		seenLinks[pair] = true
		if _, ok := m.memories[l.FromMemory]; !ok {
			problems = append(problems, fmt.Sprintf("link %s -> %s: unknown source memory domain %q", l.FromMemory, l.ToMemory, l.FromMemory))
		}
		if _, ok := m.memories[l.ToMemory]; !ok {
			problems = append(problems, fmt.Sprintf("link %s -> %s: unknown destination memory domain %q", l.FromMemory, l.ToMemory, l.ToMemory))
		}
		if math.IsNaN(l.BandwidthBytesSec) || math.IsInf(l.BandwidthBytesSec, 0) || l.BandwidthBytesSec <= 0 {
			problems = append(problems, fmt.Sprintf("link %s -> %s: bandwidth must be finite and > 0", l.FromMemory, l.ToMemory))
		}
		if math.IsNaN(l.LatencySec) || math.IsInf(l.LatencySec, 0) || l.LatencySec < 0 {
			problems = append(problems, fmt.Sprintf("link %s -> %s: latency must be finite and >= 0", l.FromMemory, l.ToMemory))
		}
	}
	return problems
}
