package planner

import (
	"math"

	"github.com/shizukutanaka/Yosegi/cost"
	"github.com/shizukutanaka/Yosegi/device"
	"github.com/shizukutanaka/Yosegi/workload"
)

// This file holds the feasibility repair and the local-search polish.
// The generators produce good shapes cheaply, but capacity is a
// global constraint: the time-optimal assignment may overflow a
// memory domain by one stage, and the fix is often a swap (move the
// I/O-bound stage out, move the compute-bound stage in) that no
// greedy pass finds. Repair + hill climbing on the TRUE objective
// (cost.Evaluate's total time) closes most of that gap.

// domainUse mirrors cost.Evaluate's residency accounting: dense
// shares live on each unit's home domain, expert shares on the tier.
type domainUsage struct {
	bytes    int64
	overflow bool
}

func addDomainUsage(used map[string]domainUsage, domain string, bytes int64) {
	if bytes <= 0 {
		return
	}
	u := used[domain]
	if u.overflow {
		return
	}
	if u.bytes > math.MaxInt64-bytes {
		u.bytes = math.MaxInt64
		u.overflow = true
	} else {
		u.bytes += bytes
	}
	used[domain] = u
}

func sharedResidentBytes(bytes int64, share float64) int64 {
	if bytes <= 0 || share <= 0 {
		return 0
	}
	if share >= 1 {
		return bytes
	}
	scaled := math.Ceil(float64(bytes) * share)
	if scaled >= float64(math.MaxInt64) {
		return math.MaxInt64
	}
	return int64(scaled)
}

func placementUsage(m *device.Machine, st workload.Stage, pl cost.Placement) map[string]domainUsage {
	used := map[string]domainUsage{}
	dense := st.Footprint - st.ExpertBytes
	if dense < 0 {
		dense = 0
	}
	denseShares := map[string]float64{}
	expertShares := map[string]float64{}
	for j, uid := range pl.Units {
		u, _ := m.Unit(uid)
		tier := pl.Tier
		if tier == "" {
			tier = u.MemoryID
		}
		expertTier := pl.ExpertTier
		if expertTier == "" {
			expertTier = tier
		}
		denseShares[tier] += shareOf(pl, j)
		expertShares[expertTier] += shareOf(pl, j)
	}
	for domain, share := range denseShares {
		addDomainUsage(used, domain, sharedResidentBytes(dense, share))
	}
	for domain, share := range expertShares {
		addDomainUsage(used, domain, sharedResidentBytes(st.ExpertBytes, share))
	}
	return used
}

func domainUse(m *device.Machine, t workload.Task, p cost.Plan) map[string]domainUsage {
	used := map[string]domainUsage{}
	for i, pl := range p.Placements {
		for domain, u := range placementUsage(m, t.Stages[i], pl) {
			if u.overflow {
				used[domain] = domainUsage{bytes: math.MaxInt64, overflow: true}
			} else {
				addDomainUsage(used, domain, u.bytes)
			}
		}
	}
	if p.Spec != nil && t.Spec != nil {
		if u, ok := m.Unit(p.Spec.DraftUnit); ok {
			addDomainUsage(used, u.MemoryID, t.Spec.DraftFootprint)
		}
	}
	return used
}

func overflowDomain(m *device.Machine, used map[string]domainUsage) (string, bool) {
	bestDom := ""
	var bestOver int64 = -1
	for _, mem := range m.Memories {
		use := used[mem.ID]
		if use.overflow {
			return mem.ID, true
		}
		if use.bytes > mem.CapacityBytes {
			over := use.bytes - mem.CapacityBytes
			if over > bestOver {
				bestOver, bestDom = over, mem.ID
			}
		}
	}
	return bestDom, bestDom != ""
}

func betterRepairMove(costA float64, effA, freedA int64, hasB bool, costB float64, effB, freedB int64) bool {
	if !hasB {
		return true
	}
	if costA <= 0 && costB > 0 {
		return true
	}
	if costA > 0 && costB <= 0 {
		return false
	}
	if costA <= 0 {
		if costA != costB {
			return costA < costB
		}
		if effA != effB {
			return effA > effB
		}
		return freedA > freedB
	}
	ratioA := costA / float64(effA)
	ratioB := costB / float64(effB)
	if ratioA != ratioB {
		return ratioA < ratioB
	}
	return freedA > freedB
}

func repairDeltaFits(m *device.Machine, used map[string]domainUsage, dom string, delta map[string]int64) (int64, bool) {
	freed := -delta[dom]
	if freed <= 0 {
		return 0, false
	}
	for d, change := range delta {
		if d == dom || change <= 0 {
			continue
		}
		mem, ok := m.Memory(d)
		if !ok {
			return 0, false
		}
		use := used[d]
		if use.overflow || change > mem.CapacityBytes-use.bytes {
			return 0, false
		}
	}
	return freed, true
}

// taskExceedsMachine reports whether the task's total footprint
// exceeds the machine's combined memory capacity (overflow-safe).
func taskExceedsMachine(m *device.Machine, t workload.Task) (totalFoot int64, exceeds bool) {
	var totalCap int64
	capOverflow := false
	for _, mem := range m.Memories {
		if totalCap > math.MaxInt64-mem.CapacityBytes {
			capOverflow = true
			break
		}
		totalCap += mem.CapacityBytes
	}
	footOverflow := false
	for _, st := range t.Stages {
		if totalFoot > math.MaxInt64-st.Footprint {
			footOverflow = true
			break
		}
		totalFoot += st.Footprint
	}
	return totalFoot, !capOverflow && (footOverflow || totalFoot > totalCap)
}

// repair moves, collapses, splits, or swaps stages out of overflowing
// domains — minimizing stage-time cost per effective byte freed —
// until the plan fits or no move helps.
func repair(m *device.Machine, t workload.Task, p cost.Plan) (cost.Plan, bool) {
	// Hopeless case: the task's total footprint exceeds the whole
	// machine's memory. No reassignment can fix that (every stage
	// must live somewhere), so don't burn time trying.
	totalFoot, exceeds := taskExceedsMachine(m, t)
	if exceeds {
		return p, false
	}
	cur := clonePlan(p)
	for iter := 0; iter < len(t.Stages)+2; iter++ {
		used := domainUse(m, t, cur)
		dom, over := overflowDomain(m, used)
		if !over {
			return cur, cost.Evaluate(m, t, cur).Feasible
		}
		domMem, _ := m.Memory(dom)
		domOverflow := int64(math.MaxInt64)
		if !used[dom].overflow {
			domOverflow = used[dom].bytes - domMem.CapacityBytes
		}

		stageUses := make([]map[string]domainUsage, len(t.Stages))
		for i, pl := range cur.Placements {
			stageUses[i] = placementUsage(m, t.Stages[i], pl)
		}

		bestStage := -1
		var bestPl cost.Placement
		var bestCost float64
		var bestEff, bestFreed int64

		trySingle := func(i int, curTime float64, candPl cost.Placement) {
			candUse := placementUsage(m, t.Stages[i], candPl)
			delta := map[string]int64{}
			for d, u := range stageUses[i] {
				if u.overflow {
					return
				}
				delta[d] -= u.bytes
			}
			for d, u := range candUse {
				if u.overflow {
					return
				}
				delta[d] += u.bytes
			}
			freed, ok := repairDeltaFits(m, used, dom, delta)
			if !ok {
				return
			}
			eff := freed
			if eff > domOverflow {
				eff = domOverflow
			}
			c := stagePlacementTime(m, t.Stages[i], candPl) - curTime
			if betterRepairMove(c, eff, freed, bestStage >= 0, bestCost, bestEff, bestFreed) {
				bestStage, bestPl, bestCost, bestEff, bestFreed = i, candPl, c, eff, freed
			}
		}

		for i, pl := range cur.Placements {
			if stageUses[i][dom].bytes <= 0 && !stageUses[i][dom].overflow {
				continue
			}
			st := t.Stages[i]
			curTime := stagePlacementTime(m, st, pl)
			for _, u := range m.Units {
				if u.MemoryID == dom || !st.Allows(u) {
					continue
				}
				trySingle(i, curTime, cost.Placement{Units: []string{u.ID}, Shares: []float64{1}})
			}
			if st.Splittable {
				if spl, ok := SplitPlacement(m, st, totalFoot, m.Units); ok && len(spl.Units) > 1 {
					trySingle(i, curTime, spl)
				}
			}
		}
		if bestStage >= 0 {
			cur.Placements[bestStage] = bestPl
			continue
		}

		// Pairwise swap fallback when no single-stage move or split
		// fits in another domain's remaining space.
		if len(t.Stages) > 24 {
			return cur, false
		}
		swapI, swapJ := -1, -1
		var swapPlI, swapPlJ cost.Placement
		var swapCost float64
		var swapEff, swapFreed int64

		for i := range t.Stages {
			if stageUses[i][dom].bytes <= 0 {
				continue
			}
			sti := t.Stages[i]
			curTimeI := stagePlacementTime(m, sti, cur.Placements[i])
			for j := range t.Stages {
				if j == i {
					continue
				}
				// Find domains outside dom where j currently holds bytes.
				stj := t.Stages[j]
				curTimeJ := stagePlacementTime(m, stj, cur.Placements[j])
				// Pick fastest allowed unit in dom for j.
				bestInDom := ""
				bestInTime := math.Inf(1)
				for _, u := range m.Units {
					if u.MemoryID == dom && stj.Allows(u) {
						if tt := stageTimeOn(m, stj, u); tt < bestInTime {
							bestInTime, bestInDom = tt, u.ID
						}
					}
				}
				if bestInDom == "" {
					continue
				}
				plJ := cost.Placement{Units: []string{bestInDom}, Shares: []float64{1}}
				useJ := placementUsage(m, stj, plJ)
				for otherDom, uo := range stageUses[j] {
					if otherDom == dom || uo.bytes <= 0 {
						continue
					}
					bestOut := ""
					bestOutTime := math.Inf(1)
					for _, u := range m.Units {
						if u.MemoryID == otherDom && sti.Allows(u) {
							if tt := stageTimeOn(m, sti, u); tt < bestOutTime {
								bestOutTime, bestOut = tt, u.ID
							}
						}
					}
					if bestOut == "" {
						continue
					}
					plI := cost.Placement{Units: []string{bestOut}, Shares: []float64{1}}
					useI := placementUsage(m, sti, plI)
					delta := map[string]int64{}
					for d, u := range stageUses[i] {
						delta[d] -= u.bytes
					}
					for d, u := range stageUses[j] {
						delta[d] -= u.bytes
					}
					for d, u := range useI {
						delta[d] += u.bytes
					}
					for d, u := range useJ {
						delta[d] += u.bytes
					}
					freed, ok := repairDeltaFits(m, used, dom, delta)
					if !ok {
						continue
					}
					eff := freed
					if eff > domOverflow {
						eff = domOverflow
					}
					c := (bestOutTime - curTimeI) + (bestInTime - curTimeJ)
					if betterRepairMove(c, eff, freed, swapI >= 0, swapCost, swapEff, swapFreed) {
						swapI, swapJ, swapPlI, swapPlJ = i, j, plI, plJ
						swapCost, swapEff, swapFreed = c, eff, freed
					}
				}
			}
		}
		if swapI < 0 {
			return cur, false
		}
		cur.Placements[swapI] = swapPlI
		cur.Placements[swapJ] = swapPlJ
	}
	return cur, cost.Evaluate(m, t, cur).Feasible
}

// stagePlacementTime is the generator-side time of a stage under an
// arbitrary placement.
func stagePlacementTime(m *device.Machine, st workload.Stage, pl cost.Placement) float64 {
	if len(pl.Units) == 1 {
		u, _ := m.Unit(pl.Units[0])
		return stageTimeOn(m, st, u)
	}
	return stageSplitTime(m, st, pl)
}

// hillClimb polishes a feasible plan: repeatedly apply the single
// best improving neighbor — moving one whole stage to another unit,
// or swapping the units of two whole stages — under the true
// objective. Split placements are left untouched (their shares are
// already the model's optimum for that shape).
func hillClimb(m *device.Machine, t workload.Task, p cost.Plan) cost.Plan {
	cur := clonePlan(p)
	curRes := cost.Evaluate(m, t, cur)
	if !curRes.Feasible {
		return p
	}
	whole := func(i int) bool { return len(cur.Placements[i].Units) == 1 }
	maxRounds := 8
	if len(t.Stages) > 24 {
		maxRounds = 3 // neighbor space grows quadratically; stay bounded
	}
	for round := 0; round < maxRounds; round++ {
		var bestPlan cost.Plan
		var bestRes cost.Result
		improved := false
		consider := func(np cost.Plan) {
			r := cost.Evaluate(m, t, np)
			if r.Feasible && r.TotalTime < curRes.TotalTime*0.999 {
				if !improved || r.TotalTime < bestRes.TotalTime {
					bestPlan, bestRes, improved = np, r, true
				}
			}
		}
		// Moves.
		for i := range t.Stages {
			if !whole(i) {
				continue
			}
			from := cur.Placements[i].Units[0]
			for _, u := range m.Units {
				if u.ID == from || !t.Stages[i].Allows(u) {
					continue
				}
				np := clonePlan(cur)
				np.Placements[i] = cost.Placement{Units: []string{u.ID}, Shares: []float64{1}}
				consider(np)
			}
		}
		// Swaps (skipped for many-stage tasks: the pair space is
		// quadratic and moves/shapes carry most of the gain there).
		for i := range t.Stages {
			if len(t.Stages) > 24 {
				break
			}
			if !whole(i) {
				continue
			}
			for j := i + 1; j < len(t.Stages); j++ {
				if !whole(j) {
					continue
				}
				ui, uj := cur.Placements[i].Units[0], cur.Placements[j].Units[0]
				if ui == uj {
					continue
				}
				ua, _ := m.Unit(ui)
				ub, _ := m.Unit(uj)
				if !t.Stages[i].Allows(ub) || !t.Stages[j].Allows(ua) {
					continue
				}
				np := clonePlan(cur)
				np.Placements[i] = cost.Placement{Units: []string{uj}, Shares: []float64{1}}
				np.Placements[j] = cost.Placement{Units: []string{ui}, Shares: []float64{1}}
				consider(np)
			}
		}
		// Shape changes: collapse a split stage onto each of its
		// units, or split a whole stage across all units. Crossing
		// between shapes is what lets the search escape valleys that
		// pure moves/swaps cannot (a collapse frees exactly the
		// domain another stage needs).
		for i := range t.Stages {
			st := t.Stages[i]
			if whole(i) {
				if st.Splittable {
					if pl, ok := SplitPlacement(m, st, t.TotalFootprint(), m.Units); ok && len(pl.Units) > 1 {
						np := clonePlan(cur)
						np.Placements[i] = pl
						consider(np)
					}
				}
				continue
			}
			for _, uid := range cur.Placements[i].Units {
				u, _ := m.Unit(uid)
				if !st.Allows(u) {
					continue
				}
				np := clonePlan(cur)
				np.Placements[i] = cost.Placement{Units: []string{uid}, Shares: []float64{1}}
				consider(np)
			}
		}
		if !improved {
			break
		}
		cur, curRes = bestPlan, bestRes
	}
	return cur
}
