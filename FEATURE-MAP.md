# Yosegi feature map

Measured against commit `d59b3ce` (`origin/main`) on 2026-12-14 with Go 1.24.11 on linux/amd64. Yosegi is a Go library plus a demonstration CLI; it has no interactive UI. Commands below run from the repository root.

## 1. Feature inventory

| Feature | How to reach it | Identifiers to inspect | Notes and defaults |
|---|---|---|---|
| Built-in planning demo | `go run ./cmd/yosegi plan` | `main`, `runPlan`, `showTo`, `planner.Solve` | Plans six bundled machine/task combinations: three Alloy-rig LLM decode cases and three whole-PC tasks. Library default `TopK` is 5. |
| Planning from local machine/task JSON | `go run ./cmd/yosegi plan -machine FILE -task FILE` | `runPlanCmd`, `readJSON`, `device.Machine`, `workload.Task` | Both flags are required. JSON decoding is strict: unknown fields, top-level `null`, and trailing data are errors. |
| Optional measured microbenchmark input | add `-bench FILE` to custom `plan` | `device.Microbench`, `Machine.ApplyMicrobench`, `Microbench.Validate` | JSON array records use `unit_id`, `compute_rate`, `sustained_rate`, `memory_bandwidth_bytes_sec`, `storage_read_bytes_sec`. Unknown unit IDs are rejected by the CLI. |
| Custom-plan display controls | `-top N`, `-spec`, `-offload` | `planner.Options` | CLI `-top` default is 3. `-spec` and `-offload` default false in custom planning. In the built-in demo, the first two LLM cases pass both options; the MoE case passes offload only. |
| JSON input templates | `go run ./cmd/yosegi template machine` or `... template task` | `writeTemplate`, `profiles.WholePC`, `profiles.TranscodeTask` | Unknown template kinds exit with usage error. Measured template sizes: machine 1698 bytes, task 493 bytes. |
| Optimality simulator CLI | `go run ./cmd/yosegi sim` | `sim.Run`, `sim.Compare`, `sim.BruteForce`, `sim.GenCase` | Hard-coded CLI invocation is `sim.Run(42, 200)`. Compares heuristic planning with exhaustive search in the documented brute-force space. |
| Cross-vendor launch/occupancy demo | `go run ./cmd/yosegi vendorcheck` | `runVendorCheck`, `vendor.Check`, `vendor.Estimate`, `vendor.FirstVendorOnly` | Tests two fixed kernel configurations across `vendor.All` (`nvidia`, `amd_cdna`, `amd_rdna`). |
| Machine model and validation | library package `device` | `device.Machine`, `Machine.Validate`, `Machine.Unit`, `Machine.Memory`, `Machine.Transfer`, `Machine.FastestStorageRead`, `Machine.ActivePower` | Models units, memory domains, storage, links, and power cap. Validation reports dangling references, duplicates, negative/non-finite values, and unknown unit kinds. |
| Thermal and power modeling | library package `device` / `cost` | `Unit.EffectiveRate`, `Unit.ThermalTauSec`, `Machine.PowerCapW` | Short work uses peak rate; longer work blends toward `SustainedRate` after the thermal time constant. Power caps throttle rather than forbid execution. |
| Machine/task configuration identity | library methods | `Machine.Signature`, `Task.Signature` | Tuner records apply only when both signatures match. Hardware or measured-rate changes invalidate the machine signature. |
| Task/stage model and validation | library package `workload` | `workload.Task`, `workload.Stage`, `Task.Validate`, `Stage.Allows`, `Stage.StreamedBytes` | Stages carry compute, memory traffic, I/O, footprint, expert bytes, activation, splitting, cacheability, and allowed unit kinds. |
| Reduction ladder | planner no-fit path and library model | `workload.Reduction`, `Task.ApplyReduction`, `quantReductions` | Reductions are never silently applied. No-fit reporting tests them and suggests only reductions that fit. |
| Speculative execution model | library and planner options | `workload.SpecCapability`, `ExpectedStepsPerCycle`, `SpecSpeedup`, `cost.SpecChoice` | Acceptance is a measured probability in `[0,1]`. The cost model reports predicted losses instead of assuming speculation helps. |
| LLM workload construction | library package `workload` | `ModelSpec.DecodeTask`, `ModelSpec.PrefillTask`, `ModelSpec.WeightsBytes`, `ModelSpec.KVBytesPerToken` | Decode creates one stage per layer and repeats per generated token. Prefill scales compute by prompt tokens and models prefix caching. |
| Cost evaluation | library package `cost` | `cost.Evaluate`, `cost.Result`, `cost.StageBreakdown`, `cost.SortedReasons` | Predicts total/per-repeat time, throughput, energy, peak power, bottlenecks, feasibility reasons, and modeling notes. These are model predictions, not hardware measurements. |
| Concurrent-task interference | library package `cost` | `cost.Instance`, `cost.ConcurrentResult`, `cost.EvaluateConcurrent` | First-order interference model: memory-bandwidth sharing by demand proportion plus uniform power derating. |
| Plan representation | library package `cost` | `cost.Plan`, `cost.Placement`, `Plan.ID`, `Plan.Complexity`, `Plan.Validate` | One placement per stage. Split shares must sum to 1 within `1e-6`; complexity is used for tie-breaking. |
| Heuristic planning | library package `planner` | `planner.Solve`, `planner.Options`, `planner.Outcome`, `planner.NoFitReport` | Candidate generation + exact cost evaluation + repair/local search. Not a proven optimizer. |
| Throughput-proportional split construction | library package `planner` | `SplitPlacement` | Shares follow measured per-stage throughput and are capped by memory capacity; they do not follow raw memory size. |
| Online tuning framework | library package `tuner` | `tuner.Runner`, `Tune`, `PickWinner`, `Store.Commit`, `Store.Lookup` | The host application implements `Runner.Measure`; the tuner never executes work itself. Ties within 1% prefer lower-complexity plans. |
| Tuning persistence | library package `tuner` | `tuner.Store`, `LoadStore`, `Store.Save`, `tuner.Record` | JSON store is strict and saved atomically by write-then-rename. Corrupt or semantically invalid records are rejected at load. |
| Planner-vs-brute-force verification | library package `sim` | `BruteForce`, `Compare`, `Run`, `GenCase` | Brute force covers whole-stage assignments and all-unit splits for splittable stages; speculation and offload variants are outside that space. |
| Vendor hardware profiles | library package `vendor` | `vendor.ID`, `vendor.Profile`, `Lookup`, `VendorIDs`, `vendor.All` | Three architecture families are built in: NVIDIA Hopper, AMD CDNA3, AMD RDNA3. |
| Kernel launch feasibility | library package `vendor` | `KernelConfig`, `KernelConfig.SharedMemBytes`, `Check`, `Feasibility` | Checks hard per-block limits for shared memory/LDS, threads, and registers. Invalid or overflowing configurations return errors. |
| Kernel occupancy estimation | library package `vendor` | `Estimate`, `Occupancy`, `CrossVendorOccupancy` | Occupancy is per compute unit and can be limited by registers, shared memory, or warp/wavefront slots. |
| Cross-vendor asymmetry helpers | library package `vendor` | `CrossVendorFeasibility`, `FirstVendorOnly`, `OccupancyGap`, `BlockDimWarnings` | Identifies configurations launchable on one vendor but not another and reports occupancy gaps/warnings. |
| Reference machine profiles | library package `profiles` | `AlloyRig`, `WholePC` | `AlloyRig` has 4 units; `WholePC` has 4 units. Bandwidth/VRAM figures in `AlloyRig` are investigation measurements; compute rates are nominal estimates pending microbenchmark replacement. |
| Reference task/model profiles | library package `profiles` | `LLM14B`, `LLM32B`, `MoE35B`, `TranscodeTask`, `ScanTask`, `CompileTask` | Bundled examples cover dense LLM capacity splitting, MoE offload, transcode, dataset scan, and CPU-only builds. |

## 2. Core flows to first success

### A. Fastest successful planner output — measured, 1 shell command

```sh
go run ./cmd/yosegi plan
```

Measured result on this checkout: exit 0. The first output block begins:

```text
== llama-14b-q4km/decode on alloy-rig
   #1 3.9307 s total (0.0307 s/repeat, 32.56 repeats/s) bottleneck=memory complexity=0
```

The command also produced plans for `llama-32b-q4km/decode`, `qwen-35b-a3b-q4km/decode`, `build`, `transcode-4k`, and `dataset-scan`. These times are cost-model predictions.

### B. Template-based custom planning — measured, 3 shell commands with unedited templates

```sh
go run ./cmd/yosegi template machine > /tmp/my-pc.json
go run ./cmd/yosegi template task > /tmp/my-task.json
go run ./cmd/yosegi plan -machine /tmp/my-pc.json -task /tmp/my-task.json
```

Measured result: exit 0; first output:

```text
== transcode-4k on whole-pc
   #1 63.7500 s total (0.1062 s/repeat, 9.41 repeats/s) bottleneck=compute complexity=0
```

For genuinely personalized input, add two edit-and-save operations (one for each JSON file): **5 user operations by design count**. Adding microbenchmarks is another file creation/edit plus the `-bench` flag; that path was code-inspected but not interactively measured here.

### C. Library planning — measured, 4 API calls after imports

```go
m := profiles.AlloyRig()
task := profiles.LLM14B().DecodeTask(128)
out := planner.Solve(&m, task, planner.Options{TopK: 3})
// inspect out.Top / out.NoFit
```

Measured with a temporary program outside the repository: `top=3 nofit=false first=3.9307`. The four productive API calls are `AlloyRig`, `LLM14B`, `DecodeTask`, and `Solve`.

### D. Simulator statistics — measured, 1 shell command

```sh
go run ./cmd/yosegi sim
```

Measured output on this checkout:

```text
simulator: 200 cases, 142 compared
  agreement with brute-force optimum: 85.2%
  mean gap 0.0004, p95 gap 0.0022, max gap 0.0098
  planner better (richer shapes): 6, both no-fit: 58, planner-only: 0, brute-only: 0
```

Note: `README.md` and the comment in `sim/sim_test.go` still report older measured values (83.7% agreement, mean gap 0.84%, p95 0.61%, worst about 70%). The current test thresholds are lower bounds/upper bounds rather than exact pins, and the current run above is newer measured output. This map does not modify those documents.

### E. Vendor-check demo — measured, 1 shell command

```sh
go run ./cmd/yosegi vendorcheck
```

Measured results:

- small `32x32x32`, 2 stages, 4 warps: launchable on all three vendor profiles; occupancy 50% NVIDIA, 100% AMD CDNA, 100% AMD RDNA.
- Hopper-tuned `128x128x64`, 4 stages, 8 warps: launchable on NVIDIA at 12% occupancy; not launchable on either AMD profile because shared memory required `131072` bytes exceeds their `65536`-byte per-block limit.

## 3. Limits and constants

### Planner/search constants

| Constant or limit | Effective value | Where verified |
|---|---:|---|
| Library `planner.Options.TopK` default | 5 | `Options.defaults` |
| CLI `-top` default | 3 | `runPlanCmd` |
| Library `planner.Options.MaxSplit` default | 4 units | `Options.defaults` |
| Plan-ranking tie band | within 1% of total time, then lower `Plan.Complexity` | `rank` |
| Maximum no-fit reduction suggestions | 2 | `rank` |
| Infeasible candidates repaired | 6 normally; 10 when stage count is at most 24 | `rank` |
| Multi-start local-search starts | at most 3 distinct feasible shapes | `rank` |
| Hill-climb rounds | 8 normally; 3 when stage count exceeds 24 | `hillClimb` |
| Hill-climb improvement threshold | strictly better than `0.999 × current time` | `hillClimb` |
| Speculation depths tried | `{1,2,3,5,8}`, capped by `SpecCapability.MaxDepth` | `specVariants` |
| Speculation base-shape bound | first 3 distinct base shapes | `specVariants` |
| Split-share validation tolerance | sum within `1e-6` of 1 | `Plan.Validate` |

### Model/input validation limits

- `Task.Repeats` must be at least 1 (`Task.Validate`).
- `active_expert_ratio`, `cacheable`, task `cache_hit_rate`, and speculative `acceptance` must be in `[0,1]` (`Task.Validate`).
- Compute, memory bytes, I/O bytes, footprints, activation, expert bytes, and draft footprint must be non-negative; finite-number checks reject NaN/Inf where applicable (`Task.Validate`).
- Unit kinds are exactly `cpu-performance`, `cpu-efficiency`, `cpu`, and `gpu` (`device.UnitKind`).
- Missing inter-memory links fall back to `device.DefaultLinkRate = 8e9` bytes/sec.
- When a machine models no storage, stage I/O uses a conservative fallback of `5e8` bytes/sec in `cost.Evaluate`.
- `SpecCapability.MaxDepth` may be 0; the planner then tries no positive depth. Negative depth is invalid.
- Tuner measurement states are `done`, `failed`, and `skipped`; a usable `done` measurement needs positive finite seconds or throughput (`measurementProblems`).

### LLM constants

| Table | Entries |
|---|---|
| `QuantBPW` | `F16` 16, `Q8_0` 8.5, `Q6_K` 6.59, `Q5_K_M` 5.69, `Q4_K_M` 4.85, `Q4_K_S` 4.37, `Q3_K_M` 3.91, `Q2_K` 3.35 bits/weight |
| `KVBytesPerElement` | `f16` 2.0, `q8_0` 1.0625, `q4_0` 0.5625 bytes/element |
| Prefill cacheable fraction | 0.95 (`ModelSpec.PrefillTask`) |
| Unknown quant fallback | 4.85 bits/weight (`ModelSpec.WeightsBytes`) |
| Unknown KV type fallback | 1.0625 bytes/element (`ModelSpec.KVBytesPerToken`) |

### Vendor hardware constants

| Vendor profile | Warp/wavefront | Max shared memory per block | Max threads/block | Max regs/thread | Registers/unit | Shared memory/unit | Max warps/unit | BF16 matrix |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `nvidia` H100/Hopper | 32 | 227 KiB | 1024 | 255 | 65536 slots | 228 KiB | 64 | yes |
| `amd_cdna` MI300X/CDNA3 | 64 | 64 KiB | 1024 | 256 | 131072 slots | 64 KiB | 32 | yes |
| `amd_rdna` RX 7900 XTX/RDNA3 | 32 | 64 KiB | 1024 | 256 | 98304 slots | 64 KiB | 32 | no |

### Bundled machine/profile constants

| Profile | Units and memory domains | Storage/link/power facts |
|---|---|---|
| `profiles.AlloyRig` | `a2000` 12 GiB VRAM at 288 GB/s; `rx6400` 4 GiB at 128 GB/s; `a310` 4 GiB at 124 GB/s; `cpu` with 16 GiB RAM at 45 GB/s | NVMe read/write 3.5/3.0 GB/s. GPU↔RAM links: A2000 25 GB/s, RX6400 12 GB/s, A310 12 GB/s. No whole-machine power cap (`0`). |
| `profiles.WholePC` | `cpu-p`, `cpu-e`, `igpu` share 64 GiB RAM at 90 GB/s; `gpu0` has 16 GiB VRAM at 900 GB/s | NVMe read/write 7/6 GB/s. GPU↔RAM link 50 GB/s. Power cap 450 W. |
| `profiles.LLM14B` | 14B params, 40 layers, context 4096, `Q4_K_M`, KV `q8_0` | About 8.5 GB weights in profile comments. |
| `profiles.LLM32B` | 32B params, 64 layers, context 4096, `Q4_K_M`, KV `q8_0` | About 19 GB weights in profile comments; intentionally exceeds A2000-only capacity. |
| `profiles.MoE35B` | 35B params, 48 layers, expert fraction 0.85, active expert ratio 0.03 | About 21 GB total and about 3B active per token in profile comments. |

### Simulator-generation bounds and pinned regression thresholds

`sim.GenCase` creates 2–3 units, 3–6 stages, 1–20 repeats, two memory domains, and optional I/O. Memory capacities are drawn as 2–15 GiB for `mem-a` and 4–31 GiB for `mem-b`. These are generation bounds, not user-facing hard limits.

`TestPlannerOptimalityGap` currently requires at least 100 comparable cases, agreement at least 0.837, mean gap at most 0.0084, p95 gap at most 0.0061, max gap at most 0.05, and zero brute-only cases.

### Known measurement limit

Energy under speculation is explicitly a lower bound because draft-pass energy is not charged. Real-GPU validation is absent in this repository. Device rates in bundled profiles are a mix of investigation measurements and nominal estimates; all plan times are model predictions until `tuner.Runner` measurements are supplied by a host application. This remains **unverified on live hardware**.

## 4. How to re-check this map

Run from the repository root with Go 1.24 or newer:

```sh
# Full test suite
go test ./...

# Built-in planner path (section 2A)
go run ./cmd/yosegi plan

# Simulator values (section 2D)
go run ./cmd/yosegi sim

# Vendor-check values (section 2E)
go run ./cmd/yosegi vendorcheck

# Template path (section 2B)
go run ./cmd/yosegi template machine > /tmp/my-pc.json
go run ./cmd/yosegi template task > /tmp/my-task.json
go run ./cmd/yosegi plan -machine /tmp/my-pc.json -task /tmp/my-task.json
```

Useful identifier checks:

```sh
rg 'func Solve|type Options|func SplitPlacement' planner
rg 'func Evaluate|func EvaluateConcurrent|func \(p Plan\) (ID|Complexity|Validate)' cost
rg 'func \(m \*?Machine\) (Validate|Signature|ApplyMicrobench|Transfer)' device
rg 'func \(m ModelSpec\) (DecodeTask|PrefillTask|WeightsBytes|KVBytesPerToken)' workload
rg 'func (LoadStore|Tune|PickWinner)|type Runner' tuner
rg 'func (BruteForce|Compare|Run|GenCase)' sim
rg 'func (Check|Estimate|FirstVendorOnly|OccupancyGap|VendorIDs)' vendor
rg 'case "plan"|case "template"|case "sim"|case "vendorcheck"' cmd/yosegi/main.go
```

If outputs change, update this map only after confirming whether the change is intentional and whether existing docs/tests were already stale. Do not infer hardware measurements from planner output: the CLI exercises the cost model.
