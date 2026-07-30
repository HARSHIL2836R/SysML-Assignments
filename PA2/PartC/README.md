# Part C - Additional Optimization Beyond Basic Tiling

This part adds a more advanced kernel on top of tiled shared memory:
- Baseline tiled kernel (`mode=0`)
- Advanced register-tiled kernel (`mode=1`) with 1x4 outputs/thread

Code file: [partC_advanced.cu](partC_advanced.cu)

---

## Step-by-step changes performed (reproducible)

### Step 1: Create Part-C source with reusable infra
- Created `partC_advanced.cu`.
- Added common utilities:
  - `CUDA_CHECK(...)`
  - random init
  - correctness check
  - CPU reference kernel
  - `Metrics` struct

Why:
- Needed for reliable benchmarking and correctness verification.

---

### Step 2: Add baseline tiled kernel (`baseline_tiled`)
- Implemented `baseline_tiled<TILE>(...)` using shared-memory tiles:
  - `As[TILE][TILE]`
  - `Bs[TILE][TILE]`
- Added tile loop and synchronization barriers.

Why:
- Serves as Part-C baseline for speedup comparison.

---

### Step 3: Add advanced kernel (`reg_tiled_1x4`)
- Implemented `reg_tiled_1x4<TILE, VEC>(...)` with `VEC=4` outputs/thread.
- Optimization used:
  1. Shared-memory tile reuse
  2. Register accumulators: `float acc[4]`
  3. One loaded `A` value reused across 4 output accumulations
  4. Shared-memory B tile with padding (`+1`) to reduce bank-conflict risk
  5. Unroll hints on inner loops

Why:
- This matches assignment Part-C direction: reduce memory overhead and increase compute per thread.

---

### Step 4: Add mode-based launcher (`run_mode`)
- Added one host function to run either:
  - `mode=0` baseline tiled
  - `mode=1` advanced register tiled
- Includes:
  - device alloc/copies
  - kernel event timing
  - D2H copy and TFLOP/s computation

Why:
- Keeps benchmark method identical for fair comparison.

---

### Step 5: Add Part-C benchmark `main(...)`
- Added args:
  - `N` (default 1024)
  - `doCheck` (default 1)
- Workflow:
  1. Generate random `A/B`
  2. Optional CPU reference
  3. Run baseline mode
  4. Run advanced mode
  5. Print both metrics and speedup

Why:
- Assignment asks to explore additional optimizations and compare with previous kernels.

---

## Build and run

From `PA2/PartC`:

```bash
nvcc -O3 -o partC partC_advanced.cu
./partC 1024 1
```

Arguments:
- `N`
- `doCheck` (`1` compare with CPU, `0` skip)

---

## How to reproduce this Part-C from scratch manually

1. Start from your Part-B tiled 1x1 kernel.
2. Keep tile loop and shared-memory structure.
3. Change per-thread work from 1 output to 4 outputs (`acc[4]`).
4. Adjust grid x-dimension by factor `VEC`.
5. Add coalesced B loads for 4 neighboring columns/thread.
6. Keep strict bounds checks on each output write.
7. Benchmark baseline and optimized kernels under the same input and timing setup.
8. Report speedup and TFLOP/s gains.

This sequence reproduces exactly what was implemented in `partC_advanced.cu`.
