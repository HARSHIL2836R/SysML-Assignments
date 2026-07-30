# Part B - Shared Memory Tiling Variants

This part implements the assignment’s tiling optimizations in three variants.

Code file: [partB_tiling.cu](partB_tiling.cu)

Modes implemented:
- `mode=1`: Classic tiled, 1 output element/thread
- `mode=2`: Row-vector style, multiple outputs/thread (row direction)
- `mode=3`: Column-vector style, multiple outputs/thread (column direction)

---

## Step-by-step changes performed (reproducible)

### Step 1: Create Part-B CUDA source and base utilities
- Created `partB_tiling.cu`.
- Added:
  - `CUDA_CHECK(...)`
  - `Metrics` struct
  - `fill_random(...)`
  - `almost_equal(...)`
  - `cpu_naive(...)` reference

Why:
- Needed for correctness and benchmark comparisons.

---

### Step 2: Implement tiled variant 1 (`tiled_1x1`)
- Added template kernel `tiled_1x1<TILE>(...)`.
- Added two shared memory tiles:
  - `As[TILE][TILE]`
  - `Bs[TILE][TILE]`
- Implemented tile loop over `t = 0..ceil(N/TILE)-1`.
- Added boundary-safe tile loads and two `__syncthreads()`.

Why:
- This is the standard tiled shared-memory version discussed in class.

---

### Step 3: Implement tiled variant 2 (`tiled_rowvec`)
- Added template kernel `tiled_rowvec<TILE, VEC>(...)`.
- Each thread computes `VEC` outputs in row direction.
- Shared memory layout:
  - `As[TILE][TILE]`
  - `Bs[TILE][TILE*VEC]`
- Added `acc[VEC]` register array per thread.

Why:
- Matches assignment requirement: each thread loads one `A` and multiple `B` row elements; computes multiple `C` elements.

---

### Step 4: Implement tiled variant 3 (`tiled_colvec`)
- Added template kernel `tiled_colvec<TILE, VEC>(...)`.
- Each thread computes `VEC` outputs in column direction.
- Shared memory layout:
  - `As[TILE*VEC][TILE]`
  - `Bs[TILE][TILE]`
- Added per-thread register accumulators `acc[VEC]`.

Why:
- Matches assignment requirement: each thread loads multiple contiguous `A` values and one `B` value; computes multiple outputs.

---

### Step 5: Add execution wrapper `run_variant(...)`
- Added a host wrapper that:
  - allocates and transfers `A/B/C`
  - launches selected mode (`1/2/3`)
  - measures kernel time via CUDA events
  - copies result back and computes TFLOP/s

Why:
- Needed to compare all tiling variants for Part-B plots.

---

### Step 6: Add mode-driven `main(...)`
- Added arguments:
  - `N` (default 1024)
  - `mode` (default 1)
  - `doCheck` (default 1)
- `doCheck=1` computes CPU reference for correctness.
- Prints runtime and TFLOP/s.

Why:
- Enables fast exam testing for each kernel style.

---

## Build and run

From `PA2/PartB`:

```bash
nvcc -O3 -o partB partB_tiling.cu
```

Run classic tiled:

```bash
./partB 1024 1 1
```

Run row-vector variant:

```bash
./partB 1024 2 1
```

Run column-vector variant:

```bash
./partB 1024 3 1
```

Arguments:
- `N`
- `mode` (`1`,`2`,`3`)
- `doCheck` (`1` compare with CPU, `0` skip)

---

## Notes for extending tile size

- Current code uses `TILE=16` in wrappers for stable shared-memory use.
- To test tile-size impact (required in assignment), duplicate launch branches and switch `TILE` to `32`.
- Keep eye on occupancy and shared memory limits while changing `TILE` and `VEC`.
