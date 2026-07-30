# Part A - CPU vs GPU vs cuBLAS Matmul

This part implements the four required variants from the assignment:
1. CPU naive triple-loop
2. GPU naive kernel (non-coalesced baseline)
3. GPU coalesced kernel
4. cuBLAS `cublasSgemm`

Code file: [partA_matmul.cu](partA_matmul.cu)

---

## Step-by-step changes performed (reproducible)

### Step 1: Create CUDA source skeleton
- Created `partA_matmul.cu` with C++ + CUDA includes:
  - `cuda_runtime.h`
  - `cublas_v2.h`
  - timing and STL headers
- Added two safety macros:
  - `CUDA_CHECK(...)`
  - `CUBLAS_CHECK(...)`

Why:
- Assignment requires GPU implementations and cuBLAS.
- Safety macros make failures visible during lab/debugging.

---

### Step 2: Add utility + metrics layer
- Added `Metrics` struct containing:
  - `total_ms`
  - `kernel_ms`
  - `tflops`
- Added utility functions:
  - `fill_random(...)`
  - `almost_equal(...)`

Why:
- Assignment asks for timing and TFLOP/s comparison.
- Correctness checks are necessary before performance comparison.

---

### Step 3: Implement CPU naive reference
- Added `cpu_naive(...)` with exact triple-loop matrix multiplication:
  - loops over `i, j, k`
  - writes `C[i*N + j]`

Why:
- Assignment explicitly asks for naive CPU baseline.
- Also used as reference output for correctness checks.

---

### Step 4: Implement GPU naive kernel
- Added `__global__ void matmul_naive_noncoalesced(...)`
- Used standard 2D indexing:
  - `row = blockIdx.y * blockDim.y + threadIdx.y`
  - `col = blockIdx.x * blockDim.x + threadIdx.x`
- Added bounds check and inner `k` accumulation.

Why:
- This is the direct GPU baseline required by Part A.

---

### Step 5: Implement GPU coalesced kernel
- Added `__global__ void matmul_coalesced(...)`
- Kept 2D thread mapping aligned with row-major indexing.
- Added loop unroll hint (`#pragma unroll 4`) in inner loop.

Why:
- Assignment asks for improved global-memory access behavior.

---

### Step 6: Add GPU launcher + event timing
- Added `run_gpu_kernel(...)` to:
  - allocate/copy device buffers
  - launch either naive or coalesced kernel
  - record kernel time with CUDA events
  - copy back result
  - compute TFLOP/s using $2N^3$
- Used assignment-required block shape:
  - `dim3 block(32, 32)`

Why:
- Required for kernel-time graph and throughput graph.

---

### Step 7: Add cuBLAS implementation
- Added `run_cublas(...)` with:
  - `cublasCreate(...)`
  - `cublasSgemm(...)`
  - swapped operands (`d_B`, `d_A`) to match row-major interpretation
  - CUDA event timing

Why:
- Assignment requires optimized library kernel baseline.

---

### Step 8: Add benchmark driver in `main(...)`
- Added command-line args:
  - `minN` (default 1024)
  - `maxN` (default 4096)
  - `runCPU` (1/0)
- For each `N *= 2`, run all variants and print metrics.
- If CPU enabled, verify all GPU outputs against CPU output.

Why:
- Assignment asks for size sweep and comparison plots.

---

## Build and run

From `PA2/PartA`:

```bash
nvcc -O3 -o partA partA_matmul.cu -lcublas
./partA
```

Custom range:

```bash
./partA 1024 8192 1
```

Where args are:
- `minN`
- `maxN`
- `runCPU` (`1` run CPU baseline, `0` skip CPU)

---

## Output interpretation

Each run prints:
- total program time (`total_ms`)
- GPU kernel-only time (`kernel_ms`)
- TFLOP/s

Use these logs to generate the 3 Part-A graphs.
