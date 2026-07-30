# PA3 Part A – MLP Forward Pass: CUDA Optimizations

## Overview

This part implements the forward pass of a two-layer MLP in three ways:

1. **Batched CUDA** (`mlp_batched.cu`) – all `B=32` samples processed
   together using custom matmul + ReLU kernels, no streams.
2. **Streaming CUDA** (`mlp_streams.cu`) – batch split into 4 sub-batches
   of 8, each processed on a separate CUDA stream for concurrency.
3. **PyTorch** (`mlp_pytorch.py`) – reference implementation using
   `nn.Linear` + `nn.ReLU`, timed with CUDA events.

The MLP computes:

```
Y  =  ReLU( X  @  W1^T )        X  : (B, N)
Z  =        Y  @  W2^T           W1 : (N, N),  W2 : (N, N)
```

Batch size `B = 32` is fixed throughout.  
Hidden dimension `N` is swept: 32, 64, 128, 256, 512, 1 K, 2 K, 4 K, 8 K, 16 K, 32 K.  
All programs write a two-column CSV (`N,time_ms`) to stdout.

---

## Files

| File | Purpose |
|------|---------|
| `mlp_batched.cu`  | Custom CUDA – full batch, no streams |
| `mlp_streams.cu`  | Custom CUDA – 4 streams, overlapped execution |
| `mlp_pytorch.py`  | PyTorch nn.Module reference benchmark |
| `plot_results.py` | Overlays the three CSV files into one plot |
| `README.md`       | This file |

---

## Prerequisites

| Tool | Version used |
|------|-------------|
| CUDA Toolkit | ≥ 11.0 |
| `nvcc` | ≥ 11.0 |
| Python | ≥ 3.10 |
| PyTorch | ≥ 2.0 (with CUDA) |
| matplotlib | ≥ 3.5 |

---

## Design Choices

### 1. Memory layout (row-major)

All matrices are stored in **row-major (C) order**, consistent with
standard C arrays and with PyTorch's default `contiguous()` tensors.

- Input `X` : shape `(B, N)` → element `X[b][n]` at offset `b*N + n`
- Weight `W` : shape `(N, N)` → element `W[i][j]` at offset `i*N + j`

This mirrors `nn.Linear(N, N, bias=False)` whose weight matrix has shape
`(out_features, in_features)` and whose forward pass computes
`output = input @ weight.T`.

### 2. `matmul_kernel` – C = A · B^T

```
C[row][col] = Σ_k  A[row][k] * B[col][k]
```

- **Why B^T instead of B?**  
  PyTorch's `nn.Linear` stores weights as `(out, in)`.  Transposing it at
  call-time (by swapping the index inside the dot product) avoids an extra
  memory copy.
- **Thread mapping**: each CUDA thread computes exactly one output
  element `C[row][col]`.  This is the canonical "one output element per
  thread" pattern.
- **Block size = 16 × 16 = 256 threads**.  This fills a full warp-multiple
  block, maximises occupancy on most architectures, and the 16-byte tile
  aligns well with cache lines.
- The naive accumulation loop (`for k`) is intentionally simple so the
  focus stays on the streaming and benchmarking aspects.  A tiled shared-
  memory version (like PA2 PartB) or `cublasSgemm` would be the next
  optimisation step (see § Advanced optimisations below).

### 3. `relu_kernel` – in-place, 1-D thread layout

A 1-D kernel with 256 threads per block iterates over the flat
`B * N` buffer.  ReLU has no data dependencies between elements, so
a 1-D map is sufficient and generates coalesced global memory accesses.

### 4. Timing methodology – CUDA Events

The CUDA Events API (`cudaEventRecord` / `cudaEventElapsedTime`) measures
GPU-side elapsed time in milliseconds with sub-microsecond resolution,
independent of CPU-side scheduling jitter.

```
cudaEventRecord(start)   ← placed immediately before first kernel
  kernel1<<<...>>>
  kernel2<<<...>>>
  kernel3<<<...>>>
cudaEventRecord(stop)
cudaEventSynchronize(stop)
cudaEventElapsedTime(&ms, start, stop)
```

H2D memory transfers are **excluded** from the timed region because the
assignment asks for "total GPU kernel execution time".

### 5. Streaming strategy

`NUM_STREAMS = 4` is chosen so that `B / NUM_STREAMS = 8`, an integer
that evenly divides the batch.  Four streams is also the typical number
that fills the CUDA hardware queue (SM work queues on most GPUs can
hold 4–32 concurrent streams).

Each stream receives a **disjoint slice** of the input/output buffers:

```
stream 0 → d_X[0  …  7, :]  ,  d_Y[0  …  7, :]  ,  d_Z[0  …  7, :]
stream 1 → d_X[8  … 15, :]  ,  ...
stream 2 → d_X[16 … 23, :]
stream 3 → d_X[24 … 31, :]
```

Weight matrices `d_W1` and `d_W2` are **shared** across all streams
(read-only), so no data races occur.

A `cudaDeviceSynchronize()` before timing ensures H2D copies are complete
before any stream kernel reads device memory.  A second
`cudaDeviceSynchronize()` after all stream launches waits for the last
stream to finish before the stop event is stamped.

### 6. OOM handling

For very large `N` (e.g. 32 K), the two weight matrices each occupy
`32768² × 4 ≈ 4 GB`.  The code detects `cudaMalloc` failures, prints a
warning to `stderr`, and skips that `N` rather than crashing.

---

## Step-by-step Reproduction

### Step 1 – Implement `matmul_kernel`

1. Open `mlp_batched.cu`.
2. Define `#define TILE 16`.
3. Write the `__global__ void matmul_kernel(...)` function with the
   2-D thread → output-element mapping shown above.
4. The inner loop accumulates `A[row*K+k] * B[col*K+k]` (the B-transposed
   dot product).
5. Guard with `if (row < M && col < N)` to handle non-tile-multiple sizes.

### Step 2 – Implement `relu_kernel`

1. Write `__global__ void relu_kernel(float* x, int n)`.
2. Compute global index `i = blockIdx.x * blockDim.x + threadIdx.x`.
3. Apply `x[i] = x[i] > 0 ? x[i] : 0` guarded by `if (i < n)`.

### Step 3 – Host setup and random initialisation

1. Fix `B = 32`.
2. Declare `N_list[]` = `{32, 64, 128, ..., 32768}`.
3. Use the LCG `fill_rand` utility (deterministic seed) to initialise host
   arrays `h_X`, `h_W1`, `h_W2`.
4. Use `size_t` (not `int`) for byte-count variables to avoid 32-bit
   overflow for large `N`.

### Step 4 – CUDA allocation with OOM guard

For each `N`:

```c
int ok = 1;
ok &= (cudaMalloc(&d_X,  x_sz) == cudaSuccess);
ok &= (cudaMalloc(&d_W1, w_sz) == cudaSuccess);
/* ... */
if (!ok) { /* free whatever was allocated, call cudaGetLastError(), continue */ }
```

`cudaGetLastError()` clears the sticky error so the next iteration works.

### Step 5 – Launch configuration

```c
dim3 blk(TILE, TILE);                             // 16×16 = 256 threads
dim3 grd((N+TILE-1)/TILE, (B+TILE-1)/TILE);       // covers N cols, B rows
int relu_blks = ((B*N) + 255) / 256;
```

### Step 6 – Timed kernel sequence

```c
cudaEventRecord(ev_start);
matmul_kernel<<<grd, blk>>>(d_X, d_W1, d_Y, B, N, N);   // FC1
relu_kernel  <<<relu_blks, 256>>>(d_Y, B * N);            // ReLU
matmul_kernel<<<grd, blk>>>(d_Y, d_W2, d_Z, B, N, N);   // FC2
cudaEventRecord(ev_stop);
cudaEventSynchronize(ev_stop);
cudaEventElapsedTime(&ms, ev_start, ev_stop);
```

### Step 7 – Add streaming (mlp_streams.cu)

1. Copy `mlp_batched.cu` to `mlp_streams.cu`.
2. Add `#define NUM_STREAMS 4` and compute `BSUB = B / NUM_STREAMS = 8`.
3. Create four streams before the `N` loop:
   ```c
   cudaStream_t streams[NUM_STREAMS];
   for (int s = 0; s < NUM_STREAMS; ++s)
       cudaStreamCreate(&streams[s]);
   ```
4. After H2D copies, call `cudaDeviceSynchronize()` to guarantee writes
   are visible before any non-default-stream kernel reads them.
5. Record `ev_start` in the default stream (device is now idle).
6. In a `for s = 0..3` loop, compute the pointer offset
   `off = s * BSUB * N` and pass `streams[s]` as the fourth
   chevron argument:
   ```c
   matmul_kernel<<<grd, blk, 0, streams[s]>>>(dX_s, d_W1, dY_s, BSUB, N, N);
   relu_kernel  <<<relu_blks, relu_thr, 0, streams[s]>>>(dY_s, BSUB * N);
   matmul_kernel<<<grd, blk, 0, streams[s]>>>(dY_s, d_W2, dZ_s, BSUB, N, N);
   ```
7. After all stream launches: `cudaDeviceSynchronize()`, then record and
   synchronize `ev_stop`.
8. Destroy streams after the `N` loop.

### Step 8 – PyTorch benchmark (mlp_pytorch.py)

1. Define `class MLP(nn.Module)` with two `nn.Linear(N, N, bias=False)`
   layers separated by `nn.ReLU()`.
2. Move model and input to `device = torch.device("cuda")`.
3. Run `NUM_WARMUP = 5` un-timed passes to warm up JIT compilation
   and CUDA caches.
4. Repeat `NUM_MEASURE = 20` timed passes using `torch.cuda.Event`:
   ```python
   ev_start.record(); _ = model(x); ev_stop.record()
   torch.cuda.synchronize()
   total_ms += ev_start.elapsed_time(ev_stop)
   ```
5. Report `total_ms / NUM_MEASURE`.

### Step 9 – Plot (plot_results.py)

1. Read the three CSV files with `csv.DictReader`.
2. Plot each as a line with log-log axes:
   ```python
   plt.xscale("log", base=2)
   plt.yscale("log")
   ```
3. Save to `mlp_timing.png`.

---

## Compiling and Running

```bash
# Compile
nvcc -O2 -o mlp_batched  mlp_batched.cu
nvcc -O2 -o mlp_streams  mlp_streams.cu

# Run and capture CSVs
./mlp_batched  > batched_results.csv
./mlp_streams  > streams_results.csv
python mlp_pytorch.py > pytorch_results.csv

# Plot
python plot_results.py
```

The output `mlp_timing.png` shows kernel time (ms) on the y-axis versus
hidden dimension N on the x-axis, both on logarithmic scales.

---

## Advanced Optimisations (optional, to approach PyTorch performance)

### Tiled shared-memory matmul

Replace the global-memory accumulation loop with a tiled version that
loads `TILE × TILE` sub-blocks of A and B into `__shared__` memory.
This cuts global memory traffic by a factor of `TILE = 16×`.

### cuBLAS SGEMM

```c
#include <cublas_v2.h>
cublasHandle_t handle;
cublasCreate(&handle);

float alpha = 1.0f, beta = 0.0f;
// cuBLAS is column-major: pass (N,B) for the transpose trick
cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
            N, B, N,
            &alpha, d_W1, N, d_X, N,
            &beta,  d_Y,  N);
```

cuBLAS uses hardware-optimised WMMA/tensor-core paths and is typically
within 5–10 % of PyTorch for square matrices.

---

## Expected Results Discussion

| N range | Dominant factor |
|---------|----------------|
| N ≤ 256 | Kernel launch overhead dominates; all three are similar (< 0.1 ms) |
| 256 – 2 K | Compute bound; naive kernel grows as O(N²·B) |
| N ≥ 4 K | Memory bandwidth for large weight matrices becomes limiting |

**Batched vs Streaming**: for small N the stream overhead may make streaming
_slower_.  For compute-bound medium N (512–4096) the 4-stream overlap can
hide latency and achieve ~1.5–2× speedup if the GPU has enough SM resources
to run 4 independent workloads simultaneously.

**CUDA vs PyTorch**: PyTorch uses cuBLAS internally, achieving near-peak
FLOP/s.  The naive kernel is typically 5–20× slower at large N.  A tiled
or cuBLAS version closes this gap to < 2×.
