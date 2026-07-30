# PA2 Lab Exam Guide: Optimizing Matrix Multiplication in CUDA

This guide is made for **exam coding speed**.
Use it as:
1. Concept refresher
2. CUDA syntax cheat sheet
3. Part-wise PA2 implementation plan
4. **4 likely lab-question code templates**

---

## 1) What the assignment wants (in one page)

Your PA2 has 3 parts:

- **Part A**: Compare CPU vs GPU matmul using:
  - CPU naive triple loop
  - GPU naive kernel (non-coalesced access)
  - GPU coalesced kernel
  - cuBLAS (`cublasSgemm`)
- **Part B**: Optimize with **tiling + shared memory** and compare performance.
- **Part C**: Try extra optimizations (register tiling, reducing shared memory pressure, etc.).

Also report:
- Total execution time
- GPU kernel time
- Achieved TFLOP/s = $\frac{2N^3}{\text{kernel time in seconds} \times 10^{12}}$

---

## 2) CUDA fundamentals you must remember for exam

## 2.1 Host vs Device

- **Host** = CPU code (normal C/C++)
- **Device** = GPU code (`__global__` kernels)

Kernel launch syntax:

```cpp
kernel<<<gridDim, blockDim>>>(args);
```

---

## 2.2 Thread indexing pattern (most important)

```cpp
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;
```

Use this in almost every 2D matrix kernel.

---

## 2.3 Memory spaces

- `__global__` memory: large, slow
- `__shared__` memory: per-block, fast, used in tiling
- Registers: fastest, private to each thread

Goal of optimization: fewer slow global-memory accesses, more reuse in shared/registers.

---

## 2.4 Core qualifiers

- `__global__`: kernel called from CPU, runs on GPU
- `__device__`: GPU function called from GPU
- `__host__`: CPU function

---

## 2.5 Error checking + timing (must do)

Use this macro:

```cpp
#define CUDA_CHECK(call) do { \
  cudaError_t e = call; \
  if (e != cudaSuccess) { \
    printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    exit(1); \
  } \
} while(0)
```

Kernel time with CUDA events:

```cpp
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);
cudaEventRecord(start);
// kernel launch
cudaEventRecord(stop);
cudaEventSynchronize(stop);
float ms = 0;
cudaEventElapsedTime(&ms, start, stop);
```

---

## 3) Part A implementation map

## A1) CPU naive matmul

```cpp
for (int i = 0; i < N; i++)
  for (int j = 0; j < N; j++) {
    float sum = 0;
    for (int k = 0; k < N; k++)
      sum += A[i*N + k] * B[k*N + j];
    C[i*N + j] = sum;
  }
```

Compile with high optimization (`-O3`).

---

## A2) GPU naive kernel (intentionally non-coalesced)

```cpp
__global__ void matmul_naive_noncoalesced(const float* A, const float* B, float* C, int N) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < N && col < N) {
    float sum = 0.0f;
    for (int k = 0; k < N; k++) {
      // Keep a pattern that causes poor global-memory behavior for one operand
      sum += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
  }
}
```

Block size for PA2 requirement: `dim3 block(32, 32);`

---

## A3) GPU coalesced kernel

Row-major coalescing idea:
- Adjacent threads in `x` should load adjacent addresses.
- Access one matrix in contiguous way per warp.

```cpp
__global__ void matmul_coalesced(const float* A, const float* B, float* C, int N) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < N && col < N) {
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < N; k++) {
      sum += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
  }
}
```

(Formula looks same, but thread mapping and memory layout decisions should favor contiguous reads.)

---

## A4) cuBLAS version

Important: cuBLAS assumes column-major.
For row-major matrices, common trick:

$C_{row} = A_{row} B_{row}$

is equivalent to

$C_{col}^T = B_{col}^T A_{col}^T$

So call `cublasSgemm` with swapped operands.

```cpp
cublasHandle_t handle;
cublasCreate(&handle);
const float alpha = 1.0f, beta = 0.0f;

// C = A*B in row-major
// equivalent cuBLAS call using column-major interpretation:
cublasSgemm(handle,
            CUBLAS_OP_N, CUBLAS_OP_N,
            N, N, N,
            &alpha,
            d_B, N,
            d_A, N,
            &beta,
            d_C, N);

cublasDestroy(handle);
```

---

## 4) Part B: shared-memory tiling (core exam topic)

Use tile size `TILE = 16` or `32` (start with 16 for safety).

## B1) 1 element/thread (classic)

```cpp
template<int TILE>
__global__ void matmul_tiled_1x1(const float* A, const float* B, float* C, int N) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];

  int row = blockIdx.y * TILE + threadIdx.y;
  int col = blockIdx.x * TILE + threadIdx.x;

  float sum = 0.0f;

  for (int t = 0; t < (N + TILE - 1) / TILE; t++) {
    int aCol = t * TILE + threadIdx.x;
    int bRow = t * TILE + threadIdx.y;

    As[threadIdx.y][threadIdx.x] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
    Bs[threadIdx.y][threadIdx.x] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;

    __syncthreads();

    #pragma unroll
    for (int k = 0; k < TILE; k++)
      sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];

    __syncthreads();
  }

  if (row < N && col < N) C[row * N + col] = sum;
}
```

---

## B2) 1 A element + multiple B elements/thread (compute multiple outputs in row)

Pattern:
- Each thread computes `VEC` outputs: `(row, col + v)`
- Reuse loaded `A[row, k]` across multiple outputs

High-level pseudocode:

```cpp
for each tile t:
  load As tile and Bs tile
  synchronize
  for k in tile:
    a = As[ty][k]
    for v in 0..VEC-1:
      acc[v] += a * Bs[k][tx*VEC + v]
```

Use this when asked: "each thread computes multiple C elements in row".

---

## B3) multiple A contiguous values + 1 B value/thread

Pattern:
- Each thread computes `VEC` outputs in column direction
- Reuse one `B[k, col]` value with multiple `A[row+v, k]`

High-level pseudocode:

```cpp
for each tile t:
  load As and Bs
  synchronize
  for k in tile:
    b = Bs[k][tx]
    for v in 0..VEC-1:
      acc[v] += As[ty*VEC + v][k] * b
```

Use this when asked: "column-based 1D tiling".

---

## 5) Part C optimization ideas (exam talking points)

If examiner asks “what next after tiling?” mention:

- Register tiling (`float acc[4]` per thread)
- `#pragma unroll` on inner loops
- Avoid bank conflicts in shared memory
- Increase arithmetic intensity (more FLOPs per global load)
- Double buffering tiles (advanced)
- Warp-level MMA/Tensor Cores (very advanced)

---

## 6) 4 likely lab coding questions + what to write

## Q1) “Write CUDA naive matmul kernel”

Steps:
1. Write `__global__` kernel with `row,col`
2. Bounds check
3. `for k` accumulation
4. Host allocation: `cudaMalloc`, `cudaMemcpy`, launch, copy back

Use block:

```cpp
dim3 block(32, 32);
dim3 grid((N + 31)/32, (N + 31)/32);
```

---

## Q2) “Convert naive to coalesced / explain coalescing”

What to say:
- Threads in same warp should access contiguous addresses.
- Prefer contiguous access in `x` direction.
- Keep memory layout and thread mapping aligned.

Code changes:
- Keep `threadIdx.x -> col`
- Keep row-major linear indexing consistent
- Verify with profiler (global load efficiency)

---

## Q3) “Implement tiled shared-memory kernel”

Write B1 template (`matmul_tiled_1x1`) first.
If asked for multi-output/thread, extend with `VEC` accumulators.

Common bugs to avoid:
- Missing second `__syncthreads()`
- Out-of-bounds global loads
- Wrong tile-loop upper bound `(N + TILE - 1)/TILE`

---

## Q4) “Use cuBLAS and compare speed / compute TFLOP/s”

Write:
- `cublasCreate`
- `cublasSgemm` swapped operand trick
- event timing
- print TFLOP/s

Formula:

```cpp
double flops = 2.0 * N * N * N;
double tsec = kernel_ms / 1000.0;
double tflops = flops / (tsec * 1e12);
```

---

## 7) Profiling + plotting checklist

For each `N = 1024, 2048, ...` up to feasible size:

- Run CPU (until too slow)
- Run naive GPU
- Run coalesced GPU
- Run tiled GPU(s)
- Run cuBLAS

Collect:
- total time
- kernel time
- TFLOP/s

Then plot 3 graphs required by PA2.

---

## 8) Exam-day quick command cheatsheet

Compile CUDA file:

```bash
nvcc -O3 -o matmul matmul.cu -lcublas
```

Run:

```bash
./matmul
```

If you have multiple kernels, keep one executable and pass mode:

```bash
./matmul --mode naive
./matmul --mode coalesced
./matmul --mode tiled
./matmul --mode cublas
```

---

## 9) Rapid viva answers (very short)

- **Why tiling helps?**
  - Reuses data from shared memory; reduces global memory traffic.
- **Why coalescing matters?**
  - Warp accesses combine into fewer memory transactions.
- **Why cuBLAS faster?**
  - Highly tuned kernels, better scheduling, vectorized loads, architecture-specific optimizations.
- **Why CPU loses for large N?**
  - Much lower parallel throughput than GPU for dense GEMM.

---

## 10) Final strategy for tomorrow

1. First implement **naive** and verify correctness.
2. Then add **timing + TFLOP/s** printing.
3. Implement **tiled 1x1 shared-memory** kernel.
4. Add **cuBLAS** variant.
5. If time remains, implement one **multi-output/thread** variant and mention Part C ideas.

If you freeze in exam, always fall back to:
- correct indexing
- bounds checks
- synchronization in tiled kernels
- simple event timing

That alone can fetch most marks.
