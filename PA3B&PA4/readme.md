# PA3 Part B & PA4 — CUDA Implementation Guide
## Gradient Checkpointing + FlashAttention

---

## Table of Contents
1. [File Overview](#file-overview)
2. [How to Run (Kaggle)](#how-to-run-kaggle)
3. [PA3 Part B — Gradient Checkpointing: Step-by-Step](#pa3-part-b--gradient-checkpointing-step-by-step)
4. [PA4 — Flash Attention: Step-by-Step](#pa4--flash-attention-step-by-step)
5. [Design Choices & Optimizations (Quiz Prep)](#design-choices--optimizations-quiz-prep)
6. [Expected Results & Analysis](#expected-results--analysis)

---

## File Overview

| File | Description |
|------|-------------|
| `pa3_partB_gradient_checkpointing.cu` | Full PA3 Part B: baseline + checkpointed 4-layer MLP in CUDA |
| `pa4_flash_attention.py` | Full PA4: Parts A–D (standard attn, flash Python, built-in, custom CUDA kernel) |

---

## How to Run (Kaggle)

### PA3 Part B
1. Create a Kaggle notebook, turn on **GPU Accelerator** (T4 or P100).
2. Upload `pa3_partB_gradient_checkpointing.cu`.
3. In a code cell:
```bash
!nvcc -O2 -o pa3_partB pa3_partB_gradient_checkpointing.cu
!./pa3_partB
```

### PA4
1. In a Kaggle notebook with GPU:
```bash
!pip install cupy-cuda12x -q   # for Part D custom kernel
!python pa4_flash_attention.py
```
> **Note:** If CuPy installation fails (cuda version mismatch), Part D is automatically skipped; Parts A–C still run.

---

## PA3 Part B — Gradient Checkpointing: Step-by-Step

### Network Architecture
```
Input(N×IN) → FC1 → ReLU → FC2 → ReLU → FC3 → ReLU → FC4 → Output(N×OUT)
```
Dimensions: N=1024, IN=512, H1=H2=H3=2048, OUT=512. Loss=MSE, SGD lr=0.001.

---

### Step 1 — CUDA Kernels Implemented

#### 1a. Tiled Matrix Multiplication (`matmul_kernel`)
- **Thread block**: `(TILE=16, TILE=16)` → 256 threads per block.
- **Tiles from global memory into shared memory**: `sA[16][16]` and `sB[16][16]`.
- Each thread computes one element `C[row][col]` by iterating over `K/TILE` tiles.
- **Boundary guards**: out-of-bounds accesses load 0 to handle non-multiples of TILE.
- **Two `__syncthreads()`** per tile: one after loading, one after computing.

#### 1b. Transposed Matmuls (`matmul_transA_kernel`, `matmul_transB_kernel`)
- **transA**: computes `C = A^T * B`. A is stored as `(K×M)`; load `A[k][row]` (i.e., `A[k*M + row]`).
- **transB**: computes `C = A * B^T`. B is stored as `(N×K)`; load `B[col][k]` (i.e., `B[col*K + k]`).
- **Key insight**: No physical transposition — swap the indexing in the shared memory load.

#### 1c. Bias Addition (`add_bias_kernel`)
- 1D kernel, linear launch: `total = rows * cols` threads.
- `Z[idx] += b[idx % cols]` — broadcasts bias across batch dimension.

#### 1d. ReLU Forward & Backward
- Forward: `A[idx] = (Z[idx] > 0) ? Z[idx] : 0`
- Backward: `dZ[idx] = (Z[idx] > 0) ? dA[idx] : 0` — uses stored pre-activation Z.

#### 1e. MSE Gradient
- `dZ4[idx] = 2*(Z4[idx] - Y[idx]) / |S|` where `|S| = N × OUT`.

#### 1f. Row Summation for Bias Gradient (`sum_rows_kernel`)
- One thread per column `j`. Loops over all `N` rows: `db[j] = Σ_i dZ[i][j]`.

#### 1g. SGD Update
- `p[idx] -= lr * dp[idx]` — simple element-wise kernel.

---

### Step 2 — Baseline (Part B.1)

**Memory allocation (before training loop):**
```
Activations : Z1(N×H1), A1(N×H1), Z2(N×H2), A2(N×H2), Z3(N×H3), A3(N×H3), Z4(N×OUT)
Gradients   : dW1–dW4, db1–db4, dZ4, dA3,dZ3, dA2,dZ2, dA1,dZ1
```
All remain in GPU memory for the **entire training loop** — backward pass can directly read them.

**Forward pass order:**
```
Z1 = X  @ W1 + b1  →  A1 = ReLU(Z1)
Z2 = A1 @ W2 + b2  →  A2 = ReLU(Z2)
Z3 = A2 @ W3 + b3  →  A3 = ReLU(Z3)
Z4 = A3 @ W4 + b4
```

**Backward pass order (reverse):**
```
dZ4 = 2*(Z4-Y)/|S|
dW4 = A3^T * dZ4,  db4 = Σ_rows dZ4,  dA3 = dZ4 * W4^T
dZ3 = dA3 ⊙ 1[Z3>0],  dW3 = A2^T * dZ3, ...
... repeat for layers 2, 1
```

**Measurement:** Use `cudaEventRecord` / `cudaEventElapsedTime` to time forward and backward separately. Call `cudaMemGetInfo` after all allocations to record memory.

---

### Step 3 — Gradient Checkpointing (Part B.2)

**Core idea:** Trade compute for memory. Only **two persistent activation buffers** are kept:
- `A2_checkpoint` (N×H2) — the activation at the midpoint of the network.
- `Z4_out` (N×OUT) — required for loss computation.

**All other activations (Z1, A1, Z2, Z3, A3) are freed immediately after forward use.**

#### Checkpointed Forward Pass (`forward_checkpointed`)
```
Phase 1 (first half):
  cudaMalloc Z1, A1, Z2                      ← temporary
  compute: X→Z1→A1→Z2→A2_checkpoint
  cudaFree Z1, A1, Z2                         ← discard immediately

Phase 2 (second half):
  cudaMalloc Z3, A3                           ← temporary
  compute: A2_checkpoint→Z3→A3→Z4_out
  cudaFree Z3, A3                             ← discard immediately
```

#### Checkpointed Backward Pass (`backward_checkpointed`)

**Phase 1 — Recompute all discarded activations:**
```
cudaMalloc Z1, A1, Z2, Z3, A3
Recompute first half:  X→Z1→A1→Z2  (A2 already in checkpoint)
Recompute second half: A2_ckpt→Z3→A3
```

**Phase 2 — Backprop (identical to baseline):**
- Now all activations are available again; run the same backward formulas.

**Phase 3 — Free recomputed temporaries:**
```
cudaFree Z1, A1, Z2, Z3, A3
```

**Memory measurement:** Call `cudaMemGetInfo` **after** all persistent buffers are allocated (weights, biases, checkpoints, gradient buffers) but **before** the training loop starts. This correctly excludes the temporary allocs inside the loop.

---

## PA4 — Flash Attention: Step-by-Step

### What FlashAttention solves
Standard attention materialises the full `N×N` score matrix in HBM (global memory), which is O(N²) memory and memory-bandwidth dominated. FlashAttention keeps tiles in fast on-chip SRAM and uses **online softmax** to avoid ever writing the full N×N matrix.

---

### Part A — Standard Attention (PyTorch)

**Steps:**
1. Scale: `S = Q @ K^T / sqrt(D)` → shape `(B, NH, N, N)`.
2. Softmax along last dim: `P = softmax(S, dim=-1)`.
3. Weighted sum: `O = P @ V`.

**Key property:** Fully explicit `N×N` matrix — memory O(N²).

---

### Part B — FlashAttention Python Tiles

**Tile sizes** (from the paper formula):
```
M  = 32768   # on-chip SRAM budget in floats
Bc = M // (4*D) = 128
Br = min(Bc, D) = 64
```

**Algorithm:**
```
for j in range(Tc):          # iterate over K/V tiles
    load Kj, Vj  (Bc rows each)
    for i in range(Tr):      # iterate over Q tiles
        load Qi  (Br rows)
        Sij = Qi @ Kj^T * scale          # (Br, Bc) tile scores
        m_tilde = row_max(Sij)           # per-row max
        P_tilde = exp(Sij - m_tilde)     # unnormalised
        l_tilde = row_sum(P_tilde)

        # Online softmax merge:
        m_new = max(m_prev, m_tilde)
        l_new = exp(m_prev - m_new)*l_prev + exp(m_tilde - m_new)*l_tilde
        O_new = (exp(m_prev - m_new)*O_prev +
                 exp(m_tilde - m_new) * P_tilde @ Vj)

# After all tiles: O /= l  (normalise)
```

**Running statistics maintained per row:**
- `m`: running maximum of attention scores seen so far.
- `ℓ`: running sum of unnormalised softmax exponentials.
- `O`: running weighted output accumulator.

---

### Part C — PyTorch Built-in (`scaled_dot_product_attention`)

- Calls PyTorch's fused FlashAttention kernel directly.
- No custom logic; serves as performance upper bound.

**Commentary required:**
1. Built-in begins to clearly outperform Part A at **N ≥ 512** (the quadratic memory cost of Part A starts dominating).
2. Built-in is much faster than Part B because Part B uses Python loops (interpreter overhead per tile), whereas built-in is a compiled CUDA kernel with no Python overhead.

---

### Part D — Custom CUDA Kernel

#### Grid and Block Layout
```
dim3 grid(B*NH);           // one block per (batch, head) slice
dim3 block(Br=32);         // 32 threads per block, one thread per Q-row in tile
```
Each block owns **all** computation for one `(b, h)` slice → **no inter-block communication needed**.

#### Shared Memory Layout
```
float smem[];
Qi = smem                    // Br×d  floats  (Q tile, thread tx owns row tx)
Kj = Qi + Br*d               // Bc×d  floats  (K tile, loaded cooperatively)
Vj = Kj + Bc*d               // Bc×d  floats  (V tile, loaded cooperatively)
S  = Vj + Bc*d               // Br×Bc floats  (score tile)

Total = (Br*d + 2*Bc*d + Br*Bc) * sizeof(float)
      = (32*64 + 2*32*64 + 32*32) * 4 = 24576 bytes
```

#### Global Memory Base Offsets
```c
int qkv_base = bh * N * d;   // start of Q_{b,h} in flat Q array
int lm_base  = bh * N;       // start of m_{b,h} and l_{b,h}
```

#### Outer Loop (K/V tiles, j = 0..Tc-1)
- All 32 threads cooperate to load the K and V tile into shared memory.
- Thread `tx` loads K-row `j*Bc + tx` and V-row `j*Bc + tx`.
- `__syncthreads()` (BARRIER 1) ensures all Bc rows are in smem before computing.

#### Inner Loop (Q tiles, i = 0..Tr-1)
**Five steps per (i,j) pair:**

1. **Load Q**: Thread `tx` loads its own row `i*Br + tx` from global memory into `Qi[tx*d + x]`. No barrier needed (thread tx is the sole reader of `Qi[tx*d + *]`).

2. **Read running stats**: Thread `tx` reads `m_prev` and `l_prev` from `m_buf[]` and `l_buf[]` — both are float32 global arrays.

3. **Compute dot products**: Thread `tx` independently computes `Bc` dot products between its Q-row and all Bc K-rows in `Kj`. Results stored in `S[tx*Bc + kc]`. Compute `row_max_new = max over kc`.

4. **Exponentiate**: For each score, `S[tx*Bc + kc] = exp(S - row_max_new)`. Accumulate `l_tilde`.

5. **Online softmax update**:
   ```c
   m_new = max(m_prev, row_max_new);
   l_new = exp(m_prev - m_new)*l_prev + exp(row_max_new - m_new)*l_tilde;
   O_new = exp(m_prev - m_new)*O_old + exp(row_max_new - m_new)*(P_tilde @ V_tile);
   ```
   Write `O_new`, `m_new`, `l_new` back to global memory.

- `__syncthreads()` (BARRIER 2) before overwriting smem with next K/V tile.

#### Normalisation Kernel
After all tiles are processed, a separate kernel divides each O element by `l`:
```c
O[bh*N*d + row*d + x] /= l_buf[bh*N + row];
```

---

## Design Choices & Optimizations (Quiz Prep)

### PA3: MLP / Gradient Checkpointing

#### Memory Layout
- **Row-major storage** for all matrices. For `Z = A*W + b` where A is `(N×K)` and W is `(K×M)`:  `C[i][j] = sum_k A[i][k] * W[k][j]`.
- **Transposed multiplications** done by swapping indexing (not physical transpose):
  - `dW = A^T * dZ`: A is `(N×K)`, dZ is `(N×M)` → access `A[k*N + i]` instead of `A[i*N + k]`.
  - `dA = dZ * W^T`: W is `(K×M)` → access `W[j*K + k]`.

#### Thread Block Dimensions
- **Tile = 16**: 16×16 = 256 threads per block, fits in all CUDA architectures.
- **1D kernels** (bias, relu, sgd): 256 threads per block, enough for register and occupancy balance.

#### Shared Memory Tiling (matmul)
- `sA[TILE][TILE]` and `sB[TILE][TILE]` in shared memory.
- Without tiling: every thread makes O(K) global memory reads with poor reuse.
- With tiling: each element is read from global memory once, then reused TILE times from smem.
- **Memory coalescing**: adjacent threads in a warp (same `threadIdx.y`, consecutive `threadIdx.x`) access consecutive columns → coalesced reads for row-major matrices.

#### Gradient Checkpointing Design Choices

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Checkpoint location | Middle of network (after FC2) | Halves the recomputation cost vs. checkpointing at layer 1 |
| What to keep | A2 (post-ReLU) and Z4 (output) | A2 needed for second-half recomputation; Z4 needed for loss |
| Gradient buffer lifecycle | Preallocated, never freed | Avoids allocation overhead in hot loop |
| Activation buffer lifecycle | Malloc/Free inside functions | Core of checkpointing — saves peak memory |

#### Memory Savings (Theoretical)
Baseline persistent activations:
```
Z1+A1 = 2*(N*H1) = 2*(1024*2048) = 4M floats = 16 MB each pair
Z2+A2 = 2*(N*H2) = 16 MB each pair
Z3+A3 = 2*(N*H3) = 16 MB each pair
Z4    = N*OUT     = 2 MB
Total ≈ 98 MB
```
Checkpointed keeps only A2 + Z4 = 8 MB + 2 MB = 10 MB persistent activations.
**Memory saving ≈ 88 MB** in activations alone.

#### Compute Overhead (Theoretical)
Recomputation re-runs the entire first half forward pass (FC1+ReLU+FC2+ReLU) once per backward pass. That's ~2 extra matmuls per backward.
- Expected slowdown on backward: ~33% (recomputing 2 of the 6 forward matmuls).
- In practice it may be less because matmuls are compute-bound and memory bandwidth is freed.

#### Trade-offs
- **Worth using gradient checkpointing when:** Model doesn't fit in GPU memory, or you want to fit a larger batch. Memory bandwidth is the bottleneck, not compute.
- **Not worth it when:** Model fits comfortably in memory and you need maximum training throughput.

---

### PA4: FlashAttention

#### Why Flash Attention Avoids the N×N Bottleneck
Standard attention: writes `N×N` matrix to HBM → O(N²) memory bandwidth.
FlashAttention: only writes/reads the O(`N×d`) output. The N×N matrix exists only in shared memory, tile by tile.

#### Tile Size Selection
```
M  = 32768 (SRAM budget)
Bc = M // (4*D)    # ensures K, V, Q tiles all fit: 3 tiles × Bc×D × 4 bytes
Br = min(Bc, D)    # ensures score tile Br×Bc also fits in remaining SRAM
```
For D=64: Bc=128, Br=64 in Python; Bc=Br=32 in the custom CUDA kernel (more conservative to avoid smem overflow and maximise occupancy).

#### Online Softmax Recurrence
The key mathematical identity that makes FlashAttention correct:
```
Given running (m, ℓ, O) and new tile (m̃, ℓ̃, P̃V):
  m_new = max(m, m̃)
  ℓ_new = exp(m - m_new)*ℓ + exp(m̃ - m_new)*ℓ̃
  O_new = exp(m - m_new)*O + exp(m̃ - m_new)*P̃V
  Final: O / ℓ_new  = exact softmax-weighted sum
```
**This works because** softmax is shift-invariant: `softmax(x) = softmax(x - c)` for any constant c. The running max correction ensures numerical stability throughout.

#### CUDA Kernel: Thread Ownership Model
- **One block per (b,h) pair.** No block communicates with another → no global synchronisation needed except barriers within a block.
- **Thread `tx` owns row `tx` of the Q tile.** It independently computes all Bc dot products, all softmax statistics, and the output row update.
- **K and V tiles are loaded cooperatively.** All 32 threads collectively fill the Bc×d K tile and Bc×d V tile into shared memory, then `__syncthreads()`.
- **Q tile loading needs no barrier.** Thread tx only reads `Qi[tx*d + *]`, which no other thread touches.

#### Memory Access Patterns
- **Global → shared (coalesced):** Loading K-row `j*Bc + tx` — consecutive threads (tx=0,1,...,31) load consecutive rows → stride-d access. Each thread loads `d=64` consecutive elements → excellent coalescing.
- **Shared → register:** Score computation reads `Qi[tx*d + x]` and `Kj[kc*d + x]` sequentially — good spatial locality in smem.
- **Output writes to global:** Thread tx writes its row `i*Br + tx` → coalesced across threads.

#### Synchronisation Strategy
Two barriers per outer iteration:
1. **BARRIER 1** (after loading K/V tile): ensures all threads can safely read Kj, Vj.
2. **BARRIER 2** (after all inner Q-tile iterations): ensures smem is not overwritten before all threads finish computing with current K/V tile.

#### Numerical Precision
- **Accumulator in float32**, I/O in float16. This is critical: intermediate sums (dot products, softmax exponentials) can overflow/underflow in float16.
- **Running max subtraction** (`S - row_max`) prevents exp overflow.
- **Max absolute difference tolerance**: 1e-3 for float16 outputs (the assignment requirement).

#### Why Built-in FlashAttention (Part C) is Much Faster Than Part B
| Aspect | Part B (Python) | Part C (Built-in) |
|--------|-----------------|-------------------|
| Loop overhead | Python interpreter per tile iteration | None (compiled CUDA) |
| Memory layout | PyTorch tensor copies | Zero-copy, fused |
| Precision | Upcasts to float32 | float16 throughout with hardware accumulators |
| Parallelism | Sequential Python loops | All tiles launch in parallel across SM |
| Register pressure | N/A | Optimised by nvcc |

#### Why Built-in Starts Outperforming Standard Attention at N≥512
- For small N (≤256), the N×N matrix fits comfortably in L2 cache; memory bandwidth isn't the bottleneck, and kernel launch overhead dominates.
- For N≥512, N×N grows beyond cache, and HBM bandwidth for `N×N` writes/reads becomes the bottleneck. FlashAttention never writes N×N, so its bandwidth cost is O(N·d) — linear in N.

#### Occupancy Considerations (Part D kernel)
- Shared memory per block = 24576 bytes.
- A100/T4 has 96 KB smem per SM. Can run ~4 blocks per SM simultaneously.
- 32 threads per block is **below the recommended minimum** (128 threads) for hiding memory latency. In practice, since the inner loop is compute-bound (dot products), this is acceptable.
- **Trade-off**: Smaller block = more registers available per thread; larger block = better memory latency hiding.

---

## Expected Results & Analysis

### PA3 Part B
Expected on Kaggle T4:
```
Baseline:    fwd~5ms  bwd~10ms  total~15ms   mem~300MB
Checkpointed: fwd~5ms  bwd~14ms  total~19ms  mem~200MB
Memory saved: ~100MB
Bwd overhead: ~1.4x
```

### PA4
```
Part A (standard): grows quadratically with N (O(N²) memory)
Part B (Python):   very slow due to Python loop overhead; ~100x slower than Part A for same N
Part C (built-in): ~5-10x faster than Part A at large N (N≥1024)
Part D (custom):   should approach Part C; within ~2-5x depending on implementation quality
```

### Memory Complexity Comparison
| Method | Memory | Time Complexity |
|--------|--------|-----------------|
| Standard Attn | O(N²) | O(N²·d) |
| FlashAttention | O(N·d) | O(N²·d) [same FLOPS, less HBM traffic] |

FlashAttention is **not faster in total FLOPs** — it performs the same number of multiply-adds. Its speedup comes entirely from **reduced HBM memory bandwidth** (the GPU bottleneck for large N).

---

## Quick Reference for Quiz

### PA3 Kernel Launch Patterns
```
matmul  : dim3 grid((N/TILE, M/TILE)), dim3 block(TILE, TILE)
element : dim3 grid((n+255)/256),      dim3 block(256)
```

### PA4 Kernel Launch
```
grid  = (B*NH,)    // one block per attention head slice
block = (Br=32,)   // one thread per query row in tile
smem  = (Br*d + 2*Bc*d + Br*Bc) * 4 bytes
```

### Checkpoint Activation Sizes
```
A2: N × H2 = 1024 × 2048 = 2M floats = 8MB
Z4: N × OUT = 1024 × 512 = 512K floats = 2MB
Saved: Z1,A1,Z2,Z3,A3 = 5 × (1024×2048) = 10M floats = 40MB at float32
```

### Online Softmax Update (must know cold)
```
m_new = max(m_old, m_tile)
ℓ_new = exp(m_old - m_new)·ℓ_old + exp(m_tile - m_new)·ℓ_tile
O_new = exp(m_old - m_new)·O_old + exp(m_tile - m_new)·(P_tile·V_tile)
Final output: O_final = O_new / ℓ_new
```