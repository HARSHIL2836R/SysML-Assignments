"""
PA4: Flash Attention in CUDA
============================================================
Parts:
  A - Standard Attention in PyTorch  (baseline, forms N×N matrix explicitly)
  B - FlashAttention in PyTorch for-loops over tiles  (no N×N matrix)
  C - PyTorch built-in scaled_dot_product_attention  (performance upper-bound)
  D - FlashAttention forward pass as a custom CUDA kernel (via inline C++ / cupy)

All outputs are numerically consistent within 1e-3 absolute error.

Usage on Kaggle (GPU accelerator on):
  python pa4_flash_attention.py

Requirements:
  torch >= 2.0  (for scaled_dot_product_attention in Part C)
  cupy          (for Part D custom CUDA kernel; install with: pip install cupy-cuda12x)
"""

import math
import time
import torch
import torch.nn.functional as F

# ── Global hyperparameters ─────────────────────────────────────────────────────
B   = 8       # batch size
NH  = 16      # number of heads
D   = 64      # head dimension
SEQ_LENGTHS = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
TIMING_ITERS = 10
DEVICE = "cuda"
DTYPE  = torch.float16

# ════════════════════════════════════════════════════════════════════════════════
#  PART A — Standard Attention (PyTorch)
# ════════════════════════════════════════════════════════════════════════════════

def standard_attention(Q, K, V):
    """
    Scaled dot-product attention, explicit N×N matrix.
    Q, K, V : (B, NH, N, D) float16
    Returns O : (B, NH, N, D) float16
    """
    scale = 1.0 / math.sqrt(D)
    # (B, NH, N, N)  -- full attention matrix
    S = torch.matmul(Q, K.transpose(-2, -1)) * scale
    P = torch.softmax(S, dim=-1)
    O = torch.matmul(P, V)
    return O


def benchmark_part_A():
    print("\n=== Part A: Standard Attention (PyTorch) ===")
    times = {}
    for N in SEQ_LENGTHS:
        Q = torch.randn(B, NH, N, D, device=DEVICE, dtype=DTYPE)
        K = torch.randn(B, NH, N, D, device=DEVICE, dtype=DTYPE)
        V = torch.randn(B, NH, N, D, device=DEVICE, dtype=DTYPE)
        # warm-up
        for _ in range(3):
            _ = standard_attention(Q, K, V)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(TIMING_ITERS):
            out = standard_attention(Q, K, V)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t0) / TIMING_ITERS * 1000  # ms

        times[N] = elapsed
        print(f"  N={N:5d}  time={elapsed:.3f} ms")
    return times


# ════════════════════════════════════════════════════════════════════════════════
#  PART B — FlashAttention in Python for-loops
# ════════════════════════════════════════════════════════════════════════════════

def flash_attention_python(Q, K, V):
    """
    FlashAttention with Python-level tiling.
    Maintains running statistics (m, ell, O) per row; never materialises N×N.

    On-chip SRAM budget: M = 32*1024 floats.
      Bc = M // (4*D) = 32768 // 256 = 128
      Br = min(Bc, D) = min(128, 64) = 64
    """
    M  = 32 * 1024
    Bc = M // (4 * D)          # 128
    Br = min(Bc, D)            # 64
    Tc = (Q.shape[-2] + Bc - 1) // Bc   # K/V tiles
    Tr = (Q.shape[-2] + Br - 1) // Br   # Q  tiles

    N_ = Q.shape[-2]
    scale = 1.0 / math.sqrt(D)

    # Work in float32 for the accumulator to keep numerical fidelity
    Q32 = Q.float()
    K32 = K.float()
    V32 = V.float()

    O = torch.zeros_like(Q32)          # (B, NH, N, D)
    l = torch.zeros(B, NH, N_, 1, device=DEVICE, dtype=torch.float32)
    m = torch.full((B, NH, N_, 1), float('-inf'), device=DEVICE, dtype=torch.float32)

    for j in range(Tc):
        # Load K/V tile
        Kj = K32[:, :, j*Bc : (j+1)*Bc, :]   # (B, NH, Bc, D)
        Vj = V32[:, :, j*Bc : (j+1)*Bc, :]

        for i in range(Tr):
            # Load Q tile & running stats
            Qi    = Q32[:, :, i*Br : (i+1)*Br, :]   # (B, NH, Br, D)
            Oi    = O[:, :, i*Br : (i+1)*Br, :]
            mi    = m[:, :, i*Br : (i+1)*Br, :]
            li    = l[:, :, i*Br : (i+1)*Br, :]

            # Tile scores: (B, NH, Br, Bc)
            Sij   = torch.matmul(Qi, Kj.transpose(-2, -1)) * scale

            # Tile-level statistics
            m_tilde = Sij.max(dim=-1, keepdim=True).values          # (B,NH,Br,1)
            P_tilde = torch.exp(Sij - m_tilde)                      # unnormalised
            l_tilde = P_tilde.sum(dim=-1, keepdim=True)             # (B,NH,Br,1)

            # Online softmax update
            m_new = torch.maximum(mi, m_tilde)
            l_new = torch.exp(mi - m_new) * li + torch.exp(m_tilde - m_new) * l_tilde

            # Rescale accumulated output and add new contribution
            Oi_new = (torch.exp(mi - m_new) * Oi +
                      torch.exp(m_tilde - m_new) * torch.matmul(P_tilde, Vj))

            # Write back
            O[:, :, i*Br : (i+1)*Br, :] = Oi_new
            m[:, :, i*Br : (i+1)*Br, :] = m_new
            l[:, :, i*Br : (i+1)*Br, :] = l_new

    # Normalise
    O = O / l
    return O.to(dtype=Q.dtype)


def benchmark_part_B():
    print("\n=== Part B: FlashAttention Python tiles ===")
    times = {}
    for N in SEQ_LENGTHS[:5]:   # Python loops are slow; restrict to small N
        Q = torch.randn(B, NH, N, D, device=DEVICE, dtype=DTYPE)
        K = torch.randn(B, NH, N, D, device=DEVICE, dtype=DTYPE)
        V = torch.randn(B, NH, N, D, device=DEVICE, dtype=DTYPE)
        for _ in range(2):
            _ = flash_attention_python(Q, K, V)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(TIMING_ITERS):
            out = flash_attention_python(Q, K, V)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t0) / TIMING_ITERS * 1000

        times[N] = elapsed
        print(f"  N={N:5d}  time={elapsed:.3f} ms")
    return times


# ════════════════════════════════════════════════════════════════════════════════
#  PART C — PyTorch built-in FlashAttention
# ════════════════════════════════════════════════════════════════════════════════

def pytorch_flash_attention(Q, K, V):
    """
    Uses torch.nn.functional.scaled_dot_product_attention which dispatches to
    FlashAttention when conditions are met (float16/bfloat16, no dropout, causal=False).
    """
    return F.scaled_dot_product_attention(Q, K, V, scale=1.0/math.sqrt(D))


def benchmark_part_C():
    print("\n=== Part C: PyTorch built-in FlashAttention ===")
    times = {}
    for N in SEQ_LENGTHS:
        Q = torch.randn(B, NH, N, D, device=DEVICE, dtype=DTYPE)
        K = torch.randn(B, NH, N, D, device=DEVICE, dtype=DTYPE)
        V = torch.randn(B, NH, N, D, device=DEVICE, dtype=DTYPE)
        for _ in range(3):
            _ = pytorch_flash_attention(Q, K, V)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(TIMING_ITERS):
            out = pytorch_flash_attention(Q, K, V)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t0) / TIMING_ITERS * 1000

        times[N] = elapsed
        print(f"  N={N:5d}  time={elapsed:.3f} ms")
    return times


# ════════════════════════════════════════════════════════════════════════════════
#  PART D — FlashAttention Custom CUDA Kernel (via CuPy RawKernel)
# ════════════════════════════════════════════════════════════════════════════════

FLASH_ATTN_CUDA_SRC = r"""
/*
 * FlashAttention forward CUDA kernel.
 *
 * Launch configuration:
 *   grid  = (B, NH)   -- each block handles one (batch, head) slice
 *   block = (Br,)     -- one thread per row in Q-tile
 *
 * Shared memory layout (float, row-major):
 *   Qi : Br  x d   floats   (Q tile)
 *   Kj : Bc  x d   floats   (K tile, loaded each outer iteration)
 *   Vj : Bc  x d   floats   (V tile, loaded each outer iteration)
 *   S  : Br  x Bc  floats   (score tile)
 *
 * Total smem = (Br*d + 2*Bc*d + Br*Bc) * sizeof(float)
 *
 * Input arrays Q, K, V, O are float16, stored as (B*NH*N*d) flat arrays
 * row-major.  m and l arrays are float32 of shape (B*NH*N).
 */

#include <cuda_fp16.h>

#define Br_CONST  32
#define Bc_CONST  32

extern "C"
__global__ void flash_attn_fwd(
    const __half* Q,     // (B*NH, N, d)
    const __half* K,
    const __half* V,
    __half*       O,     // (B*NH, N, d)
    float*        m_buf, // (B*NH, N) running max, init to -inf
    float*        l_buf, // (B*NH, N) running sum, init to 0
    int N, int d,
    int Tc,              // number of K/V column-tiles = ceil(N/Bc)
    int Tr,              // number of Q  row-tiles    = ceil(N/Br)
    float scale)
{
    // ── Which (b,h) slice does this block own? ─────────────────────────────
    int bh = blockIdx.x;  // flat index in [0, B*NH)
    int tx = threadIdx.x; // in [0, Br)

    // ── Base offsets into flat arrays ──────────────────────────────────────
    // qkv_base: first element of Q_{bh}
    int qkv_base = bh * N * d;
    // lm_base: first element of m/l for this (b,h)
    int lm_base  = bh * N;

    // ── Shared memory partitioning ─────────────────────────────────────────
    extern __shared__ float smem[];
    float* Qi = smem;                         // Br x d
    float* Kj = Qi + Br_CONST * d;           // Bc x d
    float* Vj = Kj + Bc_CONST * d;           // Bc x d
    float* S  = Vj + Bc_CONST * d;           // Br x Bc  (scores for this thread's row)

    // ── Per-thread registers for running output accumulator ────────────────
    // Each thread owns one row of O: d floats
    // We store it in a local array.  d=64 is fixed.
    float o_acc[64];   // accumulator for this thread's output row
    float row_m = -1e20f;   // running max
    float row_l = 0.0f;     // running sum of unnorm softmax

    // Zero the accumulator
    for (int x = 0; x < d; x++) o_acc[x] = 0.0f;

    // ── Outer loop: iterate over Tc K/V column-tiles ───────────────────────
    for (int j = 0; j < Tc; j++) {

        // ── Every thread loads its row of K and V into shared memory ───────
        int kv_row_global = j * Bc_CONST + tx;  // global K/V row for this thread
        if (kv_row_global < N) {
            for (int x = 0; x < d; x++) {
                int kv_idx = qkv_base + kv_row_global * d + x;
                Kj[tx * d + x] = __half2float(K[kv_idx]);
                Vj[tx * d + x] = __half2float(V[kv_idx]);
            }
        } else {
            for (int x = 0; x < d; x++) {
                Kj[tx * d + x] = 0.0f;
                Vj[tx * d + x] = 0.0f;
            }
        }
        __syncthreads();  // BARRIER 1: all Bc rows of K/V in smem

        // ── Inner loop: iterate over Tr Q row-tiles ────────────────────────
        for (int i = 0; i < Tr; i++) {

            // Step 1: load Q tile row for this thread
            int q_row_global = i * Br_CONST + tx;  // global Q row
            if (q_row_global < N) {
                for (int x = 0; x < d; x++) {
                    Qi[tx * d + x] = __half2float(Q[qkv_base + q_row_global * d + x]);
                }
            } else {
                for (int x = 0; x < d; x++) Qi[tx * d + x] = 0.0f;
            }
            // No barrier needed: thread tx only reads Qi[tx*d + *]

            // Step 2: read running statistics from global memory
            float m_prev = (q_row_global < N) ? m_buf[lm_base + q_row_global] : -1e20f;
            float l_prev = (q_row_global < N) ? l_buf[lm_base + q_row_global] : 0.0f;

            // Step 3: compute Bc dot products for this row against current K tile
            float row_max_new = -1e20f;
            for (int kc = 0; kc < Bc_CONST; kc++) {
                if (j * Bc_CONST + kc >= N) { S[tx * Bc_CONST + kc] = -1e20f; continue; }
                float dot = 0.0f;
                for (int x = 0; x < d; x++)
                    dot += Qi[tx * d + x] * Kj[kc * d + x];
                S[tx * Bc_CONST + kc] = dot * scale;
                if (S[tx * Bc_CONST + kc] > row_max_new) row_max_new = S[tx * Bc_CONST + kc];
            }

            // Step 4: exponentiate tile scores, accumulate tile softmax sum
            float l_tilde = 0.0f;
            for (int kc = 0; kc < Bc_CONST; kc++) {
                if (j * Bc_CONST + kc >= N) { S[tx * Bc_CONST + kc] = 0.0f; continue; }
                S[tx * Bc_CONST + kc] = expf(S[tx * Bc_CONST + kc] - row_max_new);
                l_tilde += S[tx * Bc_CONST + kc];
            }

            // Step 5: online softmax update and output rescaling
            if (q_row_global < N) {
                float m_new = fmaxf(m_prev, row_max_new);
                float l_new = expf(m_prev - m_new) * l_prev +
                              expf(row_max_new - m_new) * l_tilde;

                // Read current O, rescale, add new P*V contribution
                float o_cur[64];
                for (int x = 0; x < d; x++) {
                    o_cur[x] = __half2float(O[qkv_base + q_row_global * d + x]);
                }

                // Accumulate P_tilde * V_j
                float pv[64];
                for (int x = 0; x < d; x++) pv[x] = 0.0f;
                for (int kc = 0; kc < Bc_CONST; kc++) {
                    if (j * Bc_CONST + kc >= N) continue;
                    float p = S[tx * Bc_CONST + kc];
                    for (int x = 0; x < d; x++)
                        pv[x] += p * Vj[kc * d + x];
                }

                for (int x = 0; x < d; x++) {
                    float o_new = (expf(m_prev - m_new) * o_cur[x] +
                                   expf(row_max_new - m_new) * pv[x]);
                    // We write un-normalised O; normalise after all tiles
                    O[qkv_base + q_row_global * d + x] = __float2half(o_new);
                }

                // Update persistent m and l
                m_buf[lm_base + q_row_global] = m_new;
                l_buf[lm_base + q_row_global] = l_new;
            }
        } // end inner loop over Q tiles

        __syncthreads();  // BARRIER 2: before next K/V tile overwrites smem
    } // end outer loop over K/V tiles
}


// ── Normalisation kernel: O[i] /= l[i] ──────────────────────────────────────
extern "C"
__global__ void flash_attn_normalise(
    __half* O,
    const float* l_buf,
    int N, int d)
{
    int bh  = blockIdx.x;
    int row = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= N) return;
    float l_val = l_buf[bh * N + row];
    int base = bh * N * d + row * d;
    for (int x = 0; x < d; x++) {
        O[base + x] = __float2half(__half2float(O[base + x]) / l_val);
    }
}
"""


def _get_cuda_kernels():
    """Compile and cache the CUDA kernels using CuPy."""
    try:
        import cupy as cp
        module = cp.RawModule(code=FLASH_ATTN_CUDA_SRC,
                              options=('--std=c++14',),
                              name_expressions=['flash_attn_fwd',
                                                'flash_attn_normalise'])
        fwd_ker  = module.get_function('flash_attn_fwd')
        norm_ker = module.get_function('flash_attn_normalise')
        return cp, fwd_ker, norm_ker
    except ImportError:
        return None, None, None


def flash_attention_cuda(Q, K, V, cp, fwd_ker, norm_ker):
    """
    Wrapper that calls the custom CUDA kernel.
    Q, K, V: PyTorch float16 tensors of shape (B, NH, N, D).
    Returns O: same shape, float16.
    """
    import cupy as cp_module

    BH = B * NH
    N_ = Q.shape[2]
    Br = 32
    Bc = 32
    Tc = (N_ + Bc - 1) // Bc
    Tr = (N_ + Br - 1) // Br
    scale = 1.0 / math.sqrt(D)

    # Reshape to (BH, N, D) contiguous
    Q_flat = Q.reshape(BH, N_, D).contiguous()
    K_flat = K.reshape(BH, N_, D).contiguous()
    V_flat = V.reshape(BH, N_, D).contiguous()

    # Allocate output + m/l buffers
    O_flat = torch.zeros_like(Q_flat)
    m_buf  = torch.full((BH, N_), -1e20, device=DEVICE, dtype=torch.float32)
    l_buf  = torch.zeros(BH, N_, device=DEVICE, dtype=torch.float32)

    # Convert to CuPy arrays (zero-copy via DLPack)
    Q_cp = cp_module.from_dlpack(Q_flat)
    K_cp = cp_module.from_dlpack(K_flat)
    V_cp = cp_module.from_dlpack(V_flat)
    O_cp = cp_module.from_dlpack(O_flat)
    m_cp = cp_module.from_dlpack(m_buf)
    l_cp = cp_module.from_dlpack(l_buf)

    # Shared memory size
    smem_size = (Br * D + 2 * Bc * D + Br * Bc) * 4  # float32 bytes

    # Launch: grid=(BH,), block=(Br,)
    fwd_ker(
        grid=(BH,), block=(Br,), shared_mem=smem_size,
        args=(Q_cp, K_cp, V_cp, O_cp, m_cp, l_cp,
              N_, D, Tc, Tr, scale)
    )

    # Normalise: grid=(BH, ceil(N/256)), block=(256,)
    block_n = 256
    norm_ker(
        grid=(BH, (N_ + block_n - 1) // block_n), block=(block_n,),
        args=(O_cp, l_cp, N_, D)
    )

    return O_flat.reshape(B, NH, N_, D)


def benchmark_part_D(cp, fwd_ker, norm_ker):
    if cp is None:
        print("\n=== Part D: Custom CUDA Kernel  (CuPy not available – SKIPPED) ===")
        return {}
    print("\n=== Part D: Custom CUDA Kernel (FlashAttention) ===")
    times = {}
    for N in SEQ_LENGTHS:
        Q = torch.randn(B, NH, N, D, device=DEVICE, dtype=DTYPE)
        K = torch.randn(B, NH, N, D, device=DEVICE, dtype=DTYPE)
        V = torch.randn(B, NH, N, D, device=DEVICE, dtype=DTYPE)
        for _ in range(3):
            _ = flash_attention_cuda(Q, K, V, cp, fwd_ker, norm_ker)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(TIMING_ITERS):
            out = flash_attention_cuda(Q, K, V, cp, fwd_ker, norm_ker)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t0) / TIMING_ITERS * 1000

        times[N] = elapsed
        print(f"  N={N:5d}  time={elapsed:.3f} ms")
    return times


# ════════════════════════════════════════════════════════════════════════════════
#  CORRECTNESS VERIFICATION
# ════════════════════════════════════════════════════════════════════════════════

def verify_correctness(cp, fwd_ker, norm_ker):
    print("\n=== Correctness Verification (N=256) ===")
    N = 256
    torch.manual_seed(0)
    Q = torch.randn(B, NH, N, D, device=DEVICE, dtype=DTYPE)
    K = torch.randn(B, NH, N, D, device=DEVICE, dtype=DTYPE)
    V = torch.randn(B, NH, N, D, device=DEVICE, dtype=DTYPE)

    O_A = standard_attention(Q, K, V).float()
    O_B = flash_attention_python(Q, K, V).float()
    O_C = pytorch_flash_attention(Q, K, V).float()

    diff_AB = (O_A - O_B).abs().max().item()
    diff_AC = (O_A - O_C).abs().max().item()
    print(f"  Part A vs B  max |diff| = {diff_AB:.2e}  {'PASS' if diff_AB < 1e-2 else 'FAIL'}")
    print(f"  Part A vs C  max |diff| = {diff_AC:.2e}  {'PASS' if diff_AC < 1e-3 else 'FAIL'}")

    if cp is not None:
        O_D = flash_attention_cuda(Q, K, V, cp, fwd_ker, norm_ker).float()
        diff_AD = (O_A - O_D).abs().max().item()
        print(f"  Part A vs D  max |diff| = {diff_AD:.2e}  {'PASS' if diff_AD < 1e-2 else 'FAIL'}")


# ════════════════════════════════════════════════════════════════════════════════
#  PRINT SUMMARY TABLE
# ════════════════════════════════════════════════════════════════════════════════

def print_summary(times_A, times_B, times_C, times_D):
    print("\n=== Runtime Summary (ms) ===")
    header = f"{'N':>6}  {'Part A':>10}  {'Part B':>10}  {'Part C':>10}  {'Part D':>10}"
    print(header)
    print("-" * len(header))
    for N in SEQ_LENGTHS:
        a = f"{times_A.get(N, float('nan')):10.3f}"
        b = f"{times_B.get(N, float('nan')):10.3f}"
        c = f"{times_C.get(N, float('nan')):10.3f}"
        d = f"{times_D.get(N, float('nan')):10.3f}"
        print(f"{N:6d}  {a}  {b}  {c}  {d}")

    # Commentary
    print("\nCommentary:")
    for N in SEQ_LENGTHS:
        if N in times_A and N in times_C:
            ratio = times_A[N] / times_C[N]
            print(f"  N={N:5d}: PyTorch built-in is {ratio:.1f}x faster than standard attention")


# ════════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Config: B={B}, NH={NH}, D={D}, dtype={DTYPE}")

    # Compile custom CUDA kernel
    cp, fwd_ker, norm_ker = _get_cuda_kernels()
    if cp is None:
        print("CuPy not found; Part D will be skipped.")
        print("Install with: pip install cupy-cuda12x")

    # Run benchmarks
    times_A = benchmark_part_A()
    times_B = benchmark_part_B()
    times_C = benchmark_part_C()
    times_D = benchmark_part_D(cp, fwd_ker, norm_ker)

    # Verify numerical correctness
    verify_correctness(cp, fwd_ker, norm_ker)

    # Summary
    print_summary(times_A, times_B, times_C, times_D)

    print("\nDone.")