%%writefile flash_attn_kernel.cu
/*
 * flash_attn_kernel.cu
 *
 * Standalone FlashAttention forward pass CUDA kernel.
 * Compiled as a shared library (.so) and called from Python via ctypes.
 *
 * Compile on Kaggle:
 *   nvcc -O2 -shared -Xcompiler -fPIC -o flash_attn_kernel.so flash_attn_kernel.cu
 *
 * Algorithm (from the FlashAttention paper):
 *   OUTER loop: Q-tiles  i = 0..Tr-1   (one CUDA block per Q-tile × head)
 *   INNER loop: K/V-tiles j = 0..Tc-1  (stream K,V into shared memory)
 *
 *   Per-thread register state (never spills to global between j iterations):
 *     q_row[D]  : this thread's Q row  (loaded once, kept in registers)
 *     o_acc[D]  : running output accumulator
 *     row_m     : running max of attention logits
 *     row_l     : running normaliser (sum of exp)
 *
 *   After all Tc K/V tiles are processed, write O = o_acc / row_l once.
 *
 * Inputs / outputs are float32 to avoid ALL fp16 dtype-passing issues.
 * The Python wrapper converts fp16 <-> fp32 around the kernel call.
 *
 * Shared memory layout (float32, row-major):
 *   Kj : Bc x D   floats
 *   Vj : Bc x D   floats
 *   S  : Br x Bc  floats  (score scratch, one row per thread)
 *
 *   smem = (2*Bc*D + Br*Bc) * sizeof(float)
 *        = (2*32*64 + 32*32) * 4 = 20480 bytes  (well within T4's 48 KB/block)
 *
 * Launch config (set by Python wrapper):
 *   grid  = (Tr, B*NH)    2-D grid
 *   block = (Br,  1,  1)  32 threads per block
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

// ── Compile-time constants ────────────────────────────────────────────────────
#define Br   32
#define Bc   32
#define DMAX 64   // maximum (and our fixed) head dimension

// ── Kernel ────────────────────────────────────────────────────────────────────
__global__ void flash_attn_fwd_f32(
    const float* __restrict__ Q,    // (BH, N, D)  float32
    const float* __restrict__ K,    // (BH, N, D)  float32
    const float* __restrict__ V,    // (BH, N, D)  float32
    float*       __restrict__ O,    // (BH, N, D)  float32  output
    int N,                          // sequence length
    int D,                          // head dimension (<= DMAX)
    int Tc,                         // ceil(N / Bc)
    float scale)                    // 1 / sqrt(D)
{
    // ── Block identity ────────────────────────────────────────────────────
    const int i  = blockIdx.x;   // Q-tile index  (0 .. Tr-1)
    const int bh = blockIdx.y;   // batch*head    (0 .. BH-1)
    const int tx = threadIdx.x;  // thread row within Q-tile (0 .. Br-1)

    // Global query row owned by this thread
    const int q_row = i * Br + tx;

    // Base pointer for this (bh) slice
    const int base = bh * N * D;

    // ── Shared memory ─────────────────────────────────────────────────────
    extern __shared__ float smem[];
    float* Kj = smem;                  // Bc x D
    float* Vj = Kj + Bc * D;          // Bc x D
    float* S  = Vj + Bc * D;          // Br x Bc  (each thread owns row tx)

    // ── Register state (persists across all j iterations) ─────────────────
    float q_reg[DMAX];
    float o_acc[DMAX];
    float row_m = -1e30f; // Tracks running max for numerical stability (initialise very small)
    float row_l = 0.0f; // Tracks running normaliser (sum of exp, initialised zero since exp(-inf) = 0)

    #pragma unroll
    for (int x = 0; x < DMAX; x++) o_acc[x] = 0.0f;

    // Load this thread's Q row once into registers
    if (q_row < N) {
        #pragma unroll
        for (int x = 0; x < DMAX; x++)
            q_reg[x] = (x < D) ? Q[base + q_row * D + x] : 0.0f;
    } else {
        #pragma unroll
        for (int x = 0; x < DMAX; x++) q_reg[x] = 0.0f;
    }

    // ── Inner loop: stream over Tc K/V tiles ──────────────────────────────
    for (int j = 0; j < Tc; j++) {

        // Cooperatively load K-tile and V-tile into shared memory.
        // Thread tx loads the row (j*Bc + tx) of K and V.
        const int kv_row = j * Bc + tx;
        if (kv_row < N) {
            #pragma unroll
            for (int x = 0; x < DMAX; x++) {
                Kj[tx * D + x] = (x < D) ? K[base + kv_row * D + x] : 0.0f;
                Vj[tx * D + x] = (x < D) ? V[base + kv_row * D + x] : 0.0f;
            }
        } else {
            #pragma unroll
            for (int x = 0; x < DMAX; x++) {
                Kj[tx * D + x] = 0.0f;
                Vj[tx * D + x] = 0.0f;
            }
        }
        __syncthreads();  // BARRIER 1: K/V tile is in smem

        // Each thread independently processes its own Q row
        if (q_row < N) {

            // ── Step 3: compute Bc dot products, find tile max ─────────────
            float tile_max = -1e30f;
            for (int kc = 0; kc < Bc; kc++) {
                const int kv_col = j * Bc + kc;
                if (kv_col >= N) {
                    S[tx * Bc + kc] = -1e30f;
                    continue;
                }
                float dot = 0.0f;
                #pragma unroll
                for (int x = 0; x < DMAX; x++)
                    dot += q_reg[x] * Kj[kc * D + x]; // Kj is row-major in smem, so index as [col * D + x]
                S[tx * Bc + kc] = dot * scale;
                if (S[tx * Bc + kc] > tile_max)
                    tile_max = S[tx * Bc + kc];
            }

            // ── Step 4: exponentiate and accumulate tile sum ───────────────
            float l_tilde = 0.0f;
            for (int kc = 0; kc < Bc; kc++) {
                const int kv_col = j * Bc + kc;
                if (kv_col >= N) { S[tx * Bc + kc] = 0.0f; continue; }
                S[tx * Bc + kc] = expf(S[tx * Bc + kc] - tile_max);
                l_tilde += S[tx * Bc + kc];
            }

            // ── Step 5: online softmax merge ──────────────────────────────
            const float m_new = fmaxf(row_m, tile_max);
            const float l_new = expf(row_m    - m_new) * row_l // rescaled old accum
                               + expf(tile_max - m_new) * l_tilde; // rescaled new accum

            const float alpha = expf(row_m    - m_new);  // rescale old accum
            const float beta  = expf(tile_max - m_new);  // rescale new P*V

            // Compute P_tilde * V_tile and fold into o_acc
            #pragma unroll
            for (int x = 0; x < DMAX; x++) {
                if (x >= D) break;
                float pv = 0.0f;
                for (int kc = 0; kc < Bc; kc++) {
                    const int kv_col = j * Bc + kc;
                    if (kv_col >= N) continue;
                    pv += S[tx * Bc + kc] * Vj[kc * D + x];
                }
                o_acc[x] = alpha * o_acc[x] + beta * pv;
            }

            row_m = m_new;
            row_l = l_new;
        }

        __syncthreads();  // BARRIER 2: all threads done before next K/V tile
    }

    // ── Write normalised output ONCE to global memory ─────────────────────
    if (q_row < N) {
        const float inv_l = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
        #pragma unroll
        for (int x = 0; x < DMAX; x++) {
            if (x >= D) break;
            O[base + q_row * D + x] = o_acc[x] * inv_l;
        }
    }
}

// ── C-linkage entry point called from Python ctypes ──────────────────────────
extern "C" {

/*
 * flash_attn_forward(Q, K, V, O, B, NH, N, D)
 *
 * All pointers are device float32 arrays of shape (B*NH, N, D) in row-major order.
 * The caller allocates O (zeroed or uninitialized — kernel overwrites fully).
 */
void flash_attn_forward(
    const float* Q,
    const float* K,
    const float* V,
    float*       O,
    int total_BH,   // B * NH
    int N,
    int D)
{
    const float scale = 1.0f / sqrtf((float)D);
    const int Tr = (N + Br - 1) / Br;
    const int Tc = (N + Bc - 1) / Bc;

    // grid  = (Tr, total_BH)
    // block = (Br,)
    dim3 grid(Tr, total_BH);
    dim3 block(Br);

    // smem = (2*Bc*D + Br*Bc) * sizeof(float)
    const size_t smem = (2 * Bc * D + Br * Bc) * sizeof(float);

    flash_attn_fwd_f32<<<grid, block, smem>>>(Q, K, V, O, N, D, Tc, scale);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "flash_attn_fwd_f32 launch error: %s\n",
                cudaGetErrorString(err));
    }
}

} // extern "C"
