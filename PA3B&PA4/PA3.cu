/*
 * PA3 Part B: Gradient Checkpointing in CUDA
 *
 * Network: Input -> FC1 -> ReLU -> FC2 -> ReLU -> FC3 -> ReLU -> FC4 -> Output
 * Dimensions:
 *   N   = 1024  (batch size)
 *   IN  = 512   (input features)
 *   H1  = 2048  (hidden 1 width)
 *   H2  = 2048  (hidden 2 width)
 *   H3  = 2048  (hidden 3 width)
 *   OUT = 512   (output features)
 *
 * Loss:      MSE
 * Optimizer: SGD, lr = 0.001
 *
 * Part B.1: Baseline  - all intermediate activations kept in GPU memory
 * Part B.2: Checkpointed - only A2 (N x H2) and Z4 (N x OUT) kept persistently;
 *           all other activations recomputed during backward pass.
 *
 * Compile (on Kaggle / any CUDA-enabled machine):
 *   nvcc -O2 -o pa3_partB pa3_partB_gradient_checkpointing.cu
 * Run:
 *   ./pa3_partB
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

// ─────────────────────────── helper macros ────────────────────────────────────
#define CHECK_CUDA(call)                                                         \
  do {                                                                           \
    cudaError_t err = (call);                                                    \
    if (err != cudaSuccess) {                                                    \
      fprintf(stderr, "CUDA error at %s:%d  %s\n", __FILE__, __LINE__,         \
              cudaGetErrorString(err));                                           \
      exit(EXIT_FAILURE);                                                         \
    }                                                                            \
  } while (0)

// ─────────────────────────── problem dimensions ───────────────────────────────
static const int N_BATCH = 1024;
static const int IN_F    = 512;
static const int H1_F    = 2048;
static const int H2_F    = 2048;
static const int H3_F    = 2048;
static const int OUT_F   = 512;

static const float LR    = 0.001f;
static const int ITERS   = 100;
static const int TILE    = 16;   // tile width for matmul kernels

// ═══════════════════════════════════════════════════════════════════════════════
//  CUDA KERNELS
// ═══════════════════════════════════════════════════════════════════════════════

// ─── Tiled matrix multiplication: C = A * B ───────────────────────────────────
//  A: M x K  (row-major)
//  B: K x N_  (row-major)
//  C: M x N_ (row-major)
__global__ void matmul_kernel(const float* __restrict__ A,
                               const float* __restrict__ B,
                               float*       __restrict__ C,
                               int M, int K, int N_)
{
    __shared__ float sA[TILE][TILE];
    __shared__ float sB[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int aCol = t * TILE + threadIdx.x;
        int bRow = t * TILE + threadIdx.y;
        sA[threadIdx.y][threadIdx.x] = (row < M && aCol < K) ? A[row * K + aCol] : 0.0f;
        sB[threadIdx.y][threadIdx.x] = (bRow < K && col < N_) ? B[bRow * N_ + col] : 0.0f;
        __syncthreads();

        for (int k = 0; k < TILE; ++k) acc += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N_) C[row * N_ + col] = acc;
}

// ─── Tiled matmul: C = A^T * B  (A is K x M, treat as M x K transposed) ──────
//  transA=true:  C[i][j] = sum_k A[k][i] * B[k][j]   (A^T * B)
//  transB=true:  C[i][j] = sum_k A[i][k] * B[j][k]   (A * B^T)
__global__ void matmul_transA_kernel(const float* __restrict__ A,
                                      const float* __restrict__ B,
                                      float*       __restrict__ C,
                                      int M, int K, int N_)
// C(M x N_) = A^T(M x K where A is K x M) * B(K x N_)
// i.e. A stored as K x M,  C[i][j] = sum_{k} A[k*M + i] * B[k*N_ + j]
{
    __shared__ float sA[TILE][TILE];
    __shared__ float sB[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;  // indexes M dimension
    int col = blockIdx.x * TILE + threadIdx.x;  // indexes N_ dimension
    float acc = 0.0f;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int aRow = t * TILE + threadIdx.x;   // k dimension for A (A is K x M)
        int bRow = t * TILE + threadIdx.y;   // k dimension for B
        // A[aRow][row]  (transposed access)
        sA[threadIdx.y][threadIdx.x] = (aRow < K && row < M) ? A[aRow * M + row] : 0.0f;
        sB[threadIdx.y][threadIdx.x] = (bRow < K && col < N_) ? B[bRow * N_ + col] : 0.0f;
        __syncthreads();

        for (int k = 0; k < TILE; ++k) acc += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N_) C[row * N_ + col] = acc;
}

// ─── Tiled matmul: C = A * B^T ────────────────────────────────────────────────
//  A: M x K, B: N_ x K (stored row-major), C: M x N_
__global__ void matmul_transB_kernel(const float* __restrict__ A,
                                      const float* __restrict__ B,
                                      float*       __restrict__ C,
                                      int M, int K, int N_)
{
    __shared__ float sA[TILE][TILE];
    __shared__ float sB[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int aCol = t * TILE + threadIdx.x;
        int bCol = t * TILE + threadIdx.y;   // B^T: B[col][k] -> B[col*K + k]
        sA[threadIdx.y][threadIdx.x] = (row < M && aCol < K) ? A[row * K + aCol] : 0.0f;
        sB[threadIdx.y][threadIdx.x] = (col < N_ && bCol < K) ? B[col * K + bCol] : 0.0f;
        __syncthreads();

        for (int k = 0; k < TILE; ++k) acc += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N_) C[row * N_ + col] = acc;
}

// ─── Add bias (broadcast over rows): Z[i][j] += b[j] ─────────────────────────
__global__ void add_bias_kernel(float* Z, const float* b, int rows, int cols)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) Z[idx] += b[idx % cols];
}

// ─── ReLU forward: A = max(0, Z) ──────────────────────────────────────────────
__global__ void relu_forward_kernel(const float* Z, float* A, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) A[idx] = (Z[idx] > 0.0f) ? Z[idx] : 0.0f;
}

// ─── ReLU backward: dZ = dA * (Z > 0) ────────────────────────────────────────
__global__ void relu_backward_kernel(float* dZ, const float* dA, const float* Z, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dZ[idx] = (Z[idx] > 0.0f) ? dA[idx] : 0.0f;
}

// ─── MSE loss gradient: dZ4[i] = 2*(Z4[i] - y[i]) / |S| ──────────────────────
__global__ void mse_grad_kernel(float* dZ4, const float* Z4, const float* Y,
                                 int n_elem)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elem)
        dZ4[idx] = 2.0f * (Z4[idx] - Y[idx]) / (float)n_elem;
}

// ─── Sum gradient over rows to get bias gradient: db[j] = sum_i dZ[i][j] ─────
__global__ void sum_rows_kernel(const float* dZ, float* db, int rows, int cols)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < cols) {
        float s = 0.0f;
        for (int i = 0; i < rows; ++i) s += dZ[i * cols + j];
        db[j] = s;
    }
}

// ─── SGD update: p = p - lr * dp ──────────────────────────────────────────────
__global__ void sgd_update_kernel(float* p, const float* dp, float lr, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) p[idx] -= lr * dp[idx];
}

// ═══════════════════════════════════════════════════════════════════════════════
//  HOST HELPER WRAPPERS
// ═══════════════════════════════════════════════════════════════════════════════

static void launch_matmul(const float* A, const float* B, float* C,
                           int M, int K, int Nk)
{
    dim3 block(TILE, TILE);
    dim3 grid((Nk + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matmul_kernel<<<grid, block>>>(A, B, C, M, K, Nk);
}

static void launch_matmul_transA(const float* A, const float* B, float* C,
                                  int M, int K, int Nk)
// C(M x Nk) = A^T * B   where A is (K x M)
{
    dim3 block(TILE, TILE);
    dim3 grid((Nk + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matmul_transA_kernel<<<grid, block>>>(A, B, C, M, K, Nk);
}

static void launch_matmul_transB(const float* A, const float* B, float* C,
                                  int M, int K, int Nk)
// C(M x Nk) = A * B^T   where B is (Nk x K)
{
    dim3 block(TILE, TILE);
    dim3 grid((Nk + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matmul_transB_kernel<<<grid, block>>>(A, B, C, M, K, Nk);
}

static void launch_add_bias(float* Z, const float* b, int rows, int cols)
{
    int total = rows * cols;
    add_bias_kernel<<<(total + 255) / 256, 256>>>(Z, b, rows, cols);
}

static void launch_relu_fwd(const float* Z, float* A, int n)
{
    relu_forward_kernel<<<(n + 255) / 256, 256>>>(Z, A, n);
}

static void launch_relu_bwd(float* dZ, const float* dA, const float* Z, int n)
{
    relu_backward_kernel<<<(n + 255) / 256, 256>>>(dZ, dA, Z, n);
}

static void launch_sum_rows(const float* dZ, float* db, int rows, int cols)
{
    sum_rows_kernel<<<(cols + 255) / 256, 256>>>(dZ, db, rows, cols);
}

static void launch_sgd(float* p, const float* dp, float lr, int n)
{
    sgd_update_kernel<<<(n + 255) / 256, 256>>>(p, dp, lr, n);
}

// ─── Random initializer (host, then copy to device) ───────────────────────────
static float* alloc_and_init_gpu(int n, float scale)
{
    float* h = (float*)malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i)
        h[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f * scale;
    float* d;
    CHECK_CUDA(cudaMalloc(&d, n * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice));
    free(h);
    return d;
}

static float* alloc_zero_gpu(int n)
{
    float* d;
    CHECK_CUDA(cudaMalloc(&d, n * sizeof(float)));
    CHECK_CUDA(cudaMemset(d, 0, n * sizeof(float)));
    return d;
}

// ═══════════════════════════════════════════════════════════════════════════════
//  FORWARD & BACKWARD PASSES
// ═══════════════════════════════════════════════════════════════════════════════

// ─── BASELINE forward pass ────────────────────────────────────────────────────
static void forward_baseline(
    const float* X,
    const float* W1, const float* b1,
    const float* W2, const float* b2,
    const float* W3, const float* b3,
    const float* W4, const float* b4,
    float* Z1, float* A1,
    float* Z2, float* A2,
    float* Z3, float* A3,
    float* Z4)
{
    launch_matmul(X,  W1, Z1, N_BATCH, IN_F, H1_F);  launch_add_bias(Z1, b1, N_BATCH, H1_F);
    launch_relu_fwd(Z1, A1, N_BATCH * H1_F);
    launch_matmul(A1, W2, Z2, N_BATCH, H1_F, H2_F);  launch_add_bias(Z2, b2, N_BATCH, H2_F);
    launch_relu_fwd(Z2, A2, N_BATCH * H2_F);
    launch_matmul(A2, W3, Z3, N_BATCH, H2_F, H3_F);  launch_add_bias(Z3, b3, N_BATCH, H3_F);
    launch_relu_fwd(Z3, A3, N_BATCH * H3_F);
    launch_matmul(A3, W4, Z4, N_BATCH, H3_F, OUT_F);  launch_add_bias(Z4, b4, N_BATCH, OUT_F);
}

// ─── BASELINE backward pass ───────────────────────────────────────────────────
static void backward_baseline(
    const float* X,
    const float* W1, const float* W2, const float* W3, const float* W4,
    const float* Z1, const float* A1,
    const float* Z2, const float* A2,
    const float* Z3, const float* A3,
    const float* Z4, const float* Y,
    float* dW1, float* db1,
    float* dW2, float* db2,
    float* dW3, float* db3,
    float* dW4, float* db4,
    // temp gradient buffers (preallocated)
    float* dZ4,
    float* dA3, float* dZ3,
    float* dA2, float* dZ2,
    float* dA1, float* dZ1)
{
    int n_elem4 = N_BATCH * OUT_F;
    // dZ4
    mse_grad_kernel<<<(n_elem4 + 255) / 256, 256>>>(dZ4, Z4, Y, n_elem4);

    // Layer 4: Z4 = A3 * W4 + b4
    launch_matmul_transA(A3, dZ4, dW4, H3_F, N_BATCH, OUT_F);  // dW4 = A3^T * dZ4
    launch_sum_rows(dZ4, db4, N_BATCH, OUT_F);
    launch_matmul_transB(dZ4, W4, dA3, N_BATCH, OUT_F, H3_F);  // dA3 = dZ4 * W4^T

    // Layer 3: Z3 = A2 * W3 + b3,  A3 = ReLU(Z3)
    launch_relu_bwd(dZ3, dA3, Z3, N_BATCH * H3_F);
    launch_matmul_transA(A2, dZ3, dW3, H2_F, N_BATCH, H3_F);
    launch_sum_rows(dZ3, db3, N_BATCH, H3_F);
    launch_matmul_transB(dZ3, W3, dA2, N_BATCH, H3_F, H2_F);

    // Layer 2: Z2 = A1 * W2 + b2,  A2 = ReLU(Z2)
    launch_relu_bwd(dZ2, dA2, Z2, N_BATCH * H2_F);
    launch_matmul_transA(A1, dZ2, dW2, H1_F, N_BATCH, H2_F);
    launch_sum_rows(dZ2, db2, N_BATCH, H2_F);
    launch_matmul_transB(dZ2, W2, dA1, N_BATCH, H2_F, H1_F);

    // Layer 1: Z1 = X * W1 + b1,  A1 = ReLU(Z1)
    launch_relu_bwd(dZ1, dA1, Z1, N_BATCH * H1_F);
    launch_matmul_transA(X, dZ1, dW1, IN_F, N_BATCH, H1_F);
    launch_sum_rows(dZ1, db1, N_BATCH, H1_F);
    // dX not needed (no layer before)
}

// ─── CHECKPOINTED forward pass ────────────────────────────────────────────────
// Keeps only A2_checkpoint (N x H2) and Z4_out (N x OUT) persistently.
// All other intermediate buffers are allocated inside, used, and freed.
static void forward_checkpointed(
    const float* X,
    const float* W1, const float* b1,
    const float* W2, const float* b2,
    const float* W3, const float* b3,
    const float* W4, const float* b4,
    float* A2_checkpoint,   // persistent output
    float* Z4_out)          // persistent output
{
    // ── First half: X -> Z1 -> A1 -> Z2 -> A2  (discard Z1, A1, Z2 after) ──
    float *Z1, *A1, *Z2;
    CHECK_CUDA(cudaMalloc(&Z1, N_BATCH * H1_F * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&A1, N_BATCH * H1_F * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&Z2, N_BATCH * H2_F * sizeof(float)));

    launch_matmul(X,  W1, Z1, N_BATCH, IN_F,  H1_F); launch_add_bias(Z1, b1, N_BATCH, H1_F);
    launch_relu_fwd(Z1, A1, N_BATCH * H1_F);
    launch_matmul(A1, W2, Z2, N_BATCH, H1_F, H2_F);  launch_add_bias(Z2, b2, N_BATCH, H2_F);
    // A2 = ReLU(Z2) -> store into checkpoint
    launch_relu_fwd(Z2, A2_checkpoint, N_BATCH * H2_F);

    CHECK_CUDA(cudaFree(Z1));
    CHECK_CUDA(cudaFree(A1));
    CHECK_CUDA(cudaFree(Z2));

    // ── Second half: A2 -> Z3 -> A3 -> Z4  (discard Z3, A3) ──
    float *Z3, *A3;
    CHECK_CUDA(cudaMalloc(&Z3, N_BATCH * H3_F * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&A3, N_BATCH * H3_F * sizeof(float)));

    launch_matmul(A2_checkpoint, W3, Z3, N_BATCH, H2_F, H3_F); launch_add_bias(Z3, b3, N_BATCH, H3_F);
    launch_relu_fwd(Z3, A3, N_BATCH * H3_F);
    launch_matmul(A3, W4, Z4_out, N_BATCH, H3_F, OUT_F);       launch_add_bias(Z4_out, b4, N_BATCH, OUT_F);

    CHECK_CUDA(cudaFree(Z3));
    CHECK_CUDA(cudaFree(A3));
}

// ─── CHECKPOINTED backward pass ───────────────────────────────────────────────
// Phase 1: recompute all discarded activations from checkpoint.
// Phase 2: standard backprop.
// Phase 3: free temporaries.
static void backward_checkpointed(
    const float* X,
    const float* W1, const float* W2, const float* W3, const float* W4,
    const float* b1, const float* b2, const float* b3,
    const float* A2_ckpt,   // persistent checkpoint
    const float* Z4_out,    // persistent final output
    const float* Y,
    float* dW1, float* db1,
    float* dW2, float* db2,
    float* dW3, float* db3,
    float* dW4, float* db4,
    // preallocated gradient buffers
    float* dZ4,
    float* dA3, float* dZ3,
    float* dA2, float* dZ2,
    float* dA1, float* dZ1)
{
    // ─── Phase 1: Recompute discarded activations ──────────────────────────
    float *Z1, *A1, *Z2, *Z3, *A3;
    CHECK_CUDA(cudaMalloc(&Z1, N_BATCH * H1_F * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&A1, N_BATCH * H1_F * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&Z2, N_BATCH * H2_F * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&Z3, N_BATCH * H3_F * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&A3, N_BATCH * H3_F * sizeof(float)));

    // Recompute first half from X
    launch_matmul(X,  W1, Z1, N_BATCH, IN_F,  H1_F); launch_add_bias(Z1, b1, N_BATCH, H1_F);
    launch_relu_fwd(Z1, A1, N_BATCH * H1_F);
    launch_matmul(A1, W2, Z2, N_BATCH, H1_F, H2_F);  launch_add_bias(Z2, b2, N_BATCH, H2_F);
    // Note: A2 is already available as A2_ckpt — no need to recompute

    // Recompute second half from A2_ckpt
    launch_matmul(A2_ckpt, W3, Z3, N_BATCH, H2_F, H3_F); launch_add_bias(Z3, b3, N_BATCH, H3_F);
    launch_relu_fwd(Z3, A3, N_BATCH * H3_F);

    // ─── Phase 2: Backprop (identical to baseline once activations available) ──
    int n_elem4 = N_BATCH * OUT_F;
    mse_grad_kernel<<<(n_elem4 + 255) / 256, 256>>>(dZ4, Z4_out, Y, n_elem4);

    launch_matmul_transA(A3, dZ4, dW4, H3_F, N_BATCH, OUT_F);
    launch_sum_rows(dZ4, db4, N_BATCH, OUT_F);
    launch_matmul_transB(dZ4, W4, dA3, N_BATCH, OUT_F, H3_F);

    launch_relu_bwd(dZ3, dA3, Z3, N_BATCH * H3_F);
    launch_matmul_transA(A2_ckpt, dZ3, dW3, H2_F, N_BATCH, H3_F);
    launch_sum_rows(dZ3, db3, N_BATCH, H3_F);
    launch_matmul_transB(dZ3, W3, dA2, N_BATCH, H3_F, H2_F);

    launch_relu_bwd(dZ2, dA2, Z2, N_BATCH * H2_F);
    launch_matmul_transA(A1, dZ2, dW2, H1_F, N_BATCH, H2_F);
    launch_sum_rows(dZ2, db2, N_BATCH, H2_F);
    launch_matmul_transB(dZ2, W2, dA1, N_BATCH, H2_F, H1_F);

    launch_relu_bwd(dZ1, dA1, Z1, N_BATCH * H1_F);
    launch_matmul_transA(X, dZ1, dW1, IN_F, N_BATCH, H1_F);
    launch_sum_rows(dZ1, db1, N_BATCH, H1_F);

    // ─── Phase 3: Free temporaries ─────────────────────────────────────────
    CHECK_CUDA(cudaFree(Z1));
    CHECK_CUDA(cudaFree(A1));
    CHECK_CUDA(cudaFree(Z2));
    CHECK_CUDA(cudaFree(Z3));
    CHECK_CUDA(cudaFree(A3));
}

// ─── Apply SGD to all parameters ──────────────────────────────────────────────
static void apply_sgd(
    float* W1, float* b1, float* W2, float* b2,
    float* W3, float* b3, float* W4, float* b4,
    const float* dW1, const float* db1,
    const float* dW2, const float* db2,
    const float* dW3, const float* db3,
    const float* dW4, const float* db4)
{
    launch_sgd(W1, dW1, LR, IN_F  * H1_F);
    launch_sgd(b1, db1, LR, H1_F);
    launch_sgd(W2, dW2, LR, H1_F  * H2_F);
    launch_sgd(b2, db2, LR, H2_F);
    launch_sgd(W3, dW3, LR, H2_F  * H3_F);
    launch_sgd(b3, db3, LR, H3_F);
    launch_sgd(W4, dW4, LR, H3_F  * OUT_F);
    launch_sgd(b4, db4, LR, OUT_F);
}

// ═══════════════════════════════════════════════════════════════════════════════
//  MAIN
// ═══════════════════════════════════════════════════════════════════════════════
int main()
{
    srand(42);
    printf("=== PA3 Part B: Gradient Checkpointing ===\n\n");

    // ── Allocate and initialize weights / biases ───────────────────────────────
    float scale = 0.01f;
    float *W1 = alloc_and_init_gpu(IN_F  * H1_F, scale);
    float *b1 = alloc_zero_gpu(H1_F);
    float *W2 = alloc_and_init_gpu(H1_F  * H2_F, scale);
    float *b2 = alloc_zero_gpu(H2_F);
    float *W3 = alloc_and_init_gpu(H2_F  * H3_F, scale);
    float *b3 = alloc_zero_gpu(H3_F);
    float *W4 = alloc_and_init_gpu(H3_F  * OUT_F, scale);
    float *b4 = alloc_zero_gpu(OUT_F);

    // ── Input X and target Y ───────────────────────────────────────────────────
    float *X = alloc_and_init_gpu(N_BATCH * IN_F,  0.1f);
    float *Y = alloc_and_init_gpu(N_BATCH * OUT_F, 0.1f);

    // ─────────────────────────────────────────────────────────────────────────
    //  PART B.1 — BASELINE
    // ─────────────────────────────────────────────────────────────────────────
    printf("--- Part B.1: Baseline ---\n");

    // Preallocate all intermediate activation buffers
    float *Z1_b = alloc_zero_gpu(N_BATCH * H1_F);
    float *A1_b = alloc_zero_gpu(N_BATCH * H1_F);
    float *Z2_b = alloc_zero_gpu(N_BATCH * H2_F);
    float *A2_b = alloc_zero_gpu(N_BATCH * H2_F);
    float *Z3_b = alloc_zero_gpu(N_BATCH * H3_F);
    float *A3_b = alloc_zero_gpu(N_BATCH * H3_F);
    float *Z4_b = alloc_zero_gpu(N_BATCH * OUT_F);

    // Preallocate gradient buffers
    float *dW1 = alloc_zero_gpu(IN_F  * H1_F);
    float *db1 = alloc_zero_gpu(H1_F);
    float *dW2 = alloc_zero_gpu(H1_F  * H2_F);
    float *db2 = alloc_zero_gpu(H2_F);
    float *dW3 = alloc_zero_gpu(H2_F  * H3_F);
    float *db3 = alloc_zero_gpu(H3_F);
    float *dW4 = alloc_zero_gpu(H3_F  * OUT_F);
    float *db4 = alloc_zero_gpu(OUT_F);

    float *dZ4_b  = alloc_zero_gpu(N_BATCH * OUT_F);
    float *dA3_b  = alloc_zero_gpu(N_BATCH * H3_F);
    float *dZ3_b  = alloc_zero_gpu(N_BATCH * H3_F);
    float *dA2_b  = alloc_zero_gpu(N_BATCH * H2_F);
    float *dZ2_b  = alloc_zero_gpu(N_BATCH * H2_F);
    float *dA1_b  = alloc_zero_gpu(N_BATCH * H1_F);
    float *dZ1_b  = alloc_zero_gpu(N_BATCH * H1_F);

    // ── Measure GPU memory consumed by baseline ────────────────────────────────
    CHECK_CUDA(cudaDeviceSynchronize());
    size_t free_mem_b, total_mem;
    CHECK_CUDA(cudaMemGetInfo(&free_mem_b, &total_mem));
    size_t used_baseline = total_mem - free_mem_b;
    printf("  GPU memory used (baseline, after all allocs): %.2f MB\n",
           used_baseline / (1024.0 * 1024.0));

    // ── Warm-up iteration ──────────────────────────────────────────────────────
    forward_baseline(X, W1,b1,W2,b2,W3,b3,W4,b4,
                     Z1_b,A1_b,Z2_b,A2_b,Z3_b,A3_b,Z4_b);
    backward_baseline(X, W1,W2,W3,W4, Z1_b,A1_b,Z2_b,A2_b,Z3_b,A3_b,Z4_b,Y,
                      dW1,db1,dW2,db2,dW3,db3,dW4,db4,
                      dZ4_b,dA3_b,dZ3_b,dA2_b,dZ2_b,dA1_b,dZ1_b);
    apply_sgd(W1,b1,W2,b2,W3,b3,W4,b4,dW1,db1,dW2,db2,dW3,db3,dW4,db4);
    CHECK_CUDA(cudaDeviceSynchronize());

    // ── Timed loop ─────────────────────────────────────────────────────────────
    cudaEvent_t evFwdStart, evFwdStop, evBwdStart, evBwdStop;
    CHECK_CUDA(cudaEventCreate(&evFwdStart));
    CHECK_CUDA(cudaEventCreate(&evFwdStop));
    CHECK_CUDA(cudaEventCreate(&evBwdStart));
    CHECK_CUDA(cudaEventCreate(&evBwdStop));

    float total_fwd_b = 0.0f, total_bwd_b = 0.0f;

    for (int it = 0; it < ITERS; ++it) {
        CHECK_CUDA(cudaEventRecord(evFwdStart));
        forward_baseline(X, W1,b1,W2,b2,W3,b3,W4,b4,
                         Z1_b,A1_b,Z2_b,A2_b,Z3_b,A3_b,Z4_b);
        CHECK_CUDA(cudaEventRecord(evFwdStop));
        CHECK_CUDA(cudaEventSynchronize(evFwdStop));
        float ms; CHECK_CUDA(cudaEventElapsedTime(&ms, evFwdStart, evFwdStop));
        total_fwd_b += ms;

        CHECK_CUDA(cudaEventRecord(evBwdStart));
        backward_baseline(X, W1,W2,W3,W4, Z1_b,A1_b,Z2_b,A2_b,Z3_b,A3_b,Z4_b,Y,
                          dW1,db1,dW2,db2,dW3,db3,dW4,db4,
                          dZ4_b,dA3_b,dZ3_b,dA2_b,dZ2_b,dA1_b,dZ1_b);
        CHECK_CUDA(cudaEventRecord(evBwdStop));
        CHECK_CUDA(cudaEventSynchronize(evBwdStop));
        CHECK_CUDA(cudaEventElapsedTime(&ms, evBwdStart, evBwdStop));
        total_bwd_b += ms;

        apply_sgd(W1,b1,W2,b2,W3,b3,W4,b4,dW1,db1,dW2,db2,dW3,db3,dW4,db4);
    }

    printf("  Avg forward  time: %.3f ms\n", total_fwd_b / ITERS);
    printf("  Avg backward time: %.3f ms\n", total_bwd_b / ITERS);
    printf("  Avg total    time: %.3f ms\n\n", (total_fwd_b + total_bwd_b) / ITERS);

    // ── Free baseline activation buffers ──────────────────────────────────────
    CHECK_CUDA(cudaFree(Z1_b)); CHECK_CUDA(cudaFree(A1_b));
    CHECK_CUDA(cudaFree(Z2_b)); CHECK_CUDA(cudaFree(A2_b));
    CHECK_CUDA(cudaFree(Z3_b)); CHECK_CUDA(cudaFree(A3_b));
    CHECK_CUDA(cudaFree(Z4_b));
    CHECK_CUDA(cudaFree(dZ4_b));
    CHECK_CUDA(cudaFree(dA3_b)); CHECK_CUDA(cudaFree(dZ3_b));
    CHECK_CUDA(cudaFree(dA2_b)); CHECK_CUDA(cudaFree(dZ2_b));
    CHECK_CUDA(cudaFree(dA1_b)); CHECK_CUDA(cudaFree(dZ1_b));

    // ─────────────────────────────────────────────────────────────────────────
    //  PART B.2 — GRADIENT CHECKPOINTING
    // ─────────────────────────────────────────────────────────────────────────
    printf("--- Part B.2: Gradient Checkpointing ---\n");

    // Re-initialize weights to same values for fair comparison
    srand(42);
    float *W1c = alloc_and_init_gpu(IN_F  * H1_F, scale);
    float *b1c = alloc_zero_gpu(H1_F);
    float *W2c = alloc_and_init_gpu(H1_F  * H2_F, scale);
    float *b2c = alloc_zero_gpu(H2_F);
    float *W3c = alloc_and_init_gpu(H2_F  * H3_F, scale);
    float *b3c = alloc_zero_gpu(H3_F);
    float *W4c = alloc_and_init_gpu(H3_F  * OUT_F, scale);
    float *b4c = alloc_zero_gpu(OUT_F);

    // Persistent checkpoint buffers (A2 and Z4)
    float *A2_ckpt = alloc_zero_gpu(N_BATCH * H2_F);
    float *Z4_ckpt = alloc_zero_gpu(N_BATCH * OUT_F);

    // Gradient buffers (same shapes as baseline)
    float *dW1c = alloc_zero_gpu(IN_F  * H1_F);
    float *db1c = alloc_zero_gpu(H1_F);
    float *dW2c = alloc_zero_gpu(H1_F  * H2_F);
    float *db2c = alloc_zero_gpu(H2_F);
    float *dW3c = alloc_zero_gpu(H2_F  * H3_F);
    float *db3c = alloc_zero_gpu(H3_F);
    float *dW4c = alloc_zero_gpu(H3_F  * OUT_F);
    float *db4c = alloc_zero_gpu(OUT_F);

    float *dZ4c  = alloc_zero_gpu(N_BATCH * OUT_F);
    float *dA3c  = alloc_zero_gpu(N_BATCH * H3_F);
    float *dZ3c  = alloc_zero_gpu(N_BATCH * H3_F);
    float *dA2c  = alloc_zero_gpu(N_BATCH * H2_F);
    float *dZ2c  = alloc_zero_gpu(N_BATCH * H2_F);
    float *dA1c  = alloc_zero_gpu(N_BATCH * H1_F);
    float *dZ1c  = alloc_zero_gpu(N_BATCH * H1_F);

    // ── Measure GPU memory consumed by checkpointed setup ─────────────────────
    CHECK_CUDA(cudaDeviceSynchronize());
    size_t free_mem_c;
    CHECK_CUDA(cudaMemGetInfo(&free_mem_c, &total_mem));
    size_t used_ckpt = total_mem - free_mem_c;
    printf("  GPU memory used (checkpointed, after persistent allocs): %.2f MB\n",
           used_ckpt / (1024.0 * 1024.0));

    // ── Warm-up ────────────────────────────────────────────────────────────────
    forward_checkpointed(X, W1c,b1c,W2c,b2c,W3c,b3c,W4c,b4c, A2_ckpt, Z4_ckpt);
    backward_checkpointed(X, W1c,W2c,W3c,W4c, b1c,b2c,b3c,
                          A2_ckpt, Z4_ckpt, Y,
                          dW1c,db1c,dW2c,db2c,dW3c,db3c,dW4c,db4c,
                          dZ4c,dA3c,dZ3c,dA2c,dZ2c,dA1c,dZ1c);
    apply_sgd(W1c,b1c,W2c,b2c,W3c,b3c,W4c,b4c,dW1c,db1c,dW2c,db2c,dW3c,db3c,dW4c,db4c);
    CHECK_CUDA(cudaDeviceSynchronize());

    // ── Timed loop ─────────────────────────────────────────────────────────────
    float total_fwd_c = 0.0f, total_bwd_c = 0.0f;

    for (int it = 0; it < ITERS; ++it) {
        CHECK_CUDA(cudaEventRecord(evFwdStart));
        forward_checkpointed(X, W1c,b1c,W2c,b2c,W3c,b3c,W4c,b4c, A2_ckpt, Z4_ckpt);
        CHECK_CUDA(cudaEventRecord(evFwdStop));
        CHECK_CUDA(cudaEventSynchronize(evFwdStop));
        float ms; CHECK_CUDA(cudaEventElapsedTime(&ms, evFwdStart, evFwdStop));
        total_fwd_c += ms;

        CHECK_CUDA(cudaEventRecord(evBwdStart));
        backward_checkpointed(X, W1c,W2c,W3c,W4c, b1c,b2c,b3c,
                              A2_ckpt, Z4_ckpt, Y,
                              dW1c,db1c,dW2c,db2c,dW3c,db3c,dW4c,db4c,
                              dZ4c,dA3c,dZ3c,dA2c,dZ2c,dA1c,dZ1c);
        CHECK_CUDA(cudaEventRecord(evBwdStop));
        CHECK_CUDA(cudaEventSynchronize(evBwdStop));
        CHECK_CUDA(cudaEventElapsedTime(&ms, evBwdStart, evBwdStop));
        total_bwd_c += ms;

        apply_sgd(W1c,b1c,W2c,b2c,W3c,b3c,W4c,b4c,dW1c,db1c,dW2c,db2c,dW3c,db3c,dW4c,db4c);
    }

    printf("  Avg forward  time: %.3f ms\n", total_fwd_c / ITERS);
    printf("  Avg backward time: %.3f ms\n", total_bwd_c / ITERS);
    printf("  Avg total    time: %.3f ms\n\n", (total_fwd_c + total_bwd_c) / ITERS);

    // ── Summary ────────────────────────────────────────────────────────────────
    printf("=== Summary ===\n");
    printf("  Baseline   fwd=%.3f ms  bwd=%.3f ms  total=%.3f ms  mem=%.2f MB\n",
           total_fwd_b/ITERS, total_bwd_b/ITERS,
           (total_fwd_b+total_bwd_b)/ITERS, used_baseline/(1024.0*1024.0));
    printf("  Ckpt       fwd=%.3f ms  bwd=%.3f ms  total=%.3f ms  mem=%.2f MB\n",
           total_fwd_c/ITERS, total_bwd_c/ITERS,
           (total_fwd_c+total_bwd_c)/ITERS, used_ckpt/(1024.0*1024.0));
    printf("  Memory saved: %.2f MB\n",
           (used_baseline - used_ckpt) / (1024.0 * 1024.0));
    printf("  Bwd overhead: %.2fx\n",
           (total_bwd_c/ITERS) / (total_bwd_b/ITERS));

    // ── Cleanup ────────────────────────────────────────────────────────────────
    CHECK_CUDA(cudaFree(W1)); CHECK_CUDA(cudaFree(b1));
    CHECK_CUDA(cudaFree(W2)); CHECK_CUDA(cudaFree(b2));
    CHECK_CUDA(cudaFree(W3)); CHECK_CUDA(cudaFree(b3));
    CHECK_CUDA(cudaFree(W4)); CHECK_CUDA(cudaFree(b4));
    CHECK_CUDA(cudaFree(X));  CHECK_CUDA(cudaFree(Y));
    CHECK_CUDA(cudaFree(dW1)); CHECK_CUDA(cudaFree(db1));
    CHECK_CUDA(cudaFree(dW2)); CHECK_CUDA(cudaFree(db2));
    CHECK_CUDA(cudaFree(dW3)); CHECK_CUDA(cudaFree(db3));
    CHECK_CUDA(cudaFree(dW4)); CHECK_CUDA(cudaFree(db4));

    CHECK_CUDA(cudaFree(W1c)); CHECK_CUDA(cudaFree(b1c));
    CHECK_CUDA(cudaFree(W2c)); CHECK_CUDA(cudaFree(b2c));
    CHECK_CUDA(cudaFree(W3c)); CHECK_CUDA(cudaFree(b3c));
    CHECK_CUDA(cudaFree(W4c)); CHECK_CUDA(cudaFree(b4c));
    CHECK_CUDA(cudaFree(A2_ckpt)); CHECK_CUDA(cudaFree(Z4_ckpt));
    CHECK_CUDA(cudaFree(dW1c)); CHECK_CUDA(cudaFree(db1c));
    CHECK_CUDA(cudaFree(dW2c)); CHECK_CUDA(cudaFree(db2c));
    CHECK_CUDA(cudaFree(dW3c)); CHECK_CUDA(cudaFree(db3c));
    CHECK_CUDA(cudaFree(dW4c)); CHECK_CUDA(cudaFree(db4c));
    CHECK_CUDA(cudaFree(dZ4c));
    CHECK_CUDA(cudaFree(dA3c)); CHECK_CUDA(cudaFree(dZ3c));
    CHECK_CUDA(cudaFree(dA2c)); CHECK_CUDA(cudaFree(dZ2c));
    CHECK_CUDA(cudaFree(dA1c)); CHECK_CUDA(cudaFree(dZ1c));

    CHECK_CUDA(cudaEventDestroy(evFwdStart));
    CHECK_CUDA(cudaEventDestroy(evFwdStop));
    CHECK_CUDA(cudaEventDestroy(evBwdStart));
    CHECK_CUDA(cudaEventDestroy(evBwdStop));

    printf("\nDone.\n");
    return 0;
}
