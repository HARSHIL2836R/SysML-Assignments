/*
 * mlp_batched.cu
 *
 * Naive batched CUDA MLP forward pass.
 *
 *   Y  = ReLU( X  @ W1^T )    X  : (B × N)
 *   Z  =       Y  @ W2^T       W1 : (N × N)
 *                               W2 : (N × N)
 *
 * Compilation:
 *   nvcc -O2 -o mlp_batched mlp_batched.cu
 *
 * Usage:
 *   ./mlp_batched > batched_results.csv
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

/* ───────────────────────── error-check helper ───────────────────── */
#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t _e = (call);                                             \
        if (_e != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d  %s\n",                       \
                    __FILE__, __LINE__, cudaGetErrorString(_e));             \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)

/* ───────────────────────── tuneable constant ────────────────────── */
#define TILE 16   /* 2-D thread-block edge length */

/* ───────────────────────── kernels ──────────────────────────────── */

/*
 * matmul_kernel – computes  C = A * B^T
 *
 *   A : M × K  (row-major)
 *   B : N × K  (row-major)  ← weight stored as [out_feat, in_feat]
 *   C : M × N  (row-major)
 *
 * Each thread owns exactly one output element C[row][col].
 * This matches PyTorch's nn.Linear: output = input @ weight.T
 */
__global__ void matmul_kernel(const float* __restrict__ A,
                               const float* __restrict__ B,
                               float*       __restrict__ C,
                               int M, int K, int N)
{
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k)
            acc += A[row * K + k] * B[col * K + k];
        C[row * N + col] = acc;
    }
}

/*
 * relu_kernel – in-place ReLU on a flat array of length n.
 *   x[i] = max(0, x[i])
 */
__global__ void relu_kernel(float* __restrict__ x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] = (x[i] > 0.0f) ? x[i] : 0.0f;
}

/* ───────────────────────── host helpers ─────────────────────────── */

/* Deterministic LCG fill – avoids stdlib rand() global state */
static void fill_rand(float* buf, long long n, unsigned* seed)
{
    for (long long i = 0; i < n; ++i) {
        *seed = *seed * 1664525u + 1013904223u;
        buf[i] = (float)(*seed & 0xFFFFu) / 32767.5f - 1.0f;
    }
}

/* ───────────────────────── main ─────────────────────────────────── */
int main(void)
{
    const int B      = 32;
    const int N_list[] = { 32, 64, 128, 256, 512, 1024,
                           2048, 4096, 8192, 16384, 32768 };
    const int NUM_N  = (int)(sizeof N_list / sizeof *N_list);

    printf("N,time_ms\n");

    for (int ni = 0; ni < NUM_N; ++ni) {
        const int N   = N_list[ni];
        const size_t x_sz = (size_t)B * N * sizeof(float);
        const size_t w_sz = (size_t)N * N * sizeof(float);

        /* ── host allocation ── */
        float* h_X  = (float*)malloc(x_sz);
        float* h_W1 = (float*)malloc(w_sz);
        float* h_W2 = (float*)malloc(w_sz);
        if (!h_X || !h_W1 || !h_W2) {
            fprintf(stderr, "N=%d: host malloc failed\n", N);
            free(h_X); free(h_W1); free(h_W2);
            continue;
        }

        unsigned seed = 0xDEADBEEFu;
        fill_rand(h_X,  (long long)B * N, &seed);
        fill_rand(h_W1, (long long)N * N, &seed);
        fill_rand(h_W2, (long long)N * N, &seed);

        /* ── device allocation (graceful OOM skip) ── */
        float *d_X  = NULL, *d_W1 = NULL, *d_W2 = NULL,
              *d_Y  = NULL, *d_Z  = NULL;
        int ok = 1;
        ok &= (cudaMalloc(&d_X,  x_sz) == cudaSuccess);
        ok &= (cudaMalloc(&d_W1, w_sz) == cudaSuccess);
        ok &= (cudaMalloc(&d_W2, w_sz) == cudaSuccess);
        ok &= (cudaMalloc(&d_Y,  x_sz) == cudaSuccess);
        ok &= (cudaMalloc(&d_Z,  x_sz) == cudaSuccess);
        if (!ok) {
            fprintf(stderr, "N=%d: device OOM – skipping\n", N);
            cudaFree(d_X); cudaFree(d_W1); cudaFree(d_W2);
            cudaFree(d_Y); cudaFree(d_Z);
            free(h_X); free(h_W1); free(h_W2);
            cudaGetLastError(); /* clear sticky error */
            continue;
        }

        CUDA_CHECK(cudaMemcpy(d_X,  h_X,  x_sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W1, h_W1, w_sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W2, h_W2, w_sz, cudaMemcpyHostToDevice));

        /* ── launch config ── */
        /* 2-D grid: x-axis covers N output columns, y-axis covers B rows */
        dim3 blk(TILE, TILE);
        dim3 grd((N + TILE-1)/TILE, (B + TILE-1)/TILE);
        const int relu_thr  = 256;
        const int relu_blks = ((B*N) + relu_thr-1) / relu_thr;

        /* ── time only kernel execution ── */
        cudaEvent_t ev_start, ev_stop;
        CUDA_CHECK(cudaEventCreate(&ev_start));
        CUDA_CHECK(cudaEventCreate(&ev_stop));

        CUDA_CHECK(cudaEventRecord(ev_start));

        /* FC1 : d_Y  = d_X  @ W1^T   (B×N) */
        matmul_kernel<<<grd, blk>>>(d_X, d_W1, d_Y, B, N, N);
        /* ReLU  (in-place) */
        relu_kernel<<<relu_blks, relu_thr>>>(d_Y, B * N);
        /* FC2 : d_Z  = d_Y  @ W2^T   (B×N) */
        matmul_kernel<<<grd, blk>>>(d_Y, d_W2, d_Z, B, N, N);

        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        printf("%d,%.4f\n", N, ms);

        CUDA_CHECK(cudaEventDestroy(ev_start));
        CUDA_CHECK(cudaEventDestroy(ev_stop));
        cudaFree(d_X); cudaFree(d_W1); cudaFree(d_W2);
        cudaFree(d_Y); cudaFree(d_Z);
        free(h_X); free(h_W1); free(h_W2);
    }
    return 0;
}
