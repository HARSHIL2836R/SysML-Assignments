/*
 * mlp_streams.cu
 *
 * Streaming CUDA MLP forward pass.
 * Splits batch B into NUM_STREAMS independent sub-batches
 * and processes them concurrently on separate CUDA streams.
 *
 * Compilation:
 *   nvcc -O2 -o mlp_streams mlp_streams.cu
 *
 * Usage:
 *   ./mlp_streams > streams_results.csv
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t _e = (call);                                             \
        if (_e != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d  %s\n",                       \
                    __FILE__, __LINE__, cudaGetErrorString(_e));             \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)

#define TILE        16
#define NUM_STREAMS  4

/* Same kernels as mlp_batched.cu – kernels are stream-aware at call site */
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

__global__ void relu_kernel(float* __restrict__ x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] = (x[i] > 0.0f) ? x[i] : 0.0f;
}

static void fill_rand(float* buf, long long n, unsigned* seed)
{
    for (long long i = 0; i < n; ++i) {
        *seed = *seed * 1664525u + 1013904223u;
        buf[i] = (float)(*seed & 0xFFFFu) / 32767.5f - 1.0f;
    }
}

int main(void)
{
    const int B    = 32;
    const int BSUB = B / NUM_STREAMS;   /* 8 samples per stream */

    const int N_list[] = { 32, 64, 128, 256, 512, 1024,
                           2048, 4096, 8192, 16384, 32768 };
    const int NUM_N = (int)(sizeof N_list / sizeof *N_list);

    /* Create streams once; reuse across all N values */
    cudaStream_t streams[NUM_STREAMS];
    for (int s = 0; s < NUM_STREAMS; ++s)
        CUDA_CHECK(cudaStreamCreate(&streams[s]));

    printf("N,time_ms\n");

    for (int ni = 0; ni < NUM_N; ++ni) {
        const int    N    = N_list[ni];
        const size_t x_sz = (size_t)B    * N * sizeof(float);
        const size_t w_sz = (size_t)N    * N * sizeof(float);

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

        /*
         * Single contiguous device buffer for the full batch X/Y/Z.
         * Weights W1 and W2 are shared (read-only) across all streams.
         */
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
            cudaGetLastError();
            continue;
        }

        /* H2D copies in default stream */
        CUDA_CHECK(cudaMemcpy(d_X,  h_X,  x_sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W1, h_W1, w_sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W2, h_W2, w_sz, cudaMemcpyHostToDevice));

        /*
         * Synchronize so H2D copies are guaranteed complete before any
         * non-default-stream kernel reads from device memory.
         */
        CUDA_CHECK(cudaDeviceSynchronize());

        /* Per-sub-batch launch config */
        dim3 blk(TILE, TILE);
        dim3 grd((N + TILE-1)/TILE, (BSUB + TILE-1)/TILE);
        const int relu_thr  = 256;
        const int relu_blks = ((BSUB * N) + relu_thr-1) / relu_thr;

        /* ── timing starts here (device is idle) ── */
        cudaEvent_t ev_start, ev_stop;
        CUDA_CHECK(cudaEventCreate(&ev_start));
        CUDA_CHECK(cudaEventCreate(&ev_stop));
        CUDA_CHECK(cudaEventRecord(ev_start, 0)); /* default stream */

        for (int s = 0; s < NUM_STREAMS; ++s) {
            /* Pointer into the sub-batch slice (row-major offset) */
            long long off  = (long long)s * BSUB * N;
            float*    dX_s = d_X + off;
            float*    dY_s = d_Y + off;
            float*    dZ_s = d_Z + off;

            matmul_kernel<<<grd, blk, 0, streams[s]>>>(
                dX_s, d_W1, dY_s, BSUB, N, N);
            relu_kernel<<<relu_blks, relu_thr, 0, streams[s]>>>(
                dY_s, BSUB * N);
            matmul_kernel<<<grd, blk, 0, streams[s]>>>(
                dY_s, d_W2, dZ_s, BSUB, N, N);
        }

        /* Wait for all 4 streams, then stamp stop */
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev_stop, 0));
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

    for (int s = 0; s < NUM_STREAMS; ++s)
        CUDA_CHECK(cudaStreamDestroy(streams[s]));

    return 0;
}
