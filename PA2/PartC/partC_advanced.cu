#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__             \
                      << " -> " << cudaGetErrorString(err__) << std::endl;            \
            std::exit(EXIT_FAILURE);                                                     \
        }                                                                                \
    } while (0)

struct Metrics {
    double total_ms = 0.0;
    double kernel_ms = 0.0;
    double tflops = 0.0;
};

static void fill_random(std::vector<float>& x, int seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : x) v = dist(gen);
}

static bool almost_equal(const std::vector<float>& a, const std::vector<float>& b, float atol = 1e-2f, float rtol = 1e-2f) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        float diff = std::fabs(a[i] - b[i]);
        float thr = atol + rtol * std::fabs(b[i]);
        if (diff > thr) return false;
    }
    return true;
}

static void cpu_naive(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

template<int TILE>
__global__ void baseline_tiled(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float sum = 0.0f;

    for (int t = 0; t < (N + TILE - 1) / TILE; ++t) {
        int aCol = t * TILE + threadIdx.x;
        int bRow = t * TILE + threadIdx.y;

        As[threadIdx.y][threadIdx.x] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < N && col < N) C[row * N + col] = sum;
}

// Advanced Part C kernel: register tiling (1x4 outputs/thread) + shared-memory reuse.
template<int TILE, int VEC>
__global__ void reg_tiled_1x4(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE * VEC + 1]; // +1 to reduce bank conflicts

    int row = blockIdx.y * TILE + threadIdx.y;
    int baseCol = blockIdx.x * TILE * VEC + threadIdx.x * VEC;

    float acc[VEC] = {0};

    for (int t = 0; t < (N + TILE - 1) / TILE; ++t) {
        int aCol = t * TILE + threadIdx.x;
        As[threadIdx.y][threadIdx.x] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;

        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            int bCol = baseCol + v;
            int bRow = t * TILE + threadIdx.y;
            Bs[threadIdx.y][threadIdx.x * VEC + v] = (bRow < N && bCol < N) ? B[bRow * N + bCol] : 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            float a = As[threadIdx.y][k];
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                acc[v] += a * Bs[k][threadIdx.x * VEC + v];
            }
        }

        __syncthreads();
    }

    if (row < N) {
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            int col = baseCol + v;
            if (col < N) C[row * N + col] = acc[v];
        }
    }
}

static Metrics run_mode(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N, int mode) {
    const size_t bytes = static_cast<size_t>(N) * N * sizeof(float);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;

    auto t0 = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    if (mode == 0) {
        constexpr int TILE = 16;
        dim3 block(TILE, TILE);
        dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
        baseline_tiled<TILE><<<grid, block>>>(d_A, d_B, d_C, N);
    } else if (mode == 1) {
        constexpr int TILE = 16;
        constexpr int VEC = 4;
        dim3 block(TILE, TILE);
        dim3 grid((N + TILE * VEC - 1) / (TILE * VEC), (N + TILE - 1) / TILE);
        reg_tiled_1x4<TILE, VEC><<<grid, block>>>(d_A, d_B, d_C, N);
    } else {
        std::cerr << "Unknown mode. Use 0 (baseline) or 1 (advanced)." << std::endl;
        std::exit(EXIT_FAILURE);
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(C.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    auto t1 = std::chrono::high_resolution_clock::now();

    float kernel_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    Metrics m;
    m.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    m.kernel_ms = kernel_ms;
    const double flops = 2.0 * N * N * N;
    m.tflops = flops / ((m.kernel_ms / 1000.0) * 1e12);
    return m;
}

int main(int argc, char** argv) {
    int N = 1024;
    int doCheck = 1;

    if (argc >= 2) N = std::atoi(argv[1]);
    if (argc >= 3) doCheck = std::atoi(argv[2]);

    const size_t elems = static_cast<size_t>(N) * N;

    std::vector<float> A(elems), B(elems);
    std::vector<float> Cbase(elems, 0.0f), Copt(elems, 0.0f), Cref(elems, 0.0f);

    fill_random(A, 101 + N);
    fill_random(B, 202 + N);

    if (doCheck) {
        cpu_naive(A.data(), B.data(), Cref.data(), N);
    }

    Metrics m_base = run_mode(A, B, Cbase, N, 0);
    Metrics m_opt = run_mode(A, B, Copt, N, 1);

    std::cout << "Part C baseline_tiled | N=" << N
              << " | total_ms=" << m_base.total_ms
              << " | kernel_ms=" << m_base.kernel_ms
              << " | TFLOP/s=" << m_base.tflops
              << std::endl;

    std::cout << "Part C advanced_reg_tiled_1x4 | N=" << N
              << " | total_ms=" << m_opt.total_ms
              << " | kernel_ms=" << m_opt.kernel_ms
              << " | TFLOP/s=" << m_opt.tflops
              << std::endl;

    if (doCheck) {
        std::cout << "check baseline vs CPU: " << (almost_equal(Cbase, Cref) ? "OK" : "FAIL") << std::endl;
        std::cout << "check advanced vs CPU: " << (almost_equal(Copt, Cref) ? "OK" : "FAIL") << std::endl;
    }

    if (m_opt.kernel_ms > 0.0) {
        std::cout << "speedup advanced/baseline (kernel) = " << (m_base.kernel_ms / m_opt.kernel_ms) << "x" << std::endl;
    }

    return 0;
}
