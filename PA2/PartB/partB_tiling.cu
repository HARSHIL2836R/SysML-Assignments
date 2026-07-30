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
__global__ void tiled_1x1(const float* A, const float* B, float* C, int N) {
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

// Variant 2: each thread computes VEC outputs in a row direction.
template<int TILE, int VEC>
__global__ void tiled_rowvec(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE * VEC];

    int row = blockIdx.y * TILE + threadIdx.y;
    int baseCol = blockIdx.x * TILE * VEC + threadIdx.x * VEC;

    float acc[VEC] = {0};

    for (int t = 0; t < (N + TILE - 1) / TILE; ++t) {
        int aCol = t * TILE + threadIdx.x;
        As[threadIdx.y][threadIdx.x] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;

        for (int v = 0; v < VEC; ++v) {
            int col = baseCol + v;
            int bRow = t * TILE + threadIdx.y;
            Bs[threadIdx.y][threadIdx.x * VEC + v] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;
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
        for (int v = 0; v < VEC; ++v) {
            int col = baseCol + v;
            if (col < N) C[row * N + col] = acc[v];
        }
    }
}

// Variant 3: each thread computes VEC outputs in a column direction.
template<int TILE, int VEC>
__global__ void tiled_colvec(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE * VEC][TILE];
    __shared__ float Bs[TILE][TILE];

    int col = blockIdx.x * TILE + threadIdx.x;
    int baseRow = blockIdx.y * TILE * VEC + threadIdx.y * VEC;

    float acc[VEC] = {0};

    for (int t = 0; t < (N + TILE - 1) / TILE; ++t) {
        int bRow = t * TILE + threadIdx.y;
        Bs[threadIdx.y][threadIdx.x] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;

        for (int v = 0; v < VEC; ++v) {
            int row = baseRow + v;
            int aCol = t * TILE + threadIdx.x;
            As[threadIdx.y * VEC + v][threadIdx.x] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            float b = Bs[k][threadIdx.x];
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                acc[v] += As[threadIdx.y * VEC + v][k] * b;
            }
        }

        __syncthreads();
    }

    if (col < N) {
        for (int v = 0; v < VEC; ++v) {
            int row = baseRow + v;
            if (row < N) C[row * N + col] = acc[v];
        }
    }
}

static Metrics run_variant(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N, int mode) {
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

    if (mode == 1) {
        constexpr int TILE = 16;
        dim3 block(TILE, TILE);
        dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
        tiled_1x1<TILE><<<grid, block>>>(d_A, d_B, d_C, N);
    } else if (mode == 2) {
        constexpr int TILE = 16;
        constexpr int VEC = 2;
        dim3 block(TILE, TILE);
        dim3 grid((N + TILE * VEC - 1) / (TILE * VEC), (N + TILE - 1) / TILE);
        tiled_rowvec<TILE, VEC><<<grid, block>>>(d_A, d_B, d_C, N);
    } else if (mode == 3) {
        constexpr int TILE = 16;
        constexpr int VEC = 2;
        dim3 block(TILE, TILE);
        dim3 grid((N + TILE - 1) / TILE, (N + TILE * VEC - 1) / (TILE * VEC));
        tiled_colvec<TILE, VEC><<<grid, block>>>(d_A, d_B, d_C, N);
    } else {
        std::cerr << "Unknown mode. Use 1/2/3." << std::endl;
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
    int mode = 1;  // 1=1x1, 2=row-vec, 3=col-vec
    int doCheck = 1;

    if (argc >= 2) N = std::atoi(argv[1]);
    if (argc >= 3) mode = std::atoi(argv[2]);
    if (argc >= 4) doCheck = std::atoi(argv[3]);

    const size_t elems = static_cast<size_t>(N) * N;
    std::vector<float> A(elems), B(elems), C(elems, 0.0f), Cref(elems, 0.0f);

    fill_random(A, 17 + N);
    fill_random(B, 37 + N);

    if (doCheck) {
        cpu_naive(A.data(), B.data(), Cref.data(), N);
    }

    Metrics m = run_variant(A, B, C, N, mode);

    std::cout << "Part B tiled variant=" << mode
              << " | N=" << N
              << " | total_ms=" << m.total_ms
              << " | kernel_ms=" << m.kernel_ms
              << " | TFLOP/s=" << m.tflops
              << std::endl;

    if (doCheck) {
        std::cout << "correctness: " << (almost_equal(C, Cref) ? "OK" : "FAIL") << std::endl;
    }

    return 0;
}
