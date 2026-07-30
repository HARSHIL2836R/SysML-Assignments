#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

#define CUBLAS_CHECK(call)                                                               \
    do {                                                                                 \
        cublasStatus_t st__ = (call);                                                    \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                             \
            std::cerr << "cuBLAS error at " << __FILE__ << ":" << __LINE__           \
                      << " -> status " << static_cast<int>(st__) << std::endl;        \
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

__global__ void matmul_naive_noncoalesced(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

__global__ void matmul_coalesced(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

static Metrics run_cpu_naive(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N) {
    auto t0 = std::chrono::high_resolution_clock::now();
    cpu_naive(A.data(), B.data(), C.data(), N);
    auto t1 = std::chrono::high_resolution_clock::now();

    Metrics m;
    m.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    m.kernel_ms = m.total_ms;
    const double flops = 2.0 * N * N * N;
    m.tflops = flops / ((m.kernel_ms / 1000.0) * 1e12);
    return m;
}

static Metrics run_gpu_kernel(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N, bool coalesced) {
    const size_t bytes = static_cast<size_t>(N) * N * sizeof(float);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;

    auto t0 = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice));

    dim3 block(32, 32);
    dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    if (coalesced) {
        matmul_coalesced<<<grid, block>>>(d_A, d_B, d_C, N);
    } else {
        matmul_naive_noncoalesced<<<grid, block>>>(d_A, d_B, d_C, N);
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

static Metrics run_cublas(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N) {
    const size_t bytes = static_cast<size_t>(N) * N * sizeof(float);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;

    auto t0 = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const float alpha = 1.0f;
    const float beta = 0.0f;

    CUDA_CHECK(cudaEventRecord(start));
    // row-major C = A*B -> column-major call with swapped operands
    CUBLAS_CHECK(cublasSgemm(handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             N, N, N,
                             &alpha,
                             d_B, N,
                             d_A, N,
                             &beta,
                             d_C, N));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    CUDA_CHECK(cudaMemcpy(C.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    auto t1 = std::chrono::high_resolution_clock::now();

    float kernel_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUBLAS_CHECK(cublasDestroy(handle));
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

static void print_metrics(const std::string& label, int N, const Metrics& m) {
    std::cout << label
              << " | N=" << N
              << " | total_ms=" << m.total_ms
              << " | kernel_ms=" << m.kernel_ms
              << " | TFLOP/s=" << m.tflops
              << std::endl;
}

int main(int argc, char** argv) {
    int minN = 1024;
    int maxN = 4096;
    bool runCPU = true;

    if (argc >= 2) minN = std::atoi(argv[1]);
    if (argc >= 3) maxN = std::atoi(argv[2]);
    if (argc >= 4) runCPU = std::atoi(argv[3]) != 0;

    std::cout << "Part A benchmark: CPU naive, GPU naive, GPU coalesced, cuBLAS" << std::endl;
    std::cout << "Args: minN maxN runCPU(1/0)" << std::endl;

    for (int N = minN; N <= maxN; N *= 2) {
        const size_t elems = static_cast<size_t>(N) * N;
        std::vector<float> A(elems), B(elems);
        std::vector<float> C_cpu(elems, 0.0f), C_naive(elems, 0.0f), C_coal(elems, 0.0f), C_cublas(elems, 0.0f);

        fill_random(A, 123 + N);
        fill_random(B, 777 + N);

        std::cout << "\n===== N=" << N << " =====" << std::endl;

        if (runCPU) {
            Metrics m_cpu = run_cpu_naive(A, B, C_cpu, N);
            print_metrics("CPU_naive", N, m_cpu);
        }

        Metrics m_naive = run_gpu_kernel(A, B, C_naive, N, false);
        print_metrics("GPU_naive_noncoalesced", N, m_naive);

        Metrics m_coal = run_gpu_kernel(A, B, C_coal, N, true);
        print_metrics("GPU_coalesced", N, m_coal);

        Metrics m_blas = run_cublas(A, B, C_cublas, N);
        print_metrics("cuBLAS_sgemm", N, m_blas);

        if (runCPU) {
            std::cout << "check naive vs CPU: " << (almost_equal(C_naive, C_cpu) ? "OK" : "FAIL") << std::endl;
            std::cout << "check coalesced vs CPU: " << (almost_equal(C_coal, C_cpu) ? "OK" : "FAIL") << std::endl;
            std::cout << "check cublas vs CPU: " << (almost_equal(C_cublas, C_cpu) ? "OK" : "FAIL") << std::endl;
        }
    }

    return 0;
}
