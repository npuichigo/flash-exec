// Standalone cuBLAS reproducer. No model, engine, graph capture or sender library.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

using BF16 = __nv_bfloat16;
constexpr int m = 8224, n = 16, k = 1024;
constexpr int threads = 256;
constexpr int blocks(int count) {
    return (count + threads - 1) / threads;
}

void check(int status, int line) {
    if (!status) return;
    std::fprintf(stderr, "CUDA or cuBLAS status %d at line %d\n", status, line);
    std::exit(EXIT_FAILURE);
}
#define CHECK(call) check((call), __LINE__)

__global__ void ones(BF16* data, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) data[i] = __float2bfloat16(1.f);
}

__global__ void compare(const BF16* data, int* wrong) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m * n && __bfloat162float(data[i]) != float(k)) atomicAdd(wrong, 1);
}

int main(int argc, char** argv) {
    bool poison = false, pedantic = false, host = false;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--poison")
            poison = true;
        else if (arg == "--pedantic")
            pedantic = true;
        else if (arg == "--host")
            host = true;
        else {
            std::fprintf(stderr, "usage: gemm [--poison] [--pedantic] [--host]\n");
            return EXIT_FAILURE;
        }
    }

    cudaStream_t stream;
    cublasHandle_t blas;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK(cublasCreate(&blas));
    CHECK(cublasSetStream(blas, stream));
    constexpr size_t bytes = 32u << 20;
    void* workspace;
    CHECK(cudaMalloc(&workspace, bytes));
    CHECK(cublasSetWorkspace(blas, workspace, bytes));

    BF16 *w, *x, *y;
    int* wrong;
    CHECK(cudaMalloc(&w, sizeof(BF16) * m * k));
    CHECK(cudaMalloc(&x, sizeof(BF16) * n * k));
    CHECK(cudaMalloc(&y, sizeof(BF16) * m * n));
    CHECK(cudaMalloc(&wrong, sizeof(int)));
    if (host) {
        // Exercise the library and CUDA copies without launching any test kernels.
        std::vector<BF16> input(m * k, __float2bfloat16(1.f));
        CHECK(cudaMemcpyAsync(w, input.data(), sizeof(BF16) * m * k, cudaMemcpyHostToDevice, stream));
        CHECK(cudaMemcpyAsync(x, input.data(), sizeof(BF16) * n * k, cudaMemcpyHostToDevice, stream));
        CHECK(cudaStreamSynchronize(stream));
    } else {
        ones<<<blocks(m * k), threads, 0, stream>>>(w, m * k);
        CHECK(cudaGetLastError());
        ones<<<blocks(n * k), threads, 0, stream>>>(x, n * k);
        CHECK(cudaGetLastError());
    }
    if (poison) CHECK(cudaMemsetAsync(y, 0xff, sizeof(BF16) * m * n, stream));
    CHECK(cudaMemsetAsync(wrong, 0, sizeof(int), stream));

    // beta = 0. Every result of W^T X must equal the inner dimension.
    float alpha = 1.f, beta = 0.f;
    auto compute = pedantic ? CUBLAS_COMPUTE_32F_PEDANTIC : CUBLAS_COMPUTE_32F;
    CHECK(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w, CUDA_R_16BF, k, x,
                       CUDA_R_16BF, k, &beta, y, CUDA_R_16BF, m, compute,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    if (!host) {
        compare<<<blocks(m * n), threads, 0, stream>>>(y, wrong);
        CHECK(cudaGetLastError());
    }
    CHECK(cudaStreamSynchronize(stream));
    int count = 0;
    if (host) {
        std::vector<BF16> output(m * n);
        CHECK(cudaMemcpy(output.data(), y, sizeof(BF16) * output.size(), cudaMemcpyDeviceToHost));
        for (BF16 value : output)
            count += __bfloat162float(value) != float(k);
    } else {
        CHECK(cudaMemcpy(&count, wrong, sizeof(int), cudaMemcpyDeviceToHost));
    }
    int version;
    CHECK(cublasGetVersion(blas, &version));
    std::printf("cuBLAS %d, %d of %d results differ from %d\n", version, count, m * n, k);
    CHECK(cublasDestroy(blas));
    CHECK(cudaFree(wrong));
    CHECK(cudaFree(y));
    CHECK(cudaFree(x));
    CHECK(cudaFree(w));
    CHECK(cudaFree(workspace));
    CHECK(cudaStreamDestroy(stream));
    return count ? EXIT_FAILURE : EXIT_SUCCESS;
}
