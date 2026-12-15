#pragma once
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <stdexcept>

namespace flash::gpu {
inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
inline void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
}
} // namespace flash::gpu
