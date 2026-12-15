#pragma once

#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>

namespace {
void check(int error) {
    if (error) throw std::runtime_error(cudaGetErrorString(cudaError_t(error)));
}

template <class T> auto buffer(size_t n) {
    T* data;
    check(cudaMallocManaged(&data, n * sizeof(T)));
    return std::unique_ptr<T[], decltype(&cudaFree)>(data, cudaFree);
}
} // namespace
