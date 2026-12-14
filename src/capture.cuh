#pragma once
#include <cuda_runtime_api.h>
#include <span>
#include <stdexcept>

namespace flash::capture {
inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// CUDA owns this array until the next call on the stream. Copy any node
// handles needed past that point. CUDA 13 adds an optional edge data argument.
inline std::span<const cudaGraphNode_t> dependencies(cudaStream_t stream) {
    cudaStreamCaptureStatus status{};
    const cudaGraphNode_t* nodes = nullptr;
    size_t count = 0;
#if CUDART_VERSION >= 13000
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &nodes, nullptr, &count));
#else
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &nodes, &count));
#endif
    if (status != cudaStreamCaptureStatusActive) return {};
    return {nodes, count};
}

inline void update(cudaStream_t stream, cudaGraphNode_t node,
                   cudaStreamUpdateCaptureDependenciesFlags flags) {
#if CUDART_VERSION >= 13000
    check(cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, flags));
#else
    check(cudaStreamUpdateCaptureDependencies(stream, &node, 1, flags));
#endif
}

// Both operations read the same producer and write disjoint outputs. Record
// the second from the original producer, then join both before the next op.
// Eager calls and captures without a single predecessor stay in stream order.
template <class Left, class Right> void independent(cudaStream_t stream, Left left, Right right) {
    auto tail = [stream]() -> cudaGraphNode_t {
        auto nodes = dependencies(stream);
        return nodes.size() == 1 ? nodes.front() : nullptr;
    };
    auto producer = tail();
    left();
    auto done = producer ? tail() : nullptr;
    if (done) update(stream, producer, cudaStreamSetCaptureDependencies);
    right();
    if (done) update(stream, done, cudaStreamAddCaptureDependencies);
}
} // namespace flash::capture
