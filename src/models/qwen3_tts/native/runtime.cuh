#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace flash::qwen3_tts::native {
using BF = __nv_bfloat16;
using I64 = std::int64_t;

inline void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
inline void check(cublasStatus_t result) {
    if (result != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS error " + std::to_string(int(result)));
}

struct Device {
    int previous;
    explicit Device(int target) {
        check(cudaGetDevice(&previous));
        if (target != previous) check(cudaSetDevice(target));
    }
    ~Device() { cudaSetDevice(previous); }
};

// All allocations are made outside capture. A model owns its immutable
// weights. A session owns the mutable caches, graph buffers and mailboxes.
class Storage {
    struct Free {
        bool host;
        void operator()(void* p) const noexcept {
            if (host)
                cudaFreeHost(p);
            else
                cudaFree(p);
        }
    };
    std::vector<std::unique_ptr<void, Free>> blocks;

  public:
    template <class T> T* alloc(size_t count, bool host = false) {
        if (!count || count > SIZE_MAX / sizeof(T))
            throw std::invalid_argument("invalid allocation size");
        void* p = nullptr;
        if (host)
            check(cudaMallocHost(&p, sizeof(T) * count));
        else
            check(cudaMalloc(&p, sizeof(T) * count));
        std::unique_ptr<void, Free> block(p, Free{host});
        blocks.push_back(std::move(block));
        return static_cast<T*>(p);
    }
};

class Stream {
    cudaStream_t stream{};

  public:
    Stream() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    Stream(const Stream&) = delete;
    ~Stream() { cudaStreamDestroy(stream); }
    operator cudaStream_t() const { return stream; }
    void sync() const { check(cudaStreamSynchronize(stream)); }
};

class Graph {
    cudaGraphExec_t exec{};

  public:
    Graph() = default;
    Graph(const Graph&) = delete;
    ~Graph() {
        if (exec) cudaGraphExecDestroy(exec);
    }
    operator cudaGraphExec_t() const { return exec; }
    template <class Body> void capture(cudaStream_t stream, Body body) {
        cudaGraph_t graph{};
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try {
            body();
            check(cudaGetLastError());
        } catch (...) {
            cudaStreamEndCapture(stream, &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        check(cudaStreamEndCapture(stream, &graph));
        auto status = cudaGraphInstantiate(&exec, graph, 0);
        cudaGraphDestroy(graph);
        check(status);
    }
};

class Math {
    struct Delete {
        void operator()(cublasHandle_t h) const noexcept { cublasDestroy(h); }
    };
    std::unique_ptr<cublasContext, Delete> handle;

  public:
    Stream stream;
    explicit Math(Storage& storage) {
        cublasHandle_t b{};
        check(cublasCreate(&b));
        handle.reset(b);
        check(cublasSetStream(b, stream));
        constexpr size_t bytes = 8 * 1024 * 1024;
        check(cublasSetWorkspace(b, storage.alloc<char>(bytes), bytes));
    }
    // Device table contains batches of weight, input and output pointers.
    void batched_linear(void* const* matrices, int m, int k, int n, int batch) const {
        const float alpha = 1, beta = 0;
        check(cublasGemmBatchedEx(handle.get(), CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, matrices,
                                  CUDA_R_16BF, k, matrices + batch, CUDA_R_16BF, k, &beta,
                                  matrices + 2 * batch, CUDA_R_16BF, n, batch, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT));
    }
    // Row-major [m,k] times the transpose of [n,k].
    void linear(const BF* x, const BF* w, BF* y, int m, int k, int n) const {
        const float alpha = 1, beta = 0;
        check(cublasGemmEx(handle.get(), CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, w, CUDA_R_16BF, k,
                           x, CUDA_R_16BF, k, &beta, y, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT));
    }
};

// A borrowed view of one local safetensors entry. Expected shapes below
// are checkpoint constants. No file-controlled dimension drives a launch.
struct Tensor {
    const char* name;
    const void* data;
    size_t bytes;
    int element_size, rank;
    I64 shape[4];
};

class Weights {
    std::unordered_map<std::string, const Tensor*> tensors;

  public:
    Storage& storage;
    Weights(Storage& owner, const Tensor* list, int count) : storage(owner) {
        for (int i = 0; i < count; ++i) {
            auto& t = list[i];
            if (!t.name || !t.data || !tensors.emplace(t.name, &t).second)
                throw std::invalid_argument("invalid weight table");
        }
    }
    template <class T> const T* data(const std::string& name, std::initializer_list<int> dims) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::invalid_argument("missing tensor " + name);
        auto& t = *it->second;
        size_t bytes = sizeof(T);
        for (int d : dims)
            bytes *= d;
        if (dims.size() > 4 || t.rank != int(dims.size()) || t.element_size != sizeof(T) ||
            t.bytes != bytes || !std::equal(dims.begin(), dims.end(), t.shape))
            throw std::invalid_argument("incompatible tensor " + name);
        return static_cast<const T*>(t.data);
    }
    BF* load(const std::string& name, std::initializer_list<int> dims) const {
        size_t count = 1;
        for (int d : dims)
            count *= d;
        auto out = storage.alloc<BF>(count);
        check(cudaMemcpy(out, data<BF>(name, dims), count * sizeof(BF), cudaMemcpyHostToDevice));
        return out;
    }
    BF* pack(const std::string& prefix, int inputs,
             std::initializer_list<std::pair<const char*, int>> parts) const {
        int outputs = 0;
        for (auto p : parts)
            outputs += p.second;
        BF* w = storage.alloc<BF>(size_t(inputs) * outputs);
        size_t offset = 0;
        for (auto [key, rows] : parts) {
            size_t n = size_t(inputs) * rows;
            check(cudaMemcpy(w + offset, data<BF>(prefix + key + ".weight", {rows, inputs}),
                             n * sizeof(BF), cudaMemcpyHostToDevice));
            offset += n;
        }
        return w;
    }
};

__device__ inline BF bf(float x) {
    return __float2bfloat16_rn(x);
}
__device__ inline float f32(BF x) {
    return __bfloat162float(x);
}
__device__ inline float silu(float x) {
    return x / (1.f + __expf(-x));
}
__device__ inline float warp_sum(float x) {
#pragma unroll
    for (int n = 16; n; n >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, n);
    return x;
}
template <int Threads> __device__ inline float sum(float x) {
    __shared__ float sums[Threads / 32];
    x = warp_sum(x);
    if (threadIdx.x % 32 == 0) sums[threadIdx.x / 32] = x;
    __syncthreads();
    float total = warp_sum(threadIdx.x % 32 < Threads / 32 ? sums[threadIdx.x % 32] : 0.f);
    __syncthreads();
    return total;
}
} // namespace flash::qwen3_tts::native
