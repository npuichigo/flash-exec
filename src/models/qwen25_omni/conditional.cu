// Glue between CUDA Graphs captured by PyTorch. The parent graph owns
// clones of the three children. Their tensor addresses stay fixed.
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace flash::qwen25_omni {
namespace {
void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

struct Parent {
    cudaGraph_t graph{};
    Parent() { check(cudaGraphCreate(&graph, 0)); }
    ~Parent() { cudaGraphDestroy(graph); }
    Parent(const Parent&) = delete;
    Parent& operator=(const Parent&) = delete;
};

// Restrict child graphs to the node types used by these two captures.
// Some drivers fail during instantiation with a nested memcpy node.
// Keep transfers in the prologue or use a mapped output buffer.
void validate_body(cudaGraph_t graph) {
    size_t count = 0;
    check(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    check(cudaGraphGetNodes(graph, nodes.data(), &count));
    for (auto node : nodes) {
        cudaGraphNodeType type;
        check(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel && type != cudaGraphNodeTypeMemset &&
            type != cudaGraphNodeTypeEmpty)
            throw std::runtime_error("unsupported conditional body node, use diffusion='step'");
    }
}

__global__ void decide(cudaGraphConditionalHandle again, cudaGraphConditionalHandle finish,
                       const std::int64_t* index, std::int64_t* flag, int steps) {
    ::cuda::atomic_ref<std::int64_t, ::cuda::thread_scope_system> stop{*flag};
    const bool running = !stop.load(::cuda::memory_order_acquire);
    cudaGraphSetConditional(again, running && *index < steps);
    cudaGraphSetConditional(finish, running && *index == steps);
}

// Only publish a completed window. There is no trailing copy on cancellation.
__global__ void publish(float* dest, const float* samples, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dest[i] = samples[i];
}

cudaGraph_t branch(cudaGraph_t graph, cudaGraphNode_t& previous, cudaGraphConditionalHandle handle,
                   cudaGraphConditionalNodeType type) {
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = type;
    params.conditional.size = 1;
    cudaGraphNode_t node;
    check(cudaGraphAddNode(&node, graph, &previous, 1, &params));
    previous = node;
    return params.conditional.phGraph_out[0];
}

void append(cudaGraph_t parent, cudaGraph_t child, void* function, void** args, dim3 grid, dim3 block) {
    cudaGraphNode_t work, tail;
    check(cudaGraphAddChildGraphNode(&work, parent, nullptr, 0, child));
    cudaKernelNodeParams kernel{};
    kernel.func = function;
    kernel.gridDim = grid;
    kernel.blockDim = block;
    kernel.kernelParams = args;
    check(cudaGraphAddKernelNode(&tail, parent, &work, 1, &kernel));
}
} // namespace

extern "C" cudaGraphExec_t flash_omni_conditional(cudaGraph_t begin, cudaGraph_t step, cudaGraph_t end,
                                                  const std::int64_t* index, std::int64_t* control,
                                                  int steps, const float* samples, float* pcm,
                                                  int count, char* error, size_t bytes) noexcept {
    try {
        validate_body(step);
        validate_body(end);
        std::int64_t* mapped;
        float* dest;
        check(cudaHostGetDevicePointer(&mapped, control, 0));
        check(cudaHostGetDevicePointer(&dest, pcm, 0));
        auto* flag = mapped + 2;

        Parent parent;
        auto graph = parent.graph;
        cudaGraphConditionalHandle again, finish;
        // Restore both conditions on every launch, including after a stop.
        check(cudaGraphConditionalHandleCreate(&again, graph, 1, cudaGraphCondAssignDefault));
        check(cudaGraphConditionalHandleCreate(&finish, graph, 0, cudaGraphCondAssignDefault));
        cudaGraphNode_t previous;
        check(cudaGraphAddChildGraphNode(&previous, graph, nullptr, 0, begin));

        auto loop = branch(graph, previous, again, cudaGraphCondTypeWhile);
        void* test[] = {&again, &finish, &index, &flag, &steps};
        append(loop, step, reinterpret_cast<void*>(decide), test, 1, 1);
        auto output = branch(graph, previous, finish, cudaGraphCondTypeIf);
        void* copy[] = {&dest, &samples, &count};
        append(output, end, reinterpret_cast<void*>(publish), copy, (count + 255) / 256, 256);

        cudaGraphExec_t exec{};
        check(cudaGraphInstantiate(&exec, graph, 0));
        return exec;
    } catch (const std::exception& e) {
        if (error && bytes) std::snprintf(error, bytes, "%s", e.what());
    } catch (...) {
        if (error && bytes) std::snprintf(error, bytes, "cannot create conditional graph");
    }
    return nullptr;
}

extern "C" void flash_omni_destroy(cudaGraphExec_t graph) noexcept {
    cudaGraphExecDestroy(graph);
}
} // namespace flash::qwen25_omni
