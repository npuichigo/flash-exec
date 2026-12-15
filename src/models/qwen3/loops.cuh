// A bounded-size, device-controlled alternative to unrolling a full batch.
// The image and text WHILE nodes have independent termination conditions.
__global__ void loop_input(Row* rows, int* selected, int n, int length, const int* step) {
    if (threadIdx.x == 0) selected[-1] = 0;
    for (int i = int(threadIdx.x); i < n; i += int(blockDim.x)) {
        rows[i] = {i, length + *step, Row::previous};
        selected[i] = i;
    }
}

__global__ void loop_tokens(cudaGraphConditionalHandle condition, int* step, int count, int n,
                            const int* result, int* mapped, int* progress) {
    // Publish the small batch from one thread. The release store covers
    // every mapped token write, and the matching acquire runs on the CPU.
    int t = ++*step;
    for (int i = 0; i < n; ++i)
        mapped[t * n + i] = result[i];
    cuda::atomic_ref<int, cuda::thread_scope_system>(*progress).store(t + 1,
                                                                      cuda::std::memory_order_release);
    cudaGraphSetConditional(condition, t + 1 < count);
}

__global__ void loop_image(cudaGraphConditionalHandle condition, int* step, int count) {
    cudaGraphSetConditional(condition, ++*step < count);
}

namespace {
struct WhileBody {
    cudaGraphNode_t node{};
    cudaGraph_t body{};
    cudaGraphConditionalHandle handle{};
    WhileBody(cudaGraph_t graph, cudaGraphNode_t after) {
        check(cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.handle = handle;
        params.conditional.type = cudaGraphCondTypeWhile;
        params.conditional.size = 1;
        check(cudaGraphAddNode(&node, graph, &after, 1, &params));
        body = params.conditional.phGraph_out[0];
    }

    template <class F> void capture(cudaStream_t stream, cudaGraphNode_t after, F f) {
        check(cudaStreamBeginCaptureToGraph(stream, body, after ? &after : nullptr, nullptr,
                                            after ? 1 : 0, cudaStreamCaptureModeThreadLocal));
        cudaGraph_t borrowed{};
        try {
            f();
            check(cudaGetLastError());
        } catch (...) {
            cudaStreamEndCapture(stream, &borrowed);
            throw;
        }
        check(cudaStreamEndCapture(stream, &borrowed));
    }
};
} // namespace

void add_loops(Recording& plan, CUgraph parent, CUstream text, CUstream image, int length, CUgraph* dit,
               int steps, CUevent image_ready) {
    if (!plan.signaled_prefill) throw std::invalid_argument("missing first-token signal");
    auto& gpu = static_cast<Gpu&>(*plan.runner);
    int n = gpu.l.slots;
    int outputs = int(plan.tokens_ready.size());
    gpu.route(false);
    check(cudaStreamSynchronize(text));
    if (gpu.res.stream != text) throw std::logic_error("unexpected text stream");
    if (gpu.paged) {
        // Use one split count for every iteration. Kernels mask empty pages.
        gpu.paged->mixed = false;
        gpu.paged->packed_decode = false;
        int splits = 1;
        while (splits < Pages::count(length + outputs - 1))
            splits *= 2;
        gpu.paged->splits = std::min(splits, gpu.paged->pages.width);
    }
    auto* counters = gpu.res.allocate<int>(2);
    int *mapped{}, *progress{};
    check(cudaHostGetDevicePointer(&mapped, plan.tokens, 0));
    check(cudaHostGetDevicePointer(&progress, plan.progress, 0));
    cudaGraphNode_t first{}, ready{}, marker{};
    check(cudaGraphAddChildGraphNode(&first, parent, nullptr, 0, plan.signaled_prefill));
    cudaMemsetParams reset{};
    reset.dst = counters;
    reset.elementSize = sizeof(int);
    reset.width = 2;
    reset.height = 1;
    check(cudaGraphAddMemsetNode(&ready, parent, &first, 1, &reset));

    WhileBody token(parent, ready);
    token.capture(text, nullptr, [&] {
        loop_input<<<1, 32, 0, text>>>(gpu.rows, gpu.select, n, length, counters);
        run(Path::sender, gpu, gpu.s, n, n);
        loop_tokens<<<1, 1, 0, text>>>(token.handle, counters, outputs, n, gpu.result, mapped,
                                       progress);
    });
    check(cudaGraphAddEventRecordNode(&marker, parent, &token.node, 1, plan.tokens_ready.back()));

    cudaGraphNode_t setup{}, model{}, decode{};
    check(cudaGraphAddChildGraphNode(&setup, parent, &ready, 1, dit[0]));
    WhileBody frame(parent, setup);
    check(cudaGraphAddChildGraphNode(&model, frame.body, nullptr, 0, dit[1]));
    frame.capture(image, model,
                  [&] { loop_image<<<1, 1, 0, image>>>(frame.handle, counters + 1, steps); });
    check(cudaGraphAddChildGraphNode(&decode, parent, &frame.node, 1, dit[2]));
    check(cudaGraphAddEventRecordNode(&marker, parent, &decode, 1, image_ready));
}
