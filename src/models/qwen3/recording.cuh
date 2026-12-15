// Included in cuda.cu for the fixed-workload graph experiment.
Recording::~Recording() {
    if (runner) runner->drain();
    if (prefill) cudaGraphDestroy(prefill);
    if (decode) cudaGraphDestroy(decode);
    if (signaled_prefill) cudaGraphDestroy(signaled_prefill);
    if (signaled_decode) cudaGraphDestroy(signaled_decode);
    for (auto graph : windows)
        if (graph) cudaGraphDestroy(graph);
    for (auto event : tokens_ready)
        if (event) cudaEventDestroy(event);
}

// A naturally aligned, four-byte system-scope store to mapped pinned
// memory. All D2H transfers through this token precede the publication.
__global__ void publish_progress(int* progress, int value) {
    cuda::atomic_ref<int, cuda::thread_scope_system>(*progress).store(value,
                                                                      cuda::std::memory_order_release);
}

std::unique_ptr<Recording> record(CUstream stream, const Weights& weights, Limits limits,
                                  const int* ids, int length, int outputs, int windows, bool compact) {
    auto options = Options::from_environment();
    options.path = Path::sender;
    options.graphs = false; // capture the whole sequence, not nested frame replays
    options.prepare_mixed = false;
    options.validate(limits);
    int batch = limits.slots;
    if (!stream || !ids || length < 1 || outputs < 2 || length > limits.rows / batch ||
        outputs > limits.context - length + 1)
        throw std::invalid_argument("invalid fixed batch");
    for (int i = 0; i < batch * length; ++i)
        if (ids[i] < 0 || ids[i] >= weights.shape.vocab)
            throw std::invalid_argument("out-of-range token");
    auto plan = std::make_unique<Recording>();
    auto* gpu = new Gpu(weights, limits, options, stream);
    plan->runner.reset(gpu);
    for (int i = 0; i < batch; ++i)
        if (!gpu->reserve(i, length + outputs - 1))
            throw std::runtime_error("KV pool too small for static plan");

    auto& res = gpu->res;
    int stages = compact ? 2 : outputs;
    auto* rows = res.allocate<Row>(batch * (length + stages - 1), true);
    auto* selection = res.allocate<int>((batch + 1) * stages, true);
    plan->tokens = res.allocate<int>(batch * outputs, true);
    plan->tokens_ready.resize(outputs);
    for (int i = 0; i < outputs; ++i)
        if (!compact || i == 0 || i == outputs - 1) check(cudaEventCreate(&plan->tokens_ready[i]));

    std::vector<Row> input;
    input.reserve(batch * length);
    std::vector<int> last(batch);
    auto step = [&](int t, bool capturing) {
        input.clear();
        for (int i = 0; i < batch; ++i) {
            if (t == 0) {
                for (int j = 0; j < length; ++j)
                    input.push_back({i, j, ids[i * length + j]});
            } else
                input.push_back({i, length + t - 1, Row::previous});
            last[i] = int(input.size()) - 1;
        }
        auto frame = res.frames[0];
        frame.rows = rows + (t ? batch * (length + t - 1) : 0);
        frame.selection = selection + t * (batch + 1);
        frame.output = plan->tokens + t * batch;
        frame.ready = capturing ? plan->tokens_ready[t] : nullptr;
        gpu->enqueue<true>(0, {input, last}, &frame);
    };
    // Resolve all cuBLAS algorithms and kernel modules before capture.
    for (int t = 0; t < stages; ++t) {
        gpu->route(t == 0);
        step(t, false);
    }
    check(cudaStreamSynchronize(stream));
    if (gpu->paged) gpu->paged->pages.changed = true;
    auto capture = [&](int first, int end, cudaGraph_t* graph, int* signal = nullptr) {
        gpu->route(first == 0);
        auto lane = res.stream;
        check(cudaStreamBeginCapture(lane, cudaStreamCaptureModeThreadLocal));
        try {
            for (int t = first; t < end; ++t) {
                step(t, true);
                if (signal) publish_progress<<<1, 1, 0, lane>>>(signal, t + 1);
            }
            check(cudaGetLastError());
        } catch (...) {
            cudaStreamEndCapture(lane, graph);
            throw;
        }
        check(cudaStreamEndCapture(lane, graph));
    };
    if (!compact) {
        capture(0, 1, &plan->prefill);
        capture(1, outputs, &plan->decode);
    }
    if (compact || std::getenv("FLASH_SIGNAL")) {
        plan->progress = res.allocate<int>(1, true);
        int* mapped{};
        check(cudaHostGetDevicePointer(&mapped, plan->progress, 0));
        capture(0, 1, &plan->signaled_prefill, mapped);
        if (compact) return plan;
        capture(1, outputs, &plan->signaled_decode, mapped);
    }
    plan->windows.resize(windows);
    for (int j = 0; j < windows; ++j)
        capture(1 + j * (outputs - 1) / windows, 1 + (j + 1) * (outputs - 1) / windows,
                &plan->windows[j]);
    return plan;
}

#include "loops.cuh"
