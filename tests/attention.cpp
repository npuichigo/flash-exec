// Check the attention provider independently of the model and scheduler.
#include "cuda/attention/providers.cuh"
#include "cuda/check.cuh"
#include <cuda_bf16.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using namespace flash;
using gpu::check;
using B = __nv_bfloat16;
constexpr int dim = 128, heads = 16, kv_heads = 8, max_rows = 8;

template <class T> struct Buffer {
    std::vector<T> host;
    std::unique_ptr<T, decltype(&cudaFree)> device{nullptr, cudaFree};
    explicit Buffer(size_t count) : host(count) {
        void* data{};
        check(cudaMalloc(&data, count * sizeof(T)));
        device.reset(static_cast<T*>(data));
    }
    T* get() const { return device.get(); }
    void upload() const {
        check(cudaMemcpyAsync(get(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice,
                              cudaStreamPerThread));
    }
};

// Keep the page table and work list at fixed addresses. Replay must
// observe the new page assignment on every call.
struct Replay {
    cudaGraphExec_t exec{};
    ~Replay() {
        if (exec) cudaGraphExecDestroy(exec);
    }
    void run(bool graphs, auto submit) {
        if (!graphs) return check(submit());
        if (!exec) {
            cudaGraph_t graph{};
            check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            auto submitted = submit();
            auto captured = cudaStreamEndCapture(cudaStreamPerThread, &graph);
            auto cleanup =
                std::unique_ptr<std::remove_pointer_t<cudaGraph_t>, decltype(&cudaGraphDestroy)>(
                    graph, cudaGraphDestroy);
            check(submitted);
            check(captured);
            check(cudaGraphInstantiate(&exec, graph, 0));
        }
        check(cudaGraphLaunch(exec, cudaStreamPerThread));
    }
};

void exercise(int sms, int repeats, bool graphs) {
    // The second batch continues both prefixes. One query consumes the
    // previous sample, and the other slot finishes a split prompt.
    const Row prompt[] = {{0, 0, 7},  {0, 1, 8}, {0, 2, 9}, {0, 3, 10},
                          {0, 4, 11}, {1, 0, 7}, {1, 1, 8}, {1, 2, 9}};
    const Row mixed[] = {{0, 5, Row::previous}, {1, 3, 12}, {1, 4, 13}};
    const std::array<std::span<const Row>, 2> steps{prompt, mixed};
    PrefillPlan plan(sms, heads, 2, max_rows, 1);
    Buffer<int> table(2), work(plan.words());
    constexpr size_t page = Pages::size * dim;
    Buffer<B> q(max_rows * (heads + 2 * kv_heads) * dim), k(2 * kv_heads * page),
        v(2 * kv_heads * page);
    Buffer<B> out(max_rows * heads * dim);
    // Uniform softmax. Each page/head pair has its own starting value.
    // A step of two makes every causal prefix mean exactly representable.
    std::fill(q.host.begin(), q.host.end(), B(0));
    std::fill(k.host.begin(), k.host.end(), B(0));
    for (size_t i = 0; i < v.host.size(); ++i) {
        int index = int(i / page), t = int(i / dim % Pages::size);
        v.host[i] = B(float(2 + index + 2 * t));
    }
    q.upload();
    k.upload();
    v.upload();

    Replay replay[2];
    std::uint64_t errors = 0, total = 0;
    for (int pass = 0; pass < repeats; ++pass) {
        table.host = {pass % 2, 1 - pass % 2};
        table.upload();
        for (size_t step = 0; step < steps.size(); ++step) {
            auto rows = steps[step];
            const int n = int(rows.size());
            plan.build(rows, work.host.data());
            work.upload();
            const auto count = rows.size() * heads * dim;
            check(cudaMemsetAsync(out.get(), 0xff, count * sizeof(B), cudaStreamPerThread));
            replay[step].run(graphs && pass > 0, [&] {
                return paged_prefill(q.get(), k.get(), v.get(), out.get(), n, kv_heads, table.get(),
                                     plan, work.get(), cudaStreamPerThread);
            });
            check(cudaMemcpyAsync(out.host.data(), out.get(), count * sizeof(B), cudaMemcpyDeviceToHost,
                                  cudaStreamPerThread));
            check(cudaStreamSynchronize(cudaStreamPerThread));
            total += count;
            for (size_t i = 0; i < count; ++i) {
                auto row = rows[i / (heads * dim)];
                int h = int(i / dim % heads);
                int index = table.host[row.slot] * kv_heads + h / (heads / kv_heads);
                float expected = float(2 + index + row.position);
                float actual = float(out.host[i]);
                if (std::abs(actual - expected) <= 0.125f) continue;
                if (errors++ == 0)
                    std::fprintf(stderr,
                                 "pass %d step %zu slot %d position %d head %d component %zu got %g "
                                 "expected %g\n",
                                 pass, step, row.slot, row.position, h, i % dim, actual, expected);
            }
        }
    }
    std::printf("%llu wrong of %llu attention values\n", static_cast<unsigned long long>(errors),
                static_cast<unsigned long long>(total));
    if (errors) throw std::runtime_error("incorrect causal attention");
}
} // namespace

int main(int argc, char** argv) try {
    int repeats = 4;
    bool graphs = true;
    for (int i = 1; i < argc; ++i) {
        std::string_view option(argv[i]);
        if (option == "--eager")
            graphs = false;
        else if (option == "--repeat" && i + 1 < argc) {
            std::string_view value(argv[++i]);
            auto end = value.data() + value.size();
            auto [ptr, ec] = std::from_chars(value.data(), end, repeats);
            if (ec != std::errc{} || ptr != end || repeats < 1)
                throw std::invalid_argument("invalid repeat count");
        } else
            throw std::invalid_argument("usage: test-attention [--repeat N] [--eager]");
    }
    int device{}, sms{};
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    exercise(sms, repeats, graphs);
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
