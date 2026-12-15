// Measure host-side traversal only. No model math, CUDA API calls or device waits.
#include "flash/models/qwen3/model.hpp"
#include "flash/submit.hpp"
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <new>

using namespace flash;
using namespace flash::qwen;
using Clock = std::chrono::steady_clock;

static size_t allocations;
void* operator new(size_t n) {
    ++allocations;
    if (auto p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](size_t n) {
    return ::operator new(n);
}
void operator delete(void* p) noexcept {
    std::free(p);
}
void operator delete(void* p, size_t) noexcept {
    std::free(p);
}
void operator delete[](void* p) noexcept {
    std::free(p);
}
void operator delete[](void* p, size_t) noexcept {
    std::free(p);
}

// Opaque, cheap stand-ins for enqueue APIs. Force materialization of arguments
// and prevent the compiler from moving calls out of the timing loop.
struct Sink {
    enum Buffer { x, tmp, act, attn, delta, logits };
    size_t weights() const { return 123; }
    size_t calls = 0;
    [[gnu::noinline]] void record(size_t a, size_t b = 0, size_t c = 0, size_t d = 0, size_t e = 0,
                                  size_t f = 0) {
        asm volatile("" : : "r"(a), "r"(b), "r"(c), "r"(d), "r"(e), "r"(f) : "memory");
        ++calls;
    }
    void embed(size_t w, int n) { record(w, n); }
    void norm(size_t w, int n, bool add) { record(w, n, add); }
    void linear(Buffer in, size_t w, Buffer out, int n, int k, int m) { record(in, w, out, n, k, m); }
    void attention(int i, size_t q, size_t k, int n) { record(i, q, k, n); }
    void swiglu(int n) { record(n); }
    void final_norm(size_t w, int n) { record(w, n); }
    void sample_tokens(int n) { record(n); }
};

template <int mode> [[gnu::noinline]] void issue(Sink& sink, Shape shape, int n) {
    if constexpr (mode == 0) forward(sink, shape, n, n);
    if constexpr (mode == 1) run(Path::sender, sink, shape, n, n);
    if constexpr (mode == 2) run(Path::sender, sink, shape, n, n, ops::Start{});
}

int main() {
    Shape shape{1024, 3072, 16, 8, 28, 151936};
    constexpr int rounds = 21, iterations = 20000;
    constexpr std::array candidates{issue<0>, issue<1>, issue<2>};
    constexpr std::array names{"raw", "inline", "connect_start"};
    std::array<std::array<double, rounds>, candidates.size()> samples{};
    std::array<size_t, candidates.size()> counts{};
    Sink sink;
    for (int round = -3; round < rounds; ++round) {
        for (int j = 0; j < int(candidates.size()); ++j) {
            auto id = (j + round + 3) % candidates.size();
            sink.calls = 0;
            size_t before = allocations;
            auto start = Clock::now();
            for (int i = 0; i < iterations; ++i)
                candidates[id](sink, shape, 8);
            auto elapsed = std::chrono::duration<double, std::nano>(Clock::now() - start);
            if (sink.calls != 228 * iterations) throw std::logic_error("missing operations");
            if (round >= 0) {
                counts[id] += allocations - before;
                samples[id][round] = elapsed.count() / iterations;
            }
        }
    }
    auto chain = bind_ops(sink, shape, 8, 8, backbone(shape.layers) | sample());
    std::cout << "chain_bytes=" << sizeof(chain) << " operations=228 rounds=" << rounds
              << " iterations=" << iterations << '\n';
    for (size_t id = 0; id < candidates.size(); ++id) {
        auto& times = samples[id];
        std::sort(times.begin(), times.end());
        std::cout << names[id] << " p50_ns=" << times[rounds / 2]
                  << " p90_ns=" << times[rounds * 9 / 10] << " new_calls=" << counts[id] << '\n';
    }
}
