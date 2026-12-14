// This executable alone replaces global C++ allocation functions. Count
// requested bytes and calls across the clock, worker and submitting threads.
// No CUDA, model loading, tokenization or I/O occurs in the counting window.
#include "arrivals.hpp"
#include "../examples/count_up.hpp"
#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <new>

static std::atomic<size_t> calls{0}, bytes{0};
static void* allocate(size_t n, size_t alignment = 0) {
    void* p = nullptr;
    if (alignment) {
        if (posix_memalign(&p, std::max(alignment, sizeof(void*)), std::max(n, size_t(1))))
            throw std::bad_alloc();
    } else
        p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    calls.fetch_add(1, std::memory_order_relaxed);
    bytes.fetch_add(n, std::memory_order_relaxed);
    return p;
}
void* operator new(size_t n) {
    return allocate(n);
}
void* operator new[](size_t n) {
    return allocate(n);
}
void* operator new(size_t n, std::align_val_t a) {
    return allocate(n, size_t(a));
}
void* operator new[](size_t n, std::align_val_t a) {
    return allocate(n, size_t(a));
}
void operator delete(void* p) noexcept {
    std::free(p);
}
void operator delete[](void* p) noexcept {
    std::free(p);
}
void operator delete(void* p, size_t) noexcept {
    std::free(p);
}
void operator delete[](void* p, size_t) noexcept {
    std::free(p);
}
void operator delete(void* p, std::align_val_t) noexcept {
    std::free(p);
}
void operator delete[](void* p, std::align_val_t) noexcept {
    std::free(p);
}
void operator delete(void* p, size_t, std::align_val_t) noexcept {
    std::free(p);
}
void operator delete[](void* p, size_t, std::align_val_t) noexcept {
    std::free(p);
}
int main() {
    using namespace flash;
    using namespace std::chrono;
    example::CountUp gpu;
    Engine e(gpu, {2, 32, 4}, 200, 4096);
    exec::timed_thread_context timer;
    auto t = timer.get_scheduler();
    std::puts("round,n,mode,new_calls,bytes");
    // Reuse one engine and timer. Keep the request, reply and queue
    // management allocations in both totals.
    for (int n : {64, 1024, 4096}) {
        std::vector<int> offsets(n);
        for (int i = 0; i < n; ++i)
            offsets[i] = i * 80;
        for (int round = -2; round < 6; ++round) {
            for (int path = 0; path < 2; ++path) {
                bool callback = bool(path) != (round % 2 != 0);
                int actual = 0;
                const auto start = steady_clock::now() + milliseconds(4);
                calls = 0;
                bytes = 0;
                bench::online(
                    e.get_scheduler(), t, start, offsets, callback,
                    [](size_t i) { return Request{{int(i % 100)}, 4}; },
                    [&](size_t i, Tokens ids) {
                        if (ids.size() != 4 || ids.back() != int(i % 100 + 4))
                            throw std::runtime_error("bad answer");
                        ++actual;
                    });
                auto c = calls.load(), b = bytes.load();
                if (actual != n) return 1;
                if (round >= 0)
                    std::printf("%d,%d,%s,%zu,%zu\n", round, n, callback ? "callback" : "composed", c,
                                b);
            }
        }
    }
}
