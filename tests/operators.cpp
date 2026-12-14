#include "flash/qwen.hpp"
#include "flash/submit.hpp"
#include <array>
#include <cassert>
#include <iostream>

using namespace flash;
using namespace flash::qwen;

struct Log {
    enum Buffer { x, tmp, attn, act, delta, logits };
    std::vector<std::array<size_t, 7>> calls;
    size_t weights() const { return 123; }
    template <class... T> void add(T... values) { calls.push_back({size_t(values)...}); }
    void embed(size_t w, int n) { add(1, w, n); }
    void norm(size_t w, int n, bool residual) { add(2, w, n, residual); }
    void linear(Buffer in, size_t w, Buffer out, int n, int k, int m) { add(3, in, w, out, n, k, m); }
    void attention(int i, size_t q, size_t k, int n) { add(4, i, q, k, n); }
    void swiglu(int n) { add(5, n); }
    void final_norm(size_t w, int n) { add(6, w, n); }
    void sample_tokens(int n) { add(7, n); }
};

struct Result {
    int completed = 0;
    std::exception_ptr error;
};
struct Receiver {
#ifndef FLASH_DIRECT
    using receiver_concept = ex::receiver_tag;
#endif
    Result& result;
    void set_value(ops::Submitted) noexcept { ++result.completed; }
    void set_error(std::exception_ptr e) noexcept {
        ++result.completed;
        result.error = std::move(e);
    }
};

void compare(Shape s, int n, int count) {
    Log raw, lazy;
    forward(raw, s, n, count);
    run(Path::sender, lazy, s, n, count, ops::Start{});
    assert(lazy.calls == raw.calls);
    assert(raw.calls.size() == size_t(1 + s.layers * 8 + (count ? 3 : 0)));

    // Simulate a hit on either or both captured regions. The other region
    // must bind the same arguments even if it runs on its own.
    for (int mask = 0; mask < 4; ++mask) {
        Log a, b;
        auto visitor = [=](int index, const char*, auto body) {
            if ((mask & (1 << index)) == 0) body();
        };
        dispatch(Path::raw, a, s, n, count, visitor);
        dispatch(Path::sender, b, s, n, count, visitor);
        assert(a.calls == b.calls);
    }
}

int main() {
    Shape qwen{1024, 3072, 16, 8, 28, 151936};
    for (auto shape : {qwen, Shape{128, 256, 2, 1, 2, 64}}) {
        compare(shape, 8, 8);
        compare(shape, 41, 3);
        compare(shape, 23, 0);
    }
    Log log;
    Result result;
    auto program = bind_ops(log, qwen, 8, 8, backbone(qwen.layers) | sample());
    auto state = ex::connect(ops::Submission{program}, Receiver{result});
    assert(result.completed == 0 && log.calls.empty());
    ex::start(state);
    assert(result.completed == 1 && !result.error && log.calls.size() == 228);

    Result failure;
    int step = 0;
    auto failed = ops::DeviceOp{[&] { ++step; }} |
                  ops::DeviceOp{[] { throw std::runtime_error("launch failed"); }} |
                  ops::DeviceOp{[&] { ++step; }};
    auto error = ex::connect(ops::Submission{failed}, Receiver{failure});
    ex::start(error);
    assert(step == 1 && failure.completed == 1 && failure.error);
    try {
        ops::Start{}(failed);
        assert(false);
    } catch (const std::runtime_error& e) {
        assert(std::string(e.what()) == "launch failed" && step == 2);
    }
#ifndef FLASH_DIRECT
    auto once = ex::sync_wait(ops::Submission{bind_ops(log, qwen, 1, 1, sample())} |
                              ex::then([](ops::Submitted) { return 1; }));
    assert(once && std::get<0>(*once) == 1 && log.calls.size() == 231);
#endif
    std::cout << "operator tests passed\n";
}
