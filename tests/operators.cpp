#include "flash/models/qwen3/model.hpp"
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

struct FusedLog : Log {
    bool fused_output(size_t weights, size_t gain, int n) {
        add(8, weights, gain, n);
        return true;
    }
    bool fused_mlp(size_t gate, size_t down, size_t gain, int n) {
        add(9, gate, down, gain, n);
        return true;
    }
};

// Verify every weight boundary without deriving the offsets from Bindings.
// The next input norm belongs to the preceding fused MLP, except for
// the last layer. Sampling owns the final norm and vocabulary projection.
void projection_weights(Path path, bool tied) {
    Shape shape{1024, 3072, 16, 8, 2, 151936, tied};
    FusedLog record;
    run(path, record, shape, 17, 3);
    Log expected;
    const size_t base = record.weights();
    size_t cursor = base + 151936 * 1024;
    expected.embed(base, 17);
    expected.norm(cursor, 17, false);
    for (int i = 0; i < 2; ++i) {
        size_t qkv = cursor + 1024;
        size_t q = qkv + 4096 * 1024;
        size_t out = q + 2 * 128;
        size_t post = out + 2048 * 1024;
        size_t gate = post + 1024;
        size_t down = gate + 6144 * 1024;
        cursor = down + 3072 * 1024;
        expected.linear(Log::x, qkv, Log::tmp, 17, 1024, 4096);
        expected.attention(i, q, q + 128, 17);
        expected.add(8, out, post, 17);
        expected.add(9, gate, down, i == 0 ? cursor : 0, 17);
    }
    expected.final_norm(cursor, 3);
    expected.linear(Log::x, tied ? base : cursor + 1024, Log::logits, 3, 1024, 151936);
    expected.sample_tokens(3);
    assert(record.calls == expected.calls);
}

struct Result {
    int completed = 0;
    std::exception_ptr error;
};
struct Receiver {
    using receiver_concept = ex::receiver_tag;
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
    for (bool tied : {true, false}) {
        projection_weights(Path::raw, tied);
        projection_weights(Path::sender, tied);
    }
    Shape qwen{1024, 3072, 16, 8, 28, 151936};
    for (auto shape :
         {qwen, Shape{128, 256, 2, 1, 2, 64}, Shape{4096, 12288, 32, 8, 36, 151936, false}}) {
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
    auto once = ex::sync_wait(ops::Submission{bind_ops(log, qwen, 1, 1, sample())} |
                              ex::then([](ops::Submitted) { return 1; }));
    assert(once && std::get<0>(*once) == 1 && log.calls.size() == 231);
    std::cout << "operator tests passed\n";
}
