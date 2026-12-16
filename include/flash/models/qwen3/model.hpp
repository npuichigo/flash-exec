#pragma once
#include "flash/batch.hpp"
#include "flash/device_op.hpp"
#include "options.hpp"
#include "flash/trace.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <concepts>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace flash::qwen {
using Word = uint16_t;
constexpr int head = 128;
struct Shape {
    int hidden, ff, heads, kv_heads, layers, vocab;
    bool tied = true;
    int q() const { return head * heads; }
    int kv() const { return head * kv_heads; }
    int packed() const { return q() + 2 * kv(); }
    size_t norm_offset() const {
        return size_t(hidden) * vocab +
               size_t(layers) * (size_t(hidden) * (2 + packed() + q() + 3 * ff) + 2 * head);
    }
    // FXQ1 reuses the input embedding. FXQ2 appends lm_head after the final norm.
    size_t head_offset() const { return tied ? 0 : norm_offset() + hidden; }
};

// Fixed little-endian BF16 image. Tensor order is shared with tools/export.py.
class Weights {
    // CPU runners share this immutable allocation. CUDA runners upload once
    // during construction, so the host copy can be released immediately.
    std::shared_ptr<const Word[]> data_;
    size_t count_ = 0;

  public:
    Shape shape{};
    std::span<const Word> words() const noexcept { return {data_.get(), count_}; }
    explicit Weights(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        uint32_t magic = 0;
        std::array<int32_t, 6> dimensions{};
        in.read(reinterpret_cast<char*>(&magic), 4);
        in.read(reinterpret_cast<char*>(dimensions.data()), sizeof(dimensions));
        auto [h, f, a, k, l, v] = dimensions;
        if (!in || (magic != 0x31515846 && magic != 0x32515846) || h < 1 || h > 16384 || f < 1 ||
            f > 65536 || a < 1 || a > 128 || k < 1 || a % k || l < 1 || l > 128 || v < 1 || v > 1000000)
            throw std::runtime_error("invalid Qwen3 checkpoint");
        shape = {h, f, a, k, l, v, magic == 0x31515846};
        count_ = shape.norm_offset() + h + (shape.tied ? 0 : size_t(h) * v);
        in.seekg(0, std::ios::end);
        if (in.tellg() != std::streamoff(28 + count_ * 2))
            throw std::runtime_error("wrong checkpoint length");
        in.seekg(28);
        // The file fills every byte. Avoid first zeroing several GB of memory.
        std::shared_ptr<Word[]> data(new Word[count_]);
        if (!in.read(reinterpret_cast<char*>(data.get()), count_ * 2))
            throw std::runtime_error("weight read failed");
        data_ = std::move(data);
    }
};

// Each submission gets its own weight cursor. Keep projection pairs
// together so a backend can fuse a producer with its only consumer.
// The raw control and the sender program use the same operator choices.
template <class Ops, class Dim> struct Bindings {
    Ops& op;
    Shape s;
    Dim n, samples;
    using Address = decltype(std::declval<Ops&>().weights());
    Address cursor;

    Address take(size_t size) {
        auto p = cursor;
        cursor += size;
        return p;
    }
    void begin() {
        op.embed(take(size_t(s.hidden) * s.vocab), n);
        op.norm(take(s.hidden), n, false);
    }
    void qkv() { op.linear(op.x, take(s.hidden * s.packed()), op.tmp, n, s.hidden, s.packed()); }
    void attention(int i) {
        auto q = take(head);
        auto k = take(head);
        op.attention(i, q, k, n);
    }
    void attention_output() {
        auto weights = take(s.hidden * s.q());
        auto gain = take(s.hidden);
        if constexpr (requires { op.fused_output(weights, gain, n); })
            if (op.fused_output(weights, gain, n)) return;
        op.linear(op.attn, weights, op.delta, n, s.q(), s.hidden);
        op.norm(gain, n, true);
    }
    void feed_forward(int layer) {
        size_t size = size_t(s.hidden) * s.ff;
        auto gate = take(2 * size);
        auto down = take(size);
        // The last layer leaves delta for the separately replayable
        // sample region, which normalizes only the selected rows.
        bool last = layer + 1 == s.layers;
        auto gain = last ? Address{} : take(s.hidden);
        if constexpr (requires { op.fused_mlp(gate, down, gain, n); })
            if (op.fused_mlp(gate, down, gain, n)) return;
        op.linear(op.x, gate, op.tmp, n, s.hidden, 2 * s.ff);
        op.swiglu(n);
        op.linear(op.act, down, op.delta, n, s.ff, s.hidden);
        if (!last) op.norm(gain, n, true);
    }
};

// Ops handle storage, layout and execution. A forward is also the CUDA graph body.
template <class Ops, class Dim, class Region>
void forward(Ops& op, Shape s, Dim n, Dim samples, Region&& region) {
    region(0, "backbone", [&] {
        Bindings<Ops, Dim> c{op, s, n, samples, op.weights()};
        c.begin();
        for (int i = 0; i < s.layers; ++i) {
            c.qkv();
            c.attention(i);
            c.attention_output();
            c.feed_forward(i);
        }
    });
    if (samples)
        region(1, "sample", [&] {
            op.final_norm(op.weights() + s.norm_offset(), samples);
            op.linear(op.x, op.weights() + s.head_offset(), op.logits, samples, s.hidden, s.vocab);
            op.sample_tokens(samples);
        });
}

template <class Ops> void forward(Ops& op, Shape s, int n, int samples) {
    forward(op, s, n, samples, [](int, const char*, auto&& run) { run(); });
}

template <class Ops, class Dim, class F>
auto bind_ops(Ops& op, Shape s, Dim n, Dim samples, ops::DeviceOp<F> expression) {
    return ops::DeviceOp{[&op, s, n, samples, expression] {
        Bindings<Ops, Dim> context{op, s, n, samples, op.weights()};
        expression(context);
    }};
}

inline auto backbone(int layers) {
    using ops::DeviceOp;
    auto embed = DeviceOp{[](auto& c) { c.begin(); }};
    auto layer = DeviceOp{[](auto& c, int) { c.qkv(); }} |
                 DeviceOp{[](auto& c, int i) { c.attention(i); }} |
                 DeviceOp{[](auto& c, int) { c.attention_output(); }} |
                 DeviceOp{[](auto& c, int i) { c.feed_forward(i); }};
    return embed | ops::repeat(layers, layer);
}

inline auto sample() {
    using ops::DeviceOp;
    return DeviceOp{[](auto& c) { c.op.final_norm(c.op.weights() + c.s.norm_offset(), c.samples); }} |
           DeviceOp{[](auto& c) {
               c.op.linear(c.op.x, c.op.weights() + c.s.head_offset(), c.op.logits, c.samples,
                           c.s.hidden, c.s.vocab);
           }} |
           DeviceOp{[](auto& c) { c.op.sample_tokens(c.samples); }};
}

// A region visitor either executes its body inline or substitutes a cached
// graph. A cached backbone must never be needed to bind sampling weights.
template <class Ops, class Dim, class Region, class Submit = ops::Inline>
void dispatch(Path path, Ops& op, Shape s, Dim n, Dim samples, Region&& region, Submit submit = {}) {
    if (path == Path::raw) {
        forward(op, s, n, samples, region);
        return;
    }
    region(0, "backbone", [&] { submit(bind_ops(op, s, n, samples, backbone(s.layers))); });
    if (samples) region(1, "sample", [&] { submit(bind_ops(op, s, n, samples, sample())); });
}

template <class Ops, class Submit = ops::Inline>
void run(Path path, Ops& op, Shape s, int n, int samples, Submit submit = {}) {
    if (path == Path::raw) {
        forward(op, s, n, samples);
    } else if (samples) {
        submit(bind_ops(op, s, n, samples, backbone(s.layers) | sample()));
    } else {
        submit(bind_ops(op, s, n, samples, backbone(s.layers)));
    }
}

// Symbolic backend for the same forward. Individual Ops declare their storage
// effects here. Region boundaries never need a hand-maintained tensor list.
struct Recorder {
    using Dim = Trace::Axis;
    using Buffer = const char*;
    Trace trace;
    static constexpr Buffer x = "x", tmp = "tmp", attn = "attn", delta = "delta", act = "act",
                            logits = "logits";
    size_t weights() const { return 0; }
    void embed(size_t, Dim n) {
        trace.record("embed", n, {"weights", "rows", "feedback"}, {"residual"});
    }
    void norm(size_t, Dim n, bool add) {
        if (add)
            trace.record("add_rms", n, {"residual", "delta", "weights"}, {"residual", x});
        else
            trace.record("rms", n, {"residual", "weights"}, {x});
    }
    void linear(Buffer in, size_t, Buffer out, Dim n, int, int) {
        trace.record("linear", n, {in, "weights"}, {out});
    }
    void attention(int i, size_t, size_t, Dim n) {
        auto kv = "kv." + std::to_string(i);
        trace.record("attention", n, {tmp, "rows", "weights", kv}, {tmp, attn, kv});
        trace.retain(kv);
    }
    void swiglu(Dim n) { trace.record("swiglu", n, {tmp}, {act}); }
    void final_norm(size_t, Dim n) {
        trace.record("gather_rms", n, {"residual", "delta", "weights", "select"}, {"residual", x});
    }
    void sample_tokens(Dim n) {
        trace.record("sample_tokens", n, {logits, "rows", "select"}, {"result", "feedback"});
        trace.retain("feedback");
    }
};

inline Trace describe(Shape s, Path path = Path::sender) {
    Recorder op;
    dispatch(path, op, s, Trace::rows, Trace::samples, [&](int, const char* name, auto&& run) {
        op.trace.begin(name);
        run();
    });
    op.trace.begin("readback");
    op.trace.record("d2h", Trace::samples, {"result"}, {"host_ids"});
    op.trace.retain("host_ids");
    return std::move(op.trace);
}

inline Trace::Workspace scratch(const Trace& trace, Shape s, Limits l) {
    // Units are BF16 elements. Align each allocation to 256 bytes.
    auto padded = [](size_t n) { return (n + 127) / 128 * 128; };
    size_t n = l.rows;
    return trace.pack({{"x", padded(n * s.hidden)},
                       {"residual", padded(n * s.hidden)},
                       {"delta", padded(n * s.hidden)},
                       {"tmp", padded(n * std::max(2 * s.ff, s.packed()))},
                       {"attn", padded(n * s.q())},
                       {"act", padded(n * s.ff)},
                       {"logits", padded(size_t(l.slots) * s.vocab)}});
}

std::unique_ptr<Runner> make_runner(const Weights&, Limits, Options = Options::from_environment());

// Retain the path-only overload without making an explicit {} select Path::raw.
template <std::same_as<Path> P>
std::unique_ptr<Runner> make_runner(const Weights& weights, Limits limits, P path) {
    auto options = Options::from_environment();
    options.path = path;
    return make_runner(weights, limits, options);
}
} // namespace flash::qwen
