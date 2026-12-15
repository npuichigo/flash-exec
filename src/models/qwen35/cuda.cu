#include "flash/models/qwen35/model.hpp"
#include "device.cuh"
#include "operators.cuh"
#include "attention.cuh"
#include "delta.cuh"
#include <algorithm>
#include <bit>

namespace flash::qwen35 {
__global__ void invalidate_partial(Meta meta, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        Segment s = meta.segments[i];
        if (s.selected < 0) meta.state[s.slot].position = -1;
    }
}

class Gpu final : public Runner, public Verification {
    struct Prompt final : Runner {
        Gpu& owner;
        explicit Prompt(Gpu& owner) : owner(owner) {}
        void launch(int, Batch input) override { owner.prompt(input); }
        std::optional<Samples> poll(int) override { return owner.poll(max_frames); }
        void drain() noexcept override { owner.drain(); }
    } prompts{*this};
    Options options;
    Execution gpu;
    Model model;
    Meta meta;
    Recurrent linear[gd_layers];
    Cache kv[full_layers + 1];
    int stride, row_capacity;
    B *residual, *delta, *x, *projected, *activation, *gate_up, *logits, *selected, *carry, *features;
    Coeff* factors;
    Row* draft_rows;
    int *target_ids, *draft_ids, *draft_select;
    Best* parts;

    template <int W>
    void layer(Layer w, int n, int batch, Row* rows, Recurrent* state, Cache* attention, int i) {
        auto stream = gpu.stream;
        if (!i)
            normalize<false><<<n, hidden / 8, 0, stream>>>(residual, delta, w.input, x);
        else
            normalize<true><<<n, hidden / 8, 0, stream>>>(residual, delta, w.input, x);
        if (state) {
            gpu.gemm(n, gd_width, hidden, x, w.projected, projected);
            // Use the idle MLP buffer to keep the raw prompt projection
            // intact until every tile has consumed its left-hand context.
            static_assert(2 * inner >= channels);
            B* prepared = W == 0 ? gate_up : projected;
            int tiles = W == 0 ? std::min(128, (n + batch * 4 - 1) / (batch * 4)) : 1;
            prepare_delta<W><<<dim3(batch * groups, tiles), d, 0, stream>>>(
                projected, meta.segments, w, state->history, factors, prepared);
            constexpr int blocks = d * delta_lanes<W> / delta_threads<W>;
            static_assert(W || blocks >= 4);
            recurrent_delta<W><<<dim3(blocks, batch * groups), delta_threads<W>, 0, stream>>>(
                prepared, factors, meta.segments, meta.state, *state, activation, projected);
            gate_delta<<<n * groups, d, 0, stream>>>(activation, projected, w.gate_norm,
                                                     W == 0 ? rows : nullptr);
        } else {
            gpu.gemm(n, full_width, hidden, x, w.projected, projected);
            prepare_attention<<<n*(heads + kvheads), dim, 0, stream>>>(projected, rows, w, *attention);
            if (stride <= 1024)
                attend<1024><<<n * heads, 256, 0, stream>>>(projected, rows, *attention, activation);
            else
                attend<8192><<<n * heads, 256, 0, stream>>>(projected, rows, *attention, activation);
        }
        gpu.gemm(n, hidden, values, activation, w.out, delta);
        normalize<true><<<n, hidden / 8, 0, stream>>>(residual, delta, w.post, x);
        gpu.gemm(n, 2 * inner, hidden, x, w.gate_up, gate_up);
        swiglu<<<(n * inner + 2047) / 2048, 256, 0, stream>>>(gate_up, activation, n * inner);
        gpu.gemm(n, hidden, inner, activation, w.down, delta);
    }

    void sample(int n, int size, int* ids, const int* selection) {
        if (!n) return;
        if (selection) gather<<<n, hidden / 8, 0, gpu.stream>>>(x, selection, selected);
        gpu.gemm(n, size, hidden, selection ? selected : x, model.embed, logits);
        int tiles = (size + 1023) / 1024;
        argmax<false><<<dim3(tiles, n), 128, 0, gpu.stream>>>(logits, parts, ids, size, tiles);
        argmax<true><<<dim3(1, n), 128, 0, gpu.stream>>>(logits, parts, ids, size, tiles);
    }

    // W=0 consumes literal prompt segments. W=1 takes one ordinary
    // decode input per slot. W=2 verifies a prediction and a bonus token.
    template <int W> void target(int n, int batch, int count, Frame& frame) {
        if constexpr (W)
            decode_inputs<W><<<(batch + 127) / 128, 128, 0, gpu.stream>>>(meta, meta.select, batch);
        else if (batch != count)
            invalidate_partial<<<(batch + 127) / 128, 128, 0, gpu.stream>>>(meta, batch);
        embedding<<<n, hidden / 8, 0, gpu.stream>>>(model.embed, meta.rows, residual);
        int gd = 0, attn = 0;
        for (int i = 0; i < layers; ++i) {
            bool linear_attention = i % 4 != 3;
            layer<W>(model.layer[i], n, batch, meta.rows, linear_attention ? &linear[gd++] : nullptr,
                     linear_attention ? nullptr : &kv[attn++], i);
        }
        normalize<true><<<n, hidden / 8, 0, gpu.stream>>>(residual, delta, model.norm, x);
        if (count) {
            sample(W ? n : count, vocab, target_ids, W ? nullptr : meta.select);
            verify_tokens<W><<<(count + 127) / 128, 128, 0, gpu.stream>>>(
                meta, target_ids, frame.device, count, draft_select);
        }
        check(cudaGetLastError());
    }

    template <bool prompt> void draft(int n, int batch, int count, bool extra) {
        int length = n + (extra ? batch : 0);
        draft_features<prompt>
            <<<length, hidden / 8, 0, gpu.stream>>>(meta, draft_rows, x, carry, target_ids, model.embed,
                                                    model.embed_norm, model.hidden_norm, features, n);
        if (prompt && count < batch)
            retain_last<<<batch, hidden / 8, 0, gpu.stream>>>(meta.segments, x, carry);
        gpu.gemm(length, hidden, 2 * hidden, features, model.fusion, residual);
        layer<1>(model.draft, length, batch, draft_rows, nullptr, &kv[full_layers], 0);
        if (count) {
            normalize<true>
                <<<length, hidden / 8, 0, gpu.stream>>>(residual, delta, model.draft_norm, x);
            sample(count, options.draft_vocab, draft_ids, draft_select);
            publish_draft<<<(count + 127) / 128, 128, 0, gpu.stream>>>(meta, draft_ids, draft_select,
                                                                       count);
        }
        check(cudaGetLastError());
    }

    template <int W> void forward(int frame_id, int n, int batch, int count, bool extra) {
        Frame& f = gpu.frame[frame_id];
        f.count = count;
        f.width = W ? W : 1;
        // Each replay captures a fixed output pointer. The draft graph
        // reads device cursors and needs no per-frame output address.
        gpu.run({frame_id, n, batch, count, 0}, [&] { target<W>(n, batch, count, f); });
        bool early = options.early_readback && options.mtp && W == 2;
        if (early) gpu.readback(f);
        if (options.mtp)
            gpu.run({-1, n, batch, count,
                     W       ? 1
                     : extra ? 2
                             : 3},
                    [&] { draft<W == 0>(n, batch, count, extra); });
        if (options.mtp && W == 2) check(cudaEventRecord(f.updated, gpu.stream));
        if (!early) gpu.readback(f);
    }

  public:
    Gpu(const std::string& path, Limits limits, Options opts)
        : options(opts), gpu(opts.graphs), model(gpu.load(path)) {
        const int slots = limits.slots;
        row_capacity = limits.rows;
        gpu.setup(slots, limits.rows);
        // Up to two outstanding width-two blocks can extend beyond
        // the committed prefix. Only a verifier can write these extra rows.
        stride = limits.context + max_frames * verify_width;
        for (auto& s : linear) {
            s.state = gpu.allocate<float>(size_t(slots) * groups * d * d);
            s.history = gpu.allocate<B>(size_t(slots) * channels * 4);
            s.pending = opts.mtp ? gpu.allocate<Pending>(size_t(slots) * groups * 2) : nullptr;
        }
        for (int i = 0; i < full_layers + int(opts.mtp); i++) {
            auto& s = kv[i];
            s.stride = stride;
            s.k = gpu.allocate<B>(size_t(slots) * kvheads * stride * dim);
            s.v = gpu.allocate<B>(size_t(slots) * kvheads * stride * dim);
        }
        int n = limits.rows + (options.mtp ? slots : 0);
        meta = {gpu.allocate<Segment>(slots), gpu.allocate<Row>(n), gpu.allocate<int>(slots),
                gpu.allocate<Cursor>(slots)};
        residual = gpu.allocate<B>(n * hidden);
        delta = gpu.allocate<B>(n * hidden);
        x = gpu.allocate<B>(n * hidden);
        projected = gpu.allocate<B>(n * gd_width);
        activation = gpu.allocate<B>(n * inner);
        gate_up = gpu.allocate<B>(n * 2 * inner);
        factors = gpu.allocate<Coeff>(n * groups);
        int predictions = slots * (options.mtp ? verify_width : 1);
        parts = gpu.allocate<Best>(predictions * ((vocab + 1023) / 1024));
        logits = gpu.allocate<B>(size_t(predictions) * vocab);
        selected = gpu.allocate<B>(slots * hidden);
        if (options.mtp) {
            carry = gpu.allocate<B>(slots * hidden);
            features = gpu.allocate<B>(2 * n * hidden);
            draft_rows = gpu.allocate<Row>(n);
            draft_ids = gpu.allocate<int>(slots);
            check(cudaMemsetAsync(carry, 0, slots * hidden * sizeof(B), gpu.stream));
        }
        draft_select = gpu.allocate<int>(slots);
        target_ids = gpu.allocate<int>(predictions);
        check(cudaStreamSynchronize(gpu.stream));
    }
    ~Gpu() { drain(); }
    Runner* prompt_runner() noexcept override { return &prompts; }
    bool pack_prompts() const noexcept override { return true; }

    void prompt(Batch input) {
        gpu.activate();
        Frame& f = gpu.frame[max_frames];
        bool extra = false;
        int n = int(input.rows.size());
        std::copy(input.rows.begin(), input.rows.end(), f.rows);
        int batch = 0, count = 0;
        for (int i = 0; i < n;) {
            auto r = f.rows[i];
            int end = i + 1;
            while (end < n && f.rows[end].slot == r.slot)
                ++end;
            bool final = count < int(input.select.size()) && input.select[count] == end - 1;
            f.segments[batch++] = {r.slot, i, end - i, r.position, final ? count : -1};
            extra |= r.position > 0;
            if (final) f.selected[count++] = end - 1;
            i = end;
        }
        if (count != int(input.select.size())) throw std::logic_error("nonterminal prefill selection");
        // Share graph shapes between nearby prompt lengths. Only the dense
        // tensors grow. Segment lengths and selected rows stay exact, so
        // padding never advances a slot or participates in verification.
        if (gpu.use_graphs && !extra && batch == count && n <= 1024) {
            int step = std::max(1, int(std::bit_ceil(unsigned(n))) / 8);
            int width = std::min(row_capacity, (n + step - 1) / step * step);
            std::fill(f.rows + n, f.rows + width, Row{-1, -1, 0});
            n = width;
        }
        gpu.upload(meta.rows, f.rows, n);
        gpu.upload(meta.segments, f.segments, batch);
        if (count) gpu.upload(meta.select, f.selected, count);
        forward<0>(max_frames, n, batch, count, extra);
    }
    void launch(int id, Batch input) override {
        gpu.activate();
        Frame& f = gpu.frame[id];
        int batch = int(input.select.size());
        for (int i = 0; i < batch; ++i)
            f.selected[i] = input.rows[input.select[i]].slot;
        gpu.upload(meta.select, f.selected, batch);
        if (options.mtp)
            forward<2>(id, batch * 2, batch, batch, false);
        else
            forward<1>(id, batch, batch, batch, false);
    }
    std::optional<Samples> poll(int id) override {
        Frame& f = gpu.frame[id];
        auto status = cudaEventQuery(f.ready);
        if (status == cudaErrorNotReady) return std::nullopt;
        check(status);
        return Samples(f.host, size_t(f.count * f.width));
    }
    Verification* verification() noexcept override { return options.mtp ? this : nullptr; }
    int width() const noexcept override { return verify_width; }
    std::span<const int> accepted(int id) const noexcept override {
        auto& f = gpu.frame[id];
        return {f.host + f.count * f.width, size_t(f.count)};
    }
    bool state_ready(int id) override {
        auto status = cudaEventQuery(gpu.frame[id].updated);
        if (status == cudaErrorNotReady) return false;
        check(status);
        return true;
    }
    bool check_before_launch() const noexcept override { return options.check_before_launch; }
    void drain() noexcept override { gpu.drain(); }
};
std::unique_ptr<Runner> make_runner(const std::string& path, Limits limits, Options options) {
    limits.validate();
    if (limits.sampling.temperature != 0)
        throw std::invalid_argument("Qwen3.5 supports greedy decoding only");
    if (limits.context > 8188 || limits.rows > 16384 || limits.slots > 1024)
        throw std::invalid_argument(
            "Qwen3.5 requires context <= 8188, rows <= 16384 and slots <= 1024");
    if (options.draft_vocab < 8 || options.draft_vocab > vocab || options.draft_vocab % 8)
        throw std::invalid_argument("draft vocabulary must be a multiple of 8 in [8, 248320]");
    return std::make_unique<Gpu>(path, limits, options);
}
} // namespace flash::qwen35
