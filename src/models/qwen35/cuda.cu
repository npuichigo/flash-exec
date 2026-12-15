#include "flash/models/qwen35/model.hpp"
#include "device.cuh"
#include "operators.cuh"
#include "attention.cuh"
#ifdef FLASH_HOPPER
#include "paired.cuh"
#endif
#include "delta_decode.cuh"
#include <algorithm>
#include <bit>

namespace flash::qwen35 {
// Between eight and 64 slots use steps of eight. Above that keep
// four widths per doubling. A clipped final bucket fits the allocation.
constexpr int decode_width(int live, int slots) {
    int power = int(std::bit_ceil(unsigned(live)));
    int step = std::max(8, power / 8);
    return std::min(slots, live <= 8 ? power : (live + step - 1) / step * step);
}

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
    int stride, row_capacity, slot_capacity;
    B *residual, *delta, *x, *projected, *activation, *gate_up, *logits, *selected, *carry, *features;
    Coeff* factors;
    Row* draft_rows;
    int *target_ids, *draft_ids, *draft_select;
    Best* parts;

    template <int W> void full_attention(Layer w, int n, Row* rows, Cache kv) {
        auto stream = gpu.stream;
        gpu.gemm(n, full_width, hidden, x, w.projected, projected);
        prepare_attention<<<n*(heads + kvheads), dim, 0, stream>>>(projected, rows, w, kv);
#ifdef FLASH_HOPPER
        if constexpr (W == 2) {
            paired::launch(projected, rows, kv, n, logits, activation, stream);
            return;
        }
#endif
        if (stride <= 1024)
            attend<1024><<<n * heads, 256, 0, stream>>>(projected, rows, kv, activation);
        else
            attend<8192><<<n * heads, 256, 0, stream>>>(projected, rows, kv, activation);
    }

    template <int W>
    void layer(Layer w, int n, int batch, Row* rows, Recurrent* state, Cache* attention, int i) {
        auto stream = gpu.stream;
        if (!i)
            normalize<false><<<n, hidden / 8, 0, stream>>>(residual, delta, w.input, x);
        else
            normalize<true><<<n, hidden / 8, 0, stream>>>(residual, delta, w.input, x);
        if (state) {
            gpu.gemm(n, gd_width, hidden, x, w.projected, projected);
            if constexpr (W == 0) {
                static_assert(2 * inner >= channels && StateRow::lanes >= 4);
                int tiles = std::min(128, (n + batch * 4 - 1) / (batch * 4));
                prepare_delta<<<dim3(batch * groups, tiles), d, 0, stream>>>(
                    projected, meta.segments, w, state->history, factors, gate_up);
                recurrent_delta<<<dim3(StateRow::lanes, batch * groups), d, 0, stream>>>(
                    gate_up, factors, meta.segments, *state, activation, projected);
                gate_delta<<<n * groups, d, 0, stream>>>(activation, projected, w.gate_norm, rows);
            } else if (W == 2 && batch >= 32) {
                // At 32 or more slots the smaller value tiles pay for the
                // extra launches. Reuse the idle target logits as scratch.
                static_assert(verify_width * vocab * sizeof(B) >= groups * sizeof(DeltaInputs<2>));
                auto* signals = reinterpret_cast<DeltaInputs<2>*>(logits);
                filter_pairs<<<batch * groups, 3 * d, 0, stream>>>(projected, meta.segments, w,
                                                                   state->history, signals);
                advance_pairs<<<dim3(d / state_rows, batch * groups), state_rows * StateRow::lanes, 0,
                                stream>>>(signals, meta.segments, meta.state, *state, activation);
                gate_pairs<<<n * groups, d, 0, stream>>>(activation, projected, w.gate_norm,
                                                         meta.segments, meta.state, signals, *state);
            } else {
                decode_delta<W><<<batch * groups, StateRow::decode_threads, 0, stream>>>(
                    projected, meta.segments, w, meta.state, *state, activation);
            }
        } else {
            full_attention<W>(w, n, rows, *attention);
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
    template <int W> void target(int n, int batch, int count) {
        if constexpr (W)
            decode_inputs<W><<<(batch + 127) / 128, 128, 0, gpu.stream>>>(meta, batch);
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
            sample(W ? n : count, vocab, target_ids, W ? nullptr : meta.selection->indices);
            verify_tokens<W>
                <<<(count + 127) / 128, 128, 0, gpu.stream>>>(meta, target_ids, count, draft_select);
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
        // A draft prefill can include extra rows. Only decode has pairs.
        layer<prompt ? 1 : 2>(model.draft, length, batch, draft_rows, nullptr, &kv[full_layers], 0);
        if (count) {
            normalize<true>
                <<<length, hidden / 8, 0, gpu.stream>>>(residual, delta, model.draft_norm, x);
            sample(count, options.draft_vocab, draft_ids, draft_select);
            publish_draft<<<(count + 127) / 128, 128, 0, gpu.stream>>>(meta, draft_ids, draft_select);
        }
        check(cudaGetLastError());
    }

    template <int W> void forward(Frame& f, int n, int batch, bool extra = false) {
        f.width = W ? W : 1;
        if (f.count) gpu.select(meta.selection, f);
        // Decode captures the dense width. Verification writes only live
        // samples, followed immediately by their acceptance counts.
        int count = W ? batch : f.count;
        gpu.run({W ? Pass::decode : Pass::prompt, n, batch, count},
                [&] { target<W>(n, batch, count); });
        bool early = options.early_readback && options.mtp && W == 2;
        if (early) gpu.readback(f);
        if (options.mtp)
            gpu.run({W       ? Pass::draft_decode
                     : extra ? Pass::draft_chunk
                             : Pass::draft_prompt,
                     n, batch, count},
                    [&] { draft<W == 0>(n, batch, count, extra); });
        if (options.mtp && W == 2) check(cudaEventRecord(f.updated, gpu.stream));
        if (!early) gpu.readback(f);
    }

  public:
    Gpu(const std::string& path, Limits limits, Options opts)
        : options(opts), gpu(opts.graphs), model(gpu.load(path)) {
        const int slots = limits.slots;
        slot_capacity = slots;
        row_capacity = limits.rows;
        gpu.setup(slots, limits.rows);
        // Up to two outstanding width-two blocks can extend beyond
        // the committed prefix. Only a verifier can write these extra rows.
        stride = limits.context + max_frames * verify_width;
        for (auto& s : linear) {
            s.state = gpu.allocate<float>(size_t(slots) * groups * d * d);
            s.history = gpu.allocate<B>(size_t(slots) * channels * 4);
            s.pending =
                opts.mtp ? gpu.allocate<Pending>(size_t(slots) * groups * DeltaLog::capacity) : nullptr;
        }
        for (int i = 0; i < full_layers + int(opts.mtp); i++) {
            auto& s = kv[i];
            s.stride = stride;
            s.k = gpu.allocate<B>(size_t(slots) * kvheads * stride * dim);
            s.v = gpu.allocate<B>(size_t(slots) * kvheads * stride * dim);
        }
        int n = limits.rows + (options.mtp ? slots : 0);
        meta = {gpu.allocate<Segment>(slots), gpu.allocate<Row>(n), gpu.allocate<Selection>(1),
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
        size_t elements = vocab;
#ifdef FLASH_HOPPER
        if (options.mtp) elements = std::max(elements, paired::elements_per_row(stride));
#endif
        logits = gpu.allocate<B>(size_t(predictions) * elements);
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
            if (final) f.selection->indices[count++] = end - 1;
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
        f.count = count;
        forward<0>(f, n, batch, extra);
    }
    void launch(int id, Batch input) override {
        gpu.activate();
        Frame& f = gpu.frame[id];
        f.count = int(input.select.size());
        for (int i = 0; i < f.count; ++i)
            f.selection->indices[i] = input.rows[input.select[i]].slot;
        int batch = gpu.use_graphs ? decode_width(f.count, slot_capacity) : f.count;
        if (options.mtp)
            forward<2>(f, batch * 2, batch);
        else
            forward<1>(f, batch, batch);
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
    Mode mode(int) const noexcept override {
        return options.check_before_launch ? Mode::check_stop : Mode::ahead;
    }
    void drain() noexcept override { gpu.drain(); }
};
std::unique_ptr<Runner> make_runner(const std::string& path, Limits limits, Options options) {
    limits.validate();
    if (limits.sampling.temperature != 0)
        throw std::invalid_argument("Qwen3.5 supports greedy decoding only");
    if (limits.context > 8188 || limits.rows > 16384 || limits.slots > max_slots)
        throw std::invalid_argument(
            "Qwen3.5 requires context <= 8188, rows <= 16384 and slots <= 1024");
    if (options.draft_vocab < 8 || options.draft_vocab > vocab || options.draft_vocab % 8)
        throw std::invalid_argument("draft vocabulary must be a multiple of 8 in [8, 248320]");
    return std::make_unique<Gpu>(path, limits, options);
}
} // namespace flash::qwen35
