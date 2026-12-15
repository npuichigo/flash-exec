#pragma once
#include "vocoder.cuh"

namespace flash::qwen3_tts::native {

class Codec {
    const CodecWeights& w;
    const int* codes;
    Storage pool;
    int stride, limit, slots, lanes = 1;
    BF *x, *y, *z, *work, *trig, *keys, *values;
    VocoderScratch scratch;
    speech::Route* span;
    speech::Route* control;
    std::vector<std::unique_ptr<Graph>> graphs;
    float* pcm;
    std::vector<BF*> history;
    size_t cursor = 0;

    // Both graph widths share state. Take the same slice of history in
    // each capture. Allocate all slices before starting stream capture.
    BF* past() { return history.at(cursor++); }
    void carry(BF* cache, const BF* input, int rows, int cols, int depth) {
        remember<<<dim3((cols + 127) / 128, lanes), 128, 0, math.stream>>>(cache, input, span,
                                                                           rows / lanes, cols, depth);
    }

    void convolution(const Conv& c, const BF* in, BF* output, int rows) {
        BF* cache = past();
        int n = (rows / lanes) * c.inputs * c.width;
        patches<<<dim3((n + 255) / 256, lanes), 256, 0, math.stream>>>(in, cache, work, span, n,
                                                                       c.inputs, c.width);
        carry(cache, in, rows, c.inputs, c.width - 1);
        math.linear(work, c.weight, output, rows, c.inputs * c.width, c.outputs);
    }

    void add_bias(BF* input, const BF* b, int rows, int cols) {
        int n = rows * cols;
        bias<<<(n + 255) / 256, 256, 0, math.stream>>>(input, b, n, cols);
    }
    void combine(const BF* output, const BF* gain, const BF* b, int rows, int cols) {
        int n = rows * cols;
        skip<<<(n + 255) / 256, 256, 0, math.stream>>>(x, output, gain, b, n, cols);
    }
    void activation(Snake a, const BF* bias, int rows, int cols) {
        int n = rows * cols;
        transition<<<(n + 2047) / 2048, 256, 0, math.stream>>>(x, z, bias, y, a, n, cols);
    }

    void transform(int rows) {
        // x holds 1024-channel pre-convolution output, then 512 hidden channels.
        math.linear(x, w.input.weight, y, rows, 1024, 512);
        add_bias(y, w.input.bias, rows, 512);
        check(cudaMemcpyAsync(x, y, rows * 512 * sizeof(BF), cudaMemcpyDeviceToDevice, math.stream));
        int depth = 0;
        auto stream = cudaStream_t(math.stream);
        for (auto& l : w.attention) {
            BF* k = keys + size_t(depth) * slots * stride * 1024;
            BF* v = values + size_t(depth) * slots * stride * 1024;
            rms<512><<<rows, 256, 0, stream>>>(x, l.input, y, 1.e-5f);
            math.linear(y, l.qkv, work, rows, 512, 3072);
            codec_keys<<<dim3(16, rows / lanes, lanes), 64, 0, stream>>>(work, k, v, trig, span,
                                                                         stride);
            codec_attention<<<dim3(16, rows / lanes, lanes), 128, 0, stream>>>(work, k, v, z, span,
                                                                               stride);
            math.linear(z, l.out, y, rows, 1024, 512);
            combine(y, l.gain, nullptr, rows, 512);
            rms<512><<<rows, 256, 0, stream>>>(x, l.post, y, 1.e-5f);
            math.linear(y, l.gate, work, rows, 512, 2048);
            finish_gate<<<dim3(4, rows), 256, 0, stream>>>(work, z, 1024);
            math.linear(z, l.down, y, rows, 1024, 512);
            combine(y, l.scale, nullptr, rows, 512);
            ++depth;
        }
        rms<512><<<rows, 256, 0, stream>>>(x, w.norm, y, 1.e-5f);
        math.linear(y, w.output.weight, z, rows, 512, 1024);
        add_bias(z, w.output.bias, rows, 1024);
    }

    void upsample(const Upsample& u, int rows, const BF* in) {
        auto stream = cudaStream_t(math.stream);
        math.linear(in, u.up.weight, work, rows, 1024, 2048);
        rows *= 2;
        check(cudaMemcpyAsync(y, work, rows * 1024 * sizeof(BF), cudaMemcpyDeviceToDevice, stream));
        add_bias(y, u.up.bias, rows, 1024);
        auto cache = past();
        depthwise<<<dim3(rows / lanes, lanes), 256, 0, stream>>>(y, cache, u.depth, u.bias, x, span);
        carry(cache, y, rows, 1024, 6);
        affine<<<rows * 4, 256, 0, stream>>>(x, u.norm.weight, u.norm.bias);
        math.linear(x, u.expand.weight, work, rows, 1024, 4096);
        gelu<<<rows * 16, 256, 0, stream>>>(work, u.expand.bias);
        math.linear(work, u.shrink.weight, z, rows, 4096, 1024);
        skip<<<rows * 4, 256, 0, stream>>>(y, z, u.gamma, u.shrink.bias, rows * 1024, 1024);
    }

    template <int C, int D> void residual(const Residual& layer, const BF* previous, int rows) {
        scratch.convolve<C, D>(math, x, z, previous, y, past(), span, rows / lanes, lanes,
                               {layer.in, layer.dilated.weight, layer.dilated.bias, layer.out});
        math.linear(y, layer.point.weight, z, rows, C, C);
    }

    template <int C> void residuals(const VocoderBlock& block, int rows) {
        residual<C, 1>(block.layers[0], nullptr, rows);
        residual<C, 3>(block.layers[1], block.layers[0].point.bias, rows);
        residual<C, 9>(block.layers[2], block.layers[1].point.bias, rows);
    }

    int vocode(const VocoderBlock& block, const BF* bias, int rows) {
        auto& conv = block.up;
        int step = conv.width / 2;
        int cols = conv.outputs;
        activation(block.input, bias, rows, conv.inputs);
        math.linear(y, conv.weight, work, rows, conv.inputs, cols * conv.width);
        auto hist = past();
        rows *= step;
        int n = (rows / lanes) * cols;
        overlap_add<<<dim3((n + 255) / 256, lanes), 256, 0, math.stream>>>(work, hist, conv.bias, x,
                                                                           span, n, cols, step);
        int width = step * cols;
        if (control)
            save_tail<<<dim3((width + 255) / 256, lanes), 256, 0, math.stream>>>(work, hist, span, n,
                                                                                 width);
        else
            check(cudaMemcpyAsync(hist, work + 2 * n - width, width * sizeof(BF),
                                  cudaMemcpyDeviceToDevice, math.stream));
        switch (cols) {
        case 768:
            residuals<768>(block, rows);
            break;
        case 384:
            residuals<384>(block, rows);
            break;
        case 192:
            residuals<192>(block, rows);
            break;
        case 96:
            residuals<96>(block, rows);
            break;
        default:
            throw std::logic_error("unexpected vocoder channel count");
        }
        return rows;
    }

    void render(int frames) {
        cursor = 0;
        auto stream = cudaStream_t(math.stream);
        const void* from = control ? static_cast<void*>(control) : static_cast<void*>(range);
        check(
            cudaMemcpyAsync(span, from, lanes * sizeof(speech::Route), cudaMemcpyHostToDevice, stream));
        quantized<<<dim3(frames, lanes), 256, 0, stream>>>(w.table, codes, span, limit, y, z);
        frames *= lanes;
        math.linear(y, w.semantic, x, frames, 256, 512);
        math.linear(z, w.residual, y, frames, 256, 512);
        add<<<frames * 2, 256, 0, stream>>>(x, y, frames * 512);
        convolution(w.pre, x, x, frames);
        add_bias(x, w.pre.bias, frames, 1024);
        transform(frames);
        upsample(w.upsample[0], frames, z);
        upsample(w.upsample[1], frames * 2, y);
        int rows = frames * 4;
        convolution(w.expand, y, x, rows);
        add_bias(x, w.expand.bias, rows, 1536);
        const BF* previous = nullptr;
        for (auto& stage : w.blocks) {
            rows = vocode(stage, previous, rows);
            previous = stage.layers.back().point.bias;
        }
        activation(w.last, previous, rows, 96);
        auto tail = past();
        waveform_samples<<<dim3((rows / lanes + 7) / 8, lanes), 256, 0, stream>>>(
            y, tail, w.waveform.weight, w.waveform.bias, span, pcm, rows / lanes);
        carry(tail, y, rows, 96, 6);
        check(cudaMemcpyAsync(host, pcm, rows * sizeof(float), cudaMemcpyDeviceToHost, stream));
        if (cursor != history.size()) throw std::logic_error("invalid convolution state");
    }

  public:
    Math math;
    I64* range;
    float* host;
    Graph small, large;
    Codec(const CodecWeights& weights, const int* ids, int limit, int width, int batch = 0)
        : w(weights), codes(ids), stride(width + 72), limit(limit), slots(std::max(1, batch)),
          scratch(pool, size_t(3) * 1920 * 96 * width * slots), math(pool) {
        size_t size = size_t(1920) * 96 * width * slots;
        x = pool.alloc<BF>(size);
        y = pool.alloc<BF>(size);
        z = pool.alloc<BF>(size);
        work = scratch.work;
        int length = limit + width;
        trig = pool.alloc<BF>(length * 64);
        keys = pool.alloc<BF>(8 * stride * 1024 * slots);
        values = pool.alloc<BF>(8 * stride * 1024 * slots);
        span = pool.alloc<speech::Route>(slots);
        control = batch ? pool.alloc<speech::Route>(slots, true) : nullptr;
        range = pool.alloc<I64>(3, true);
        range[2] = 0;
        pcm = pool.alloc<float>(1920 * width * slots);
        host = pool.alloc<float>(1920 * width * slots, true);
        history.push_back(pool.alloc<BF>(slots * 2 * 512));
        for (int i = 0; i < 3; ++i)
            history.push_back(pool.alloc<BF>(slots * 6 * 1024));
        for (auto& layer : w.blocks) {
            int cols = layer.up.outputs;
            history.push_back(pool.alloc<BF>(slots * cols * layer.up.width / 2));
            for (int dilation : {1, 3, 9})
                history.push_back(pool.alloc<BF>(slots * 6 * dilation * cols));
        }
        history.push_back(pool.alloc<BF>(slots * 6 * 96));
        frequencies<<<(length + 7) / 8, 256, 0, math.stream>>>(trig, length, 64, 10000.f);
        math.stream.sync();
    }
    speech::Graph capture_batch(int n, int width) {
        lanes = n;
        auto& g = *graphs.emplace_back(std::make_unique<Graph>());
        g.capture(math.stream, [&] { render(width); });
        return {math.stream, g, control, host, 1, width, n, width * 1920};
    }

    void capture(int a, int b) {
        small.capture(math.stream, [this, a] { render(a); });
        if (a != b) large.capture(math.stream, [this, b] { render(b); });
    }
};
} // namespace flash::qwen3_tts::native
