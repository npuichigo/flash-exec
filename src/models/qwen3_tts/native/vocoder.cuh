#pragma once
#include "history.cuh"

namespace flash::qwen3_tts::native {

struct alignas(16) Channels {
    BF v[8];
};

__device__ inline Channels read_channels(const BF* p) {
    return *reinterpret_cast<const Channels*>(p);
}
__device__ inline void write_channels(BF* p, Channels value) {
    *reinterpret_cast<Channels*>(p) = value;
}

// Preserve the codec's two BF16 roundings at the residual boundary.
__device__ inline Channels residual_add(Channels x, const BF* result, const BF* bias) {
    auto y = read_channels(result);
    auto b = read_channels(bias);
#pragma unroll
    for (int j = 0; j < 8; ++j)
        x.v[j] = bf(f32(x.v[j]) + f32(bf(f32(y.v[j]) + f32(b.v[j]))));
    return x;
}

__global__ void transition(const BF* in, const BF* skip, const BF* bias, BF* out, Snake a, int count,
                           int cols) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= count) return;
    int c = i % cols;
    auto x = read_channels(in + i);
    if (bias) x = residual_add(x, skip + i, bias + c);
    auto alpha = read_channels(a.alpha + c);
    auto inv = read_channels(a.inverse_beta + c);
#pragma unroll
    for (int j = 0; j < 8; ++j)
        x.v[j] = activate(x.v[j], alpha.v[j], inv.v[j]);
    write_channels(out + i, x);
}

// A causal seven-tap convolution only needs six past samples in each
// dilation phase. Store each input once in [lane, phase, time, channel]
// order. The windows starting at offsets p, p+7, p+14, ... are disjoint.
// Each offset p in [0,7) can therefore use a dense BF16 projection.
template <int C, int D>
__global__ void pack_phases(BF* in, const BF* skip, const BF* bias, BF* packed, const BF* history,
                            const speech::Route* routes, int rows, int stride, Snake a) {
    static_assert(C % 8 == 0);
    constexpr int groups = C / 8;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = blockIdx.y;
    int at = i / groups, c = i % groups * 8;
    if (at >= D * stride) return;
    int t = (at % stride - 6) * D + at / stride;
    Channels out;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        out.v[j] = bf(0.f);
    if (t < 0) {
        auto route = routes[lane];
        if (route.begin) out = read_channels(history + ((route.slot + 1) * 6 * D + t) * C + c);
    } else if (t < rows) {
        int index = (lane * rows + t) * C + c;
        auto x = read_channels(in + index);
        if (bias) {
            x = residual_add(x, skip + index, bias + c);
            write_channels(in + index, x);
        }
        auto alpha = read_channels(a.alpha + c);
        auto inv = read_channels(a.inverse_beta + c);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            out.v[j] = activate(x.v[j], alpha.v[j], inv.v[j]);
    }
    write_channels(packed + (lane * D * stride + at) * C + c, out);
}

// All lanes finish reading their old tails before we replace them. The
// packed prefix also works when a first chunk is shorter than 6 * D.
template <int C, int D>
__global__ void save_phases(BF* packed, BF* history, const speech::Route* routes, int rows, int stride,
                            BF* weight, BF* output, int columns, void** matrices) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!blockIdx.y && i < 7) {
        matrices[i] = weight;
        matrices[7 + i] = packed + i * C;
        matrices[14 + i] = output + i * columns * C;
    }
    if (i >= 6 * D * C) return;
    int t = rows + i / C;
    int src = (blockIdx.y * D + t % D) * stride + t / D;
    history[routes[blockIdx.y].slot * 6 * D * C + i] = packed[src * C + i % C];
}

template <int C, int D>
__global__ void unpack_phases(const BF* projected, BF* out, const BF* bias, int rows, int stride,
                              int columns, Snake a) {
    static_assert(C % 8 == 0);
    constexpr int groups = C / 8;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i / groups, c = i % groups * 8;
    if (t >= rows) return;
    int at = (blockIdx.y * D + t % D) * stride + t / D;
    int src = (at % 7) * columns + at / 7;
    auto value = read_channels(projected + src * C + c);
    auto b = read_channels(bias + c);
    auto alpha = read_channels(a.alpha + c);
    auto inv = read_channels(a.inverse_beta + c);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        BF x = bf(f32(value.v[j]) + f32(b.v[j]));
        value.v[j] = activate(x, alpha.v[j], inv.v[j]);
    }
    write_channels(out + (blockIdx.y * rows + t) * C + c, value);
}

struct DilatedFilter {
    Snake input;
    BF* weight;
    const BF* bias;
    Snake output;
};

// Reuse one allocation and one device pointer table across all layers,
// chunk lengths and batch sizes on the waveform stream.
struct VocoderScratch {
    size_t capacity;
    BF* work;
    void** matrices;
    VocoderScratch(Storage& pool, size_t size)
        : capacity(size), work(pool.alloc<BF>(size)), matrices(pool.alloc<void*>(21)) {}

    template <int C, int D>
    void convolve(const Math& math, BF* x, const BF* z, const BF* previous, BF* y, BF* hist,
                  const speech::Route* span, int samples, int lanes, DilatedFilter filter) const {
        auto [input, weight, bias, output] = filter;
        int stride = (samples + D - 1) / D + 6;
        int packed = lanes * D * stride;
        int columns = (packed + 6) / 7;
        auto stream = cudaStream_t(math.stream);
        // Every group has the same number of columns. The last window
        // may touch six extra rows. Ignore those outputs during unpack.
        if (size_t(14 * columns + 6) * C > capacity)
            throw std::logic_error("insufficient vocoder workspace");
        BF* projected = work + size_t(7 * columns + 6) * C;
        pack_phases<C, D><<<dim3((D * stride * (C / 8) + 255) / 256, lanes), 256, 0, stream>>>(
            x, z, previous, work, hist, span, samples, stride, input);
        check(cudaMemsetAsync(work + size_t(packed) * C, 0, (7 * columns + 6 - packed) * C * sizeof(BF),
                              stream));
        save_phases<C, D><<<dim3((6 * D * C + 255) / 256, lanes), 256, 0, stream>>>(
            work, hist, span, samples, stride, weight, projected, columns, matrices);
        math.batched_linear(matrices, columns, 7 * C, C, 7);
        unpack_phases<C, D><<<dim3((samples * (C / 8) + 255) / 256, lanes), 256, 0, stream>>>(
            projected, y, bias, samples, stride, columns, output);
    }
};

// A warp reduces one 7 x 96 dot product directly from the activated
// signal. There is only one output channel, so no patch buffer is needed.
__global__ void waveform_samples(const BF* x, const BF* history, const BF* weight, const BF* bias,
                                 const speech::Route* routes, float* pcm, int rows) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int t = blockIdx.x * (blockDim.x / 32) + warp;
    if (t >= rows) return;
    auto route = routes[blockIdx.y];
    x += blockIdx.y * rows * 96;
    history += route.slot * 6 * 96;
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 7; ++k) {
        int r = t + k - 6;
        const BF* input = r >= 0 ? x + r * 96 : history + (r + 6) * 96;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            int c = j * 32 + lane;
            float v = r >= 0 || route.begin ? f32(input[c]) : 0.f;
            sum = fmaf(v, f32(weight[k * 96 + c]), sum);
        }
    }
    float sample = f32(bf(f32(bf(warp_sum(sum))) + f32(bias[0])));
    if (lane == 0) pcm[blockIdx.y * rows + t] = fminf(1.f, fmaxf(-1.f, sample));
}
} // namespace flash::qwen3_tts::native
