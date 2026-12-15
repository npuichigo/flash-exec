#pragma once
#include "runtime.cuh"
#include "../../../speech/graph.hpp"

namespace flash::qwen3_tts::native {
enum class Epilogue { linear, residual, gate };
using Act = Epilogue;

struct alignas(16) Pack {
    __nv_bfloat162 halves[4];
};

__device__ inline float dot(Pack a, Pack b, float acc) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 x = __bfloat1622float2(a.halves[i]);
        float2 y = __bfloat1622float2(b.halves[i]);
        acc = fmaf(x.y, y.y, fmaf(x.x, y.x, acc));
    }
    return acc;
}

// The residual projections have just 1024 outputs and long dot products.
// Give one output a whole block during decode. The two-row predictor
// prefix instead shares each 128-bit weight load between rows in one warp.
template <int Rows, Act Op>
inline constexpr int threads_per_output = Rows == 1 && Op == Act::residual ? 128 : 32;

template <int Rows, int K, Act Op>
__global__ void gemv(const BF* __restrict__ input, const BF* __restrict__ weight, BF* output, int n) {
    constexpr int width = threads_per_output<Rows, Op>;
    static_assert(K % (width * 8) == 0);
    int col = (blockIdx.x * blockDim.x + threadIdx.x) / width, lane = threadIdx.x % width;
    if (col >= n) return;
    auto x = reinterpret_cast<const Pack*>(input);
    auto w = reinterpret_cast<const Pack*>(weight) + col * (K / 8);
    float acc[Rows] = {}, up[Rows] = {};
#pragma unroll
    for (int i = 0; i < K / 8; i += width) {
        Pack a = w[i + lane], b;
        if constexpr (Op == Act::gate) b = w[n * (K / 8) + i + lane];
#pragma unroll
        for (int j = 0; j < Rows; ++j) {
            Pack value = x[j * (K / 8) + i + lane];
            acc[j] = dot(a, value, acc[j]);
            if constexpr (Op == Act::gate) up[j] = dot(b, value, up[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
        float total;
        if constexpr (width == 128)
            total = sum<128>(acc[j]);
        else
            total = warp_sum(acc[j]);
        float v = f32(bf(total));
        if constexpr (Op == Act::gate) v = f32(bf(silu(v))) * f32(bf(warp_sum(up[j])));
        if (!lane) {
            if constexpr (Op == Act::residual) v += f32(output[j * n + col]);
            output[j * n + col] = bf(v);
        }
    }
}

// Decode uses a single 1024-channel row for both projections. Load each
// weight tile before reducing RMS and share the normalized row across
// the four warps. This keeps the dependent projection in the same launch.
template <bool Gate>
__global__ void fused_input(const BF* __restrict__ in, const BF* __restrict__ norm,
                            const BF* __restrict__ weight, BF* output, int n) {
    __shared__ uint4 shared[128];
    auto tile = reinterpret_cast<Pack*>(shared);
    int t = threadIdx.x, col = blockIdx.x * 4 + t / 32, lane = t % 32;
    auto w = reinterpret_cast<const Pack*>(weight) + col * 128 + lane;
    auto x = reinterpret_cast<const Pack*>(in)[t];
    auto scale = reinterpret_cast<const Pack*>(norm)[t];
    Pack a[4], b[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        a[j] = w[j * 32];
        if constexpr (Gate) b[j] = w[n * 128 + j * 32];
    }
    float ss = dot(x, x, 0.f);
    float inv = rsqrtf(sum<128>(ss) * (1.f / 1024) + 1.e-6f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 z = __bfloat1622float2(x.halves[j]), p = __bfloat1622float2(scale.halves[j]);
        x.halves[j] = __floats2bfloat162_rn(z.x * inv * p.x, z.y * inv * p.y);
    }
    tile[t] = x;
    __syncthreads();
    float acc = 0.f, up = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        auto y = tile[j * 32 + lane];
        acc = dot(a[j], y, acc);
        if constexpr (Gate) up = dot(b[j], y, up);
    }
    float value = f32(bf(warp_sum(acc)));
    if constexpr (Gate) value = f32(bf(silu(value))) * f32(bf(warp_sum(up)));
    if (!lane) output[col] = bf(value);
}

__global__ void finish_gate(const BF* in, BF* out, int width) {
    int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width)
        out[r * width + i] =
            bf(f32(bf(silu(f32(in[2 * r * width + i])))) * f32(in[(2 * r + 1) * width + i]));
}

__global__ void add(BF* x, const BF* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = bf(f32(x[i]) + f32(y[i]));
}

// One warp updates a complete 1024-channel residual in four vector
// loads per input. Preserve the reduction order of the 256-thread RMS
// kernel by folding the low three column bits within a lane.
__global__ void residual_norm(BF* state, const BF* delta, const BF* weight, BF* norm) {
    int lane = threadIdx.x;
    Pack regs[4], gain[4];
    float squares[8] = {};
    int row = blockIdx.x * 128 + lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int at = row + j * 32;
        auto x = reinterpret_cast<Pack*>(state)[at];
        auto y = reinterpret_cast<const Pack*>(delta)[at];
        gain[j] = reinterpret_cast<const Pack*>(weight)[lane + j * 32];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            x.halves[k] = __hadd2(x.halves[k], y.halves[k]);
            auto z = __bfloat1622float2(x.halves[k]);
            squares[k * 2] = fmaf(z.x, z.x, squares[k * 2]);
            squares[k * 2 + 1] = fmaf(z.y, z.y, squares[k * 2 + 1]);
        }
        regs[j] = x;
        reinterpret_cast<Pack*>(state)[at] = x;
    }
    // The original warp folds columns 16, 8, 4, 2 and 1 apart. The
    // first two distances cross lanes, the final three stay in registers.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        squares[i] += __shfl_xor_sync(0xffffffffu, squares[i], 2);
        squares[i] += __shfl_xor_sync(0xffffffffu, squares[i], 1);
    }
#pragma unroll
    for (int stride = 4; stride; stride /= 2)
#pragma unroll
        for (int i = 0; i < stride; ++i)
            squares[i] += squares[i + stride];
    float total = squares[0];
    // Reduce the eight warp totals in the original order.
#pragma unroll
    for (int bit = 16; bit >= 4; bit /= 2)
        total += __shfl_xor_sync(0xffffffffu, total, bit);
    float inv = rsqrtf(total / 1024.f + 1.e-6f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            auto z = __bfloat1622float2(regs[j].halves[k]);
            auto w = __bfloat1622float2(gain[j].halves[k]);
            regs[j].halves[k] = __floats2bfloat162_rn(z.x * inv * w.x, z.y * inv * w.y);
        }
        reinterpret_cast<Pack*>(norm)[row + j * 32] = regs[j];
    }
}

template <int K, Act Op = Act::linear>
void project(const Math& math, const BF* input, const BF* weights, BF* output, int rows, int n,
             BF* scratch = nullptr) {
    if (rows == 1) {
        constexpr int outputs = 128 / threads_per_output<1, Op>;
        gemv<1, K, Op><<<(n + outputs - 1) / outputs, 128, 0, math.stream>>>(input, weights, output, n);
    } else if (rows == 2)
        gemv<2, K, Op><<<(n + 3) / 4, 128, 0, math.stream>>>(input, weights, output, n);
    else {
        math.linear(input, weights, Op == Act::linear ? output : scratch, rows, K,
                    Op == Act::gate ? 2 * n : n);
        if constexpr (Op == Act::gate)
            finish_gate<<<dim3((n + 255) / 256, rows), 256, 0, math.stream>>>(scratch, output, n);
        if constexpr (Op == Act::residual)
            add<<<(rows * n + 255) / 256, 256, 0, math.stream>>>(output, scratch, rows * n);
    }
}

template <int K, bool Batched = false>
__global__ void rms(const BF* x, const BF* weight, BF* out, float epsilon, const int* length = nullptr,
                    const speech::Route* routes = nullptr, int width = 1, BF* state = nullptr,
                    int packed_slots = 0) {
    int row = blockIdx.x;
    if constexpr (Batched) {
        // Read the last real prompt token or the second predictor token.
        int slot = int(routes[blockIdx.x].slot);
        int n = length ? length[slot * (2 * width + 1)] : width;
        if (packed_slots && slot >= packed_slots) return;
        row = packed_slots ? int(routes[blockIdx.x].end) - 1 : blockIdx.x * width + n - 1;
        if (state) state += slot * K;
    } else if (length)
        row = *length - 1;
    int offset = row * K;
    float a[K / 256], v = 0;
#pragma unroll
    for (int j = 0; j < K / 256; ++j) {
        float z = f32(x[offset + j * 256 + threadIdx.x]);
        a[j] = z;
        v = fmaf(z, z, v);
    }
    float scale = rsqrtf(sum<256>(v) / K + epsilon);
#pragma unroll
    for (int j = 0; j < K / 256; ++j) {
        int i = j * 256 + threadIdx.x;
        BF value = bf(a[j] * scale * f32(weight[i]));
        out[blockIdx.x * K + i] = value;
        if constexpr (Batched)
            if (state) state[i] = value;
    }
}
} // namespace flash::qwen3_tts::native
