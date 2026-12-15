#pragma once
#include "linear.cuh"
#include "../mixed.hpp"
#include <math_constants.h>

namespace flash::qwen3_tts::native {
struct Position {
    const int* length; // Set for a main Talker decode
    const int* frame;
    int offset;
    const speech::Route* routes = nullptr;
    int stride = 0, input_stride = 0;
    // A packed main forward has one lane per token, possibly several per slot.
    const TokenPosition* packed = nullptr;

    // The predictor cache lives only for the current frame. The main cache
    // follows the request even when it moves between lanes at each step.
    __device__ int slot() const {
        if (packed) return packed[blockIdx.z].slot;
        return routes ? int(routes[blockIdx.z].slot) : blockIdx.z;
    }
    __device__ int row() const {
        if (packed) return packed[blockIdx.z].position;
        return length ? length[slot() * input_stride] + frame[slot()] : offset;
    }
};

// QK normalization, rotary transform and KV writes share a pass. The
// main cache follows its slot across changes in batch composition.
__global__ void prepare_heads(BF* qkv, BF* keys, BF* values, const BF* qw, const BF* kw, const BF* trig,
                              Position pos) {
    int i = threadIdx.x, h = blockIdx.x, r = blockIdx.y;
    if (pos.packed && pos.slot() < 0) return;
    qkv += blockIdx.z * gridDim.y * 4096;
    keys += pos.slot() * pos.stride;
    values += pos.slot() * pos.stride;
    int at = pos.row() + r;
    BF* x = qkv + r * 4096 + h * 128;
    if (h >= 24) {
        values[at * 1024 + (h - 24) * 128 + i] = x[i];
        return;
    }
    float z = f32(x[i]);
    float a = rsqrtf(sum<128>(z * z) / 128.f + 1.e-6f);
    __shared__ float unit[128];
    unit[i] = f32(bf(z * a * f32((h < 16 ? qw : kw)[i])));
    __syncthreads();
    float first = f32(bf(unit[i] * f32(trig[at * 128 + i % 64])));
    float second = f32(bf(unit[i ^ 64] * f32(trig[at * 128 + i % 64 + 64])));
    BF* dst = h < 16 ? x : keys + at * 1024 + (h - 16) * 128;
    dst[i] = bf(i < 64 ? first - second : first + second);
}

__global__ void frequencies(BF* trig, int count, int width, float base) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count * width / 2) return;
    int at = index / (width / 2), i = index % (width / 2);
    float angle = at * (1.f / powf(base, float(2 * i) / width));
    trig[at * width + i] = bf(cosf(angle));
    trig[at * width + i + width / 2] = bf(sinf(angle));
}

__device__ inline float warp_max(float x) {
#pragma unroll
    for (int i = 16; i; i /= 2)
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, i));
    return x;
}

__device__ inline float maximum(float x) {
    __shared__ float maxima[4];
    x = warp_max(x);
    if (!(threadIdx.x % 32)) maxima[threadIdx.x / 32] = x;
    __syncthreads();
    return warp_max(threadIdx.x % 32 < 4 ? maxima[threadIdx.x % 32] : -CUDART_INF_F);
}

// Divide the prefix among sixteen cooperating groups. A lane covers
// eight adjacent head dimensions, so keys and values use vector loads.
// Share the dynamic memory between the score array and the final reduction.
__global__ void attention(const BF* qkv, const BF* keys, const BF* values, BF* out, Position pos) {
    extern __shared__ float shared[];
    int head = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
    qkv += blockIdx.z * gridDim.y * 4096;
    out += blockIdx.z * gridDim.y * 2048;
    if (pos.packed && pos.slot() < 0) return;
    keys += pos.slot() * pos.stride;
    values += pos.slot() * pos.stride;
    int n = pos.row() + r + 1;
    int lane = i % 16, group = i / 16;
    int offset = (head / 2) * 16 + lane;
    auto query = reinterpret_cast<const Pack*>(qkv + r * 4096 + head * 128)[lane];
    auto k = reinterpret_cast<const Pack*>(keys) + offset;
    auto v = reinterpret_cast<const Pack*>(values) + offset;
    float mx = -CUDART_INF_F;
    for (int t = group; t < n; t += 16) {
        float s = dot(query, k[t * 128], 0.f);
#pragma unroll
        for (int j = 8; j > 0; j /= 2)
            s += __shfl_xor_sync(i & 16 ? 0xffff0000u : 0x0000ffffu, s, j, 16);
        s *= 0.088388347648f;
        if (!lane) shared[t] = s;
        mx = fmaxf(mx, s);
    }
    __shared__ float partial[8];
    mx = warp_max(mx);
    if (!(i % 32)) partial[i / 32] = mx;
    __syncthreads();
    mx = warp_max(i % 32 < 8 ? partial[i % 32] : -CUDART_INF_F);
    float denom = 0.f;
    for (int t = i; t < n; t += 256) {
        float p = __expf(shared[t] - mx);
        shared[t] = p;
        denom += p;
    }
    float inv = 1.f / sum<256>(denom);
    float acc[8] = {};
    for (int t = group; t < n; t += 16) {
        Pack value = v[t * 128];
        float p = shared[t];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto z = __bfloat1622float2(value.halves[j]);
            acc[j * 2] = fmaf(z.x, p, acc[j * 2]);
            acc[j * 2 + 1] = fmaf(z.y, p, acc[j * 2 + 1]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j)
        shared[group * 128 + j * 16 + lane] = acc[j];
    __syncthreads();
    if (i < 128) {
        float result = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            result += shared[j * 128 + i];
        out[r * 2048 + head * 128 + (i % 16) * 8 + i / 16] = bf(result * inv);
    }
}

// One block owns a predictor KV head for a complete update. Each of its
// 128-thread groups rotates two queries and appends one K/V pair. The
// first step appends two positions at once, the rest append just one.
template <int Width>
__global__ void predictor_attention(const BF* qkv, BF* keys, BF* values, BF* out, const BF* qw,
                                    const BF* kw, const BF* trig, int start) {
    static_assert(Width == 1 || Width == 2);
    int group = blockIdx.x, row = blockIdx.y;
    int r = threadIdx.x / 128, i = threadIdx.x % 128;
    int warp = i / 32, lane = i % 32, at = start + r;
    keys += row * 16 * 1024 + group * 128;
    values += row * 16 * 1024 + group * 128;
    int head = warp < 2 ? 2 * group + warp : 16 + (warp - 2) * 8 + group;
    const BF* src = qkv + (row * Width + r) * 4096 + head * 128;
    __shared__ __align__(16) BF tile[Width][4][128];
    BF* current = tile[r][warp];
    if (warp < 3) {
        // Pair columns 16 apart first, then fold the four original
        // 32-column groups in the same order as the main head reduction.
        // Each lane owns both halves of its two rotary pairs.
        int c = lane % 16 + lane / 16 * 32;
        float x[2], y[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            x[j] = f32(src[c + 16 * j]);
            y[j] = f32(src[c + 16 * j + 64]);
        }
        auto square = [](float a) { return __fmul_rn(a, a); };
        float lo = square(x[0]) + square(x[1]);
        float hi = square(y[0]) + square(y[1]);
#pragma unroll
        for (int step = 8; step; step /= 2) {
            lo += __shfl_xor_sync(0xffffffffu, lo, step);
            hi += __shfl_xor_sync(0xffffffffu, hi, step);
        }
        float sum2 = lo + hi;
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, 16);
        float scale = rsqrtf(sum2 / 128.f + 1.e-6f);
        const BF* gain = warp == 2 ? kw : qw;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int d = c + 16 * j;
            BF u = bf(x[j] * scale * f32(gain[d]));
            BF v = bf(y[j] * scale * f32(gain[d + 64]));
            BF cs = trig[at * 128 + d], sn = trig[at * 128 + d + 64];
            // Round each rotary product before the add, as in prepare_heads.
            BF a = __hsub(__hmul_rn(u, cs), __hmul_rn(v, sn));
            BF b = __hadd(__hmul_rn(v, cs), __hmul_rn(u, sn));
            current[d] = a;
            current[d + 64] = b;
            if (warp == 2) {
                keys[at * 1024 + d] = a;
                keys[at * 1024 + d + 64] = b;
            }
        }
    } else {
        auto v = reinterpret_cast<const uint2*>(src)[lane];
        reinterpret_cast<uint2*>(current)[lane] = v;
        reinterpret_cast<uint2*>(values + at * 1024)[lane] = v;
    }
    __syncthreads();

    // Eight lanes per prefix token. Only read the old prefix from global
    // memory. Both queries consume the new key and value from the tile.
    int token = i / 8, d = i % 8;
    float scores[2]{};
    if (token <= at) {
        const BF* key = token < start ? keys + token * 1024 : tile[token - start][2];
        auto k = reinterpret_cast<const Pack*>(key);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            auto q = reinterpret_cast<const Pack*>(tile[r][g]);
            scores[g] = dot(q[d + 8], k[d + 8], dot(q[d], k[d], 0.f));
        }
    }
    __shared__ float weights[Width][2][16];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
#pragma unroll
        for (int step = 4; step; step /= 2)
            scores[g] += __shfl_xor_sync(0xffffffffu, scores[g], step, 8);
        if (!d) weights[r][g][token] = token <= at ? scores[g] * 0.088388347648f : -CUDART_INF_F;
    }
    __syncthreads();
    if (!warp) {
        float& score = weights[r][lane / 16][lane % 16];
        float peak = score;
#pragma unroll
        for (int step = 8; step; step /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step, 16));
        float p = __expf(score - peak), total = p;
#pragma unroll
        for (int step = 8; step; step /= 2)
            total += __shfl_xor_sync(0xffffffffu, total, step, 16);
        score = p * (1.f / total);
    }
    __syncthreads();
    float a = 0, b = 0;
    for (int j = 0; j <= at; ++j) {
        float v = f32(j < start ? values[j * 1024 + i] : tile[j - start][3][i]);
        a = fmaf(weights[r][0][j], v, a);
        b = fmaf(weights[r][1][j], v, b);
    }
    out += (row * Width + r) * 2048 + group * 256;
    out[i] = bf(a);
    out[128 + i] = bf(b);
}
} // namespace flash::qwen3_tts::native
