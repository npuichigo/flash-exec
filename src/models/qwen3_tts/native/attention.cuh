#pragma once
#include "linear.cuh"
#include "../../../speech/graph.hpp"
#include <math_constants.h>

namespace flash::qwen3_tts::native {
struct Position {
    const int* length; // Set for a main Talker decode
    const int* frame;
    int offset;
    const speech::Route* routes = nullptr;
    int stride = 0, input_stride = 0;

    // The predictor cache lives only for the current frame. The main cache
    // follows the request even when it moves between lanes at each step.
    __device__ int slot() const { return routes ? int(routes[blockIdx.z].slot) : blockIdx.z; }
    __device__ int row() const {
        return length ? length[slot() * input_stride] + frame[slot()] : offset;
    }
};

// QK normalization, rotary transform and KV writes share a pass. The
// residual predictor always uses positions 0 through 15 for one frame.
__global__ void prepare_heads(BF* qkv, BF* keys, BF* values, const BF* qw, const BF* kw, const BF* trig,
                              Position pos) {
    int i = threadIdx.x, h = blockIdx.x, r = blockIdx.y;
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

// The 16-slot predictor fits in registers and a single shared vector.
__global__ void predictor_attention(const BF* qkv, const BF* keys, const BF* values, BF* out,
                                    int count) {
    int h = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
    qkv += blockIdx.z * gridDim.y * 4096;
    out += blockIdx.z * gridDim.y * 2048;
    keys += blockIdx.z * 16 * 1024;
    values += blockIdx.z * 16 * 1024;
    int n = count + r;
    int t = i / 8, lane = i % 8;
    int offset = (h / 2) * 128;
    auto q = reinterpret_cast<const Pack*>(qkv + r * 4096 + h * 128);
    auto k = reinterpret_cast<const Pack*>(keys + t * 1024 + offset);
    float x = 0;
    if (t < n) x = dot(q[lane + 8], k[lane + 8], dot(q[lane], k[lane], 0.f));
#pragma unroll
    for (int j = 4; j; j /= 2)
        x += __shfl_xor_sync(0xffffffffu, x, j, 8);
    __shared__ float scores[16], weights[16];
    if (!lane) scores[t] = t < n ? x * 0.088388347648f : -CUDART_INF_F;
    __syncthreads();
    if (i < 32) {
        float score = scores[i % 16];
        float w = __expf(score - warp_max(score));
        float inv = 2.f / warp_sum(w);
        if (i < 16) weights[i] = w * inv;
    }
    __syncthreads();
    float z = 0;
    for (int j = 0; j < n; ++j)
        z = fmaf(weights[j], f32(values[j * 1024 + offset + i]), z);
    out[r * 2048 + h * 128 + i] = bf(z);
}
} // namespace flash::qwen3_tts::native
