#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include "cuda/check.cuh"
#include "flash/models/qwen35/model.hpp"
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace flash::qwen35 {
using B = __nv_bfloat16;
using gpu::check;
static constexpr int hidden = 1024, inner = 3584, vocab = vocabulary_size, layers = 24;
static constexpr int heads = 8, kvheads = 2, dim = 256, rotary = 64;
static constexpr int d = 128, groups = 16, values = groups * d, channels = 3 * values;
static constexpr int gd_width = 4 * values + 2 * groups,
                     full_width = 2 * heads * dim + 2 * kvheads * dim;
static constexpr int gd_layers = 18, full_layers = 6;
static constexpr int verify_width = 2;
static constexpr int max_slots = 1024;
constexpr float eps = 1e-6f;

struct Layer {
    const B* input;
    const B* projected;
    const B* conv{};
    const float *a{}, *bias{}, *gate_norm{};
    const B *qnorm{}, *knorm{};
    const B *out, *post, *gate_up, *down;
};
struct Model {
    const B* embed;
    Layer layer[layers];
    const B *norm, *embed_norm, *hidden_norm, *fusion;
    Layer draft;
    const B* draft_norm;
    // Count BF16 words, including the small FP32 GatedDeltaNet weights.
    static constexpr size_t common = 2 * hidden + hidden * values + 3 * hidden * inner;
    static constexpr size_t gdn = common + hidden * gd_width + 4 * channels + 2 * (2 * groups + d);
    static constexpr size_t attention = common + hidden * full_width + 2 * dim;
    static constexpr size_t bytes =
        sizeof(B) * (hidden * vocab + gdn * gd_layers + attention * (full_layers + 1) + 4 * hidden +
                     2 * hidden * hidden);
    explicit Model(const B* data) {
        const B* cur = data;
        auto take = [&](int n) {
            auto p = cur;
            cur += n;
            return p;
        };
        auto floats = [&](int n) { return reinterpret_cast<const float*>(take(2 * n)); };
        auto read_layer = [&](Layer& l, bool gdn) {
            l.input = take(hidden);
            l.projected = take(hidden * (gdn ? gd_width : full_width));
            if (gdn) {
                l.conv = take(4 * channels);
                l.a = floats(groups);
                l.bias = floats(groups);
                l.gate_norm = floats(d);
            } else {
                l.qnorm = take(dim);
                l.knorm = take(dim);
            }
            l.out = take(hidden * values);
            l.post = take(hidden);
            l.gate_up = take(hidden * 2 * inner);
            l.down = take(inner * hidden);
        };
        embed = take(hidden * vocab);
        for (int i = 0; i < layers; ++i)
            read_layer(layer[i], i % 4 != 3);
        norm = take(hidden);
        embed_norm = take(hidden);
        hidden_norm = take(hidden);
        fusion = take(hidden * hidden * 2);
        read_layer(draft, false);
        draft_norm = take(hidden);
        if (size_t(cur - data) * sizeof(B) != bytes)
            throw std::logic_error("Qwen3.5 weight layout mismatch");
    }
};

// A short sequence of accepted rank-one updates follows the dense
// recurrent matrix. All layers see the same count until verification.
struct DeltaLog {
    static constexpr int capacity = 6;
    int count;

    // Index -1 means commit position zero to the matrix. The draft
    // remains provisional and is visible next time only on acceptance.
    __host__ __device__ constexpr int index(int i) const {
        return count + verify_width <= capacity ? count + i : i - 1;
    }
    // The first unused index becomes the new count. A rejected
    // proposal can be overwritten without touching the dense state.
    __host__ __device__ constexpr DeltaLog after(int accepted) const { return {index(accepted)}; }
};

// Position of the next target input. A single target pass can advance by one
// or two tokens, so decode reads it from the device, independent of readback.
struct Cursor {
    int position, token, draft;
    DeltaLog updates;
};
struct Segment {
    int slot;
    int first;
    int count;
    int position;
    int selected; // output index or -1 for an intermediate prompt chunk
};
// A replay can land in either readback frame. Upload the destination
// together with the live indices before launching the graph.
struct Selection {
    int* output;
    int count;
    int indices[max_slots]; // Prompt row indices or decode slot IDs.
};
struct Meta {
    Segment* segments;
    Row* rows;
    Selection* selection;
    Cursor* state;
};
struct Best {
    float score;
    int id;
};
__device__ inline float sum(float value) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        value += __shfl_xor_sync(0xffffffff, value, i);
    return value;
}
__device__ inline float sigmoid(float x) {
    return 1.f / (1.f + __expf(-x));
}
__device__ inline float silu(float x) {
    return x * sigmoid(x);
}
__device__ inline Best best(Best a, Best b) {
    return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}
__device__ inline Best reduce(Best v) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        v = best(v, {__shfl_xor_sync(0xffffffff, v.score, i), __shfl_xor_sync(0xffffffff, v.id, i)});
    return v;
}
template <int threads> __device__ inline float block_sum(float x) {
    __shared__ float part[threads / 32];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    x = sum(x);
    if (!lane) part[warp] = x;
    __syncthreads();
    float v = lane < threads / 32 ? part[lane] : 0.f;
    __syncthreads();
    return sum(v);
}
struct alignas(16) Eight {
    B x[8];
};
__device__ inline Eight load(const B* src) {
    return *reinterpret_cast<const Eight*>(src);
}
__device__ inline void store(B* dst, Eight v) {
    *reinterpret_cast<Eight*>(dst) = v;
}
} // namespace flash::qwen35
