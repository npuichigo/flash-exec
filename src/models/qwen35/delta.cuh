#pragma once
#include "model.cuh"

namespace flash::qwen35 {
struct Coeff {
    float q, k, decay, beta;
};
struct Pending {
    float key[d], delta[d], decay;
};
struct Recurrent {
    float* state; // [slot, head, value, key]
    B* history;   // four rows per slot, most recent raw inputs to the convolution
    Pending* pending;
};

// One CTA owns the history of one head. Keep the three preceding values in
// registers across the segment. Decoding uses the committed cursor to select
// which row of the ring is current, even when the candidate was rejected.
template <int width>
__global__ void prepare_delta(B* input, const Segment* segments, Layer weights, B* history,
                              Coeff* factors) {
    int lane = threadIdx.x, head = blockIdx.x % groups;
    Segment seg = segments[blockIdx.x / groups];
    const int count = width == 0 ? seg.count : width;
    int ch = head * d + lane;
    B* ring = history + size_t(seg.slot) * channels * 4 + ch;
    float old[3][3];
    float kernel[4][3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
#pragma unroll
        for (int lag = 0; lag < 3; ++lag) {
            int p = seg.position + lag - 3;
            old[lag][c] = p < 0 ? 0.f : float(ring[(p & 3) * channels + c * values]);
        }
#pragma unroll
        for (int lag = 0; lag < 4; ++lag)
            kernel[lag][c] = weights.conv[lag * channels + c * values + ch];
    }
    for (int i = 0; i < count; ++i) {
        int row = seg.first + i;
        B* proj = input + row * gd_width;
        float norm[2];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            int index = ch + c * values;
            B raw = proj[index];
            float val = float(raw) * kernel[3][c];
#pragma unroll
            for (int lag = 0; lag < 3; ++lag)
                val = fmaf(old[lag][c], kernel[lag][c], val);
            old[0][c] = old[1][c];
            old[1][c] = old[2][c];
            old[2][c] = raw;
            if (i >= count - 4) ring[((seg.position + i) & 3) * channels + c * values] = raw;
            B out = B(silu(val));
            proj[index] = out;
            if (c < 2) norm[c] = rsqrtf(block_sum<d>(float(out) * float(out)) + eps);
        }
        if (!lane) {
            float a = float(proj[4 * values + groups + head]) + weights.bias[head];
            float rate = a > 20.f ? a : log1pf(__expf(a));
            factors[row * groups + head] = {norm[0] * rsqrtf(float(d)), norm[1],
                                            __expf(-__expf(weights.a[head]) * rate),
                                            sigmoid(proj[4 * values + head])};
        }
    }
}

// Each warp owns an entire row of the FP32 recurrent matrix. For a tentative
// token retain only its rank-one update. The next verification folds it into
// the initial state if accepted, avoiding another full matrix write and copy.
template <int width>
__global__ void recurrent_delta(const B* projected, const Coeff* factors, const Segment* segments,
                                const Cursor* cursor, Recurrent cache, B* output) {
    constexpr int warps = 8;
    int lane = threadIdx.x % 32;
    int v = (blockIdx.x % (d / warps)) * warps + threadIdx.x / 32;
    int group = blockIdx.x / (d / warps), head = group % groups;
    Segment seg = segments[group / groups];
    int slothead = seg.slot * groups + head;
    int phase = width == 2 ? cursor[seg.slot].phase : 0;
    int k = 4 * lane;
    auto p = reinterpret_cast<float4*>(cache.state + (size_t(slothead) * d + v) * d + k);
    float4 s = seg.position == 0 ? make_float4(0, 0, 0, 0) : *p;
    if constexpr (width == 2) {
        if (cursor[seg.slot].accepted == 2) {
            auto& update = cache.pending[2 * slothead + 1 - phase];
            float alpha = update.decay, dv = update.delta[v];
            s.x = fmaf(update.key[k], dv, s.x * alpha);
            s.y = fmaf(update.key[k + 1], dv, s.y * alpha);
            s.z = fmaf(update.key[k + 2], dv, s.z * alpha);
            s.w = fmaf(update.key[k + 3], dv, s.w * alpha);
        }
    }
    const int count = width == 0 ? seg.count : width;
    for (int i = 0; i < count; ++i) {
        int row = seg.first + i;
        Coeff f = factors[row * groups + head];
        auto q = projected + row * gd_width + head * d;
        float key[4], query[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            key[j] = float(q[values + k + j]) * f.k;
            query[j] = float(q[k + j]) * f.q;
        }
        s.x *= f.decay;
        s.y *= f.decay;
        s.z *= f.decay;
        s.w *= f.decay;
        float kv = sum(key[0] * s.x + key[1] * s.y + key[2] * s.z + key[3] * s.w);
        float delta = (float(q[2 * values + v]) - kv) * f.beta;
        s.x = fmaf(key[0], delta, s.x);
        s.y = fmaf(key[1], delta, s.y);
        s.z = fmaf(key[2], delta, s.z);
        s.w = fmaf(key[3], delta, s.w);
        float y = sum(query[0] * s.x + query[1] * s.y + query[2] * s.z + query[3] * s.w);
        if (!lane) output[row * values + head * d + v] = B(y);
        if constexpr (width == 2) {
            if (!i)
                *p = s;
            else {
                auto& update = cache.pending[2 * slothead + phase];
                if (!lane) update.delta[v] = delta;
                if (v == 0) {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        update.key[k + j] = key[j];
                    if (!lane) update.decay = f.decay;
                }
            }
        }
    }
    if constexpr (width != 2) *p = s;
}

__global__ void gate_delta(B* output, const B* input, const float* norm) {
    int row = blockIdx.x / groups, h = blockIdx.x % groups;
    int t = threadIdx.x;
    int k = h * d + t;
    float v = output[row * values + k];
    float r = rsqrtf(block_sum<d>(v * v) / d + eps);
    float gate = silu(input[row * gd_width + channels + k]);
    output[row * values + k] = B(v * r * norm[t] * gate);
}
} // namespace flash::qwen35
