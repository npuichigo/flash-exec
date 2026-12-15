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

// Each time tile starts with up to three raw rows from its left neighbor
// or the slot's history. Prompt tiles read these sources concurrently, so
// they write the activation to separate scratch. Decode updates in place.
template <int width>
__global__ void prepare_delta(const B* input, const Segment* segments, Layer weights, B* history,
                              Coeff* factors, B* prepared) {
    int lane = threadIdx.x, head = blockIdx.x % groups;
    Segment seg = segments[blockIdx.x / groups];
    int start = 0, count = width;
    if constexpr (width == 0) {
        int tile = (seg.count + int(gridDim.y) - 1) / int(gridDim.y);
        start = int(blockIdx.y) * tile;
        if (start >= seg.count) return;
        count = min(tile, seg.count - start);
    }
    int ch = head * d + lane;
    B* ring = history + size_t(seg.slot) * channels * 4 + ch;
    float old[3][3];
    float kernel[4][3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
#pragma unroll
        for (int lag = 0; lag < 3; ++lag) {
            int prior = start + lag - 3;
            int p = seg.position + prior;
            if (prior >= 0)
                old[lag][c] = float(input[(seg.first + prior) * gd_width + ch + c * values]);
            else
                old[lag][c] = p < 0 ? 0.f : float(ring[(p & 3) * channels + c * values]);
        }
#pragma unroll
        for (int lag = 0; lag < 4; ++lag)
            kernel[lag][c] = weights.conv[lag * channels + c * values + ch];
    }
    for (int i = 0; i < count; ++i) {
        int row = seg.first + start + i;
        const B* proj = input + row * gd_width;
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
            B out = B(silu(val));
            if constexpr (width != 0) ring[((seg.position + i) & 3) * channels + c * values] = raw;
            constexpr int stride = width == 0 ? channels : gd_width;
            prepared[row * stride + index] = out;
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

// During prefill each lane holds several interleaved sets of four keys.
// Fold the high bits of the original warp reduction in registers before
// exchanging partial sums with the remaining lanes.
template <int N> __device__ inline float reduce_keys(float (&v)[N]) {
#pragma unroll
    for (int step = N / 2; step; step /= 2) {
#pragma unroll
        for (int i = 0; i < step; ++i)
            v[i] += v[i + step];
    }
    float x = v[0];
#pragma unroll
    for (int step = 16 / N; step; step /= 2)
        x += __shfl_xor_sync(0xffffffff, x, step, 32 / N);
    return x;
}

__device__ inline float4 scaled_keys(const B* src, float scale) {
    struct alignas(8) Four {
        B x[4];
    };
    Four b = *reinterpret_cast<const Four*>(src);
    return {float(b.x[0]) * scale, float(b.x[1]) * scale, float(b.x[2]) * scale, float(b.x[3]) * scale};
}
__device__ inline float dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// All time tiles have finished reading the old history. Each of the first
// four blocks for a head commits one raw token, newest first.
__device__ inline void commit_history(const B* raw, B* history, Segment seg, int head) {
    int j = seg.count - 1 - int(blockIdx.x);
    if (j < 0 || blockIdx.x >= 4) return;
    int ch = head * d + threadIdx.x;
    int dst = seg.slot * 4 + ((seg.position + j) & 3);
#pragma unroll
    for (int c = 0; c < 3; ++c)
        history[dst * channels + ch + c * values] = raw[(seg.first + j) * gd_width + ch + c * values];
}

// The prompt kernel assigns eight lanes per value row. Decode keeps a
// full warp per row and only retains a tentative token's rank-one update.
template <int width> inline constexpr int delta_lanes = width == 0 ? 8 : 32;
template <int width> inline constexpr int delta_threads = width == 0 ? d : 256;

template <int width>
__global__ void recurrent_delta(const B* projected, const Coeff* factors, const Segment* segments,
                                const Cursor* cursor, Recurrent cache, B* output, const B* raw) {
    constexpr int lanes = delta_lanes<width>, chunks = d / (4 * lanes);
    constexpr int stride = width == 0 ? channels : gd_width;
    int head = blockIdx.y % groups;
    Segment seg = segments[blockIdx.y / groups];
    if constexpr (width == 0) commit_history(raw, cache.history, seg, head);
    int slothead = seg.slot * groups + head;
    int lane = threadIdx.x % lanes;
    int v = blockIdx.x * (delta_threads<width> / lanes) + threadIdx.x / lanes;
    auto p = reinterpret_cast<float4*>(cache.state + (size_t(slothead) * d + v) * d);
    float4 state[chunks] = {};
    if (seg.position) {
#pragma unroll
        for (int j = 0; j < chunks; ++j)
            state[j] = p[lane + j * lanes];
    }
    int phase = width == 2 ? cursor[seg.slot].phase : 0;
    if constexpr (width == 2) {
        if (cursor[seg.slot].accepted == 2) {
            auto& update = cache.pending[2 * slothead + 1 - phase];
            float alpha = update.decay, dv = update.delta[v];
            auto& s = state[0];
            int k = 4 * lane;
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
        auto q = projected + row * stride + head * d;
        float4 key[chunks];
        float dot[chunks];
#pragma unroll
        for (int j = 0; j < chunks; ++j) {
            int k = (lane + j * lanes) * 4;
            key[j] = scaled_keys(q + values + k, f.k);
            auto& s = state[j];
            s.x *= f.decay;
            s.y *= f.decay;
            s.z *= f.decay;
            s.w *= f.decay;
            dot[j] = dot4(key[j], s);
        }
        float delta = (float(q[2 * values + v]) - reduce_keys(dot)) * f.beta;
#pragma unroll
        for (int j = 0; j < chunks; ++j) {
            auto& s = state[j];
            s.x = fmaf(key[j].x, delta, s.x);
            s.y = fmaf(key[j].y, delta, s.y);
            s.z = fmaf(key[j].z, delta, s.z);
            s.w = fmaf(key[j].w, delta, s.w);
            dot[j] = dot4(scaled_keys(q + (lane + j * lanes) * 4, f.q), s);
        }
        float y = reduce_keys(dot);
        if (!lane) output[row * values + head * d + v] = B(y);
        if constexpr (width == 2) {
            if (!i)
                p[lane] = state[0];
            else {
                auto& update = cache.pending[2 * slothead + phase];
                if (!lane) update.delta[v] = delta;
                if (v == 0) {
                    int k = lane * 4;
                    update.key[k] = key[0].x;
                    update.key[k + 1] = key[0].y;
                    update.key[k + 2] = key[0].z;
                    update.key[k + 3] = key[0].w;
                    if (!lane) update.decay = f.decay;
                }
            }
        }
    }
    if constexpr (width != 2) {
#pragma unroll
        for (int j = 0; j < chunks; ++j)
            p[lane + j * lanes] = state[j];
    }
}

__global__ void gate_delta(B* output, const B* input, const float* norm, const Row* rows) {
    int row = blockIdx.x / groups, h = blockIdx.x % groups;
    int t = threadIdx.x;
    int k = h * d + t;
    // The recurrence only writes real segments.
    if (rows && rows[row].position < 0) {
        output[row * values + k] = B(0.f);
        return;
    }
    float v = output[row * values + k];
    float r = rsqrtf(block_sum<d>(v * v) / d + eps);
    float gate = silu(input[row * gd_width + channels + k]);
    output[row * values + k] = B(v * r * norm[t] * gate);
}
} // namespace flash::qwen35
