#pragma once
#include "delta.cuh"

namespace flash::qwen35 {
// Each proposal depends on the previous raw inputs in this slot. One
// block per head updates the history, even if the matrix uses many blocks.
template <int W> struct alignas(16) DeltaInputs {
    float qkv[3][W][d];
    Coeff factors[W];
};

__device__ inline float sum4(const float* p) {
    return (p[0] + p[2]) + (p[1] + p[3]);
}

template <int W>
__device__ __forceinline__ void filter_head(const B* input, Segment seg, int h, Layer w, B* history,
                                            DeltaInputs<W>& result) {
    const B* proj = input + seg.first * gd_width;
    int t = threadIdx.x, col = t % d, a = t / d;
    __shared__ float partial[2][W][4];
    float y[W]{};
    if (t < 3 * d) {
        int ch = h * d + a * values + col;
        auto ring = history + size_t(seg.slot) * 4 * channels;
        Filter filter;
        filter.start(input, ring, w.conv, seg, 0, ch);
#pragma unroll
        for (int i = 0; i < W; ++i) {
            B raw = proj[i * gd_width + ch];
            y[i] = filter.push(raw);
            ring[((seg.position + i) & 3) * channels + ch] = raw;
            if (a < 2) {
                float square = sum(y[i] * y[i]);
                if (!(col % 32)) partial[a][i][col / 32] = square;
            }
        }
    }
    if (t < W) result.factors[t] = coefficients(proj + t * gd_width, w, h, 1.f, 1.f);
    __syncthreads();
    if (t < 3 * d) {
#pragma unroll
        for (int i = 0; i < W; ++i) {
            if (a < 2) {
                float r = rsqrtf(sum4(partial[a][i]) + eps);
                if (!a) r *= rsqrtf(float(d));
                y[i] *= r;
            }
            result.qkv[a][i][col] = y[i];
        }
    }
}

// The first position is always accepted. Only commit the full matrix
// when space for another pair would run out. Each value row owns its
// delta. All rows share the key and decay, written after the last reader.
struct DeltaUpdates {
    Pending* entries;
    DeltaLog log;

    __device__ void save_key(int i, const DeltaInputs<2>& x) const {
        int offset = log.index(i);
        if (offset < 0) return;
        int t = threadIdx.x;
        entries[offset].key[t] = x.qkv[1][i][t];
        if (!t) entries[offset].decay = x.factors[i].decay;
    }
    __device__ void save_row(int i, const StateRow& state, int v, float delta) const {
        int offset = log.index(i);
        if (offset < 0)
            state.commit();
        else if (!state.lane)
            entries[offset].delta[v] = delta;
    }
};

__device__ inline DeltaUpdates updates(Recurrent cache, const Cursor* cursor, int slot, int h) {
    return {cache.pending + (slot * groups + h) * DeltaLog::capacity, cursor[slot].updates};
}

__device__ __forceinline__ float advance(StateRow& state, const float* query, const float* key,
                                         float value, Coeff factors, float& delta) {
    auto q = reinterpret_cast<const float4*>(query);
    auto k = reinterpret_cast<const float4*>(key);
    return state.advance(
        value, factors, [&](int j) { return q[j]; }, [&](int j) { return k[j]; }, delta);
}

// A single block services one head for ordinary decode and small
// verification batches. Stage the accepted updates alongside the filter.
template <int W>
__global__ __launch_bounds__(StateRow::decode_threads) void decode_delta(const B* input,
                                                                         const Segment* segments,
                                                                         Layer w, const Cursor* cursor,
                                                                         Recurrent cache, B* output) {
    static_assert(W == 1 || W == 2);
    int t = threadIdx.x, h = blockIdx.x % groups;
    Segment seg = segments[blockIdx.x / groups];
    if (seg.slot < 0) {
        if (t < d)
            for (int i = 0; i < W; ++i)
                output[(seg.first + i) * values + h * d + t] = B(0.f);
        return;
    }
    __shared__ DeltaInputs<W> x;
    __shared__ float partial[W][4], result[W][d];
    __shared__ Pending prior[W == 2 ? DeltaLog::capacity : 1];
    DeltaUpdates pending{};
    if constexpr (W == 2) {
        static_assert(StateRow::decode_threads >= d * DeltaLog::capacity);
        pending = updates(cache, cursor, seg.slot, h);
        int j = t / d, col = t % d;
        if (j < pending.log.count) {
            prior[j].key[col] = pending.entries[j].key[col];
            prior[j].delta[col] = pending.entries[j].delta[col];
            if (!col) prior[j].decay = pending.entries[j].decay;
        }
    }
    filter_head(input, seg, h, w, cache.history, x);
    int v = t / StateRow::lanes;
    StateRow state(cache.state, seg.slot * groups + h, v, true);
    __syncthreads();
    if constexpr (W == 2) {
#pragma unroll 1
        for (int j = 0; j < pending.log.count; ++j)
            state.accept(prior[j], v);
    }
#pragma unroll
    for (int i = 0; i < W; ++i) {
        float delta;
        float y = advance(state, x.qkv[0][i], x.qkv[1][i], x.qkv[2][i][v], x.factors[i], delta);
        if (!state.lane) result[i][v] = float(B(y));
        if constexpr (W == 2) {
            pending.save_row(i, state, v, delta);
            if (t < d) pending.save_key(i, x);
        } else
            state.commit();
    }
    __syncthreads();
    float y = 0.f;
    int i = t / d;
    if (t < W * d) {
        y = result[i][t % d];
        float square = sum(y * y);
        if (!(t % 32)) partial[i][(t % d) / 32] = square;
    }
    __syncthreads();
    if (t < W * d) {
        int col = h * d + t % d, row = seg.first + i;
        float r = rsqrtf(sum4(partial[i]) / d + eps);
        float gate = silu(input[row * gd_width + channels + col]);
        output[row * values + col] = B(y * r * w.gate_norm[t % d] * gate);
    }
}

// At high concurrency split the 128 value rows among four smaller
// blocks. The first and last kernels handle the work shared by a head.
// The matrix and the pending row updates have disjoint writers.
constexpr int state_rows = 32;

__global__ void filter_pairs(const B* input, const Segment* segments, Layer w, B* history,
                             DeltaInputs<2>* signals) {
    Segment seg = segments[blockIdx.x / groups];
    if (seg.slot >= 0) filter_head(input, seg, blockIdx.x % groups, w, history, signals[blockIdx.x]);
}

__global__ void advance_pairs(const DeltaInputs<2>* signals, const Segment* segments,
                              const Cursor* cursor, Recurrent cache, B* output) {
    int task = blockIdx.y, t = threadIdx.x, h = task % groups;
    Segment seg = segments[task / groups];
    if (seg.slot < 0) return;
    int first = blockIdx.x * state_rows;
    int v = first + t / StateRow::lanes;
    auto pending = updates(cache, cursor, seg.slot, h);
    const auto& x = signals[task];
    StateRow state(cache.state, seg.slot * groups + h, v, true);
    constexpr int packs = d / 4;
    static_assert(state_rows * StateRow::lanes >= DeltaLog::capacity * packs);
    static_assert(StateRow::lanes >= DeltaLog::capacity && d % state_rows == 0);
    __shared__ Pending prior[DeltaLog::capacity];
    __shared__ float4 q[2][packs], k[2][packs];
    if (t < 2 * packs) {
        int i = t / packs, j = t % packs;
        q[i][j] = reinterpret_cast<const float4*>(x.qkv[0][i])[j];
        k[i][j] = reinterpret_cast<const float4*>(x.qkv[1][i])[j];
    }
    // Every tile needs all keys but only its own rows of each delta.
    if (t < pending.log.count * packs) {
        int i = t / packs, j = t % packs;
        reinterpret_cast<float4*>(prior[i].key)[j] =
            reinterpret_cast<const float4*>(pending.entries[i].key)[j];
        if (!j) prior[i].decay = pending.entries[i].decay;
    }
    if (t < pending.log.count * state_rows) {
        int i = t / state_rows, row = first + t % state_rows;
        prior[i].delta[row] = pending.entries[i].delta[row];
    }
    __syncthreads();
#pragma unroll 1
    for (int i = 0; i < pending.log.count; ++i)
        state.accept(prior[i], v);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float delta;
        float y = state.advance(
            x.qkv[2][i][v], x.factors[i], [&](int j) { return q[i][j]; },
            [&](int j) { return k[i][j]; }, delta);
        if (!state.lane) output[(seg.first + i) * values + h * d + v] = B(y);
        pending.save_row(i, state, v, delta);
    }
}

__global__ void gate_pairs(B* output, const B* input, const float* norm, const Segment* segments,
                           const Cursor* cursor, const DeltaInputs<2>* signals, Recurrent cache) {
    int t = threadIdx.x, h = blockIdx.x % groups, row = blockIdx.x / groups;
    auto seg = segments[row / 2];
    int k = h * d + t;
    if (seg.slot < 0) {
        output[row * values + k] = B(0.f);
        return;
    }
    float y = output[row * values + k];
    float r = rsqrtf(block_sum<d>(y * y) / d + eps);
    float gate = silu(input[row * gd_width + channels + k]);
    output[row * values + k] = B(y * r * norm[t] * gate);
    // All value tiles have finished reading the previous keys.
    updates(cache, cursor, seg.slot, h).save_key(row % 2, signals[(row / 2) * groups + h]);
}
} // namespace flash::qwen35
