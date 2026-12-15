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

struct Filter {
    float previous[3], kernel[4];

    // A prompt tile can read its left neighbor directly. Decode starts
    // at the previous cache boundary and only needs the three ring entries.
    __device__ void start(const B* raw, const B* ring, const B* weights, Segment seg, int offset,
                          int ch) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            int prior = offset + i - 3, pos = seg.position + prior;
            if (prior >= 0)
                previous[i] = raw[(seg.first + prior) * gd_width + ch];
            else
                previous[i] = pos < 0 ? 0.f : float(ring[(pos & 3) * channels + ch]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
            kernel[i] = weights[i * channels + ch];
    }

    __device__ B push(B raw) {
        float y = float(raw) * kernel[3];
#pragma unroll
        for (int i = 0; i < 3; ++i)
            y = fmaf(previous[i], kernel[i], y);
        previous[0] = previous[1];
        previous[1] = previous[2];
        previous[2] = raw;
        return B(silu(y));
    }
};

__device__ inline Coeff coefficients(const B* proj, Layer w, int head, float q, float k) {
    float a = float(proj[4 * values + groups + head]) + w.bias[head];
    float rate = a > 20.f ? a : log1pf(__expf(a));
    return {q * rsqrtf(float(d)), k, __expf(-__expf(w.a[head]) * rate),
            sigmoid(proj[4 * values + head])};
}

// Disjoint tiles write the idle feed-forward workspace. The input
// projection and the ring remain read-only until the recurrence.
__global__ void prepare_delta(const B* input, const Segment* segments, Layer weights, const B* history,
                              Coeff* factors, B* prepared) {
    int lane = threadIdx.x, head = blockIdx.x % groups;
    Segment seg = segments[blockIdx.x / groups];
    int tile = (seg.count + int(gridDim.y) - 1) / int(gridDim.y);
    int start = int(blockIdx.y) * tile;
    if (start >= seg.count) return;
    int count = min(tile, seg.count - start);
    int ch = head * d + lane;
    auto ring = history + size_t(seg.slot) * channels * 4;
    Filter filter[3];
#pragma unroll
    for (int c = 0; c < 3; ++c)
        filter[c].start(input, ring, weights.conv, seg, start, ch + c * values);
    for (int i = 0; i < count; ++i) {
        int row = seg.first + start + i;
        const B* proj = input + row * gd_width;
        float norm[2];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            int index = ch + c * values;
            B out = filter[c].push(proj[index]);
            prepared[row * channels + index] = out;
            if (c < 2) norm[c] = rsqrtf(block_sum<d>(float(out) * float(out)) + eps);
        }
        if (!lane) factors[row * groups + head] = coefficients(proj, weights, head, norm[0], norm[1]);
    }
}

// Each lane holds several interleaved sets of four keys.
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

// Eight lanes keep one complete value row in registers. Both paths
// advance the same FP32 state. Only the source of Q and K differs.
struct StateRow {
    static constexpr int lanes = 8, chunks = d / (lanes * 4);
    static constexpr int decode_threads = d * lanes;
    float4* base;
    float4 state[chunks];
    int lane = threadIdx.x % lanes;

    __device__ StateRow(float* cache, int head, int v, bool load) {
        base = reinterpret_cast<float4*>(cache + (size_t(head) * d + v) * d);
#pragma unroll
        for (int j = 0; j < chunks; ++j)
            state[j] = load ? base[lane + j * lanes] : float4{};
    }

    __device__ void commit() const {
#pragma unroll
        for (int j = 0; j < chunks; ++j)
            base[lane + j * lanes] = state[j];
    }

    __device__ void accept(const Pending& update, int v) {
        float x = update.delta[v], a = update.decay;
#pragma unroll
        for (int j = 0; j < chunks; ++j) {
            auto& s = state[j];
            int k = 4 * (lane + j * lanes);
            s.x = fmaf(update.key[k], x, s.x * a);
            s.y = fmaf(update.key[k + 1], x, s.y * a);
            s.z = fmaf(update.key[k + 2], x, s.z * a);
            s.w = fmaf(update.key[k + 3], x, s.w * a);
        }
    }

    __device__ float advance(float value, Coeff f, auto query, auto key, float& delta) {
        float4 k[chunks];
        float dot[chunks];
#pragma unroll
        for (int j = 0; j < chunks; ++j) {
            k[j] = key(lane + j * lanes);
            auto& s = state[j];
            s.x *= f.decay;
            s.y *= f.decay;
            s.z *= f.decay;
            s.w *= f.decay;
            dot[j] = dot4(k[j], s);
        }
        delta = (value - reduce_keys(dot)) * f.beta;
#pragma unroll
        for (int j = 0; j < chunks; ++j) {
            auto& s = state[j];
            s.x = fmaf(k[j].x, delta, s.x);
            s.y = fmaf(k[j].y, delta, s.y);
            s.z = fmaf(k[j].z, delta, s.z);
            s.w = fmaf(k[j].w, delta, s.w);
            dot[j] = dot4(query(lane + j * lanes), s);
        }
        return reduce_keys(dot);
    }
};

__global__ void recurrent_delta(const B* projected, const Coeff* factors, const Segment* segments,
                                Recurrent cache, B* output, const B* raw) {
    int head = blockIdx.y % groups;
    Segment seg = segments[blockIdx.y / groups];
    commit_history(raw, cache.history, seg, head);
    int v = (blockIdx.x * d + threadIdx.x) / StateRow::lanes;
    StateRow state(cache.state, seg.slot * groups + head, v, seg.position != 0);
    for (int i = 0; i < seg.count; ++i) {
        int row = seg.first + i;
        auto q = projected + row * channels + head * d;
        Coeff f = factors[row * groups + head];
        float delta;
        float y = state.advance(
            q[2 * values + v], f, [&](int j) { return scaled_keys(q + 4 * j, f.q); },
            [&](int j) { return scaled_keys(q + values + 4 * j, f.k); }, delta);
        if (!state.lane) output[row * values + head * d + v] = B(y);
    }
    state.commit();
}

__global__ void gate_delta(B* output, const B* input, const float* norm, const Row* rows) {
    int row = blockIdx.x / groups, h = blockIdx.x % groups;
    int t = threadIdx.x;
    int k = h * d + t;
    // The recurrence only writes real segments.
    if (rows[row].position < 0) {
        output[row * values + k] = B(0.f);
        return;
    }
    float v = output[row * values + k];
    float r = rsqrtf(block_sum<d>(v * v) / d + eps);
    float gate = silu(input[row * gd_width + channels + k]);
    output[row * values + k] = B(v * r * norm[t] * gate);
}

// One block owns all 128 value rows of a decode head. The convolution
// and gate use four warps per vector. State updates use the whole block.
template <int width>
__global__ __launch_bounds__(StateRow::decode_threads) void decode_delta(const B* input,
                                                                         const Segment* segments,
                                                                         Layer w, const Cursor* cursor,
                                                                         Recurrent cache, B* output) {
    static_assert(width == 1 || width == 2);
    int t = threadIdx.x, head = blockIdx.x % groups;
    Segment seg = segments[blockIdx.x / groups];
    if (seg.slot < 0) {
        if (t < d)
            for (int i = 0; i < width; ++i)
                output[(seg.first + i) * values + head * d + t] = B(0.f);
        return;
    }
    int slothead = seg.slot * groups + head;
    const B* proj = input + seg.first * gd_width;
    __shared__ __align__(16) float qkv[3][width][d];
    __shared__ Coeff factors[width];
    __shared__ float partial[3][width][4], result[width][d];

    if (t < 3 * d) {
        int col = t % d, a = t / d, ch = head * d + a * values + col;
        auto ring = cache.history + size_t(seg.slot) * 4 * channels;
        Filter filter;
        filter.start(input, ring, w.conv, seg, 0, ch);
#pragma unroll
        for (int i = 0; i < width; ++i) {
            B raw = proj[i * gd_width + ch];
            float y = filter.push(raw);
            ring[((seg.position + i) & 3) * channels + ch] = raw;
            qkv[a][i][col] = y;
            if (a < 2) {
                float square = sum(y * y);
                if (!(col % 32)) partial[a][i][col / 32] = square;
            }
        }
    }
    if (t < width) factors[t] = coefficients(proj + t * gd_width, w, head, 1.f, 1.f);
    __syncthreads();

    auto sum4 = [](const float* p) { return (p[0] + p[2]) + (p[1] + p[3]); };
    if (t < 2 * width * d) {
        int a = t / (width * d), i = t / d % width;
        float r = rsqrtf(sum4(partial[a][i]) + eps);
        if (!a) r *= rsqrtf(float(d));
        qkv[a][i][t % d] *= r;
    }

    int v = t / StateRow::lanes, phase = 0;
    StateRow state(cache.state, slothead, v, true);
    if constexpr (width == 2) {
        auto c = cursor[seg.slot];
        phase = c.phase;
        if (c.accepted == 2) state.accept(cache.pending[2 * slothead + 1 - phase], v);
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < width; ++i) {
        auto q = reinterpret_cast<const float4*>(qkv[0][i]);
        auto k = reinterpret_cast<const float4*>(qkv[1][i]);
        float delta;
        float y = state.advance(
            qkv[2][i][v], factors[i], [&](int j) { return q[j]; }, [&](int j) { return k[j]; }, delta);
        if (!state.lane) result[i][v] = float(B(y));
        if (i == 0) state.commit();
        if constexpr (width == 2) {
            // Keep only the speculative rank-one update. The next step
            // reads it from the other phase if verification accepts it.
            if (i == 1) {
                auto& pending = cache.pending[2 * slothead + phase];
                if (!state.lane) pending.delta[v] = delta;
                if (t < d) pending.key[t] = qkv[1][i][t];
                if (!t) pending.decay = factors[i].decay;
            }
        }
    }
    __syncthreads();

    float y = 0.f;
    if (t < width * d) {
        y = result[t / d][t % d];
        float square = sum(y * y);
        if (!(t % 32)) partial[2][t / d][(t % d) / 32] = square;
    }
    __syncthreads();
    if (t < width * d) {
        int i = t / d, col = head * d + t % d;
        float r = rsqrtf(sum4(partial[2][i]) / float(d) + eps);
        float gate = silu(proj[i * gd_width + channels + col]);
        output[(seg.first + i) * values + col] = B(y * r * w.gate_norm[t % d] * gate);
    }
}
} // namespace flash::qwen35
