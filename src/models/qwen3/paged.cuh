// The persistent cache is [layer, page, KV head, token, dimension] for contiguous reads.
struct KVMap {
    const int* pages;
    int width, heads;

    __device__ size_t base(int slot, int tile, int group) const {
        return (size_t(pages[slot * width + tile]) * heads + group) * Pages::size * head;
    }
};

__device__ __forceinline__ void init_rotary(B* table) {
    int pos = blockIdx.x, j = threadIdx.x;
    float sn, cs;
    sincosf(pos * exp2f(-19.9315685693f * j / 64.f), &sn, &cs);
    table[pos * head + j] = B(cs);
    table[pos * head + j + 64] = B(sn);
}

// A warp owns a single head, including both halves of each rotary pair.
__device__ __forceinline__ void rotate_head(const B* in, const B* w, B* dst, const B* basis) {
    int j = threadIdx.x % 32 * 2;
    auto load = [](const B* p) { return *reinterpret_cast<const __nv_bfloat162*>(p); };
    auto store = [](B* p, __nv_bfloat162 v) { *reinterpret_cast<__nv_bfloat162*>(p) = v; };
    auto u = __bfloat1622float2(load(in + j));
    auto v = __bfloat1622float2(load(in + j + 64));
    auto cs = load(basis + j);
    auto sn = load(basis + j + 64);
    auto wu = load(w + j), wv = load(w + j + 64);
    float sum = u.x * u.x + u.y * u.y + v.x * v.x + v.y * v.y;
    float scale = rsqrtf(sum_warp(sum) / head + 1e-6f);
    auto x = __hmul2(__floats2bfloat162_rn(u.x * scale, u.y * scale), wu);
    auto y = __hmul2(__floats2bfloat162_rn(v.x * scale, v.y * scale), wv);
    store(dst + j, __hsub2(__hmul2(x, cs), __hmul2(y, sn)));
    store(dst + j + 64, __hadd2(__hmul2(y, cs), __hmul2(x, sn)));
}

__device__ __forceinline__ void copy_value(const B* src, B* dst) {
    int col = threadIdx.x % 32 * 4;
    *reinterpret_cast<uint2*>(dst + col) = *reinterpret_cast<const uint2*>(src + col);
}

// Pack four heads in a CTA for prompt batches. Each lane processes two
// adjacent columns in both halves of RoPE. Keep queries in the projection.
template <int Warps, bool PackQuery = false>
__device__ __forceinline__ void prepare_pages(B* qkv, const B* qw, const B* kw, B* keys, B* values,
                                              const Row* rows, KVMap map, int heads, const B* rotary,
                                              int n, B* packed_query, B* out) {
    int warp = blockIdx.x * Warps + threadIdx.x / 32;
    int i = warp / (heads + map.heads), a = warp % (heads + map.heads);
    if (i >= n) return;
    if (rows[i].slot < 0) {
        // Padded rows have no KV address or attention tile. The following
        // dense projection still reads their attention output.
        if (a < heads) {
            auto* dst = out + (i * heads + a) * head;
#pragma unroll
            for (int j = threadIdx.x % 32; j < head; j += 32)
                dst[j] = B(0);
        }
        return;
    }
    int pos = rows[i].position;
    bool key = a >= heads;
    auto* in = qkv + (i * (heads + 2 * map.heads) + a) * head;
    const B* w = key ? kw : qw;
    B* dst = in;
    if constexpr (PackQuery) {
        if (!key) dst = packed_query + (i * heads + a) * head;
    }
    if (key) {
        size_t offset = map.base(rows[i].slot, pos / Pages::size, a - heads) + pos % Pages::size * head;
        dst = keys + offset;
        copy_value(in + map.heads * head, values + offset);
    }
    rotate_head(in, w, dst, rotary + pos * head);
}

struct alignas(16) Partial {
    float numerator[head];
    float peak, sum;
};
// A page reduction either contributes FP32 state to merge_pages or
// finishes the whole query when the request fits on a single page.
struct Page {
    const B *query, *key, *value;
    int length;
    Partial* partial;
    B* result;

    __device__ const B* data(int g) const { return query + g * head; }
    __device__ int visible(int) const { return length; }
    __device__ void store(int g, int d, float y, float z, float peak) const {
        if (result) {
            result[g * head + d] = B(y / z);
        } else {
            partial[g].numerator[d] = y;
            if (!d) {
                partial[g].sum = z;
                partial[g].peak = peak;
            }
        }
    }
};

#include "mma_decode.cuh"

// Each K and V vector serves G sibling queries before it leaves registers.
// FP32 softmax across and within pages.
template <int G> __device__ __forceinline__ void scalar_attention(Page page) {
    int t = threadIdx.x, lane = t % 16, group = t / 16;
    const B* q = page.query + lane * 8;
    int length = page.length;
    __shared__ float scores[G][256], peaks[G][8], sums[G][8];
    __shared__ float partial[G][8][head];
    float2 query[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        auto data = load8(q + g * head);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            query[g][j] = __bfloat1622float2(data.v[j]);
    }
#pragma unroll 4
    for (int pos = group; pos < length; pos += 16) {
        auto data = load8(page.key + pos * head + lane * 8);
        float dot[G] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto key = __bfloat1622float2(data.v[j]);
#pragma unroll
            for (int g = 0; g < G; ++g)
                dot[g] += query[g][j].x * key.x + query[g][j].y * key.y;
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int d = 8; d; d >>= 1)
                dot[g] += __shfl_xor_sync(0xffffu << (t & 16), dot[g], d, 16);
            if (!lane) scores[g][pos] = dot[g] * 0.088388347648f;
        }
    }
    __syncthreads();
    float score[G], peak[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        score[g] = t < length ? scores[g][t] : -INFINITY;
        float p = score[g];
#pragma unroll
        for (int d = 16; d; d >>= 1)
            p = fmaxf(p, __shfl_xor_sync(0xffffffff, p, d));
        if (t % 32 == 0) peaks[g][t / 32] = p;
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float p = peaks[g][t % 8];
#pragma unroll
        for (int d = 4; d; d >>= 1)
            p = fmaxf(p, __shfl_xor_sync(0xffffffff, p, d));
        peak[g] = p;
        float w = __expf(score[g] - p);
        scores[g][t] = w;
        float sum = sum_warp(w);
        if (t % 32 == 0) sums[g][t / 32] = sum;
    }
    __syncthreads();
    float acc[G][8] = {};
#pragma unroll 4
    for (int pos = group; pos < length; pos += 16) {
        auto data = load8(page.value + pos * head + lane * 8);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float scale = scores[g][pos];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                auto v = __bfloat1622float2(data.v[j]);
                acc[g][2 * j] += scale * v.x;
                acc[g][2 * j + 1] += scale * v.y;
            }
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float x = acc[g][j] + __shfl_xor_sync(0xffffffff, acc[g][j], 16);
            if (!(group & 1)) partial[g][t / 32][j * 16 + lane] = x;
        }
    }
    __syncthreads();
    if (t < head) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float y = 0, z = 0;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                y += partial[g][r][t];
                z += sums[g][r];
            }
            page.store(g, (t % 16) * 8 + t / 16, y, z, peak[g]);
        }
    }
}

struct PageNorm {
    const B *query, *key, *rotary;
};

#include "split_decode.cuh"

template <int G, int Mma, bool Direct>
__device__ __forceinline__ void decode_pages(const B* qkv, B* keys, B* values, Partial* output,
                                             const Row* rows, KVMap map, int heads, int splits,
                                             const int* active, PageNorm norm, B* out) {
    static_assert(Pages::size == 256);
    int shard = blockIdx.x / (heads / G);
    int i = shard / splits, tile = shard % splits, a = (blockIdx.x % (heads / G)) * G;
    if (active && i >= *active) return;
    auto row = rows[i];
    int length = min(Pages::size, row.position + 1 - tile * Pages::size);
    if (row.slot < 0 || length <= 0) {
        if constexpr (Direct) {
            // The dense output projection reads padded rows too.
            for (int d = threadIdx.x; d < G * head; d += blockDim.x)
                out[(i * heads + a) * head + d] = B(0);
        }
        return;
    }
    int group = a / (heads / map.heads);
    auto base = map.base(row.slot, tile, group);
    auto* src = qkv + i * (heads + 2 * map.heads) * head;
    Page page{src + a * head,
              keys + base,
              values + base,
              length,
              Direct ? nullptr : output + shard * heads + a,
              nullptr};
    if constexpr (Direct) {
        // One block owns the page update and all its readers. Each of
        // the first G warps rotates a query. The next two append K and V.
        __shared__ __align__(16) B rotated[G * head];
        int warp = threadIdx.x / 32;
        const B* basis = norm.rotary + row.position * head;
        auto offset = base + row.position * head;
        if (warp < G) rotate_head(page.query + warp * head, norm.query, rotated + warp * head, basis);
        if (warp == G) rotate_head(src + (heads + group) * head, norm.key, keys + offset, basis);
        if (warp == G + 1) copy_value(src + (heads + map.heads + group) * head, values + offset);
        __syncthreads();
        page.query = rotated;
        page.result = out + (i * heads + a) * head;
    }
    if constexpr (Mma)
        mma_attention<G, Mma == 2>(page);
    else
        scalar_attention<G>(page);
}

template <int Span = Pages::size>
__device__ __forceinline__ void merge_pages(const Partial* input, B* out, const Row* rows, int heads,
                                            int splits, const int* active) {
    int i = blockIdx.x / heads, a = blockIdx.x % heads, t = threadIdx.x;
    if (active && i >= *active) return;
    if (rows[i].slot < 0) return;
    int count = rows[i].position / Span + 1;
    auto* states = input + i * splits * heads + a;
    float peak = -INFINITY;
    for (int j = t; j < count; j += 32)
        peak = fmaxf(peak, states[j * heads].peak);
#pragma unroll
    for (int d = 16; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    float x[4] = {}, z = 0;
    for (int j = 0; j < count; ++j) {
        const auto& state = states[j * heads];
        float f = __expf(state.peak - peak);
        z += f * state.sum;
#pragma unroll
        for (int d = 0; d < 4; ++d)
            x[d] += f * state.numerator[t + d * 32];
    }
#pragma unroll
    for (int d = 0; d < 4; ++d)
        out[(i * heads + a) * head + t + d * 32] = B(x[d] / z);
}

#include "verify_mma.cuh"
