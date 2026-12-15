// Incremental Qwen2.5-Omni attention on the slot table used by the prompt graphs.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace {
using BF = __nv_bfloat16;
using Index = std::int64_t;

struct alignas(16) Vector {
    __nv_bfloat162 pair[4];
};

// Preserve the BF16 products and the BF16 sum in the checkpoint's rotate_half.
template <int Dim> __device__ BF rotary(const BF* row, int i, BF cosine, BF sine) {
    BF x = __hmul_rn(row[i], cosine);
    BF y = __hmul_rn(row[i ^ (Dim / 2)], sine);
    return i < Dim / 2 ? __hsub(x, y) : __hadd(x, y);
}

// One block owns a query head. Every head reads the current K/V from
// the projections. Just one head per group writes them to the cache.
// Thus another block never has to wait for an append in this launch.
template <int Dim, int Group>
__global__ void attend(const BF* queries, const BF* keys, const BF* values, const BF* cosine,
                       const BF* sine, BF* cache_k, BF* cache_v, const Index* slots, const Index* rows,
                       const Index* starts, BF* output, int capacity) {
    constexpr int lanes = Dim / 8, parts = 256 / lanes;
    const int head = blockIdx.x, row = blockIdx.y, kv = head / Group;
    const int t = threadIdx.x, part = t / lanes, lane = t % lanes;
    const unsigned mask = ((1u << lanes) - 1) << (t % 32 - lane);

    // The batch driver supplies distinct live slots and private padding slots.
    // A generated row includes the prompt and excludes future cache columns.
    const int slot = int(slots[row]), last = int(rows[row]), first = int(starts[slot]);
    const auto base = (size_t(slot) * capacity * 2 + kv) * Dim;
    cache_k += base;
    cache_v += base;
    const int offset = (row * 2 * Group + head) * Dim;
    queries += offset;
    keys += (row * 2 + kv) * Dim;
    values += (row * 2 + kv) * Dim;

    __shared__ __align__(16) BF tile[3][Dim];
    if (t < Dim) {
        // Both halves use the same time, height and width sections.
        // Talker uses (16, 16, 0), Thinker uses (16, 24, 24).
        int d = t % (Dim / 2);
        int axis = d < 16 ? 0 : (d < 40 ? 1 : 2);
        int i = (axis * gridDim.y + row) * Dim + t;
        BF cs = cosine[i], sn = sine[i];
        tile[0][t] = rotary<Dim>(queries, t, cs, sn);
        BF k = rotary<Dim>(keys, t, cs, sn);
        tile[1][t] = k;
        tile[2][t] = values[t];
        if (head % Group == 0) {
            cache_k[last * 2 * Dim + t] = k;
            cache_v[last * 2 * Dim + t] = values[t];
        }
    }
    __syncthreads();

    // A subgroup streams one stripe of visible history, keeping the
    // unnormalized weighted sum and stable softmax statistics in FP32.
    auto q = reinterpret_cast<const Vector*>(tile[0])[lane];
    float peak = -CUDART_INF_F, sum = 0;
    float acc[8] = {};
    for (int p = first + part; p <= last; p += parts) {
        const BF* a = p == last ? tile[1] : cache_k + p * 2 * Dim;
        const BF* b = p == last ? tile[2] : cache_v + p * 2 * Dim;
        auto k = reinterpret_cast<const Vector*>(a)[lane];
        auto v = reinterpret_cast<const Vector*>(b)[lane];
        float score = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto u = __bfloat1622float2(q.pair[j]);
            auto z = __bfloat1622float2(k.pair[j]);
            score = fmaf(u.y, z.y, fmaf(u.x, z.x, score));
        }
#pragma unroll
        for (int step = lanes / 2; step; step /= 2)
            score += __shfl_xor_sync(mask, score, step, lanes);
        score *= Dim == 64 ? 0.125f : 0.088388347648f;
        float next = fmaxf(peak, score);
        float scale = __expf(peak - next), weight = __expf(score - next);
        sum = fmaf(sum, scale, weight);
        peak = next;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto z = __bfloat1622float2(v.pair[j]);
            acc[2 * j] = fmaf(z.x, weight, acc[2 * j] * scale);
            acc[2 * j + 1] = fmaf(z.y, weight, acc[2 * j + 1] * scale);
        }
    }

    // Transpose each stripe for a bank-friendly reduction across stripes.
    // Empty stripes have zero mass. At least the current key is visible.
    __shared__ float partial[parts][Dim], maxima[parts], weights[parts];
    if (lane == 0) {
        maxima[part] = peak;
        weights[part] = sum;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
        partial[part][lane + lanes * j] = acc[j];
    __syncthreads();
    if (t < 32) {
        float local = t < parts ? maxima[t] : -CUDART_INF_F;
        float global = local;
#pragma unroll
        for (int j = 16; j; j /= 2)
            global = fmaxf(global, __shfl_xor_sync(0xffffffffu, global, j));
        float scale = __expf(local - global);
        float total = t < parts ? weights[t] * scale : 0;
#pragma unroll
        for (int j = 16; j; j /= 2)
            total += __shfl_xor_sync(0xffffffffu, total, j);
        if (t < parts) weights[t] = scale / total;
    }
    __syncthreads();
    if (t < Dim) {
        float y = 0;
#pragma unroll
        for (int j = 0; j < parts; ++j)
            y = fmaf(partial[j][t], weights[j], y);
        output[offset + t % lanes * 8 + t / lanes] = __float2bfloat16(y);
    }
}

// The next layer consumes both the BF16 residual and its normalized
// copy. Accumulate the RMS in FP32 and round before multiplying by gain.
template <int Width, int Threads>
__global__ void add_norm(const BF* x, const BF* change, const BF* gain, BF* residual, BF* normalized,
                         float epsilon) {
    constexpr int cols = Width / Threads;
    static_assert(Width % Threads == 0);
    int t = threadIdx.x, at = blockIdx.x * Width + t;
    float data[cols], total = 0;
#pragma unroll
    for (int j = 0; j < cols; ++j) {
        BF v = __hadd(x[at + j * Threads], change[at + j * Threads]);
        residual[at + j * Threads] = v;
        data[j] = __bfloat162float(v);
        total = fmaf(data[j], data[j], total);
    }
#pragma unroll
    for (int j = 16; j; j /= 2)
        total += __shfl_xor_sync(0xffffffffu, total, j);
    __shared__ float sums[Threads / 32];
    if (t % 32 == 0) sums[t / 32] = total;
    __syncthreads();
    total = t % 32 < Threads / 32 ? sums[t % 32] : 0.f;
#pragma unroll
    for (int j = Threads / 64; j; j /= 2)
        total += __shfl_xor_sync(0xffffffffu, total, j);
    float factor = rsqrtf(__shfl_sync(0xffffffffu, total, 0) / Width + epsilon);
#pragma unroll
    for (int j = 0; j < cols; ++j)
        normalized[at + j * Threads] =
            __hmul_rn(gain[t + j * Threads], __float2bfloat16(data[j] * factor));
}
} // namespace

extern "C" int flash_omni_decode(const BF* q, const BF* k, const BF* v, const BF* cosine,
                                 const BF* sine, BF* cache_k, BF* cache_v, const Index* slots,
                                 const Index* rows, const Index* starts, BF* out, int count,
                                 int capacity, int dim, cudaStream_t stream) {
    if (count < 1 || count > 64 || capacity < 1 || capacity > 32768) return int(cudaErrorInvalidValue);
    if (dim == 64)
        attend<64, 7><<<dim3(14, count), 256, 0, stream>>>(q, k, v, cosine, sine, cache_k, cache_v,
                                                           slots, rows, starts, out, capacity);
    else if (dim == 128)
        attend<128, 8><<<dim3(16, count), 256, 0, stream>>>(q, k, v, cosine, sine, cache_k, cache_v,
                                                            slots, rows, starts, out, capacity);
    else
        return int(cudaErrorInvalidValue);
    return int(cudaGetLastError());
}

extern "C" int flash_omni_add_norm(const BF* x, const BF* change, const BF* gain, BF* residual,
                                   BF* normalized, int rows, int width, float epsilon,
                                   cudaStream_t stream) {
    if (rows < 1 || rows > 64 || !(epsilon > 0)) return int(cudaErrorInvalidValue);
    if (width == 896)
        add_norm<896, 128><<<rows, 128, 0, stream>>>(x, change, gain, residual, normalized, epsilon);
    else if (width == 2048)
        add_norm<2048, 256><<<rows, 256, 0, stream>>>(x, change, gain, residual, normalized, epsilon);
    else
        return int(cudaErrorInvalidValue);
    return int(cudaGetLastError());
}
