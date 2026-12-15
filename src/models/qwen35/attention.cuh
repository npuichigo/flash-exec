#pragma once
#include "model.cuh"

namespace flash::qwen35 {
struct Cache {
    B* k;
    B* v;
    int stride;
    __device__ size_t base(int slot, int head) const {
        return (size_t(slot) * kvheads + head) * stride * dim;
    }
};
__global__ void prepare_attention(B* input, const Row* rows, Layer w, Cache cache) {
    int row = blockIdx.x / (heads + kvheads), head = blockIdx.x % (heads + kvheads);
    int t = threadIdx.x;
    Row r = rows[row];
    if (r.position < 0) return;
    bool query = head < heads;
    B* qkv = input + row * full_width;
    B* a = qkv + (query ? head * dim * 2 : 2 * values + (head - heads) * dim);
    float x = a[t];
    float inv = rsqrtf(block_sum<dim>(x * x) / dim + eps);
    x *= inv * (1.f + float((query ? w.qnorm : w.knorm)[t]));
    __shared__ float tmp[rotary];
    if (t < rotary) tmp[t] = x;
    __syncthreads();
    if (t < rotary) {
        int j = t % (rotary / 2);
        float angle = float(r.position) * __expf(-16.11809565095832f * float(j) / (rotary / 2));
        float sn, cs;
        __sincosf(angle, &sn, &cs);
        x = x * cs + (t < rotary / 2 ? -sn : sn) * tmp[t ^ (rotary / 2)];
    }
    if (query)
        a[t] = B(x);
    else {
        size_t offset = cache.base(r.slot, head - heads) + r.position * dim + t;
        cache.k[offset] = B(x);
        cache.v[offset] = a[t + kvheads * dim];
    }
}

template <int limit> __global__ void attend(const B* input, const Row* rows, Cache cache, B* output) {
    constexpr int warps = 8;
    int row = blockIdx.x / heads, head = blockIdx.x % heads;
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    Row r = rows[row];
    auto out = output + row * values + head * dim;
    if (r.position < 0) {
        out[t] = B(0.f);
        return;
    }
    const B* query = input + row * full_width + head * 2 * dim;
    int offset = 8 * lane;
    Eight q = load(query + offset);
    size_t base = cache.base(r.slot, head / (heads / kvheads));
    __shared__ float scores[limit];
    __shared__ float partial[warps][dim];
    __shared__ float top[warps];
    float mx = -CUDART_INF_F;
    for (int j = warp; j <= r.position; j += warps) {
        Eight k = load(cache.k + base + j * dim + offset);
        float s = 0;
#pragma unroll
        for (int u = 0; u < 8; ++u)
            s = fmaf(float(q.x[u]), float(k.x[u]), s);
        s = sum(s) * (1.f / 16.f);
        if (!lane) scores[j] = s;
        mx = fmaxf(mx, s);
    }
    if (!lane) top[warp] = mx;
    __syncthreads();
    mx = lane < warps ? top[lane] : -CUDART_INF_F;
#pragma unroll
    for (int k = 16; k; k >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, k));
    float accum[8] = {};
    float total = 0;
    for (int j = warp; j <= r.position; j += warps) {
        float weight = __expf(scores[j] - mx);
        total += weight;
        Eight val = load(cache.v + base + j * dim + offset);
#pragma unroll
        for (int u = 0; u < 8; ++u)
            accum[u] = fmaf(weight, float(val.x[u]), accum[u]);
    }
    // The first warp may still be reading top while another has no values.
    __syncthreads();
    if (!lane) top[warp] = total;
#pragma unroll
    for (int u = 0; u < 8; ++u)
        partial[warp][offset + u] = accum[u];
    __syncthreads();
    float num = 0, den = 0;
#pragma unroll
    for (int k = 0; k < warps; k++) {
        num += partial[k][t];
        den += top[k];
    }
    out[t] = B((num / den) * sigmoid(query[dim + t]));
}
} // namespace flash::qwen35
