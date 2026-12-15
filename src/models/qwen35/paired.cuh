#pragma once
#include "attention.cuh"
#include "cuda/attention/mma.cuh"

namespace flash::qwen35::paired {
using gpu::mma16;
using gpu::transpose8;

// One tile supplies a softmax numerator and two scalars per query.
// The draft and target calls are ordered on the same stream as sampling.
// Both can borrow the logits workspace until the next output projection.
struct alignas(16) TileState {
    float result[dim], peak, denominator;
};
constexpr int tile_warps = 4;
constexpr int tokens_per_tile = 32 * tile_warps;

inline int tile_count(int stride) {
    return (stride + tokens_per_tile - 1) / tokens_per_tile;
}

inline size_t elements_per_row(int stride) {
    static_assert(sizeof(TileState) % sizeof(B) == 0);
    return tile_count(stride) * heads * (sizeof(TileState) / sizeof(B));
}

// The two positions have four sibling queries per KV head. A warp computes
// 32 keys by eight queries, then 256 value channels by eight softmax rows.
__global__ void pair_attention(const B* input, const Row* rows, Cache kv, TileState* states) {
    static_assert(heads == 8 && kvheads == 2 && dim == 256);
    int t = threadIdx.x, warp = t / 32, r = t % 32 / 4, c = t % 4;
    int row = (blockIdx.y / kvheads) * 2, group = blockIdx.y % kvheads;
    Row first = rows[row];
    int start = blockIdx.x * tokens_per_tile;
    int length = first.position + 2 - start;
    if (first.position < 0 || length <= 0) return;
    // MMA computes K times Q transposed. Columns 0..3 select sibling
    // heads at the committed token, columns 4..7 at the proposed token.
    auto* query = input + (row + r / 4) * full_width + (group * 4 + r % 4) * dim * 2;
    size_t base = kv.base(first.slot, group) + start * dim;
    auto fetch = [&](const B* matrix, int index, int col) {
        return index < length ? *reinterpret_cast<const uint4*>(matrix + base + index * dim + col)
                              : uint4{};
    };
    float4 dot[2]{};
#pragma unroll
    for (int j = 0; j < dim; j += 32) {
        int col = j + 8 * c;
        auto q = *reinterpret_cast<const uint4*>(query + col);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            int p = warp * 32 + b * 16 + r;
            auto lo = fetch(kv.k, p, col);
            auto hi = fetch(kv.k, p + 8, col);
            mma16(dot[b], lo.x, hi.x, lo.y, hi.y, q.x, q.y);
            mma16(dot[b], lo.z, hi.z, lo.w, hi.w, q.z, q.w);
        }
    }
    // A lane holds two sibling heads of one position. The first position
    // must not attend to the candidate even though both keys are resident.
    int visible = length - (c < 2);
    float hi0 = -CUDART_INF_F, hi1 = -CUDART_INF_F;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        int p = warp * 32 + b * 16 + r;
        auto& x = dot[b];
        x.x = p < visible ? x.x * (1.f / 16) : -CUDART_INF_F;
        x.y = p < visible ? x.y * (1.f / 16) : -CUDART_INF_F;
        x.z = p + 8 < visible ? x.z * (1.f / 16) : -CUDART_INF_F;
        x.w = p + 8 < visible ? x.w * (1.f / 16) : -CUDART_INF_F;
        hi0 = fmaxf(hi0, fmaxf(x.x, x.z));
        hi1 = fmaxf(hi1, fmaxf(x.y, x.w));
    }
#pragma unroll
    for (int k = 4; k < 32; k *= 2) {
        hi0 = fmaxf(hi0, __shfl_xor_sync(0xffffffff, hi0, k));
        hi1 = fmaxf(hi1, __shfl_xor_sync(0xffffffff, hi1, k));
    }
    __shared__ float peak[tile_warps][8], den[tile_warps][8];
    if (!r) {
        peak[warp][c * 2] = hi0;
        peak[warp][c * 2 + 1] = hi1;
    }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < tile_warps; ++w) {
        hi0 = fmaxf(hi0, peak[w][2 * c]);
        hi1 = fmaxf(hi1, peak[w][2 * c + 1]);
    }
    // At a tile boundary only the second query may see this tile.
    // A finite origin keeps the fully masked query's numerator zero.
    if (visible <= 0) hi0 = hi1 = 0;
    float sum0 = 0, sum1 = 0;
    uint2 fragments[2], rem[2];
    auto pair = [](float a, float b) {
        unsigned lo = __bfloat16_as_ushort(B(a)), hi = __bfloat16_as_ushort(B(b));
        return transpose8(lo | (hi << 16));
    };
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        auto x = dot[j];
        float a0 = __expf(x.x - hi0), a1 = __expf(x.y - hi1);
        float b0 = __expf(x.z - hi0), b1 = __expf(x.w - hi1);
        sum0 += a0 + b0;
        sum1 += a1 + b1;
        fragments[j] = {pair(a0, a1), pair(b0, b1)};
        // Split the FP32 weight into two BF16 terms. Applying both to V
        // recovers most of the bits lost to rounding without rereading V.
        rem[j] = {pair(a0 - float(B(a0)), a1 - float(B(a1))),
                  pair(b0 - float(B(b0)), b1 - float(B(b1)))};
    }
#pragma unroll
    for (int k = 4; k < 32; k *= 2) {
        sum0 += __shfl_xor_sync(0xffffffff, sum0, k);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, k);
    }
    if (!r) {
        den[warp][c * 2] = sum0;
        den[warp][c * 2 + 1] = sum1;
    }
    // The second product uses transposed V fragments. Accumulate in
    // FP32, then undo the lane permutation before combining warps.
    float4 acc[dim / 16]{};
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        int p = warp * 32 + b * 16 + r;
        auto w = fragments[b];
#pragma unroll
        for (int j = 0; j < dim / 32; ++j) {
            int col = 32 * j + 8 * c;
            auto lo = fetch(kv.v, p, col), hi = fetch(kv.v, p + 8, col);
            auto mult = [&](uint2 a) {
                mma16(acc[2 * j], transpose8(lo.x), transpose8(lo.y), transpose8(hi.x),
                      transpose8(hi.y), a.x, a.y);
                mma16(acc[2 * j + 1], transpose8(lo.z), transpose8(lo.w), transpose8(hi.z),
                      transpose8(hi.w), a.x, a.y);
            };
            mult(w);
            mult(rem[b]);
        }
    }
    // Offset adjacent heads by two banks for the paired stores.
    __shared__ float partial[tile_warps][8][dim + 2];
#pragma unroll
    for (int j = 0; j < dim / 16; ++j) {
        int col = j / 2 * 32 + j % 2 * 4 + r / 2 * 8 + r % 2;
        partial[warp][2 * c][col] = acc[j].x;
        partial[warp][2 * c + 1][col] = acc[j].y;
        partial[warp][2 * c][col + 2] = acc[j].z;
        partial[warp][2 * c + 1][col + 2] = acc[j].w;
    }
    __syncthreads();
    auto state = [&](int g) -> TileState& {
        int h = (row + g / 4) * heads + group * 4 + g % 4;
        return states[h * gridDim.x + blockIdx.x];
    };
    if (!warp && !r) {
        int g = 2 * c;
        auto& a = state(g);
        auto& b = state(g + 1);
        float total0 = 0, total1 = 0;
#pragma unroll
        for (int w = 0; w < tile_warps; ++w) {
            total0 += den[w][g];
            total1 += den[w][g + 1];
        }
        a.peak = hi0;
        b.peak = hi1;
        a.denominator = total0;
        b.denominator = total1;
    }
#pragma unroll
    for (int i = 0; i < 8 * dim / (tile_warps * 32); ++i) {
        int idx = i * (tile_warps * 32) + t;
        int g = idx / dim, col = idx % dim;
        float y = 0;
#pragma unroll
        for (int w = 0; w < tile_warps; ++w)
            y += partial[w][g][col];
        state(g).result[col] = y;
    }
}

__global__ void reduce_pair(const B* input, const Row* rows, const TileState* states, int stride,
                            B* output) {
    int t = threadIdx.x, i = blockIdx.x, row = i / heads, head = i % heads;
    Row r = rows[row];
    if (r.position < 0) {
        output[i * dim + t] = B(0.f);
        return;
    }
    auto* part = states + i * stride;
    // Count tiles for this position separately. The bonus token may
    // start the next tile while the first token still ends this one.
    int count = r.position / tokens_per_tile + 1;
    float peak = part[0].peak;
    for (int k = 1; k < count; ++k)
        peak = fmaxf(peak, part[k].peak);
    float x = 0, den = 0;
    for (int k = 0; k < count; ++k) {
        float scale = __expf(part[k].peak - peak);
        den += scale * part[k].denominator;
        x += scale * part[k].result[t];
    }
    float gate = sigmoid(input[row * full_width + head * 2 * dim + dim + t]);
    output[i * dim + t] = B(x / den * gate);
}

inline void launch(const B* input, const Row* rows, Cache kv, int n, B* workspace, B* output,
                   cudaStream_t stream) {
    int tiles = tile_count(kv.stride);
    auto* partial = reinterpret_cast<TileState*>(workspace);
    pair_attention<<<dim3(tiles, n / 2 * kvheads), 32 * tile_warps, 0, stream>>>(input, rows, kv,
                                                                                 partial);
    reduce_pair<<<n * heads, dim, 0, stream>>>(input, rows, partial, tiles, output);
}

} // namespace flash::qwen35::paired
