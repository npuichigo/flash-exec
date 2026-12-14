// One CTA per physical page and four sibling queries. A warp owns two
// groups of 16 tokens. Permuting K and Q dimensions together makes every
// lane's vector loads contiguous. Transpose V in registers for the second
// matrix product, leaving the HND cache usable by either prefill library.
__device__ __forceinline__ unsigned transpose8(unsigned x) {
    unsigned y;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

__device__ __forceinline__ void mma16(float4& c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                      unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool Registers>
__device__ __forceinline__ void decode_mma4(const B* qkv, const B* keys, const B* values,
                                            Partial* output, const Row* rows, KVMap map, int heads,
                                            int splits, const int* active) {
    static_assert(Pages::size == 256 && head == 128);
    int shard = blockIdx.x / (heads / 4);
    int i = shard / splits, tile = shard % splits, a = blockIdx.x % (heads / 4) * 4;
    if (active && i >= *active) return;
    auto row = rows[i];
    int length = min(Pages::size, row.position + 1 - tile * Pages::size);
    if (row.slot < 0 || length <= 0) return;
    int t = threadIdx.x, warp = t / 32, r = t % 32 / 4, c = t % 4;
    auto offset = map.base(row.slot, tile, a / (heads / map.heads));
    auto* q = qkv + (i * (heads + 2 * map.heads) + a + r % 4) * head;
    auto read = [](const B* p) { return *reinterpret_cast<const uint4*>(p); };
    auto load = [&](const B* p, int token, int column) {
        return token < length ? read(p + offset + token * head + column) : uint4{};
    };
    __shared__ float peaks[4][8], sums[4][8];
    __shared__ __align__(16) unsigned short weights[4][Registers ? 1 : 256];
    __shared__ float partial[8][4][130];
    float4 dot[2]{};
#pragma unroll
    for (int j = 0; j < head; j += 32) {
        int d = j + 8 * c;
        auto query = read(q + d);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            int token = warp * 32 + b * 16 + r;
            auto k0 = load(keys, token, d);
            auto k1 = load(keys, token + 8, d);
            mma16(dot[b], k0.x, k1.x, k0.y, k1.y, query.x, query.y);
            mma16(dot[b], k0.z, k1.z, k0.w, k1.w, query.z, query.w);
        }
    }
    float peak[4];
    uint2 fragments[2];
    if constexpr (Registers) {
        // Each lane has two queries and four scores per query. The two
        // columns for each head are duplicated in the 8-wide MMA result.
        // Keep logits, maxima and weights in registers. A register
        // transpose produces B for the PV product without shared memory.
        float hi0 = -INFINITY, hi1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int p = warp * 32 + j * 16 + r;
            auto& x = dot[j];
            x.x = p < length ? x.x * 0.088388347648f : -INFINITY;
            x.y = p < length ? x.y * 0.088388347648f : -INFINITY;
            x.z = p + 8 < length ? x.z * 0.088388347648f : -INFINITY;
            x.w = p + 8 < length ? x.w * 0.088388347648f : -INFINITY;
            hi0 = fmaxf(hi0, fmaxf(x.x, x.z));
            hi1 = fmaxf(hi1, fmaxf(x.y, x.w));
        }
#pragma unroll
        for (int d = 4; d < 32; d *= 2) {
            hi0 = fmaxf(hi0, __shfl_xor_sync(0xffffffff, hi0, d));
            hi1 = fmaxf(hi1, __shfl_xor_sync(0xffffffff, hi1, d));
        }
        if (!r && c < 2) {
            peaks[2 * c][warp] = hi0;
            peaks[2 * c + 1][warp] = hi1;
        }
        // Fully masked warps contribute zero to the page reduction.
        if (warp * 32 >= length) hi0 = hi1 = 0;
        float s0 = 0, s1 = 0;
        auto pair = [](float x, float y) {
            unsigned lo = __bfloat16_as_ushort(B(x)), hi = __bfloat16_as_ushort(B(y));
            return transpose8(lo | (hi << 16));
        };
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            auto x = dot[j];
            float a0 = __expf(x.x - hi0), a1 = __expf(x.y - hi1);
            float b0 = __expf(x.z - hi0), b1 = __expf(x.w - hi1);
            s0 += a0 + b0;
            s1 += a1 + b1;
            fragments[j] = {pair(a0, a1), pair(b0, b1)};
        }
#pragma unroll
        for (int d = 4; d < 32; d *= 2) {
            s0 += __shfl_xor_sync(0xffffffff, s0, d);
            s1 += __shfl_xor_sync(0xffffffff, s1, d);
        }
        if (!r && c < 2) {
            sums[2 * c][warp] = s0;
            sums[2 * c + 1][warp] = s1;
        }
    } else {
        __shared__ float scores[4][256];
        if (c < 2) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                int p = warp * 32 + b * 16 + r;
                scores[2 * c][p] = dot[b].x;
                scores[2 * c + 1][p] = dot[b].y;
                scores[2 * c][p + 8] = dot[b].z;
                scores[2 * c + 1][p + 8] = dot[b].w;
            }
        }
        __syncthreads();
        float score[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            score[g] = t < length ? scores[g][t] * 0.088388347648f : -INFINITY;
            float p = score[g];
#pragma unroll
            for (int d = 16; d; d >>= 1)
                p = fmaxf(p, __shfl_xor_sync(0xffffffff, p, d));
            if (t % 32 == 0) peaks[g][warp] = p;
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float p = peaks[g][t % 8];
#pragma unroll
            for (int d = 4; d; d >>= 1)
                p = fmaxf(p, __shfl_xor_sync(0xffffffff, p, d));
            peak[g] = p;
            float w = __expf(score[g] - p);
            weights[g][t] = __bfloat16_as_ushort(B(w));
            float sum = sum_warp(w);
            if (t % 32 == 0) sums[g][warp] = sum;
        }
        __syncthreads();
    }
    // FP32 accumulators with BF16 attention probabilities. The same
    // softmax denominator and inter-page merge as the scalar path.
    float4 acc[8]{};
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        int start = warp * 32 + b * 16;
        unsigned w0, w1;
        if constexpr (Registers) {
            w0 = fragments[b].x;
            w1 = fragments[b].y;
        } else {
            auto* w = reinterpret_cast<const unsigned*>(weights[r % 4] + start + 2 * c);
            w0 = w[0];
            w1 = w[4];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = j * 32 + c * 8;
            auto v0 = load(values, start + r, d);
            auto v1 = load(values, start + r + 8, d);
            mma16(acc[j * 2], transpose8(v0.x), transpose8(v0.y), transpose8(v1.x), transpose8(v1.y),
                  w0, w1);
            mma16(acc[j * 2 + 1], transpose8(v0.z), transpose8(v0.w), transpose8(v1.z),
                  transpose8(v1.w), w0, w1);
        }
    }
    if (c < 2) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = j / 2 * 32 + j % 2 * 4 + r / 2 * 8 + r % 2;
            partial[warp][2 * c][d] = acc[j].x;
            partial[warp][2 * c + 1][d] = acc[j].y;
            partial[warp][2 * c][d + 2] = acc[j].z;
            partial[warp][2 * c + 1][d + 2] = acc[j].w;
        }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 4; h += 2) {
        int g = h + t / head, d = t % head;
        auto& dst = output[shard * heads + a + g];
        if constexpr (Registers) {
            // One barrier in total. Merge independent warp softmax states
            // in FP32, then merge the pages of each request as usual.
            float p = peaks[g][t % 8], top = p;
#pragma unroll
            for (int j = 1; j < 8; j *= 2)
                top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, j));
            float weight = __expf(p - top);
            float total = sums[g][t % 8] * weight, y = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                y += partial[j][g][d] * __shfl_sync(0xffffffff, weight, j, 8);
#pragma unroll
            for (int j = 1; j < 8; j *= 2)
                total += __shfl_xor_sync(0xffffffff, total, j);
            dst.numerator[d] = y;
            if (!d) {
                dst.sum = total;
                dst.peak = top;
            }
        } else {
            float y = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                y += partial[j][g][d];
            dst.numerator[d] = y;
            if (!d) {
                float sum = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    sum += sums[g][j];
                dst.sum = sum;
                dst.peak = peak[g];
            }
        }
    }
}
