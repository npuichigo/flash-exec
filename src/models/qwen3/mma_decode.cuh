// One CTA per physical page and a group of sibling queries. A warp owns two
// groups of 16 tokens. Permuting K and Q dimensions together makes every
// lane's vector loads contiguous. Transpose V in registers for the second
// matrix product, leaving the HND cache usable by either prefill library.
template <int G, bool Registers, bool Refine = false, class Block>
__device__ __forceinline__ void mma_attention(Block page) {
    static_assert(!Refine || Registers);
    using gpu::mma16;
    using gpu::transpose8;
    static_assert((G == 2 || G == 4 || G == 8) && Pages::size == 256 && head == 128);
    int t = threadIdx.x, warp = t / 32, r = t % 32 / 4, c = t % 4;
    int length = page.length;
    auto* q = page.data(r % G);
    auto read = [](const B* p) { return *reinterpret_cast<const uint4*>(p); };
    auto load = [&](const B* p, int token, int column) {
        return token < length ? read(p + token * head + column) : uint4{};
    };
    __shared__ float peaks[G][8], sums[G][8];
    __shared__ __align__(16) unsigned short weights[G][Registers ? 1 : 256];
    __shared__ float partial[8][G][130];
    float4 dot[2]{};
#pragma unroll
    for (int j = 0; j < head; j += 32) {
        int d = j + 8 * c;
        auto query = read(q + d);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            int token = warp * 32 + b * 16 + r;
            auto k0 = load(page.key, token, d);
            auto k1 = load(page.key, token + 8, d);
            mma16(dot[b], k0.x, k1.x, k0.y, k1.y, query.x, query.y);
            mma16(dot[b], k0.z, k1.z, k0.w, k1.w, query.z, query.w);
        }
    }
    float peak[G];
    uint2 fragments[2], rem[2];
    if constexpr (Registers) {
        // Each lane has two queries and four scores per query. Each
        // adjacent pair belongs to the same causal position. Short
        // query groups repeat across the eight columns of the MMA result.
        // Keep logits, maxima and weights in registers. A register
        // transpose produces B for the PV product without shared memory.
        int visible = page.visible(2 * c);
        float hi0 = -INFINITY, hi1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int p = warp * 32 + j * 16 + r;
            auto& x = dot[j];
            x.x = p < visible ? x.x * 0.088388347648f : -INFINITY;
            x.y = p < visible ? x.y * 0.088388347648f : -INFINITY;
            x.z = p + 8 < visible ? x.z * 0.088388347648f : -INFINITY;
            x.w = p + 8 < visible ? x.w * 0.088388347648f : -INFINITY;
            hi0 = fmaxf(hi0, fmaxf(x.x, x.z));
            hi1 = fmaxf(hi1, fmaxf(x.y, x.w));
        }
#pragma unroll
        for (int d = 4; d < 32; d *= 2) {
            hi0 = fmaxf(hi0, __shfl_xor_sync(0xffffffff, hi0, d));
            hi1 = fmaxf(hi1, __shfl_xor_sync(0xffffffff, hi1, d));
        }
        if (!r && c < G / 2) {
            peaks[2 * c][warp] = hi0;
            peaks[2 * c + 1][warp] = hi1;
        }
        // Fully masked warps contribute zero to the page reduction.
        if (warp * 32 >= visible) hi0 = hi1 = 0;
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
            // At higher precision, apply the BF16 rounding residual
            // to V in a second product without loading V again.
            if constexpr (Refine)
                rem[j] = {pair(a0 - float(B(a0)), a1 - float(B(a1))),
                          pair(b0 - float(B(b0)), b1 - float(B(b1)))};
        }
#pragma unroll
        for (int d = 4; d < 32; d *= 2) {
            s0 += __shfl_xor_sync(0xffffffff, s0, d);
            s1 += __shfl_xor_sync(0xffffffff, s1, d);
        }
        if (!r && c < G / 2) {
            sums[2 * c][warp] = s0;
            sums[2 * c + 1][warp] = s1;
        }
    } else {
        __shared__ float scores[G][256];
        if (c < G / 2) {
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
        float score[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            score[g] = t < length ? scores[g][t] * 0.088388347648f : -INFINITY;
            float p = score[g];
#pragma unroll
            for (int d = 16; d; d >>= 1)
                p = fmaxf(p, __shfl_xor_sync(0xffffffff, p, d));
            if (t % 32 == 0) peaks[g][warp] = p;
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
            auto* w = reinterpret_cast<const unsigned*>(weights[r % G] + start + 2 * c);
            w0 = w[0];
            w1 = w[4];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = j * 32 + c * 8;
            auto v0 = load(page.value, start + r, d);
            auto v1 = load(page.value, start + r + 8, d);
            auto product = [&](uint2 w) {
                mma16(acc[j * 2], transpose8(v0.x), transpose8(v0.y), transpose8(v1.x),
                      transpose8(v1.y), w.x, w.y);
                mma16(acc[j * 2 + 1], transpose8(v0.z), transpose8(v0.w), transpose8(v1.z),
                      transpose8(v1.w), w.x, w.y);
            };
            product({w0, w1});
            if constexpr (Refine) product(rem[b]);
        }
    }
    if (c < G / 2) {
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
    for (int h = 0; h < G; h += 2) {
        int g = h + t / head, d = t % head;
        if constexpr (Registers) {
            // Merge independent warp softmax states in FP32.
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
            page.store(g, d, y, total, top);
        } else {
            float y = 0, z = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                y += partial[j][g][d];
                z += sums[g][j];
            }
            page.store(g, d, y, z, peak[g]);
        }
    }
}
