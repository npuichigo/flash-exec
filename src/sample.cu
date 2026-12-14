#include "sample.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <curand_kernel.h>

namespace flash::sampling {
namespace {
using B = __nv_bfloat16;
constexpr int threads = 256, items = tile / threads;
using Sort = cub::BlockRadixSort<B, threads, items, int>;

// Every global top-20 item must be in its tile's top 20. Preserve original
// column order for equal BF16 keys in both stable radix sorts. Only the
// survivors cross a kernel boundary and participate in FP32 softmax.
template <bool merge>
__global__ void select20(const B* logits, int n, int vocab, Sampling config, Candidate* scratch,
                         const Row* rows, const int* selected, int* result, int* feedback) {
    __shared__ Sort::TempStorage storage;
    const int t = threadIdx.x;
    const int row = merge ? blockIdx.x : blockIdx.y;
    const int width = candidates(vocab);
    auto* candidates_for_row = scratch + size_t(row) * width;
    const int start = (merge ? 0 : int(blockIdx.x) * tile) + t * items;
    B scores[items];
    int ids[items];
    if constexpr (merge) {
#pragma unroll
        for (int i = 0; i < items; ++i) {
            auto v = start + i < width ? candidates_for_row[start + i] : Candidate{-INFINITY, -1};
            scores[i] = B(v.score);
            ids[i] = v.id;
        }
    } else {
        const B* base = logits + size_t(row) * vocab;
        if (start + items <= vocab && vocab % items == 0) {
            static_assert(items * sizeof(B) == sizeof(uint4));
            alignas(16) B packed[items];
            *reinterpret_cast<uint4*>(packed) = *reinterpret_cast<const uint4*>(base + start);
#pragma unroll
            for (int i = 0; i < items; ++i)
                scores[i] = packed[i];
        } else {
#pragma unroll
            for (int i = 0; i < items; ++i)
                scores[i] = start + i < vocab ? base[start + i] : B(-INFINITY);
        }
#pragma unroll
        for (int i = 0; i < items; ++i)
            ids[i] = start + i;
    }
    Sort(storage).SortDescendingBlockedToStriped(scores, ids);
    if constexpr (!merge) {
        if (t < top) candidates_for_row[blockIdx.x * top + t] = {float(scores[0]), ids[0]};
    } else {
        if (t >= 32) return;
        const float peak = __shfl_sync(0xffffffff, float(scores[0]), 0);
        const float mass = t < top ? expf((float(scores[0]) - peak) / config.temperature) : 0.f;
        float prefix = mass;
#pragma unroll
        for (int d = 1; d <= 16; d *= 2) {
            const float preceding = __shfl_up_sync(0xffffffff, prefix, d);
            if (t >= d) prefix += preceding;
        }
        const float total = __shfl_sync(0xffffffff, prefix, top - 1);
        const unsigned cut = __ballot_sync(0xffffffff, t < top && prefix >= config.top_p * total);
        const int last = cut ? __ffs(cut) - 1 : top - 1;
        const float retained = __shfl_sync(0xffffffff, prefix, last);
        const Row state = rows[selected[row]];
        float u = 0.f;
        if (t == 0) {
            // Neither the scheduling order, graph bucket nor physical KV
            // slot enters the Philox counter. Discarded lookahead is harmless.
            curandStatePhilox4_32_10_t rng;
            curand_init(config.seed, unsigned(selected[n + row]), unsigned(state.position), &rng);
            u = curand_uniform(&rng);
        }
        const float target = __shfl_sync(0xffffffff, u, 0) * retained;
        const unsigned hit = __ballot_sync(0xffffffff, t <= last && prefix >= target);
        const int chosen = hit ? __ffs(hit) - 1 : last;
        const int id = __shfl_sync(0xffffffff, ids[0], chosen);
        if (t == 0) {
            result[selected[-1] + row] = id;
            if (state.slot >= 0) feedback[state.slot] = id;
        }
    }
}
} // namespace

cudaError_t launch(const B* logits, int n, int vocab, Sampling config, Candidate* scratch,
                   const Row* rows, const int* selected, int* result, int* feedback,
                   cudaStream_t stream) {
    if (n <= 0 || vocab < top || candidates(vocab) > tile || !(config.temperature > 0.f) ||
        !(config.top_p > 0.f && config.top_p <= 1.f))
        return cudaErrorInvalidValue;
    dim3 grid((vocab + tile - 1) / tile, n);
    select20<false><<<grid, threads, 0, stream>>>(logits, n, vocab, config, scratch, rows, selected,
                                                  result, feedback);
    if (auto rc = cudaGetLastError(); rc != cudaSuccess) return rc;
    select20<true><<<n, threads, 0, stream>>>(logits, n, vocab, config, scratch, rows, selected, result,
                                              feedback);
    return cudaGetLastError();
}
} // namespace flash::sampling
