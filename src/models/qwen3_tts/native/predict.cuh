#pragma once
#include "runtime.cuh"
#include "../../../speech/graph.hpp"
#include <cub/block/block_radix_sort.cuh>
#include <math_constants.h>
#include <type_traits>

namespace flash::qwen3_tts::native {

struct Sequence {
    int *length, *frame;
    int *words, *codec;
    int* codes;
    I64* token;
    float* draws;
    unsigned char* seen;
    int capacity, limit;
    const speech::Route* routes;
    I64* results;

    __device__ int slot(int lane) const { return routes ? int(routes[lane].slot) : 0; }
    __host__ __device__ Sequence at(int slot) const {
        int offset = slot * (2 * capacity + 1);
        return {length + offset,
                frame + slot,
                words + offset,
                codec + offset,
                codes + slot * limit * 16,
                token + slot,
                draws + slot * (limit + 1) * 16,
                seen + slot * 3072,
                capacity,
                limit,
                routes,
                results};
    }
};

__global__ void text_features(const BF* table, Sequence seq, BF* out) {
    int r = blockIdx.x;
    seq = seq.at(seq.slot(blockIdx.y));
    out += blockIdx.y * gridDim.x * 2048;
    int token = r < *seq.length ? seq.words[r] : 151671;
    for (int j = threadIdx.x; j < 2048; j += blockDim.x)
        out[r * 2048 + j] = table[token * 2048 + j];
}

__global__ void text_act(BF* values, const BF* bias) {
    for (int j = threadIdx.x; j < 2048; j += blockDim.x) {
        BF& x = values[blockIdx.x * 2048 + j];
        x = bf(silu(f32(bf(f32(x) + f32(bias[j])))));
    }
}

__global__ void prompt(Sequence seq, const BF* table, const BF* projected, BF* out, BF* pad,
                       const BF* bias, bool packed) {
    int slot = seq.slot(blockIdx.y);
    seq = seq.at(slot);
    pad += slot * 1024;
    int row = blockIdx.x, n = *seq.length;
    if (packed && row >= n) return;
    projected += blockIdx.y * gridDim.x * 1024;
    int start = packed ? int(seq.routes[blockIdx.y].end) - n : blockIdx.y * gridDim.x;
    out += start * 1024;
    for (int j = threadIdx.x; j < 1024; j += blockDim.x) {
        int at = row * 1024 + j;
        BF x = bf(f32(projected[at]) + f32(bias[j]));
        if (row == n - 1) pad[j] = x;
        if (row >= 3 && row < n) x = bf(f32(x) + f32(table[seq.codec[row - 3] * 1024 + j]));
        out[at] = x;
    }
}

__global__ void start_frame(Sequence seq, const BF* hidden, const BF* table, BF* x, float* accum) {
    int slot = seq.slot(blockIdx.x);
    seq = seq.at(slot);
    x += blockIdx.x * 2048;
    hidden += slot * 1024;
    accum += blockIdx.x * 1024;
    int code = int(*seq.token);
    if (threadIdx.x == 0) seq.codes[*seq.frame * 16] = code;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        BF first = table[code * 1024 + i];
        x[i] = hidden[i];
        x[1024 + i] = first;
        accum[i] = f32(first);
    }
}

struct Feedback {
    const BF* table;
    BF* x;
    float* accum;
    const BF* pad;

    // Feed the next residual predictor directly. The final code completes
    // the sum of all sixteen embeddings for the next main Talker step.
    __device__ void embed(int code, int column) const {
        for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
            BF word = table[code * 1024 + i];
            float next = accum[i] + f32(word);
            accum[i] = next;
            x[i] = column == 15 ? bf(f32(bf(next)) + f32(pad[i])) : word;
        }
    }
};

// Rank one 2048-entry codebook per block. The Talker additionally allows
// EOS, except at the first two positions. Random draws are indexed by
// (frame, codebook) so graph replay and the host see the same sequence.
template <bool Sample, bool Residual>
__global__ void select_code(const BF* scores, Sequence seq, int column, bool advance, Feedback next,
                            int packed_slots) {
    if constexpr (!Residual) {
        if (packed_slots) {
            if (seq.slot(blockIdx.x) >= packed_slots) return;
            advance = seq.routes[blockIdx.x].begin != 0;
        }
    }
    // Predictor scores already fit in BF16. Only the main codebook needs
    // the extra EOS slot and FP32 keys for the repetition penalty.
    using Key = std::conditional_t<Residual, BF, float>;
    constexpr int items = Residual ? 8 : 9;
    using Sort = cub::BlockRadixSort<Key, 256, items, int>;
    __shared__ typename Sort::TempStorage sort;
    __shared__ float peak, prob[50];
    __shared__ int ids[50], chosen;
    int slot = seq.slot(blockIdx.x);
    seq = seq.at(slot);
    scores += blockIdx.x * (Residual ? 2048 : 2151);
    int frame = *seq.frame + int(advance);
    Key keys[items];
    int indices[items];
#pragma unroll
    for (int j = 0; j < items; ++j) {
        int id = j * 256 + threadIdx.x;
        if constexpr (Residual)
            keys[j] = scores[id];
        else if (id < 2048 || (id == 2150 && frame >= 2)) {
            float x = f32(scores[id]);
            keys[j] = seq.seen[id] ? (x < 0 ? x * 1.05f : x / 1.05f) : x;
        } else
            keys[j] = -CUDART_INF_F;
        indices[j] = id;
    }
    Sort(sort).SortDescendingBlockedToStriped(keys, indices);
    if (threadIdx.x < 50) ids[threadIdx.x] = indices[0];
    if constexpr (Sample) {
        if (!threadIdx.x) peak = float(keys[0]);
        __syncthreads();
        if (threadIdx.x < 50) prob[threadIdx.x] = __expf((float(keys[0]) - peak) / 0.9f);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int choice = 0;
        if constexpr (Sample) {
            float denom = 0;
            for (int i = 0; i < 50; ++i)
                denom += prob[i];
            float target = seq.draws[frame * 16 + column] * denom;
            float cdf = prob[0];
            while (choice < 49 && cdf < target)
                cdf += prob[++choice];
        }
        int code = ids[choice];
        if constexpr (Residual) {
            chosen = code;
            seq.codes[frame * 16 + column] = code;
        } else {
            *seq.token = code;
            if (seq.results) seq.results[blockIdx.x] = code;
            seq.seen[code] = 1;
            *seq.frame = frame;
        }
    }
    if constexpr (Residual) {
        __syncthreads();
        next.accum += blockIdx.x * 1024;
        next.x += blockIdx.x * 1024;
        next.pad += slot * 1024;
        next.embed(chosen, column);
    }
}
} // namespace flash::qwen3_tts::native
