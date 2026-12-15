#pragma once
#include "runtime.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <math_constants.h>

namespace flash::qwen3_tts::native {

struct Sequence {
    int *length, *frame;
    int *words, *codec;
    int* codes;
    I64* token;
    float* draws;
    unsigned char* seen;
};

__global__ void text_features(const BF* table, Sequence seq, BF* out) {
    int r = blockIdx.x;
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

__global__ void prompt(Sequence seq, const BF* table, BF* out, BF* pad, const BF* bias) {
    int row = blockIdx.x, n = *seq.length;
    for (int j = threadIdx.x; j < 1024; j += blockDim.x) {
        int at = row * 1024 + j;
        BF x = bf(f32(out[at]) + f32(bias[j]));
        if (row == n - 1) pad[j] = x;
        if (row >= 3 && row < n) x = bf(f32(x) + f32(table[seq.codec[row - 3] * 1024 + j]));
        out[at] = x;
    }
}

__global__ void start_frame(Sequence seq, const BF* hidden, const BF* table, BF* x, float* accum) {
    int code = int(*seq.token);
    if (threadIdx.x == 0) seq.codes[*seq.frame * 16] = code;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        BF first = table[code * 1024 + i];
        x[i] = hidden[i];
        x[1024 + i] = first;
        accum[i] = f32(first);
    }
}

// Keep all sixteen codebooks on the GPU. The last residual embedding
// becomes the input for the next main Talker step.
__global__ void embed(Sequence seq, int column, const BF* table, BF* x, float* accum, const BF* pad) {
    int code = seq.codes[*seq.frame * 16 + column];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        BF word = table[code * 1024 + i];
        float next = accum[i] + f32(word);
        accum[i] = next;
        x[i] = column == 15 ? bf(f32(bf(next)) + f32(pad[i])) : word;
    }
}

// Rank one 2048-entry codebook per block. The Talker additionally allows
// EOS, except at the first two positions. Random draws are indexed by
// (frame, codebook) so graph replay and the host see the same sequence.
template <bool Sample>
__global__ void select_code(const BF* scores, Sequence seq, int column, bool advance) {
    using Sort = cub::BlockRadixSort<float, 256, 9, int>;
    __shared__ typename Sort::TempStorage sort;
    __shared__ float logits[50];
    __shared__ int ids[50];
    int frame = *seq.frame + int(advance);
    float keys[9];
    int indices[9];
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        int id = j * 256 + threadIdx.x;
        float x = -CUDART_INF_F;
        if (id < 2048 || (!column && id == 2150 && frame >= 2)) {
            x = f32(scores[id]);
            if (!column && seq.seen[id]) x = x < 0 ? x * 1.05f : x / 1.05f;
        }
        keys[j] = x;
        indices[j] = id;
    }
    Sort(sort).SortDescendingBlockedToStriped(keys, indices);
    if (threadIdx.x < 50) {
        logits[threadIdx.x] = keys[0];
        ids[threadIdx.x] = indices[0];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int choice = 0;
        if constexpr (Sample) {
            float denom = 0;
            for (int i = 0; i < 50; ++i) {
                logits[i] = __expf((logits[i] - keys[0]) / 0.9f);
                denom += logits[i];
            }
            float target = seq.draws[frame * 16 + column] * denom;
            float cdf = logits[0];
            while (choice < 49 && cdf < target)
                cdf += logits[++choice];
        }
        int code = ids[choice];
        if (!column) {
            *seq.token = code;
            seq.seen[code] = 1;
            *seq.frame = frame;
        } else
            seq.codes[frame * 16 + column] = code;
    }
}
} // namespace flash::qwen3_tts::native
