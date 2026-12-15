#pragma once
#include "flash/batch.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace flash::sampling {
constexpr int top = 20, tile = 2048;
__host__ __device__ constexpr int candidates(int vocab) {
    return (vocab + tile - 1) / tile * top;
}
struct Candidate {
    float score;
    int id;
};

// Scratch holds candidates(vocab) elements per row. The selected row
// indices are followed by per-request keys, both supplied in one DMA.
cudaError_t launch(const __nv_bfloat16* logits, int n, int vocab, Sampling config, Candidate* scratch,
                   const Row* rows, const int* selected, int* result, int* feedback,
                   cudaStream_t stream);
} // namespace flash::sampling
