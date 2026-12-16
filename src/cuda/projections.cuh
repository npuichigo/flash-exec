#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace flash::gpu {

// Precision of the normalized activation just before multiplication
// by the learned RMSNorm scale. Both variants accumulate in FP32.
enum class NormInput { fp32, bf16 };

// Fixed BF16 projection shapes for a 1024-wide decoder. Calls on the
// same workspace must be ordered. All launches can be captured.
class Decoder1024 {
    using BF = __nv_bfloat16;
    float* partial_;
    NormInput input_;

  public:
    static constexpr int max_rows = 64;
    static constexpr int scratch_floats = 8 * max_rows * 1024;
    static bool supports(int rows) { return rows > 2 && rows <= max_rows; }

    explicit Decoder1024(float* scratch, NormInput input = NormInput::fp32);
    void qkv(cudaStream_t stream, const BF* input, const BF* weights, BF* output, int rows) const;
    void swiglu(cudaStream_t stream, const BF* input, const BF* weights, BF* output, int rows) const;

    // Inputs are either concatenated attention heads (K=2048) or the
    // gated hidden states (K=3072). Both projections update the residual.
    template <int K>
    void residual(cudaStream_t stream, const BF* input, const BF* weights, BF* state, const BF* gain,
                  BF* norm, int rows) const;
};
} // namespace flash::gpu
