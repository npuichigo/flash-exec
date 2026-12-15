#pragma once
#include "flash/paged.hpp"
#include <cuda_runtime_api.h>

// The providers use different CUTLASS headers. Only the buffer layout,
// page plan and submission stream cross this translation unit boundary.
namespace flash {
cudaError_t paged_prefill(void* q, void* k, void* v, void* out, int n, int kv_heads, int* pages,
                          const PrefillPlan& plan, int* device, cudaStream_t stream);
cudaError_t fa3_attention(void* q, void* k, void* v, void* out, int n, int kv_heads, int slots,
                          int capacity, const PrefillPlan& plan, int* device, float* lse, int* scratch,
                          bool first, bool decode, cudaStream_t stream);
int xqa_group();
cudaError_t xqa_decode(int sms, int kv_heads, int n, int context, void* q, void* k, void* v, void* out,
                       int* lengths, int* pages, void* workspace, cudaStream_t stream);
} // namespace flash
