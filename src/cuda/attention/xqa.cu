// BF16 decode through the XQA launch interface packaged with FlashInfer.
// The same 256-token HND storage is addressed as two 128-token spans.
// Each virtual page ID includes the physical page and its half, so the
// KV cache does not need a transpose, a copy or a second allocation.
#include "providers.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include "mha.h"

namespace flash {
int xqa_group() {
    return HEAD_GRP_SIZE;
}

cudaError_t xqa_decode(int sms, int kv_heads, int n, int context, void* q, void* k, void* v, void* out,
                       int* lengths, int* pages, void* workspace, cudaStream_t stream) {
    static_assert(TOKENS_PER_PAGE == 128 && HEAD_ELEMS == 128);
    auto* scratch = static_cast<char*>(workspace) + (8u << 20);
    launchMHAFlashInfer(
        sms, kv_heads, 0, 1.f, nullptr, static_cast<OutputHead*>(out), static_cast<const InputHead*>(q),
        nullptr, static_cast<GMemCacheHead*>(k), static_cast<GMemCacheHead*>(v), pages, context,
        reinterpret_cast<uint32_t*>(lengths), n, 1.f, nullptr, static_cast<uint32_t*>(workspace),
        scratch, false, 128 * 128, 128, 256 * 128, stream);
    return cudaGetLastError();
}
} // namespace flash
