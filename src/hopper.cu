// Only this translation unit needs FlashInfer and sm_90a. No Python or
// libtorch in the hot path, including CUDA graph capture and replay.
#include "flash/paged.hpp"
#include <flashinfer/attention/hopper/default_params.cuh>
#include <flashinfer/attention/hopper/prefill_sm90.cuh>
#include <flashinfer/attention/hopper/variants.cuh>

namespace flash {
cudaError_t paged_prefill(void* q, void* k, void* v, void* out, int n, int kv_heads,
                          int* pages, const PrefillPlan& plan, int* device, cudaStream_t stream) {
    using T = cutlass::bfloat16_t;
    using namespace flashinfer;
    BatchPrefillPagedParams<T, T, T, int> p{};
    p.q_ptr = static_cast<T*>(q);
    p.k_ptr = static_cast<T*>(k);
    p.v_ptr = static_cast<T*>(v);
    p.o_ptr = static_cast<T*>(out);
    p.q_stride_n = (plan.heads + 2 * kv_heads) * 128;
    p.o_stride_n = plan.heads * 128;
    p.q_stride_h = p.o_stride_h = 128;
    p.k_stride_n = p.v_stride_n = 128;
    p.k_stride_h = p.v_stride_h = Pages::size * 128;
    p.k_page_stride = p.v_page_stride = kv_heads * Pages::size * 128;
    p.nnz_qo = n;
    p.num_qo_heads = plan.heads;
    p.num_kv_heads = kv_heads;
    p.group_size = plan.heads / kv_heads;
    p.page_size = Pages::size;
    p.window_left = -1;
    p.causal = true;
    p.additional_params.sm_scale = 0.088388347648f;
    p.kv_indices = pages;
    p.work_indptr = device;
    p.head_indices = device + plan.sms + 1;
    p.qo_tile_indices = p.head_indices + plan.stride;
    p.qo_indptr = p.qo_tile_indices + plan.stride;
    p.kv_indptr = p.qo_indptr + plan.stride;
    p.qo_lens = p.kv_indptr + plan.stride;
    p.kv_lens = p.qo_lens + plan.stride;
    p.batch_indices = p.kv_lens + plan.stride;
    using Traits = AttentionKernelTraits<false, 128, 128, PrefillPlan::tile, 96, 2, T, T, T, int,
                                         StandardAttention>;
    return BatchPrefillWithPagedKVCacheKernelTraitsDispatched<Traits, false, true, false>(p, stream);
}
} // namespace flash
