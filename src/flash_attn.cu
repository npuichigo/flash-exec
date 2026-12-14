// Direct FlashAttention-3 integration, isolated from both PyTorch and
// FlashInfer. Compile one causal BF16 head-128 Hopper specialization.
#include "flash/paged.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include "cuda_check.h"
// Propagate library failures through the runner's sender error channel.
#undef CHECK_CUDA
#undef CHECK_CUTLASS
#define CHECK_CUDA(expr)                                                                               \
    do {                                                                                               \
        auto rc = (expr);                                                                              \
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));                       \
    } while (0)
#define CHECK_CUTLASS(expr)                                                                            \
    do {                                                                                               \
        auto rc = (expr);                                                                              \
        if (rc != cutlass::Status::kSuccess)                                                           \
            throw std::runtime_error(cutlass::cutlassGetStatusString(rc));                             \
    } while (0)
#include "flash_fwd_launch_template.h"
#undef CHECK_CUDA
#undef CHECK_CUTLASS

namespace flash {
cudaError_t fa3_attention(void* q, void* k, void* v, void* out, int n, int kv_heads, int slots,
                          int capacity, const PrefillPlan& plan, int* device, float* lse, int* scratch,
                          bool first, bool decode, cudaStream_t stream) {
    using T = cutlass::bfloat16_t;
    static_assert(Pages::size % 128 == 0);
    Flash_fwd_params p{};
    p.arch = 90;
    p.num_sm = plan.sms;
    p.is_bf16 = true;
    p.is_causal = true;
    p.pagedkv_tma = true;
    p.q_ptr = q;
    p.k_ptr = k;
    p.v_ptr = v;
    p.o_ptr = out;
    p.softmax_lse_ptr = lse;
    p.q_row_stride = (plan.heads + 2 * kv_heads) * 128;
    p.o_row_stride = plan.heads * 128;
    p.q_head_stride = p.o_head_stride = 128;
    p.k_row_stride = p.v_row_stride = 128;
    p.k_head_stride = p.v_head_stride = Pages::size * 128;
    p.k_batch_stride = p.v_batch_stride = kv_heads * Pages::size * 128;
    p.v_dim_stride = 1;
    p.h = plan.heads;
    p.h_k = kv_heads;
    p.d = p.dv = p.d_rounded = p.dv_rounded = 128;
    p.b = p.b_k = decode ? n : slots;
    p.total_q = n;
    p.seqlen_q = decode ? 1 : n;
    p.q_batch_stride = p.q_row_stride;
    p.o_batch_stride = p.o_row_stride;
    p.seqlen_k = plan.width * Pages::size;
    p.page_size = Pages::size;
    p.num_pages = capacity;
    p.window_size_left = -1;
    p.window_size_right = 0;
    p.scale_softmax = 0.088388347648f;
    p.num_splits = 1;
    p.cu_seqlens_q = decode ? nullptr : device;
    p.seqused_k = device + slots + 1;
    p.page_table = device + 2 * slots + 1;
    p.page_table_batch_stride = plan.width;
    p.varlen_sort_batches = p.head_swizzle = true;
    int stride = (slots + 3) / 4 * 4;
    p.num_splits_dynamic_ptr = scratch;
    p.num_m_blocks_ptr = scratch + stride;
    p.varlen_batch_idx_ptr = scratch + 2 * stride;
    p.num_nheads_in_l2_ptr = scratch + 3 * stride;
    p.tile_count_semaphore = scratch + 4 * stride;
    // Lengths and page layout are identical for all layers in a frame.
    p.skip_scheduler_metadata_computation = !first;
    if (!first) {
        auto status = cudaMemsetAsync(p.tile_count_semaphore, 0, sizeof(int), stream);
        if (status != cudaSuccess) return status;
    }
    if (decode) {
        // One query per request, packed by KV head. Causal mode also
        // selects a 128-token TMA tile that divides the 256-token pages.
        run_flash_fwd<90, 128, 128, 1, T, T, true, false, false, true, false, false, false, true, false,
                      false>(p, stream);
    } else {
        run_flash_fwd<90, 128, 128, 1, T, T, true, false, false, true, false, false, false, false,
                      false, false>(p, stream);
    }
    return cudaGetLastError();
}
} // namespace flash
