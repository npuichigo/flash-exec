#pragma once
#include <cuda.h>
#include <cuda/ptx>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace flash::gpu::warp_group {

// A K-major BF16 matrix, copied 64 elements at a time. The last tile can
// extend past the final row. TMA supplies zeros for the missing rows.
inline CUtensorMap matrix(const void* data, int rows, int k, int tile_rows) {
    CUtensorMap map{};
    cuuint64_t shape[] = {cuuint64_t(k), cuuint64_t(rows)}, pitch = k * 2;
    cuuint32_t box[] = {64, cuuint32_t(tile_rows)}, step[] = {1, 1};
    auto result = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(data), shape, &pitch, box, step,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (result != CUDA_SUCCESS)
        throw std::runtime_error("BF16 tensor map error " + std::to_string(int(result)));
    return map;
}

__device__ inline void copy(void* dst, const CUtensorMap* map, int k, int row, std::uint64_t* bar) {
    const std::int32_t coords[] = {k, row};
    cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_cluster, cuda::ptx::space_global, dst, map, coords,
                                    bar);
}

// Both operands use the 128-byte swizzle, with 1024-byte aligned bases.
// The descriptor stores addresses and strides in units of 16 bytes.
// Eight rows span 1024 bytes. Each inner step advances by 16 BF16 values.
__device__ inline std::uint64_t descriptor(const void* ptr) {
    return (__cvta_generic_to_shared(ptr) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

// One warp group computes 64 rows. The accumulator size selects the
// number of columns. Two elements per lane cover each eight-column group
// in two rows, eight rows apart. Both inputs are K-major, scale one.

__device__ inline void multiply(float (&acc)[16], std::uint64_t a, std::uint64_t b, bool add) {
    asm volatile("{ .reg .pred p;\n"
                 "  setp.ne.b32 p, %18, 0;\n"
                 "  wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
                 "%16, %17, p, 1, 1, 0, 0;\n}"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]),
                   "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]),
                   "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15])
                 : "l"(a), "l"(b), "r"(int(add))
                 : "memory");
}

__device__ inline void multiply(float (&acc)[24], std::uint64_t a, std::uint64_t b, bool add) {
    asm volatile(
        "{ .reg .pred p;\n"
        "  setp.ne.b32 p, %26, 0;\n"
        "  wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, "
        "%24, %25, p, 1, 1, 0, 0;\n}"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]),
          "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]),
          "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]),
          "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23])
        : "l"(a), "l"(b), "r"(int(add))
        : "memory");
}

__device__ inline void multiply(float (&acc)[32], std::uint64_t a, std::uint64_t b, bool add) {
    asm volatile("{ .reg .pred p;\n"
                 "  setp.ne.b32 p, %34, 0;\n"
                 "  wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%"
                 "23,%24,%25,%26,%27,%28,%29,%30,%31}, "
                 "%32, %33, p, 1, 1, 0, 0;\n}"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]),
                   "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]),
                   "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]),
                   "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]),
                   "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]),
                   "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31])
                 : "l"(a), "l"(b), "r"(int(add))
                 : "memory");
}
} // namespace flash::gpu::warp_group
