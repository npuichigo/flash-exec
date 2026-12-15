#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
// Each input row [x] becomes [low, middle, high]. All three planes
// multiply the same weights in one BF16 GEMM with an FP32 result.
struct alignas(8) Four {
    __nv_bfloat162 a, b;
};

template <int K> __global__ void expand(const float4* input, Four* out, size_t count) {
    constexpr int width = K / 4;
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float4 x = input[i];
    auto row = out + (i / width) * (3 * width) + i % width;
#pragma unroll
    for (int plane = 2; plane >= 0; --plane) {
        auto a = __floats2bfloat162_rn(x.x, x.y);
        auto b = __floats2bfloat162_rn(x.z, x.w);
        row[plane * width] = {a, b};
        auto first = __bfloat1622float2(a);
        auto second = __bfloat1622float2(b);
        x.x -= first.x;
        x.y -= first.y;
        x.z -= second.x;
        x.w -= second.y;
    }
}
} // namespace

extern "C" int flash_omni_expand(const float4* input, void* output, size_t elements, int width,
                                 cudaStream_t stream) {
    auto out = static_cast<Four*>(output);
    if (!input || !out || (width != 1024 && width != 2048) || !elements || elements % width ||
        elements > size_t(INT32_MAX) * 1024 || uintptr_t(input) % alignof(float4) ||
        uintptr_t(out) % alignof(Four))
        return cudaErrorInvalidValue;
    auto blocks = unsigned((elements + 1023) / 1024);
    if (width == 1024)
        expand<1024><<<blocks, 256, 0, stream>>>(input, out, elements / 4);
    else
        expand<2048><<<blocks, 256, 0, stream>>>(input, out, elements / 4);
    return cudaGetLastError();
}
