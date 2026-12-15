#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
struct alignas(8) Four {
    __nv_bfloat162 a, b;
};

// Each row becomes [low, middle, high]. All three parts multiply the
// same weights in one BF16 GEMM with an FP32 result.
template <int Width> __device__ void split(float4 x, Four* out) {
#pragma unroll
    for (int plane = 2; plane >= 0; --plane) {
        auto a = __floats2bfloat162_rn(x.x, x.y);
        auto b = __floats2bfloat162_rn(x.z, x.w);
        out[plane * (Width / 4)] = {a, b};
        auto first = __bfloat1622float2(a);
        auto second = __bfloat1622float2(b);
        x.x -= first.x;
        x.y -= first.y;
        x.z -= second.x;
        x.w -= second.y;
    }
}

template <int Width> __global__ void expand(const float4* input, Four* out, size_t count) {
    constexpr int stride = Width / 4;
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) split<Width>(input[i], out + i / stride * (3 * stride) + i % stride);
}

__device__ float4 add(float4 a, float4 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}
__device__ float4 mul(float4 a, float4 b) {
    return {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w};
}
__device__ float4 broadcast(float a) {
    return {a, a, a, a};
}

__device__ float row_sum(float4 x) {
    float v = x.x + x.y + x.z + x.w;
#pragma unroll
    for (int i = 16; i; i /= 2)
        v += __shfl_xor_sync(0xffffffff, v, i);
    __shared__ float sums[8];
    if (threadIdx.x % 32 == 0) sums[threadIdx.x / 32] = v;
    __syncthreads();
    v = sums[threadIdx.x % 8];
#pragma unroll
    for (int i = 4; i; i /= 2)
        v += __shfl_xor_sync(0xffffffff, v, i);
    return v;
}

// The previous projection's gate precedes the next shift and scale in
// the modulation table. At the first layer only shift and scale apply.
template <bool Update>
__global__ void normalize(float4* state, const float4* delta, const float4* bias,
                          const float4* modulation, Four* out) {
    int col = threadIdx.x;
    size_t i = size_t(blockIdx.x) * 256 + col;
    float4 x = state[i];
    if constexpr (Update) {
        x = add(x, mul(modulation[col], add(delta[i], bias[col])));
        state[i] = x;
        modulation += 256;
    }
    float4 shift = modulation[col], scale = modulation[256 + col];
    float mean = row_sum(x) * (1.f / 1024);
    x = add(x, broadcast(-mean));
    __syncthreads(); // The second reduction reuses the warp partials.
    float inv = rsqrtf(row_sum(mul(x, x)) * (1.f / 1024) + 1.e-6f);
    x = add(shift, mul(mul(x, broadcast(inv)), add(broadcast(1.f), scale)));
    split<1024>(x, out + size_t(blockIdx.x) * 768 + col);
}

__device__ float gelu(float x) {
    return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

__global__ void activate(const float4* data, const float4* bias, Four* out) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    float4 x = add(data[i], bias[i % 512]);
    split<2048>({gelu(x.x), gelu(x.y), gelu(x.z), gelu(x.w)}, out + i / 512 * 1536 + i % 512);
}

template <class T> bool aligned(const T* p) {
    return p && uintptr_t(p) % alignof(T) == 0;
}
} // namespace

extern "C" int flash_omni_expand(const float4* input, void* output, size_t elements, int width,
                                 cudaStream_t stream) {
    auto out = static_cast<Four*>(output);
    if (!aligned(input) || !aligned(out) || (width != 1024 && width != 2048) || !elements ||
        elements % width || elements > size_t(INT32_MAX) * 1024)
        return cudaErrorInvalidValue;
    auto blocks = unsigned((elements + 1023) / 1024);
    if (width == 1024)
        expand<1024><<<blocks, 256, 0, stream>>>(input, out, elements / 4);
    else
        expand<2048><<<blocks, 256, 0, stream>>>(input, out, elements / 4);
    return cudaGetLastError();
}

extern "C" int flash_omni_norm(float4* state, const float4* delta, const float4* bias,
                               const float4* modulation, void* output, int rows, cudaStream_t stream) {
    auto out = static_cast<Four*>(output);
    if (!aligned(state) || !aligned(out) || !aligned(modulation) || rows <= 0 ||
        ((delta || bias) && !(aligned(delta) && aligned(bias))))
        return cudaErrorInvalidValue;
    if (delta)
        normalize<true><<<rows, 256, 0, stream>>>(state, delta, bias, modulation, out);
    else
        normalize<false><<<rows, 256, 0, stream>>>(state, delta, bias, modulation, out);
    return cudaGetLastError();
}

extern "C" int flash_omni_gelu(const float4* data, const float4* bias, void* output, int rows,
                               cudaStream_t stream) {
    auto out = static_cast<Four*>(output);
    if (!aligned(data) || !aligned(bias) || !aligned(out) || rows <= 0 || rows > INT32_MAX / 2)
        return cudaErrorInvalidValue;
    activate<<<rows * 2, 256, 0, stream>>>(data, bias, out);
    return cudaGetLastError();
}
