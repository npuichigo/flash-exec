#include "projections.cuh"
#include "check.cuh"
#include "warp_group.cuh"
#include <type_traits>

namespace flash::gpu {
namespace {
namespace wg = warp_group;
using BF = __nv_bfloat16;

__device__ float silu(float value) {
    return value / (1.f + __expf(-value));
}

__device__ float warp_sum(float value) {
#pragma unroll
    for (int i = 16; i; i /= 2)
        value += __shfl_xor_sync(0xffffffffu, value, i);
    return value;
}

__device__ float row_sum(float value) {
    __shared__ float totals[8];
    value = warp_sum(value);
    if (threadIdx.x % 32 == 0) totals[threadIdx.x / 32] = value;
    __syncthreads();
    int lane = threadIdx.x % 32;
    return warp_sum(lane < 8 ? totals[lane] : 0.f);
}

// Each of the four projections distributes one short batch over 128
// blocks. For the narrow output projections, split the reduction across
// eight blocks. For SwiGLU, load the gate and up columns side by side.
template <int K, int N, bool Gate = false> struct Shape {
    static constexpr int parts = N == 1024 ? 8 : 1;
    static constexpr int columns = N * parts / 128;
    static constexpr int width = Gate ? 2 * columns : columns;
    static constexpr int stages = K / (64 * parts);
    static constexpr int stride = (64 + width) * 128;
    static constexpr int bytes = stages * (stride + sizeof(std::uint64_t));
    using Output = std::conditional_t<parts == 1, BF, float>;
    static_assert(K % (64 * parts) == 0 && N % columns == 0);
    static_assert(bytes <= 227 * 1024);
};

template <int K, int N, bool Gate>
__global__ __launch_bounds__(128) void multiply(__grid_constant__ const CUtensorMap input,
                                                __grid_constant__ const CUtensorMap weights,
                                                typename Shape<K, N, Gate>::Output* out, int rows) {
    using S = Shape<K, N, Gate>;
    namespace ptx = cuda::ptx;
    extern __shared__ __align__(1024) unsigned char storage[];
    auto* barriers = reinterpret_cast<std::uint64_t*>(storage + S::stride * S::stages);
    int part = blockIdx.x / (N / S::columns);
    int column = blockIdx.x % (N / S::columns) * S::columns;

    // These shapes fit all K tiles in shared memory. Each barrier protects
    // exactly one pair of inputs, so no stage is reused or needs a phase flip.
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < S::stages; ++i)
            ptx::mbarrier_init(barriers + i, 1);
        ptx::fence_proxy_async(ptx::space_shared);
#pragma unroll
        for (int i = 0; i < S::stages; ++i) {
            auto* tile = storage + i * S::stride;
            auto* bar = barriers + i;
            int k = part * (K / S::parts) + i * 64;
            ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta, ptx::space_shared, bar,
                                           S::stride);
            wg::copy(tile, &input, k, 0, bar);
            wg::copy(tile + 8192, &weights, k, column, bar);
            if constexpr (Gate) wg::copy(tile + 8192 + S::columns * 128, &weights, k, N + column, bar);
        }
    }
    __syncthreads();

    float acc[S::width / 2] = {};
#pragma unroll
    for (int i = 0; i < S::stages; ++i) {
        while (!ptx::mbarrier_try_wait_parity(barriers + i, 0)) {
        }
        auto a = wg::descriptor(storage + i * S::stride);
        auto b = a + 8192 / 16;
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
        for (int k = 0; k < 4; ++k)
            wg::multiply(acc, a + k * 2, b + k * 2, i || k);
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        if (i == 7) asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

    int lane = threadIdx.x % 32;
    int first = threadIdx.x / 32 * 16 + lane / 4;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        int row = first + 8 * half;
        if (row >= rows) continue;
#pragma unroll
        for (int i = 0; i < S::columns / 8; ++i) {
            int at = (part * 64 + row) * N + column + lane % 4 * 2 + i * 8;
            int j = 4 * i + 2 * half;
            if constexpr (S::parts > 1) {
                *reinterpret_cast<float2*>(out + at) = make_float2(acc[j], acc[j + 1]);
            } else {
                auto value = __floats2bfloat162_rn(acc[j], acc[j + 1]);
                if constexpr (Gate) {
                    // Preserve both BF16 roundings in the cuBLAS path.
                    auto gate = __bfloat1622float2(value);
                    int up = j + S::columns / 2;
                    value = __hmul2(__floats2bfloat162_rn(silu(gate.x), silu(gate.y)),
                                    __floats2bfloat162_rn(acc[up], acc[up + 1]));
                }
                *reinterpret_cast<__nv_bfloat162*>(out + at) = value;
            }
        }
    }
}

struct alignas(8) Four {
    __nv_bfloat162 lo, hi;
};

// One block owns a complete row. The FP32 split reduction feeds the
// residual update and the next layer's RMSNorm without a temporary BF16 row.
template <NormInput Precision>
__global__ void finish(const float4* parts, Four* state, const Four* scale, Four* output) {
    int pos = blockIdx.x * 256 + threadIdx.x;
    auto x = state[pos], gain = scale[threadIdx.x];
    float4 v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        v[i] = parts[pos + i * 64 * 256];
#pragma unroll
    for (int d = 4; d; d /= 2)
#pragma unroll
        for (int i = 0; i < d; ++i) {
            v[i].x += v[i + d].x;
            v[i].y += v[i + d].y;
            v[i].z += v[i + d].z;
            v[i].w += v[i + d].w;
        }
    x.lo = __hadd2(x.lo, __floats2bfloat162_rn(v[0].x, v[0].y));
    x.hi = __hadd2(x.hi, __floats2bfloat162_rn(v[0].z, v[0].w));
    state[pos] = x;
    auto a = __bfloat1622float2(x.lo), b = __bfloat1622float2(x.hi);
    float squares = a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
    float inv = rsqrtf(row_sum(squares) / 1024.f + 1.e-6f);
    if constexpr (Precision == NormInput::bf16) {
        output[pos] = {__hmul2(__floats2bfloat162_rn(a.x * inv, a.y * inv), gain.lo),
                       __hmul2(__floats2bfloat162_rn(b.x * inv, b.y * inv), gain.hi)};
    } else {
        auto g = __bfloat1622float2(gain.lo), h = __bfloat1622float2(gain.hi);
        output[pos] = {__floats2bfloat162_rn(a.x * inv * g.x, a.y * inv * g.y),
                       __floats2bfloat162_rn(b.x * inv * h.x, b.y * inv * h.y)};
    }
}

template <int K, int N, bool Gate = false> void prepare() {
    check(cudaFuncSetAttribute(multiply<K, N, Gate>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               Shape<K, N, Gate>::bytes));
}

template <int K, int N, bool Gate = false>
void launch(cudaStream_t stream, const BF* input, const BF* weights,
            typename Shape<K, N, Gate>::Output* out, int rows) {
    using S = Shape<K, N, Gate>;
    auto a = wg::matrix(input, rows, K, 64);
    auto b = wg::matrix(weights, Gate ? 2 * N : N, K, S::columns);
    multiply<K, N, Gate><<<128, 128, S::bytes, stream>>>(a, b, out, rows);
}

} // namespace

Decoder1024::Decoder1024(float* scratch, NormInput input) : partial_(scratch), input_(input) {
    prepare<1024, 4096>();
    prepare<1024, 3072, true>();
    prepare<2048, 1024>();
    prepare<3072, 1024>();
}

void Decoder1024::qkv(cudaStream_t stream, const BF* input, const BF* weights, BF* output,
                      int rows) const {
    launch<1024, 4096>(stream, input, weights, output, rows);
}

void Decoder1024::swiglu(cudaStream_t stream, const BF* input, const BF* weights, BF* output,
                         int rows) const {
    launch<1024, 3072, true>(stream, input, weights, output, rows);
}

template <int K>
void Decoder1024::residual(cudaStream_t stream, const BF* input, const BF* weights, BF* state,
                           const BF* gain, BF* norm, int rows) const {
    launch<K, 1024>(stream, input, weights, partial_, rows);
    auto* parts = reinterpret_cast<float4*>(partial_);
    auto* x = reinterpret_cast<Four*>(state);
    auto* scale = reinterpret_cast<const Four*>(gain);
    auto* y = reinterpret_cast<Four*>(norm);
    if (input_ == NormInput::bf16)
        finish<NormInput::bf16><<<rows, 256, 0, stream>>>(parts, x, scale, y);
    else
        finish<NormInput::fp32><<<rows, 256, 0, stream>>>(parts, x, scale, y);
}
template void Decoder1024::residual<2048>(cudaStream_t, const BF*, const BF*, BF*, const BF*, BF*,
                                          int) const;
template void Decoder1024::residual<3072>(cudaStream_t, const BF*, const BF*, BF*, const BF*, BF*,
                                          int) const;
} // namespace flash::gpu
