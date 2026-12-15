#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace {
constexpr int window = 24, heads = 16, width = 64;
constexpr int warps = 8, queries = window / warps;
constexpr int hidden = heads * width;

__device__ void write_term(float value, __nv_bfloat16* out) {
#pragma unroll
    for (int plane = 2; plane >= 0; --plane) {
        auto part = __float2bfloat16_rn(value);
        out[plane * hidden] = part;
        value -= __bfloat162float(part);
    }
}

// A warp owns three queries. Lane j supplies the score for position j
// in each visible block. The last eight lanes participate in reductions
// and in the 64-column value product.
template <int Blocks>
__device__ void softmax(float (&scores)[Blocks], int first, int frames, int neighbor) {
    int key = first + threadIdx.x % 32;
    float peak = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < Blocks; ++i) {
        bool visible = threadIdx.x % 32 < window && unsigned(key) < unsigned(frames);
        scores[i] = visible ? scores[i] * 0.125f : -CUDART_INF_F;
        peak = fmaxf(peak, scores[i]);
        key += neighbor * window;
    }
#pragma unroll
    for (int i = 16; i; i /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i));
    float sum = 0;
#pragma unroll
    for (int i = 0; i < Blocks; ++i) {
        scores[i] = __expf(scores[i] - peak);
        sum += scores[i];
    }
#pragma unroll
    for (int i = 16; i; i /= 2)
        sum += __shfl_xor_sync(0xffffffff, sum, i);
    float inv = 1.f / sum;
#pragma unroll
    for (int i = 0; i < Blocks; ++i)
        scores[i] *= inv;
}

__device__ float2 load(const float2* data, const float2* bias, size_t row, int column) {
    auto x = data[row * (3 * hidden / 2) + column];
    auto b = bias[column];
    return {x.x + b.x, x.y + b.y};
}

// One block covers one head of 24 query positions. Most layers only
// read keys from this region. The others use one neighboring region.
// The mask depends on the position in the utterance, never the batch.
template <int Blocks>
__global__ void attend(const float2* qkv, const float2* bias, const float2* cosine, const float2* sine,
                       __nv_bfloat16* out, int frames, int tiles, int neighbor) {
    constexpr int keys = Blocks * window;
    int head = blockIdx.x % heads;
    int tile = blockIdx.x / heads;
    int first = tile % tiles * window;
    size_t batch = size_t(tile / tiles) * frames;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float query[window][width];
    __shared__ float key[width][keys + 1]; // Transpose K and pad the shared stride.
    __shared__ float value[keys][width];

    // Load queries followed by key/value pairs. Clamp only the physical
    // read for a missing neighbor or a partial tail. Softmax excludes it.
    for (int j = warp; j < window + keys; j += warps) {
        int position = first + j % window + (j >= 2 * window ? neighbor * window : 0);
        size_t row = batch + (unsigned(position) < unsigned(frames) ? position : 0);
        int col = head * (width / 2) + lane + (j >= window ? hidden / 2 : 0);
        float2 x = load(qkv, bias, row, col);
        // This checkpoint applies pairwise rotary embedding to head zero only.
        if (head == 0) {
            size_t at = row * (width / 2) + lane;
            auto c = cosine[at], s = sine[at];
            x = {x.x * c.x - x.y * s.x, x.y * c.y + x.x * s.y};
        }
        if (j < window) {
            query[j][2 * lane] = x.x;
            query[j][2 * lane + 1] = x.y;
        } else {
            int dest = j - window;
            key[2 * lane][dest] = x.x;
            key[2 * lane + 1][dest] = x.y;
            auto v = load(qkv, bias, row, col + hidden / 2);
            value[dest][2 * lane] = v.x;
            value[dest][2 * lane + 1] = v.y;
        }
    }
    __syncthreads();
    float scores[queries][Blocks] = {};
#pragma unroll
    for (int d = 0; d < width; ++d) {
#pragma unroll
        for (int i = 0; i < Blocks; ++i) {
            float k = key[d][i * window + (lane < window ? lane : 0)];
#pragma unroll
            for (int q = 0; q < queries; ++q)
                scores[q][i] = fmaf(query[warp + q * warps][d], k, scores[q][i]);
        }
    }
#pragma unroll
    for (int q = 0; q < queries; ++q)
        softmax(scores[q], first, frames, neighbor);

    // Broadcast each probability to the two value columns owned by
    // each lane. Write the next projection's input directly.
    float result[queries][2] = {};
#pragma unroll
    for (int j = 0; j < keys; ++j) {
        float lo = value[j][lane], hi = value[j][lane + 32];
#pragma unroll
        for (int q = 0; q < queries; ++q) {
            float p = __shfl_sync(0xffffffff, scores[q][j / window], j % window);
            result[q][0] = fmaf(lo, p, result[q][0]);
            result[q][1] = fmaf(hi, p, result[q][1]);
        }
    }
#pragma unroll
    for (int q = 0; q < queries; ++q) {
        int position = first + warp + q * warps;
        if (position < frames) {
            auto row = out + (batch + position) * (3 * hidden) + head * width + lane;
            write_term(result[q][0], row);
            write_term(result[q][1], row + 32);
        }
    }
}
} // namespace

extern "C" int flash_omni_attention(const float2* qkv, const float2* bias, const float2* cosine,
                                    const float2* sine, void* output, int batch, int frames,
                                    int neighbor, cudaStream_t stream) {
    if (!qkv || !bias || !cosine || !sine || !output || batch <= 0 || frames <= 0 || frames > 65536 ||
        neighbor < -1 || neighbor > 1 ||
        (uintptr_t(qkv) | uintptr_t(bias) | uintptr_t(cosine) | uintptr_t(sine)) % alignof(float2) ||
        uintptr_t(output) % alignof(__nv_bfloat16))
        return cudaErrorInvalidValue;
    int tiles = (frames + window - 1) / window;
    if (batch > INT32_MAX / (tiles * heads)) return cudaErrorInvalidValue;
    int blocks = batch * tiles * heads;
    auto out = static_cast<__nv_bfloat16*>(output);
    if (neighbor)
        attend<2>
            <<<blocks, warps * 32, 0, stream>>>(qkv, bias, cosine, sine, out, frames, tiles, neighbor);
    else
        attend<1><<<blocks, warps * 32, 0, stream>>>(qkv, bias, cosine, sine, out, frames, tiles, 0);
    return cudaGetLastError();
}
