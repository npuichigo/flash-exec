#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int tile = 256, taps = 12;
constexpr int halo = taps / 2 - 1;

// One block renders a time tile of one channel. Keep the doubled-rate
// signal in shared memory for the duration of the activation.
__global__ void snake(const float* input, float* output, const float2* params, const float* up,
                      const float* down, int channels, int length) {
    __shared__ float source[tile + 2 * halo], active[tile * 2 + 2 * halo];
    int first = blockIdx.x * tile, lane = threadIdx.x;
    size_t row = (blockIdx.y + size_t(blockIdx.z) * channels) * length;
    auto [frequency, gain] = params[blockIdx.y];
    for (int j = lane; j < tile + 2 * halo; j += tile)
        source[j] = input[row + max(0, min(length - 1, first - halo + j))];
    __syncthreads();

    // Stride two inserts a zero between samples. Only one parity of the
    // twelve filter coefficients contributes to any given position. The
    // crop shifts the origin by five samples on the doubled time grid.
    for (int j = lane; j < tile * 2 + 2 * halo; j += tile) {
        int at = max(0, min(length * 2 - 1, first * 2 - halo + j)) + halo;
        int k = at / 2 + halo - first;
        float value = 0;
#pragma unroll
        for (int t = 0; t < taps / 2; ++t)
            value = fmaf(source[k - t], up[t * 2 + (at & 1)], value);
        float x = 2.f * value, wave = sinf(x * frequency);
        active[j] = x + gain * (wave * wave);
    }
    __syncthreads();

    if (first + lane < length) {
        float value = 0;
#pragma unroll
        for (int j = 0; j < taps; ++j)
            value = fmaf(active[2 * lane + j], down[j], value);
        output[row + first + lane] = value;
    }
}
} // namespace

extern "C" int flash_omni_snake(const float* input, float* output, const float2* params,
                                const float* up, const float* down, int batch, int channels, int length,
                                cudaStream_t stream) {
    if (!input || !output || !params || !up || !down || batch <= 0 || batch > 65535 || channels <= 0 ||
        channels > 65535 || length <= 0 || length > INT32_MAX / 2 - tile ||
        uintptr_t(params) % alignof(float2))
        return cudaErrorInvalidValue;
    dim3 grid((length + tile - 1) / tile, channels, batch);
    snake<<<grid, tile, 0, stream>>>(input, output, params, up, down, channels, length);
    return cudaGetLastError();
}
