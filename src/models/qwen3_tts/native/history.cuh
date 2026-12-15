#pragma once
#include "wave.cuh"

namespace flash::qwen3_tts::native {
// A ring also reserves space for the entire new chunk. The last query
// cannot overwrite keys still needed by the first query in the same graph.
__global__ void codec_keys(BF* qkv, BF* keys, BF* values, const BF* trig, const speech::Route* routes,
                           int stride) {
    int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const auto r = routes[blockIdx.z];
    qkv += blockIdx.z * gridDim.y * 3072;
    keys += r.slot * stride * 1024;
    values += r.slot * stride * 1024;
    int pos = int(r.begin) + t;
    BF* q = qkv + t * 3072 + h * 64;
    int dst = (pos % stride) * 1024 + h * 64 + i;
    float c = f32(trig[pos * 64 + i % 32]), s = f32(trig[pos * 64 + i % 32 + 32]);
    __shared__ BF rotated[64];
    float a = f32(bf(f32(q[i]) * c)), b = f32(bf(f32(q[i ^ 32]) * s));
    rotated[i] = bf(i < 32 ? a - b : a + b);
    a = f32(bf(f32(q[1024 + i]) * c));
    b = f32(bf(f32(q[1024 + (i ^ 32)]) * s));
    keys[dst] = bf(i < 32 ? a - b : a + b);
    values[dst] = q[2048 + i];
    __syncthreads();
    q[i] = rotated[i];
}

__global__ void codec_attention(const BF* qkv, const BF* keys, const BF* values, BF* out,
                                const speech::Route* routes, int stride) {
    int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const auto r = routes[blockIdx.z];
    qkv += blockIdx.z * gridDim.y * 3072;
    keys += r.slot * stride * 1024;
    values += r.slot * stride * 1024;
    int pos = int(r.begin) + t;
    out += blockIdx.z * gridDim.y * 1024;
    int count = min(pos + 1, 72);
    const BF* q = qkv + t * 3072 + h * 64;
    __shared__ float scores[72];
    float mx = -CUDART_INF_F;
    for (int j = i / 32; j < count; j += 4) {
        auto k = keys + ((pos - j) % stride) * 1024 + h * 64;
        int lane = i % 32;
        float s =
            warp_sum(f32(k[lane]) * f32(q[lane]) + f32(k[lane + 32]) * f32(q[lane + 32])) * 0.125f;
        if (!lane) scores[j] = s;
        mx = fmaxf(mx, s);
    }
    mx = maximum(mx);
    float e = i < count ? __expf(scores[i] - mx) : 0;
    if (i < count) scores[i] = e;
    float inv = 1.f / sum<128>(e);
    if (i < 64) {
        float v = 0;
        for (int j = 0; j < count; ++j)
            v = fmaf(scores[j], f32(values[((pos - j) % stride) * 1024 + h * 64 + i]), v);
        out[t * 1024 + h * 64 + i] = bf(v * inv);
    }
}

// Store exactly the input rows needed by the next convolution. One thread
// owns a channel. Forward iteration also works for chunks shorter than depth.
__global__ void remember(BF* history, const BF* x, const speech::Route* routes, int rows, int cols,
                         int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cols) return;
    auto route = routes[blockIdx.y];
    history += route.slot * depth * cols;
    x += size_t(blockIdx.y) * rows * cols;
    for (int j = 0; j < depth; ++j) {
        int r = rows + j - depth;
        history[j * cols + i] =
            r >= 0 ? x[r * cols + i] : (route.begin ? history[(j + rows) * cols + i] : bf(0));
    }
}

__global__ void patches(const BF* x, const BF* history, BF* out, const speech::Route* routes, int count,
                        int cols, int width, int dilation) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    auto route = routes[blockIdx.y];
    x += size_t(blockIdx.y) * (count / width);
    out += size_t(blockIdx.y) * count;
    history += route.slot * (width - 1) * dilation * cols;
    int row = i / cols / width;
    int t = row - (width - 1 - i / cols % width) * dilation;
    if (t >= 0)
        out[i] = x[t * cols + i % cols];
    else
        out[i] = route.begin ? history[(t + (width - 1) * dilation) * cols + i % cols] : bf(0);
}

__global__ void depthwise(const BF* x, const BF* hist, const BF* weight, const BF* bias, BF* out,
                          const speech::Route* routes) {
    auto route = routes[blockIdx.y];
    hist += route.slot * 6 * 1024;
    x += blockIdx.y * gridDim.x * 1024;
    out += blockIdx.y * gridDim.x * 1024;
    int t = blockIdx.x;
    float y[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = threadIdx.x + j * 256;
        float s = f32(bias[i]);
#pragma unroll
        for (int k = 0; k < 7; ++k) {
            int r = t + k - 6;
            float v =
                r >= 0 ? f32(x[r * 1024 + i]) : (route.begin ? f32(hist[(r + 6) * 1024 + i]) : 0.f);
            s = fmaf(v, f32(weight[i * 7 + k]), s);
        }
        y[j] = f32(bf(s));
    }
    float mean = sum<256>(y[0] + y[1] + y[2] + y[3]) / 1024.f;
    float ss = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[j] -= mean;
        ss += y[j] * y[j];
    }
    float inv = rsqrtf(sum<256>(ss) / 1024.f + 1.e-6f);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        out[t * 1024 + j * 256 + threadIdx.x] = bf(y[j] * inv);
}

__global__ void affine(BF* x, const BF* w, const BF* bias) {
    int i = blockIdx.x * 256 + threadIdx.x;
    x[i] = bf(f32(x[i]) * f32(w[i % 1024]) + f32(bias[i % 1024]));
}

__global__ void gelu(BF* x, const BF* bias) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float a = f32(bf(f32(x[i]) + f32(bias[i % 4096])));
    x[i] = bf(0.5f * a * (1.f + erff(0.7071067812f * a)));
}

// A stride-s transpose convolution contributes one block for the current
// time step and (for width 2s) a second block for the next one.
__global__ void overlap_add(const BF* projected, const BF* hist, const BF* bias, BF* out,
                            const speech::Route* routes, int n, int cols, int step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int width = cols * step;
    auto route = routes[blockIdx.y];
    projected += size_t(blockIdx.y) * 2 * n;
    out += size_t(blockIdx.y) * n;
    hist += route.slot * width;
    int at = i / width;
    int p = at * width + i;
    float val = f32(projected[p]);
    if (at)
        val += f32(projected[p - width]);
    else if (route.begin)
        val += f32(hist[i]);
    out[i] = bf(val + f32(bias[i % cols]));
}

// All reads of the old tail must finish before a new tail replaces it.
__global__ void save_tail(const BF* projected, BF* hist, const speech::Route* routes, int n,
                          int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    hist[routes[blockIdx.y].slot * width + i] = projected[size_t(blockIdx.y + 1) * 2 * n - width + i];
}

__global__ void snake(const BF* in, BF* out, Snake weights, const BF* bias, int count, int cols) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    int c = i % cols;
    float a = f32(bf(__expf(f32(weights.alpha[c]))));
    float b = f32(bf(__expf(f32(weights.beta[c]))));
    float x = f32(in[i]);
    if (bias) x = f32(bf(x + f32(bias[c])));
    float z = f32(bf(__sinf(f32(bf(x * a)))));
    out[i] = bf(x + f32(bf(f32(bf(1.f / b)) * f32(bf(z * z)))));
}

__global__ void output_pcm(const BF* x, const BF* bias, float* samples) {
    int t = blockIdx.x * 128 + threadIdx.x;
    samples[t] = fminf(1.f, fmaxf(-1.f, f32(bf(f32(x[t]) + f32(bias[0])))));
}
} // namespace flash::qwen3_tts::native
