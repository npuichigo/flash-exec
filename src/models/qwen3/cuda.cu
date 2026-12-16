#include "flash/models/qwen3/model.hpp"
#include "cuda/check.cuh"
#ifdef FLASH_QWEN_PROJECTIONS
#include "cuda/projections.cuh"
#endif
#ifdef FLASH_COMPOSE
#include "flash/models/qwen3/green.hpp"
#include "cuda/sample.cuh"
#include <cuda/atomic>
#endif
#ifdef FLASH_HOPPER
#include "cuda/attention/mma.cuh"
#include "cuda/attention/providers.cuh"
#include "cuda/capture.cuh"
#include <cublasLt.h>
#include <cuda_runtime.h>
#endif
#ifdef FLASH_NVEXEC
#include "cuda/nv_stream.cuh"
#endif
#include <cuda_bf16.h>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <optional>
#include <tuple>

namespace flash::qwen {
namespace {
using B = __nv_bfloat16;
using gpu::check;

#include "vectors.cuh"

template <bool Remember>
__device__ __forceinline__ void lookup(const B* w, B* residual, const Row* rows, int h,
                                       const int* feedback, int* history, int context) {
    int i = blockIdx.x;
    int token = rows[i].token;
    if (token == Row::previous) token = feedback[rows[i].slot];
    if constexpr (Remember) {
        // The next lookup searches only the accepted prefix. Rejected
        // proposals are overwritten on the next pass, just like KV.
        if (!threadIdx.x && rows[i].slot >= 0)
            history[rows[i].slot * context + rows[i].position] = token;
    }
    for (int j = threadIdx.x; j < h; j += blockDim.x)
        residual[i * h + j] = w[size_t(token) * h + j];
}

// Use 16 lanes per KV row and 16 independent rows per CTA. Keep the whole
// softmax in shared memory and normalize once, after the V reduction.
__device__ __forceinline__ void short_attention(const B* q, const B* k, const B* v, B* dst, int length,
                                                int stride) {
    __shared__ float scores[256], peaks[8], sums[8];
    __shared__ float partial[8][head];
    int t = threadIdx.x;
    int lane = t % 16, group = t / 16;
    auto query = load8(q + lane * 8);
    float2 query_fp[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        query_fp[j] = __bfloat1622float2(query.v[j]);
    // Read every key once and compute all dot products before softmax.
#ifndef __clang__
#pragma unroll 4
#endif
    for (int p = group; p < length; p += 16) {
        auto key = load8(k + p * stride + lane * 8);
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a = __bfloat1622float2(key.v[j]);
            dot += query_fp[j].x * a.x + query_fp[j].y * a.y;
        }
#pragma unroll
        for (int d = 8; d; d >>= 1)
            dot += __shfl_xor_sync(0xffffu << (t & 16), dot, d, 16);
        if (!lane) scores[p] = dot * 0.088388347648f;
    }
    __syncthreads();
    float score = t < length ? scores[t] : -INFINITY;
    float peak = score;
#pragma unroll
    for (int d = 16; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    if (t % 32 == 0) peaks[t / 32] = peak;
    __syncthreads();
    peak = peaks[t % 8];
#pragma unroll
    for (int d = 4; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    float prob = __expf(score - peak);
    scores[t] = prob;
    float sum = sum_warp(prob);
    if (t % 32 == 0) sums[t / 32] = sum;
    __syncthreads();
    float acc[8] = {};
#ifndef __clang__
#pragma unroll 4
#endif
    for (int p = group; p < length; p += 16) {
        auto value = load8(v + p * stride + lane * 8);
        float a = scores[p];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 b = __bfloat1622float2(value.v[j]);
            acc[j * 2] += a * b.x;
            acc[j * 2 + 1] += a * b.y;
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float pair = acc[j] + __shfl_xor_sync(0xffffffff, acc[j], 16);
        if (!(group & 1)) partial[t / 32][j * 16 + lane] = pair;
    }
    __syncthreads();
    if (t < head) {
        float y = 0, z = 0;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            y += partial[r][t];
            z += sums[r];
        }
        dst[(t % 16) * 8 + t / 16] = B(y / z);
    }
}

// One CTA per row. On the last layer, gather only rows that need a prediction.
__device__ __forceinline__ void add_rms(B* residual, const B* delta, const B* w, B* x, int h,
                                        const int* select) {
    __shared__ float sums[8];
    int t = threadIdx.x, i = blockIdx.x;
    int base = (select ? select[i] : i) * h;
    float ss = 0;
    for (int j = t; j < h; j += 256) {
        B val = residual[base + j];
        if (delta) residual[base + j] = val = val + delta[base + j];
        ss += float(val) * float(val);
    }
    ss = sum_warp(ss);
    if (t % 32 == 0) sums[t / 32] = ss;
    __syncthreads();
    float scale = rsqrtf(sum_warp(t % 32 < 8 ? sums[t % 32] : 0.f) / h + 1e-6f);
    for (int j = t; j < h; j += 256)
        x[i * h + j] = B(float(residual[base + j]) * scale) * w[j];
}

// Keep the residual in registers across the reduction. A thread owns
// eight contiguous BF16 values. Handle non-power-of-two warp counts too.
template <int Width>
__device__ __forceinline__ void rms_packed(B* residual, const B* delta, const B* w, B* x,
                                           const int* select) {
    constexpr int warps = Width / 256;
    __shared__ float sums[warps];
    int t = threadIdx.x, i = blockIdx.x;
    int index = (select ? select[i] : i) * Width + t * 8;
    auto v = load8(residual + index);
    auto weights = load8(w + t * 8);
    if (delta) {
        auto d = load8(delta + index);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            v.v[j] = __hadd2(v.v[j], d.v[j]);
        *reinterpret_cast<Pack*>(residual + index) = v;
    }
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = __bfloat1622float2(v.v[j]);
        sum += a.x * a.x + a.y * a.y;
    }
    sum = sum_warp(sum);
    if (t % 32 == 0) sums[t / 32] = sum;
    __syncthreads();
    float total = 0;
#pragma unroll
    for (int r = 0; r < warps; ++r)
        total += sums[r];
    float inv = rsqrtf(total / float(Width) + 1e-6f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = __bfloat1622float2(v.v[j]);
        v.v[j] = __hmul2(__floats2bfloat162_rn(a.x * inv, a.y * inv), weights.v[j]);
    }
    *reinterpret_cast<Pack*>(x + i * Width + t * 8) = v;
}

// One warp handles a whole head, including both halves of split-half RoPE.
// Keys and values go straight to the persistent slot, queries stay in QKV.
__device__ __forceinline__ void prepare(B* qkv, const B* qw, const B* kw, B* keys, B* values,
                                        const Row* rows, int context, int heads, int kv_heads) {
    int i = blockIdx.x / (heads + kv_heads), a = blockIdx.x % (heads + kv_heads), t = threadIdx.x;
    int stride = (heads + 2 * kv_heads) * head;
    bool key = a >= heads;
    B* in = qkv + i * stride + a * head;
    const B* w = key ? kw : qw;
    size_t base = (size_t(rows[i].slot) * context + rows[i].position) * kv_heads * head;
    B* dst = key ? keys + base + (a - heads) * head : in;
    float sq = 0;
#pragma unroll
    for (int j = t; j < head; j += 32) {
        float z = float(in[j]);
        sq += z * z;
    }
    float scale = rsqrtf(sum_warp(sq) / head + 1e-6f);
#pragma unroll
    for (int j = t; j < head / 2; j += 32) {
        float sn, cs;
        sincosf(rows[i].position * exp2f(-19.9315685693f * j / 64.f), &sn, &cs);
        B u = B(float(in[j]) * scale) * w[j];
        B v = B(float(in[j + 64]) * scale) * w[j + 64];
        dst[j] = u * B(cs) - v * B(sn);
        dst[j + 64] = v * B(cs) + u * B(sn);
        if (key) {
            size_t off = base + (a - heads) * head + j;
            values[off] = in[kv_heads * head + j];
            values[off + 64] = in[kv_heads * head + j + 64];
        }
    }
}

// Each warp reduces an interleaved shard of the causal prefix with online
// softmax. Merge eight partial numerators using a common maximum.
template <bool Fast>
__device__ __forceinline__ void attend(const B* qkv, const B* keys, const B* values, B* out,
                                       const Row* rows, int context, int heads, int kv_heads) {
    __shared__ float partial[8][head], peaks[8], sums[8];
    int i = blockIdx.x / heads, a = blockIdx.x % heads;
    int warp = threadIdx.x / 32, t = threadIdx.x % 32;
    int group = a / (heads / kv_heads);
    size_t base = (size_t(rows[i].slot) * context * kv_heads + group) * head;
    const B* q = qkv + (i * (heads + 2 * kv_heads) + a) * head;
    if constexpr (Fast) {
        if (rows[i].position < 256) {
            short_attention(q, keys + base, values + base, out + (i * heads + a) * head,
                            rows[i].position + 1, kv_heads * head);
            return;
        }
    }
    float peak = -INFINITY, denom = 0, acc[4] = {}, query[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        query[j] = float(q[t + 32 * j]);
    for (int p = warp; p <= rows[i].position; p += 8) {
        size_t offset = base + p * kv_heads * head + t;
        float score = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            score += query[j] * float(keys[offset + 32 * j]);
        score = sum_warp(score) * 0.088388347648f;
        float next = fmaxf(peak, score);
        float alpha = __expf(peak - next), beta = __expf(score - next);
        denom = denom * alpha + beta;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[j] = acc[j] * alpha + beta * float(values[offset + 32 * j]);
        peak = next;
    }
    if (!t) {
        peaks[warp] = peak;
        sums[warp] = denom;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
        partial[warp][t + 32 * j] = acc[j];
    __syncthreads();
    int j = threadIdx.x;
    if (j < head) {
        float top = peaks[0], z = 0, y = 0;
#pragma unroll
        for (int r = 1; r < 8; ++r)
            top = fmaxf(top, peaks[r]);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float factor = __expf(peaks[r] - top);
            z += sums[r] * factor;
            y += partial[r][j] * factor;
        }
        out[(i * heads + a) * head + j] = B(y / z);
    }
}

__device__ __forceinline__ void activate(const B* gate_up, B* act, int f) {
    int i = blockIdx.x;
    for (int j = threadIdx.x; j < f; j += blockDim.x) {
        int p = 2 * i * f + j;
        float g = float(gate_up[p]);
        act[i * f + j] = B(g / (1.f + __expf(-g))) * gate_up[p + f];
    }
}

// Flatten rows and columns across the grid, including decode batches
// too small to occupy the device with a single CTA per row.
__device__ __forceinline__ void swiglu_flat(const B* gate_up, B* act, int f, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int gate = i + (i / f) * f;
    float g = float(gate_up[gate]);
    act[i] = B(g / (1.f + __expf(-g))) * gate_up[gate + f];
}

// Coalesced activation pass for large batches. One thread per eight
// elements amortizes row indexing and the BF16 loads/stores.
__device__ __forceinline__ void swiglu_pack(const B* input, B* output, int f, int total) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= total) return;
    int j = i + (i / f) * f;
    auto gate = load8(input + j), up = load8(input + j + f);
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        auto g = __bfloat1622float2(gate.v[a]);
        auto y = __floats2bfloat162_rn(__fdividef(g.x, 1.f + __expf(-g.x)),
                                       __fdividef(g.y, 1.f + __expf(-g.y)));
        gate.v[a] = __hmul2(y, up.v[a]);
    }
    *reinterpret_cast<Pack*>(output + i) = gate;
}

#ifdef FLASH_HOPPER
#include "paged.cuh"

__device__ __forceinline__ void decode_short(const B* qkv, const B* k, const B* v, B* out,
                                             const Row* rows, KVMap map, int heads) {
    int i = blockIdx.x / heads, a = blockIdx.x % heads;
    if (rows[i].slot < 0) return;
    auto off = map.base(rows[i].slot, 0, a / (heads / map.heads));
    auto* q = qkv + (i * (heads + 2 * map.heads) + a) * head;
    short_attention(q, k + off, v + off, out + (i * heads + a) * head, rows[i].position + 1, head);
}
#endif

struct Best {
    float score;
    int id;
};
__device__ Best best(Best a, Best b) {
    return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}
__device__ Best reduce(Best x) {
    for (int d = 16; d; d >>= 1)
        x = best(x, {__shfl_xor_sync(0xffffffff, x.score, d), __shfl_xor_sync(0xffffffff, x.id, d)});
    return x;
}
constexpr int partitions = 128;
template <bool final>
__device__ __forceinline__ void argmax(const B* logits, Best* parts, int* result, int vocab,
                                       const Row* rows, const int* select, int* feedback) {
    __shared__ Best winners[8];
    int t = threadIdx.x, row = final ? blockIdx.x : blockIdx.x / partitions;
    int part = blockIdx.x % partitions;
    Best x{-INFINITY, INT_MAX};
    if constexpr (final) {
        if (t < partitions) x = parts[row * partitions + t];
    } else {
        for (int j = part * 256 + t; j < vocab; j += partitions * 256)
            x = best(x, {float(logits[row * vocab + j]), j});
    }
    x = reduce(x);
    if (t % 32 == 0) winners[t / 32] = x;
    __syncthreads();
    if (t < 32) {
        x = reduce(winners[t % 8]);
        if (t == 0) {
            if constexpr (final) {
                // The prefix of the selection vector is this frame's output
                // offset. Capture never specializes on the ring index.
                result[select[-1] + row] = x.id;
                int slot = rows[select[row]].slot;
                if (feedback && slot >= 0) feedback[slot] = x.id;
            } else
                parts[row * partitions + part] = x;
        }
    }
}

struct Staging {
    Row* rows{};
#ifdef FLASH_HOPPER
    int *pages{}, *schedule{};
#endif
    int *selection{}, *output{};
    int count{};
    cudaEvent_t produced{}, ready{};
};

// The native and custom routes share device functions and launch geometry.
// Flatten head and partition dimensions for nvexec's 1D launch API.
template <auto Kernel, class... Args> __global__ void invoke(Args... args) {
    Kernel(args...);
}

struct Resources {
#ifdef FLASH_NVEXEC
    std::unique_ptr<NvStream> native;
#endif
    bool owns_stream = false;
    bool trace = false;
    void init_stream(const Options& options) {
#ifdef FLASH_NVEXEC
        if (options.backend == Backend::nvexec) {
            native = std::make_unique<NvStream>();
            stream = native->get();
            return;
        }
#endif
        int priority = 0;
        if (options.high_priority) check(cudaDeviceGetStreamPriorityRange(nullptr, &priority));
        check(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, priority));
        owns_stream = true;
    }

#ifdef FLASH_NVEXEC
    template <auto Kernel, class... Args> static auto task(int blocks, int threads, Args... args) {
        // Explicit captures keep host and device closure layouts identical.
        auto fn = [args...] __host__ __device__(cudaStream_t) {
#ifdef __CUDA_ARCH__
            Kernel(args...);
#else
            ((void)args, ...);
#endif
        };
        return NvStream::launch(blocks, threads, fn);
    }
#endif

    template <auto Kernel, class... Args> void launch(int blocks, int threads, Args... args) {
#ifdef FLASH_NVEXEC
        if (native) {
            native->run(task<Kernel>(blocks, threads, args...));
            return;
        }
#endif
        invoke<Kernel><<<blocks, threads, 0, stream>>>(args...);
    }

    cudaStream_t stream{}, copy{};
    cudaEvent_t lookahead{};
#ifdef FLASH_COMPOSE
    cudaStream_t prefill{}, decode{};
    cudaEvent_t handoff{};
#endif
    Staging frames[max_frames]{};
    cublasHandle_t blas{};
    static constexpr size_t workspace_bytes = 32 << 20;
    char* workspace{};
    std::vector<void*> device, pinned;
    struct Graph {
        bool warm = false;
        unsigned long long replays = 0;
        cudaGraphExec_t exec{};
    };
    // A graph captured on a green stream retains its SM allocation even
    // when submitted from another stream. Cache the two captures separately.
    std::map<std::tuple<int, int, int, bool>, Graph> graphs;
    template <class T> T* allocate(size_t n, bool host = false) {
        void* p = nullptr;
        if (host)
            check(cudaMallocHost(&p, n * sizeof(T)));
        else
            check(cudaMalloc(&p, n * sizeof(T)));
        (host ? pinned : device).push_back(p);
        return static_cast<T*>(p);
    }
    ~Resources() {
        if (stream) cudaStreamSynchronize(stream);
        if (copy) cudaStreamSynchronize(copy);
        for (auto& [key, g] : graphs)
            if (g.exec) cudaGraphExecDestroy(g.exec);
        if (blas) cublasDestroy(blas);
        for (auto& f : frames) {
            if (f.ready) cudaEventDestroy(f.ready);
            if (f.produced) cudaEventDestroy(f.produced);
        }
        if (lookahead) cudaEventDestroy(lookahead);
        if (copy) cudaStreamDestroy(copy);
#ifdef FLASH_COMPOSE
        if (handoff) cudaEventDestroy(handoff);
        if (prefill) cudaStreamDestroy(prefill);
#endif
        if (owns_stream) cudaStreamDestroy(stream);
        for (auto p : pinned)
            cudaFreeHost(p);
        for (auto p : device)
            cudaFree(p);
    }
};

#ifdef FLASH_HOPPER
#include "suffix.cuh"
#include "paged_backend.cuh"
#include "gemm.cuh"
#endif

struct Gpu : Runner {
#ifdef FLASH_COMPOSE
    std::unique_ptr<Lanes> lanes;
    bool phase = false;
#endif
#ifdef FLASH_HOPPER
    std::unique_ptr<PagedBackend> paged;
    bool reserve(int slot, int tokens) override { return reserve_prefix(slot, tokens, tokens) != 0; }
    int reserve_prefix(int slot, int positions, int max_positions) override {
        if (!paged) return max_positions;
        auto& pages = paged->pages;
        int covered = pages.reserve_prefix(slot, positions, max_positions);
        if (!covered) return 0;
#ifdef FLASH_COMPOSE
        if (prompts) {
            auto& mirror = prompts->paged->pages;
            std::copy_n(pages.map.data() + slot * pages.width, pages.width,
                        mirror.map.data() + slot * pages.width);
            mirror.changed = true;
        }
#endif
        return covered;
    }
    void release(int slot) noexcept override {
        if (paged) paged->pages.release(slot);
    }
    bool pack_prompts() const noexcept override { return paged && paged->pack; }
#endif
    Resources res;
#ifdef FLASH_QWEN_PROJECTIONS
    std::optional<gpu::Decoder1024> projections;
    B* gated = nullptr;
#endif
#ifdef FLASH_HOPPER
    std::unique_ptr<GemmPlans> gemms;
#endif
    Path path;
    Shape s;
    Limits l;
    B *w, *x, *tmp, *act, *delta, *residual, *attn, *logits, *keys, *values;
    Best* parts;
    Row* rows;
    int *select, *result, *feedback;
    int* history{};
    int result_stride;
    Trace plan;
    int plan_layer = -1;
    bool capture;
    bool fast;
#ifdef FLASH_COMPOSE
    // Own the child after the parent resources so its independent streams
    // drain before the shared model, KV, and slot feedback are destroyed.
    std::unique_ptr<Gpu> prompts;
    sampling::Candidate* candidates{};
    Runner* prompt_runner() noexcept override { return prompts.get(); }
#endif

    Gpu(const Weights& model, Limits limits, const Options& options, cudaStream_t borrowed = nullptr,
        Gpu* shared = nullptr, [[maybe_unused]] bool elastic = false)
        : path(options.path), s(model.shape), l(limits), capture(options.graphs), fast(options.fast) {
        if (options.lookahead_layers > s.layers)
            throw std::invalid_argument("lookahead exceeds the model layer count");
        if (options.suffix && borrowed)
            throw std::invalid_argument("suffix verification requires the continuous Qwen3 runner");
        if (options.lookahead_layers && l.depth > 1 && !shared) {
            plan_layer = s.layers - options.lookahead_layers;
            check(cudaEventCreateWithFlags(&res.lookahead, cudaEventDisableTiming));
        }
        res.trace = options.trace;
        if (borrowed)
            res.stream = borrowed;
        else
            res.init_stream(options);
        if (options.copy_stream) check(cudaStreamCreateWithFlags(&res.copy, cudaStreamNonBlocking));
        plan = describe(s, path);
        if (plan.regions.back().waits.empty()) throw std::logic_error("readback has no producer");
        check(cublasCreate(&res.blas));
        check(cublasSetStream(res.blas, res.stream));
        res.workspace = res.allocate<char>(res.workspace_bytes);
        check(cublasSetWorkspace(res.blas, res.workspace, res.workspace_bytes));
#ifdef FLASH_QWEN_PROJECTIONS
        if (fast && !options.tune_gemm && s.hidden == 1024 && s.q() == 2048 && s.packed() == 4096 &&
            s.ff == 3072) {
            projections.emplace(res.allocate<float>(gpu::Decoder1024::scratch_floats),
                                gpu::NormInput::bf16);
            // The generic plan can reuse x for act after writing the
            // gate and up matrices. A fused kernel needs both live.
            gated = res.allocate<B>(gpu::Decoder1024::max_rows * s.ff);
        }
#endif
#ifdef FLASH_HOPPER
        if (options.tune_gemm) {
            gemms = std::make_unique<GemmPlans>(res);
            gemms->setup();
        }
#endif
#ifdef FLASH_COMPOSE
        if (borrowed && (elastic || options.full_prefill)) {
            res.decode = borrowed;
            check(cudaEventCreateWithFlags(&res.handoff, cudaEventDisableTiming));
            check(cudaStreamCreateWithFlags(&res.prefill, cudaStreamNonBlocking));
        }
#endif
        Limits work = l;
        result_stride = l.slots;
#ifdef FLASH_HOPPER
        if (options.suffix) {
            // Only scratch and readback grow. Page counts, table stride
            // and admission capacity always refer to real request slots.
            int proposals = std::min(l.slots, suffix::max_batch);
            work.slots = std::max(l.slots, proposals * suffix::width);
            work.rows = std::max(l.rows, work.slots);
            result_stride = std::max(l.slots, proposals * (suffix::width + 1));
            history = res.allocate<int>(size_t(l.slots) * l.context);
        }
#endif
        size_t n = work.rows;
        if (shared)
            w = shared->w;
        else {
            w = res.allocate<B>(model.words().size());
            check(
                cudaMemcpy(w, model.words().data(), model.words().size() * 2, cudaMemcpyHostToDevice));
        }
        auto layout = scratch(plan, s, work);
        auto* arena = res.allocate<B>(layout.size);
        x = arena + layout.offset.at("x");
        residual = arena + layout.offset.at("residual");
        delta = arena + layout.offset.at("delta");
        tmp = arena + layout.offset.at("tmp");
        act = arena + layout.offset.at("act");
        attn = arena + layout.offset.at("attn");
        logits = arena + layout.offset.at("logits");
        size_t stride = size_t(l.slots) * l.context * s.kv();
#ifdef FLASH_HOPPER
        if (options.attention != Attention::contiguous) {
            int capacity = shared && shared->paged ? shared->paged->pages.capacity : 0;
            paged = std::make_unique<PagedBackend>(res, s, l, options, capacity, work.slots);
            stride = paged->layer_stride();
        }
#endif
        keys = shared ? shared->keys : res.allocate<B>(size_t(s.layers) * stride);
        values = shared ? shared->values : res.allocate<B>(size_t(s.layers) * stride);
        int selection_words = work.slots + 1;
        if (l.sampling.temperature != 0) {
#ifdef FLASH_COMPOSE
            if (!(l.sampling.temperature > 0.f && std::isfinite(l.sampling.temperature)) ||
                !(l.sampling.top_p > 0.f && l.sampling.top_p <= 1.f) || s.vocab < sampling::top ||
                sampling::candidates(s.vocab) > sampling::tile)
                throw std::invalid_argument("invalid top-20 sampling configuration or vocabulary");
            candidates = res.allocate<sampling::Candidate>(l.slots * sampling::candidates(s.vocab));
            selection_words += l.slots;
#else
            throw std::invalid_argument("build the stream library for top-20 sampling");
#endif
        }
        parts = res.allocate<Best>(work.slots * partitions);
        rows = res.allocate<Row>(n);
        select = res.allocate<int>(selection_words) + 1;
        result = res.allocate<int>(max_frames * result_stride);
        feedback = shared ? shared->feedback : res.allocate<int>(l.slots);
        for (auto& f : res.frames) {
            if (res.copy) check(cudaEventCreateWithFlags(&f.produced, cudaEventDisableTiming));
            check(cudaEventCreateWithFlags(&f.ready, cudaEventDisableTiming));
            f.rows = res.allocate<Row>(n, true);
            f.selection = res.allocate<int>(selection_words, true);
            f.output = res.allocate<int>(result_stride, true);
        }
#ifdef FLASH_HOPPER
        if (paged && paged->prepared) prepare_mixed();
#endif
    }
    const B* weights() const { return w; }
    void embed(const B* table, int n) {
        if (history)
            res.launch<lookup<true>>(n, 256, table, residual, rows, s.hidden, feedback, history,
                                     l.context);
        else
            res.launch<lookup<false>>(n, 256, table, residual, rows, s.hidden, feedback, history,
                                      l.context);
    }
    void norm(const B* scale, int n, bool add, const int* indices = nullptr) {
        if (fast && s.hidden == 1024)
            res.launch<rms_packed<1024>>(n, 128, residual, add ? delta : nullptr, scale, x, indices);
        else if (fast && s.hidden == 2048)
            res.launch<rms_packed<2048>>(n, 256, residual, add ? delta : nullptr, scale, x, indices);
        else if (fast && s.hidden == 2560)
            res.launch<rms_packed<2560>>(n, 320, residual, add ? delta : nullptr, scale, x, indices);
        else
            res.launch<add_rms>(n, 256, residual, add ? delta : nullptr, scale, x, s.hidden, indices);
    }
    void final_norm(const B* scale, int n) { norm(scale, n, true, select); }
#ifdef FLASH_QWEN_PROJECTIONS
    bool short_batch(int n) const { return projections && projections->supports(n); }
    bool fused_output(const B* weights, const B* gain, int n) {
        if (!short_batch(n)) return false;
        projections->residual<2048>(res.stream, attn, weights, residual, gain, x, n);
        return true;
    }
    bool fused_mlp(const B* gate, const B* down, const B* gain, int n) {
        if (!short_batch(n)) return false;
        projections->swiglu(res.stream, x, gate, gated, n);
        if (gain)
            projections->residual<3072>(res.stream, gated, down, residual, gain, x, n);
        else
            linear(gated, down, delta, n, s.ff, s.hidden);
        return true;
    }
#endif
    void linear(const B* in, const B* matrix, B* out, int n, int k, int m) {
#ifdef FLASH_QWEN_PROJECTIONS
        if (m == 4096 && k == 1024 && out == tmp && short_batch(n))
            return projections->qkv(res.stream, in, matrix, out, n);
#endif
#ifdef FLASH_HOPPER
        if (gemms && gemms->invoke(n, k, m, w, s.norm_offset(), matrix, in, out)) return;
#endif
        float one = 1, zero = 0;
        check(cublasGemmEx(res.blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, matrix, CUDA_R_16BF, k,
                           in, CUDA_R_16BF, k, &zero, out, CUDA_R_16BF, m, CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT));
    }
    template <bool Fast> void attention_impl(int layer, const B* qw, const B* kw, int n) {
        size_t offset = size_t(layer) * l.slots * l.context * s.kv();
        auto* k = keys + offset;
        auto* v = values + offset;
        int blocks = n * (s.heads + s.kv_heads);
#ifdef FLASH_NVEXEC
        if (res.native) {
            res.native->run(Resources::task<prepare>(blocks, 32, tmp, qw, kw, k, v, rows, l.context,
                                                     s.heads, s.kv_heads),
                            Resources::task<attend<Fast>>(n * s.heads, 256, tmp, k, v, attn, rows,
                                                          l.context, s.heads, s.kv_heads));
            return;
        }
#endif
        res.launch<prepare>(blocks, 32, tmp, qw, kw, k, v, rows, l.context, s.heads, s.kv_heads);
        res.launch<attend<Fast>>(n * s.heads, 256, tmp, k, v, attn, rows, l.context, s.heads,
                                 s.kv_heads);
    }
    // One marker per compute lane. Only the newest launch controls
    // planning. Each frame keeps its own completion and readback events.
    bool ready_for_lookahead() override {
        if (!res.lookahead) return true;
        auto status = cudaEventQuery(res.lookahead);
        if (status == cudaErrorNotReady) return false;
        check(status);
        return true;
    }
    void attention(int layer, const B* qw, const B* kw, int n) {
        if (layer == plan_layer) {
            cudaStreamCaptureStatus state{};
            check(cudaStreamIsCapturing(res.stream, &state));
            if (state == cudaStreamCaptureStatusActive)
                check(cudaEventRecordWithFlags(res.lookahead, res.stream, cudaEventRecordExternal));
            else
                check(cudaEventRecord(res.lookahead, res.stream));
        }
#ifdef FLASH_HOPPER
        if (paged) {
            auto base = layer * paged->layer_stride();
            paged->attention(layer, n, tmp, qw, kw, keys + base, values + base, attn, rows);
            return;
        }
#endif
        if (fast)
            attention_impl<true>(layer, qw, kw, n);
        else
            attention_impl<false>(layer, qw, kw, n);
    }
    void swiglu(int n) {
        if (fast && n >= 64 && s.ff % 8 == 0)
            res.launch<swiglu_pack>((n * s.ff + 1023) / 1024, 128, tmp, act, s.ff, n * s.ff);
        else if (fast)
            res.launch<swiglu_flat>((n * s.ff + 127) / 128, 128, tmp, act, s.ff, n * s.ff);
        else
            res.launch<activate>(n, 256, tmp, act, s.ff);
    }
    void sample_tokens(int n) {
#ifdef FLASH_COMPOSE
        if (candidates) {
            check(sampling::launch(logits, n, s.vocab, l.sampling, candidates, rows, select, result,
                                   feedback, res.stream));
            return;
        }
#endif
#ifdef FLASH_NVEXEC
        if (res.native) {
            res.native->run(Resources::task<argmax<false>>(n * partitions, 256, logits, parts, result,
                                                           s.vocab, rows, select, feedback),
                            Resources::task<argmax<true>>(n, 256, logits, parts, result, s.vocab, rows,
                                                          select, feedback));
            return;
        }
#endif
        int* next = feedback;
#ifdef FLASH_HOPPER
        // Verification owns the single feedback write for a group of
        // positions. Their independent maxima must never race on a slot.
        if (paged && paged->verifying) next = nullptr;
#endif
        res.launch<argmax<false>>(n * partitions, 256, logits, parts, result, s.vocab, rows, select,
                                  next);
        res.launch<argmax<true>>(n, 256, logits, parts, result, s.vocab, rows, select, next);
    }

    auto graph_id(int region, std::pair<int, int> key) const {
        bool full = false;
#ifdef FLASH_COMPOSE
        full = res.prefill && res.stream == res.prefill;
#endif
#ifdef FLASH_HOPPER
        if (region == 0 && paged && paged->mixed) key.second = -1;
#endif
        return std::make_tuple(region, key.first, key.second, full);
    }

    template <class Body> void instantiate(Resources::Graph& g, Body&& body) {
        cudaGraph_t graph{};
        check(cudaStreamBeginCapture(res.stream, cudaStreamCaptureModeThreadLocal));
        try {
            body();
            check(cudaGetLastError());
        } catch (...) {
            cudaStreamEndCapture(res.stream, &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        check(cudaStreamEndCapture(res.stream, &graph));
        auto status = cudaGraphInstantiate(&g.exec, graph, 0);
        cudaGraphDestroy(graph);
        check(status);
    }

#ifdef FLASH_HOPPER
    void prepare_mixed() {
        // A mixed step needs a leading decode group and at least one
        // prompt. Its actual spans live in the device work list.
        constexpr int prefix = PagedBackend::min_decode;
        if (!paged->split_mixed() || l.slots <= prefix || paged->pages.capacity <= prefix ||
            l.context < 2)
            return;
        int prompts =
            std::min((l.slots - prefix) * l.context, (paged->pages.capacity - prefix) * Pages::size);
        int limit = std::min(l.rows, prefix + prompts);
        if (limit < PrefillPlan::first_mixed) return;
        paged->mixed = true;
        for (int first = PrefillPlan::first_mixed; first <= limit;) {
            auto width = PrefillPlan::mixed_bucket(first, l.rows, true);
            if (!width) break;
            // Capture only the backbone. Leave upload to the first launch.
            // The page table and work list have no requests yet.
            dispatch(path, *this, s, *width, 0, [&](int region, const char*, auto&& body) {
                auto id = graph_id(region, plan.regions[region].key(*width, 0));
                instantiate(res.graphs[id], body);
            });
            first = *width + 1;
        }
        paged->mixed = false;
    }
#endif

    // Keep up to 16 exact prefill shapes. Decode and mixed buckets have
    // their own finite sets of keys, even after a run of unusual prompts.
    template <class Body>
    void replay(int region, std::pair<int, int> key, Body&& body, bool exact_prefill = false) {
        auto id = graph_id(region, key);
        auto it = res.graphs.find(id);
        if (it == res.graphs.end()) {
            if (exact_prefill && prefill_keys == 16) {
                body();
                return;
            }
            if (exact_prefill) ++prefill_keys;
            it = res.graphs.try_emplace(id).first;
        }
        auto& g = it->second;
        if (!g.exec) {
            if (!g.warm) {
                body();
                g.warm = true;
                return;
            }
            instantiate(g, body);
        }
        check(cudaGraphLaunch(g.exec, res.stream));
        ++g.replays;
    }
    int prefill_keys = 0;

#ifdef FLASH_COMPOSE
    Placement* placement{};
    // A gated peer cannot run until the first sample. Let prefill use the
    // whole device, then hand the KV cache to the partitioned decode stream.
    void route(bool prefill) {
        if (!res.prefill) return;
        bool reclaim = !prefill && placement && placement->full.load(std::memory_order_acquire);
        if (reclaim) ++placement->full_decode_batches;
        auto target = prefill || reclaim ? res.prefill : res.decode;
        if (target == res.stream) return;
        check(cudaEventRecord(res.handoff, res.stream));
        check(cudaStreamWaitEvent(target, res.handoff, 0));
        res.stream = target;
        check(cublasSetStream(res.blas, target));
        check(cublasSetWorkspace(res.blas, res.workspace, res.workspace_bytes));
    }
#endif
    void launch(int id, Batch b) override {
#ifdef FLASH_COMPOSE
        route(phase ? !b.concurrent : b.rows.size() > b.select.size());
#endif
#ifdef FLASH_NVEXEC
        if (res.native) {
            res.native->submit([&] { enqueue(id, b); });
            return;
        }
#endif
        enqueue(id, b);
    }
    template <bool recording = false> void enqueue(int id, Batch b, Staging* landing = nullptr) {
        auto& f = recording ? *landing : res.frames[id];
        int n = int(b.rows.size()), count = int(b.select.size());
        f.count = count;
        std::copy(b.rows.begin(), b.rows.end(), f.rows);
        int split_key = 0;
        bool mixed_bucket = false;
        bool full_decode = n == count && n <= 32;
#ifdef FLASH_HOPPER
        if (paged) {
            auto staged = paged->stage(f, b, capture);
            full_decode = n == count && (paged->buckets || n <= 32);
            split_key = paged->splits;
            mixed_bucket = staged.mixed_bucket;
            // Decode pads both axes. Mixed prefill pads only the backbone.
            // Its row count can exceed the capacity of the selection buffer.
            std::fill(f.rows + n, f.rows + staged.rows, Row{-1, 0, 0});
            std::iota(f.selection + 1 + count, f.selection + 1 + staged.samples, count);
            n = staged.rows;
            count = staged.samples;
        }
#endif
        check(cudaMemcpyAsync(rows, f.rows, n * sizeof(Row), cudaMemcpyHostToDevice, res.stream));
        if (count) {
            f.selection[0] = id * result_stride;
            std::copy(b.select.begin(), b.select.end(), f.selection + 1);
            int words = count + 1;
            if (l.sampling.temperature > 0) {
                if (recording || b.random_streams.size() != b.select.size())
                    throw std::invalid_argument("sampling requires a key per live request");
                auto* keys = f.selection + words;
                std::copy(b.random_streams.begin(), b.random_streams.end(), keys);
                std::fill(keys + b.random_streams.size(), keys + count, 0);
                words += count;
            }
            check(cudaMemcpyAsync(select - 1, f.selection, words * sizeof(int), cudaMemcpyHostToDevice,
                                  res.stream));
        }

        // The model regions share the compute stream. Record a single fence
        // after the last producer needed by the independent readback region.
        auto& waits = plan.regions.back().waits;
        auto signal = [&](int region) {
            if (!recording && res.copy && count && region == *waits.rbegin())
                check(cudaEventRecord(f.produced, res.stream));
        };
        if (capture && full_decode) {
            replay(-1, {n, split_key}, [&] { run(path, *this, s, n, count); });
            signal(1);
        } else {
            dispatch(path, *this, s, n, count, [&](int region, const char*, auto&& body) {
                if (capture && !split_key && (region == 0 || count <= 32)) {
                    auto key = plan.regions[region].key(n, count);
                    replay(region, key, body, region == 0 && !mixed_bucket);
                } else
                    body();
                signal(region);
            });
        }
        check(cudaGetLastError());
        if constexpr (recording) {
            // The static graph keeps a separate pinned landing per token.
            // An external event timestamps the point when IDs reach the host.
            check(cudaMemcpyAsync(f.output, result, f.count * sizeof(int), cudaMemcpyDeviceToHost,
                                  res.stream));
            if (f.ready) check(cudaEventRecordWithFlags(f.ready, res.stream, cudaEventRecordExternal));
            return;
        }
        readback(id, f.count);
    }
    void readback(int id, int count) {
        auto& f = res.frames[id];
        // A prompt fragment without samples completes on the producer.
        auto delivery = count && res.copy ? res.copy : res.stream;
        if (count) {
            if (res.copy) check(cudaStreamWaitEvent(delivery, f.produced, 0));
            check(cudaMemcpyAsync(f.output, result + id * result_stride, count * sizeof(int),
                                  cudaMemcpyDeviceToHost, delivery));
        }
        check(cudaEventRecord(f.ready, delivery));
    }
    std::optional<Samples> poll(int id) override {
        auto& f = res.frames[id];
        auto status = cudaEventQuery(f.ready);
        if (status == cudaErrorNotReady) return std::nullopt;
        check(status);
        return Samples(f.output, size_t(f.count));
    }
    void drain() noexcept override {
        cudaStreamSynchronize(res.stream);
        if (res.copy) cudaStreamSynchronize(res.copy);
        if (res.trace) {
#ifdef FLASH_HOPPER
            if (paged)
                std::fprintf(stderr, "page_size=%d high_water=%d capacity=%d kv_bytes=%zu\n",
                             Pages::size, paged->pages.high_water, paged->pages.capacity,
                             paged->layer_stride() * s.layers * 4);
#endif
            for (auto& [id, g] : res.graphs) {
                auto [region, n, count, full] = id;
                if (full) std::fprintf(stderr, "full_device=1 ");
                if (region == -2)
                    std::fprintf(stderr, "graph=suffix rows=%d splits=%d replays=%llu\n", n, count,
                                 g.replays);
                else if (region < 0)
                    std::fprintf(stderr, "graph=decode rows=%d splits=%d replays=%llu\n", n, count,
                                 g.replays);
                else if (!region)
                    std::fprintf(stderr, "graph=backbone rows=%d mixed=%d replays=%llu\n", n,
                                 int(count == -1), g.replays);
                else
                    std::fprintf(stderr, "graph=%s rows=%d samples=%d replays=%llu\n",
                                 plan.regions[region].name.c_str(), n, count, g.replays);
            }
        }
    }
};
#ifdef FLASH_HOPPER
#include "suffix_runner.cuh"
#endif
} // namespace
std::unique_ptr<Runner> make_runner(const Weights& w, Limits l, Options options) {
    options.validate(l);
#ifdef FLASH_HOPPER
    if (options.suffix) return std::make_unique<SuffixRunner>(w, l, options);
#endif
#ifdef FLASH_COMPOSE
    if (options.prefill_sms) {
        int sms = *options.prefill_sms;
        check(cudaFree(nullptr)); // ensure the runtime's primary context is current
        auto lanes = std::make_unique<Lanes>();
        int observed[2048]{};
        lanes->setup(sms, observed);
        if (options.trace)
            std::fprintf(stderr, "decode_sms=%d prefill_sms=%d\n",
                         int(std::count(observed, observed + 1024, 1)),
                         int(std::count(observed + 1024, observed + 2048, 1)));
        bool elastic = sms && !options.fixed_partition;
        auto d = l;
        d.rows = d.slots;
        auto runner = std::make_unique<Gpu>(w, d, options, lanes->streams[0], nullptr, elastic);
        runner->prompts =
            std::make_unique<Gpu>(w, l, options, lanes->streams[1], runner.get(), elastic);
        runner->phase = runner->prompts->phase = true;
        runner->lanes = std::move(lanes);
        return runner;
    }
#endif
    return std::make_unique<Gpu>(w, l, options);
}
#ifdef FLASH_COMPOSE
#include "recording.cuh"

std::unique_ptr<Runner> on_stream(const Weights& w, Limits l, Path path, cudaStream_t stream,
                                  Placement& placement) {
    auto options = Options::from_environment();
    options.path = path;
    options.validate(l);
    auto runner = std::make_unique<Gpu>(w, l, options, stream);
    runner->placement = &placement;
    return runner;
}

// Check the actual SM IDs on replay. A graph captured on a default stream
// and launched on a green stream could otherwise give misleading results.
__global__ void mark_sms(int* seen) {
    unsigned id;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
    if (threadIdx.x == 0 && id < 1024) atomicExch(seen + id, 1);
    __nanosleep(500);
}

void probe_sms(cudaStream_t stream, int* host) {
    Resources r;
    r.stream = stream;
    int* gpu = r.allocate<int>(1024);
    check(cudaMemsetAsync(gpu, 0, 1024 * sizeof(int), stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    mark_sms<<<16384, 256, 0, stream>>>(gpu);
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream, &graph));
    auto& exec = r.graphs[{}].exec;
    auto status = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    check(status);
    check(cudaGraphLaunch(exec, stream));
    check(cudaStreamSynchronize(stream));
    check(cudaMemcpy(host, gpu, 1024 * sizeof(int), cudaMemcpyDeviceToHost));
}
#endif
} // namespace flash::qwen
