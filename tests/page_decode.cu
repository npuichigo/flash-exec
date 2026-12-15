// Check fused attention and cache updates on either side of slice and
// page boundaries. Padded rows must never touch the page table.
#include "cuda/attention/mma.cuh"
#include "cuda/check.cuh"
#include "flash/models/qwen3/model.hpp"
#include "flash/paged.hpp"
#include <cuda_bf16.h>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>

namespace flash::qwen {
namespace {
using B = __nv_bfloat16;
using gpu::check;
#include "models/qwen3/vectors.cuh"
#include "models/qwen3/paged.cuh"

template <class T> auto buffer(size_t size) {
    T* data;
    check(cudaMallocManaged(&data, size * sizeof(T)));
    return std::unique_ptr<T[], decltype(&cudaFree)>(data, cudaFree);
}

__global__ void prepare(B* x, B* k, B* v, const Row* rows, KVMap map, int heads, PageNorm norm, int n,
                        B* out) {
    prepare_pages<4>(x, norm.query, norm.key, k, v, rows, map, heads, norm.rotary, n, nullptr, out);
}

template <int G, int Mma>
__global__ void fused(const B* x, B* k, B* v, const Row* rows, KVMap map, int heads, PageNorm norm,
                      B* out) {
    decode_pages<G, Mma, true>(x, k, v, nullptr, rows, map, heads, 1, nullptr, norm, out);
}

__global__ void split(const B* x, B* k, B* v, Partial* states, const Row* rows, KVMap map, int heads,
                      int pieces, PageNorm norm, B* out) {
    split_decode(x, k, v, states, rows, map, heads, pieces, norm, out);
}

__global__ void merge(const Partial* states, B* out, const Row* rows, int heads, int pieces) {
    merge_pages<split_span>(states, out, rows, heads, pieces, nullptr);
}

template <int G, int Mma, int pages, int N> void exercise(const int (&positions)[N]) {
    constexpr int n = N + 1, kv = 2, heads = G * kv, width = (heads + 2 * kv) * head;
    constexpr int tokens = pages * Pages::size, cache = N * kv * tokens * head;
    auto ids = buffer<int>(N * pages);
    // Reverse page order and wrap across slots. A logical page need not
    // follow the preceding one in the physical cache.
    for (int i = 0; i < N * pages; ++i)
        ids[i] = (N * pages + 3 - i) % (N * pages);
    auto rows = buffer<Row>(n);
    for (int i = 0; i < N; ++i)
        rows[i] = {i, positions[i], 7};
    rows[N] = {-1, 0, 0};
    KVMap map{ids.get(), pages, kv};
    auto x = buffer<B>(n * width), k = buffer<B>(cache), v = buffer<B>(cache);
    auto rk = buffer<B>(cache), rv = buffer<B>(cache);
    auto w = buffer<B>(2 * head), table = buffer<B>(tokens * head);
    auto result = buffer<B>(n * heads * head), scratch = buffer<B>(n * heads * head);
    for (int j = 0; j < n * width; ++j)
        x[j] = B(sinf(j * 0.035f) + 0.2f * cosf(j * 0.07f));
    for (int j = 0; j < cache; ++j) {
        k[j] = rk[j] = B(sinf(j * 0.062f));
        v[j] = rv[j] = B(cosf(j * 0.21f));
    }
    for (int j = 0; j < 2 * head; ++j)
        w[j] = B(0.95f + 0.3f * cosf(j * 0.27f));
    for (int j = 0; j < tokens * head; ++j)
        table[j] = B(cosf(j * 0.95f));
    for (int j = 0; j < n * heads * head; ++j)
        result[j] = B(NAN);
    PageNorm norm{w.get(), w.get() + head, table.get()};
    auto states = buffer<Partial>(n * pages * 2 * heads);
    if constexpr (pages == 1) {
        fused<G, Mma>
            <<<n * kv, 256>>>(x.get(), k.get(), v.get(), rows.get(), map, heads, norm, result.get());
    } else {
        static_assert(G == 2 && !Mma);
        constexpr int pieces = 2 * pages;
        split<<<n * kv * pieces, 256>>>(x.get(), k.get(), v.get(), states.get(), rows.get(), map, heads,
                                        pieces, norm, result.get());
        check(cudaGetLastError());
        merge<<<n * heads, 32>>>(states.get(), result.get(), rows.get(), heads, pieces);
    }
    check(cudaGetLastError());
    // This independent launch uses the normal prefill path to produce
    // rotated queries and the expected K/V contents in separate storage.
    prepare<<<(n * (heads + kv) + 3) / 4, 128>>>(x.get(), rk.get(), rv.get(), rows.get(), map, heads,
                                                 norm, n, scratch.get());
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    for (int j = 0; j < cache; ++j)
        if (float(k[j]) != float(rk[j]) || float(v[j]) != float(rv[j]))
            throw std::runtime_error("incorrect KV append or write to another position");

    for (int i = 0; i < n; ++i)
        for (int a = 0; a < heads; ++a) {
            int off = (i * heads + a) * head;
            std::array<double, head> values{};
            double total = 0;
            for (int t = 0; i < N && t <= positions[i]; ++t) {
                int page = ids[i * pages + t / Pages::size];
                int base = ((page * kv + a / G) * Pages::size + t % Pages::size) * head;
                double dot = 0;
                for (int j = 0; j < head; ++j)
                    dot += double(float(x[i * width + a * head + j])) * float(rk[base + j]);
                double prob = std::exp(dot / std::sqrt(double(head)));
                total += prob;
                for (int j = 0; j < head; ++j)
                    values[j] += prob * float(rv[base + j]);
            }
            for (int j = 0; j < head; ++j) {
                double want = total ? values[j] / total : 0.;
                double actual = float(result[off + j]);
                // Values are in [-1,1]. The MMA path rounds the unnormalized
                // probabilities to BF16 as well as the output.
                if (!std::isfinite(actual) || std::abs(actual - want) > (total ? 0.01 : 0.))
                    throw std::runtime_error("page attention differs from the causal reference");
            }
        }
}
} // namespace
} // namespace flash::qwen

int main() try {
    constexpr int single[] = {0, 1, 31, 128, 255};
    flash::qwen::exercise<2, 0, 1>(single);
    flash::qwen::exercise<2, 2, 1>(single);
    flash::qwen::exercise<4, 2, 1>(single);
    flash::qwen::exercise<2, 0, 2>({0, 1, 31, 127, 128, 129, 255, 256, 257, 383, 384, 511});
    flash::qwen::exercise<2, 0, 3>({127, 255, 384, 511, 512, 640, 767});
    flash::qwen::exercise<2, 0, 4>({256, 383, 640, 768, 895, 896, 1023});
    flash::qwen::exercise<2, 0, 8>({127, 1024, 2047});
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
