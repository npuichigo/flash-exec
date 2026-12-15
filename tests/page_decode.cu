// Exercise the single-page update directly, including re-ordered pages,
// masked warps, the very last token of a page and a padded graph row.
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

template <int G, int Mma> void exercise() {
    constexpr int n = 6, kv = 2, heads = G * kv, width = (heads + 2 * kv) * head;
    constexpr int tokens = Pages::size, cache = (n - 1) * kv * tokens * head;
    const int positions[n] = {0, 1, 31, 128, 255, 0};
    auto ids = buffer<int>(n - 1);
    auto rows = buffer<Row>(n);
    for (int i = 0; i < n - 1; ++i) {
        rows[i] = {i, positions[i], 7};
        ids[i] = (i + 3) % (n - 1);
    }
    rows[n - 1] = {-1, 0, 0};
    KVMap map{ids.get(), 1, kv};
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
    fused<G, Mma>
        <<<n * kv, 256>>>(x.get(), k.get(), v.get(), rows.get(), map, heads, norm, result.get());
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
            int base = i == n - 1 ? 0 : (ids[i] * kv + a / G) * tokens * head;
            int off = (i * heads + a) * head;
            std::array<double, head> values{};
            double total = 0;
            for (int t = 0; i < n - 1 && t <= positions[i]; ++t) {
                double dot = 0;
                for (int j = 0; j < head; ++j)
                    dot += double(float(x[i * width + a * head + j])) * float(rk[base + t * head + j]);
                double prob = std::exp(dot / std::sqrt(double(head)));
                total += prob;
                for (int j = 0; j < head; ++j)
                    values[j] += prob * float(rv[base + t * head + j]);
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
    flash::qwen::exercise<2, 0>();
    flash::qwen::exercise<2, 2>();
    flash::qwen::exercise<4, 2>();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
