// A consumer of the attention provider with no model or scheduler dependency.
#include "cuda/attention/providers.cuh"
#include "cuda/check.cuh"
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>

using flash::gpu::check;

template <class T> auto buffer(size_t count) {
    void* data{};
    check(cudaMallocManaged(&data, count * sizeof(T)));
    return std::unique_ptr<T[], decltype(&cudaFree)>(static_cast<T*>(data), cudaFree);
}

int main() try {
    using namespace flash;
    using B = __nv_bfloat16;
    int device{}, sms{};
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    constexpr int dim = 128, heads = 2, n = 2, kv_heads = 1;
    const Row rows[] = {{0, 0, 7}, {0, 1, 8}};
    PrefillPlan plan(sms, heads, 1, n, 1);
    auto table = buffer<int>(1);
    auto work = buffer<int>(plan.words());
    table[0] = 1; // Leave the first physical page empty to test page translation.
    plan.build(rows, work.get());

    // Zero queries and keys give uniform weights over the causal prefix.
    // Both query heads should read 2 for row zero and (2 + 4) / 2 for row one.
    constexpr int packed = n * (heads + 2 * kv_heads) * dim;
    constexpr int page = Pages::size * dim;
    auto q = buffer<B>(packed);
    auto k = buffer<B>(2 * page);
    auto v = buffer<B>(2 * page);
    auto out = buffer<B>(n * heads * dim);
    std::fill_n(q.get(), packed, B(0.f));
    std::fill_n(k.get(), 2 * page, B(0.f));
    std::fill_n(v.get(), 2 * page, B(0.f));
    std::fill_n(v.get() + page, dim, B(2.f));
    std::fill_n(v.get() + page + dim, dim, B(4.f));
    check(paged_prefill(q.get(), k.get(), v.get(), out.get(), n, kv_heads, table.get(), plan,
                        work.get(), nullptr));
    check(cudaDeviceSynchronize());
    for (int i = 0; i < n * heads * dim; ++i) {
        float expected = i < heads * dim ? 2.f : 3.f;
        if (!(std::abs(float(out[i]) - expected) < 0.02f))
            throw std::runtime_error("unexpected paged attention result");
    }
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
