#include "../src/models/qwen3_tts/native/linear.cuh"
#include <iostream>
#include <random>

namespace {
using namespace flash::qwen3_tts::native;

void exercise() {
    constexpr int rows = 129, n = rows * 1024;
    Storage pool;
    Stream stream;
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    std::vector<BF> host(n);
    auto random = [&](size_t count) {
        auto p = pool.alloc<BF>(count);
        for (size_t i = 0; i < count; ++i)
            host[i] = BF(normal(rng));
        check(cudaMemcpy(p, host.data(), count * sizeof(BF), cudaMemcpyHostToDevice));
        return p;
    };
    auto x = random(n), delta = random(n), scale = random(1024);
    auto input = pool.alloc<BF>(n), expected = pool.alloc<BF>(n), actual = pool.alloc<BF>(n);
    check(cudaMemcpyAsync(input, x, n * sizeof(BF), cudaMemcpyDeviceToDevice, stream));
    add<<<n / 256, 256, 0, stream>>>(input, delta, n);
    rms<1024><<<rows, 256, 0, stream>>>(input, scale, expected, 1.e-6f);
    residual_norm<<<rows, 32, 0, stream>>>(x, delta, scale, actual);
    check(cudaGetLastError());
    stream.sync();
    auto compare = [&](BF* a, BF* b) {
        std::vector<BF> other(n);
        check(cudaMemcpy(host.data(), a, n * sizeof(BF), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(other.data(), b, n * sizeof(BF), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i)
            if (float(host[i]) != float(other[i]))
                throw std::runtime_error("residual normalization mismatch at " + std::to_string(i));
    };
    compare(x, input);
    compare(actual, expected);
}
} // namespace

int main() {
    try {
        exercise();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
