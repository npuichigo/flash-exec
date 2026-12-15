#include "../src/models/qwen3_tts/native/attention.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

namespace {
using namespace flash::qwen3_tts::native;
constexpr int lanes = 3, positions = 16, cache = positions * 1024;

std::vector<BF> read_back(const BF* device, int n) {
    std::vector<BF> host(n);
    check(cudaMemcpy(host.data(), device, n * sizeof(BF), cudaMemcpyDeviceToHost));
    return host;
}

// Use the main Talker head transform, then compute causal attention on the
// host. The first two queries have different prefixes even in the same launch.
void compare(const BF* qkv, const BF* out, const BF* k, const BF* v, int last) {
    for (int h = 0; h < 16; ++h) {
        const BF* q = qkv + h * 128;
        int offset = h / 2 * 128;
        std::array<double, positions> score{};
        for (int t = 0; t <= last; ++t) {
            for (int i = 0; i < 128; ++i)
                score[t] += double(float(q[i])) * float(k[t * 1024 + offset + i]);
            score[t] /= std::sqrt(128.);
        }
        double peak = *std::max_element(score.begin(), score.begin() + last + 1);
        double sum = 0;
        for (int t = 0; t <= last; ++t)
            sum += score[t] = std::exp(score[t] - peak);
        for (int i = 0; i < 128; ++i) {
            double expected = 0;
            for (int t = 0; t <= last; ++t)
                expected += score[t] * float(v[t * 1024 + offset + i]);
            double diff = std::abs(expected / sum - float(out[h * 128 + i]));
            if (!(diff < 0.02))
                throw std::runtime_error("attention mismatch at position " + std::to_string(last) +
                                         " head " + std::to_string(h));
        }
    }
}

void exercise() {
    Storage pool;
    std::mt19937 rng(174);
    std::normal_distribution<float> sample;
    auto upload = [&](BF* dst, int n, float mean, float scale) {
        std::vector<BF> host(n);
        for (auto& x : host)
            x = BF(mean + sample(rng) * scale);
        check(cudaMemcpy(dst, host.data(), n * sizeof(BF), cudaMemcpyHostToDevice));
    };
    auto q = pool.alloc<BF>(128), k = pool.alloc<BF>(128), trig = pool.alloc<BF>(positions * 128);
    upload(q, 128, 1, .3f);
    upload(k, 128, 1, .3f);
    frequencies<<<4, 256>>>(trig, positions, 128, 1.e6f);
    auto keys = pool.alloc<BF>(lanes * cache), values = pool.alloc<BF>(lanes * cache);
    auto ref_k = pool.alloc<BF>(lanes * cache), ref_v = pool.alloc<BF>(lanes * cache);
    for (auto* p : {keys, values, ref_k, ref_v})
        check(cudaMemset(p, 0, lanes * cache * sizeof(BF)));
    auto input = pool.alloc<BF>(lanes * 2 * 4096), ref = pool.alloc<BF>(lanes * 2 * 4096);
    auto output = pool.alloc<BF>(lanes * 2 * 2048);
    for (int start = 0; start < positions;) {
        int width = start ? 1 : 2;
        int rows = lanes * width;
        upload(input, rows * 4096, 0, 1);
        check(cudaMemcpy(ref, input, rows * 4096 * sizeof(BF), cudaMemcpyDeviceToDevice));
        Position pos{nullptr, nullptr, start, nullptr, cache, 0};
        prepare_heads<<<dim3(32, width, lanes), 128>>>(ref, ref_k, ref_v, q, k, trig, pos);
        if (width == 2)
            predictor_attention<2>
                <<<dim3(8, lanes), 256>>>(input, keys, values, output, q, k, trig, start);
        else
            predictor_attention<1>
                <<<dim3(8, lanes), 128>>>(input, keys, values, output, q, k, trig, start);
        check(cudaGetLastError());
        auto expected_k = read_back(ref_k, lanes * cache), expected_v = read_back(ref_v, lanes * cache);
        if (read_back(keys, lanes * cache) != expected_k ||
            read_back(values, lanes * cache) != expected_v)
            throw std::runtime_error("predictor cache mismatch at position " + std::to_string(start));
        auto queries = read_back(ref, rows * 4096), actual = read_back(output, rows * 2048);
        for (int row = 0; row < rows; ++row) {
            int base = row / width * cache;
            compare(queries.data() + row * 4096, actual.data() + row * 2048, expected_k.data() + base,
                    expected_v.data() + base, start + row % width);
        }
        start += width;
    }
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
