// Compare with scalar attention across both sides of the causal boundary.
#include "models/qwen35/paired.cuh"
#include <algorithm>
#include <array>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

namespace {
using namespace flash::qwen35;
using flash::Row;
template <class T> auto buffer(size_t n) {
    T* data;
    check(cudaMallocManaged(&data, n * sizeof(T)));
    return std::unique_ptr<T[], decltype(&cudaFree)>(data, cudaFree);
}

void exercise(const std::vector<int>& positions, int stride) {
    int batch = int(positions.size());
    int n = batch * 2;

    auto q = buffer<B>(n * full_width);
    int size = batch * kvheads * stride * dim;
    auto k = buffer<B>(size), v = buffer<B>(size);
    auto rows = buffer<Row>(n);
    auto scratch = buffer<B>(n * paired::elements_per_row(stride));
    auto out = buffer<B>(n * values);
    std::mt19937 gen(1493);
    std::uniform_real_distribution<float> sample(-1.75f, 1.75f);
    for (int i = 0; i < n * full_width; ++i)
        q[i] = B(sample(gen));
    for (int i = 0; i < batch; ++i) {
        int p = positions[i], slot = p < 0 ? -1 : batch - 1 - i;
        rows[2 * i] = {slot, p, 0};
        rows[2 * i + 1] = {slot, p < 0 ? -1 : p + 1, 0};
        if (slot < 0) continue;
        for (int h = 0; h < kvheads; ++h) {
            int start = (slot * kvheads + h) * stride * dim;
            for (int j = 0; j < (p + 2) * dim; ++j) {
                k[start + j] = B(sample(gen));
                v[start + j] = B(sample(gen));
            }
            // Force the last key to dominate one head in the second position.
            // The first position has the same query but must ignore that key.
            for (int j = 0; j < dim; ++j) {
                B z = k[start + (p + 1) * dim + j];
                for (int a = 0; a < 2; ++a)
                    q[(2 * i + a) * full_width + 4 * h * 2 * dim + j] = B(2.f * float(z));
            }
        }
    }
    Cache cache{k.get(), v.get(), stride};
    paired::launch(q.get(), rows.get(), cache, n, scratch.get(), out.get(), nullptr);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    // Compute both positions separately with a double-precision softmax.
    float max_err = 0;
    for (int row = 0; row < n; ++row) {
        auto r = rows[row];
        if (r.position < 0) {
            for (int j = 0; j < values; ++j)
                if (float(out[row * values + j]) != 0) throw std::runtime_error("nonzero padding");
            continue;
        }
        for (int h = 0; h < heads; ++h) {
            int start = (r.slot * kvheads + h / (heads / kvheads)) * stride * dim;
            auto* query = q.get() + row * full_width + 2 * h * dim;
            std::vector<double> score(r.position + 1);
            for (int t = 0; t <= r.position; ++t) {
                for (int j = 0; j < dim; ++j)
                    score[t] += double(float(query[j])) * float(k[start + t * dim + j]);
                score[t] /= std::sqrt(double(dim));
            }
            double peak = *std::max_element(score.begin(), score.end()), den = 0;
            std::array<double, dim> y{};
            for (int t = 0; t <= r.position; ++t) {
                double p = std::exp(score[t] - peak);
                den += p;
                for (int j = 0; j < dim; ++j)
                    y[j] += p * float(v[start + t * dim + j]);
            }
            for (int j = 0; j < dim; ++j) {
                float expected = y[j] / den / (1. + std::exp(-double(float(query[dim + j]))));
                float actual = out[(row * heads + h) * dim + j];
                float err = std::abs(actual - expected);
                max_err = std::max(max_err, err);
                // Allow BF16 rounding and a small absolute tolerance near zero.
                if (!(err <= 2e-5f + .004f * std::abs(expected)))
                    throw std::runtime_error("attention mismatch at row " + std::to_string(row) +
                                             ", head " + std::to_string(h) + ", channel " +
                                             std::to_string(j) + ", got " + std::to_string(actual) +
                                             " vs " + std::to_string(expected));
            }
        }
    }
    std::cout << "stride " << stride << " rows " << n << " max abs " << max_err << '\n';
}
} // namespace

int main() {
    exercise({0, 1, -1, 15, 31, 32, 63, 64, 126, 127, 128, 255, 256, 257}, 259);
    exercise({-1, 1022, 1023, 4094}, 4096);
    exercise({8190}, 8192);
}
