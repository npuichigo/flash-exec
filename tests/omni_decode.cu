// Weight-free check of both decode layouts, including inactive and reused slots.
#include "../src/models/qwen25_omni/decode.cu"
#include "omni_cuda.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

namespace {
auto inputs(int size) {
    static std::mt19937 random(312);
    std::normal_distribution<float> normal(0.f, 0.8f);
    auto data = buffer<BF>(size);
    for (int i = 0; i < size; ++i)
        data[i] = BF(normal(random));
    return data;
}

void close(float got, float ref) {
    if (!(std::abs(got - ref) <= 0.0004f + 0.008f * std::abs(ref)))
        throw std::runtime_error("unexpected decode result " + std::to_string(got) + " for " +
                                 std::to_string(ref));
}

void attention(int dim, int heads) {
    // Live rows arrive out of order. Include the first and last column,
    // nonempty left padding, partial stripes and a private padding slot.
    constexpr int count = 6, capacity = 303, total = 12;
    const int size = total * capacity * 2 * dim;
    auto cache_k = inputs(size), cache_v = inputs(size);
    auto q = inputs(count * heads * dim), k = inputs(count * 2 * dim), v = inputs(count * 2 * dim);
    auto cosines = inputs(3 * count * dim), sines = inputs(3 * count * dim);
    auto slots = buffer<Index>(count), rows = buffer<Index>(count), starts = buffer<Index>(total);
    auto output = buffer<BF>(count * heads * dim);
    std::fill_n(starts.get(), total, 0);
    for (int i = 0; i < count; ++i) {
        slots[i] = std::array{3, 0, 5, 2, 1, 11}[i];
        rows[i] = std::array{0, 43, 78, 181, 302, 123}[i];
        starts[slots[i]] = std::array{0, 42, 48, 47, 0, 60}[i];
    }
    std::vector<BF> keys(cache_k.get(), cache_k.get() + size),
        values(cache_v.get(), cache_v.get() + size);
    auto run = [&](int n, int length, int width) {
        return flash_omni_decode(q.get(), k.get(), v.get(), cosines.get(), sines.get(), cache_k.get(),
                                 cache_v.get(), slots.get(), rows.get(), starts.get(), output.get(), n,
                                 length, width, nullptr);
    };
    if (run(0, capacity, dim) != cudaErrorInvalidValue ||
        run(count, 32769, dim) != cudaErrorInvalidValue ||
        run(count, capacity, 80) != cudaErrorInvalidValue)
        throw std::runtime_error("bad decode shape accepted");
    check(run(count, capacity, dim));
    check(cudaDeviceSynchronize());

    for (int i = 0; i < count; ++i) {
        auto rotate = [&](const BF* a, int j) {
            int axis = j % (dim / 2);
            if (axis < 16)
                axis = 0;
            else if (dim == 64 || axis < 16 + 24)
                axis = 1;
            else
                axis = 2;
            int pos = (axis * count + i) * dim + j;
            BF x = BF(float(a[j]) * float(cosines[pos]));
            BF y = BF(float(a[(j + dim / 2) % dim]) * float(sines[pos]));
            return BF(float(x) + (j < dim / 2 ? -float(y) : float(y)));
        };
        const int first = int(starts[slots[i]]), last = int(rows[i]);
        for (int head = 0; head < heads; ++head) {
            int group = head / (heads / 2);
            int base = (int(slots[i]) * capacity * 2 + group) * dim;
            int projected = (i * 2 + group) * dim, at = (i * heads + head) * dim;
            std::vector<float> query(dim);
            for (int j = 0; j < dim; ++j) {
                query[j] = float(rotate(q.get() + at, j));
                keys[base + last * 2 * dim + j] = rotate(k.get() + projected, j);
                values[base + last * 2 * dim + j] = v[projected + j];
            }
            std::vector<double> scores;
            for (int col = first; col <= last; ++col) {
                double score = 0;
                for (int j = 0; j < dim; ++j)
                    score += double(query[j]) * float(keys[base + col * 2 * dim + j]);
                scores.push_back(score / std::sqrt(double(dim)));
            }
            double peak = *std::max_element(scores.begin(), scores.end());
            double sum = 0;
            std::vector<double> result(dim);
            for (int col = first; col <= last; ++col) {
                double prob = std::exp(scores[col - first] - peak);
                sum += prob;
                for (int j = 0; j < dim; ++j)
                    result[j] += prob * float(values[base + col * 2 * dim + j]);
            }
            for (int j = 0; j < dim; ++j)
                close(float(output[at + j]), float(result[j] / sum));
        }
    }
    // Check every append and the rest of the allocation, including other
    // requests and stale history on either side of the valid interval.
    for (int j = 0; j < size; ++j)
        if (float(cache_k[j]) != float(keys[j]) || float(cache_v[j]) != float(values[j]))
            throw std::runtime_error("unexpected KV write");
}

void normalization(int width) {
    constexpr int rows = 5;
    constexpr float eps = 1e-6f;
    auto x = inputs(rows * width), step = inputs(rows * width), weight = inputs(width);
    auto residual = buffer<BF>(rows * width), normalized = buffer<BF>(rows * width);
    // Leave one entire row exactly zero to check the epsilon path.
    for (int i = 0; i < width; ++i)
        step[i] = BF(-float(x[i]));
    auto run = [&](int cols) {
        return flash_omni_add_norm(x.get(), step.get(), weight.get(), residual.get(), normalized.get(),
                                   rows, cols, eps, nullptr);
    };
    if (run(width - 1) != cudaErrorInvalidValue) throw std::runtime_error("bad RMS width accepted");
    check(run(width));
    check(cudaDeviceSynchronize());
    for (int i = 0; i < rows; ++i) {
        double sum = 0;
        for (int j = 0; j < width; ++j) {
            int p = i * width + j;
            float value = float(BF(float(x[p]) + float(step[p])));
            close(float(residual[p]), value);
            sum += double(value) * value;
        }
        for (int j = 0; j < width; ++j) {
            int p = i * width + j;
            BF y = BF(float(float(residual[p]) / std::sqrt(sum / width + eps)));
            close(float(normalized[p]), float(y) * float(weight[j]));
        }
    }
}
} // namespace

int main() {
    for (auto [dim, heads] : {std::pair{64, 14}, std::pair{128, 16}}) {
        attention(dim, heads);
        normalization(dim * heads);
    }
    std::cout << "Omni decode attention, KV writes and residual RMSNorm passed\n";
}
