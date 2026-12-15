// Exercise Token2Wav operations against CPU references without a
// checkpoint, cuBLAS or a PyTorch process.
#include "../src/models/qwen25_omni/attention.cu"
#include "../src/models/qwen25_omni/projection.cu"
#include "../src/models/qwen25_omni/vocoder.cu"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <numbers>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void check(int error) {
    if (error) throw std::runtime_error(cudaGetErrorString(cudaError_t(error)));
}

template <class T> auto buffer(size_t n) {
    T* data;
    check(cudaMallocManaged(&data, n * sizeof(T)));
    return std::unique_ptr<T[], decltype(&cudaFree)>(data, cudaFree);
}

auto inputs(int size) {
    static std::mt19937 random(541);
    std::normal_distribution<float> normal(0.f, 0.6f);
    auto data = buffer<float>(size);
    for (int i = 0; i < size; ++i)
        data[i] = normal(random);
    return data;
}

void compare(float actual, double expected, const char* name) {
    if (!(std::abs(actual - expected) <= 2.e-5 * (1 + std::abs(expected))))
        throw std::runtime_error(std::string(name) + " mismatch at " + std::to_string(actual) +
                                 " versus " + std::to_string(expected));
}

float unpack(const __nv_bfloat16* parts, int index, int n) {
    auto one = parts + index / n * (3 * n) + index % n;
    return float(one[0]) + float(one[n]) + float(one[n * 2]);
}

void attention(int frames, int neighbor) {
    constexpr int batch = 2;
    int rows = frames * batch;
    auto x = inputs(rows * 3072), bias = inputs(3072), c = inputs(rows * 64), s = inputs(rows * 64);
    auto packed = buffer<__nv_bfloat16>(rows * 3072);
    for (int i = 0; i < rows * 64; i += 2) {
        float t = c[i];
        c[i] = c[i + 1] = std::cos(t);
        s[i] = s[i + 1] = std::sin(t);
    }
    auto pairs = [](auto& array) { return reinterpret_cast<float2*>(array.get()); };
    check(flash_omni_attention(pairs(x), pairs(bias), pairs(c), pairs(s), packed.get(), batch, frames,
                               neighbor, nullptr));
    check(cudaDeviceSynchronize());

    for (int i = 0; i < rows * 3072; ++i)
        x[i] += bias[i % 3072];
    for (int row = 0; row < rows; ++row) {
        for (int offset : {0, 1024})
            for (int i = 0; i < 64; i += 2) {
                auto pair = x.get() + 3072 * row + offset + i;
                auto a = pair[0], b = pair[1];
                int position = row * 64 + i;
                pair[0] = a * c[position] - b * s[position];
                pair[1] = a * s[position] + b * c[position];
            }
    }
    for (int row = 0; row < rows; ++row)
        for (int h = 0; h < 16; ++h) {
            auto q = x.get() + row * 3072 + h * 64;
            std::array<double, 64> weighted{};
            double sum = 0;
            for (int j = 0; j < frames; ++j) {
                int dist = j / 24 - row % frames / 24;
                if (dist != 0 && dist != neighbor) continue;
                auto k = x.get() + (row / frames * frames + j) * 3072 + 1024 + h * 64;
                double dot = 0;
                for (int i = 0; i < 64; ++i)
                    dot += double(q[i]) * k[i];
                double weight = std::exp(dot / 8);
                sum += weight;
                for (int i = 0; i < 64; ++i)
                    weighted[i] += weight * k[1024 + i];
            }
            for (int i = 0; i < 64; ++i)
                compare(unpack(packed.get(), row * 1024 + h * 64 + i, 1024), weighted[i] / sum,
                        "attention");
        }
}

void modulation(bool update) {
    constexpr int rows = 7;
    auto x = inputs(rows * 1024), delta = inputs(rows * 1024), bias = inputs(1024),
         table = inputs(3072);
    auto packed = buffer<__nv_bfloat16>(rows * 3072);
    std::vector<float> initial(x.get(), x.get() + rows * 1024);
    auto vec = [](auto& array) { return reinterpret_cast<float4*>(array.get()); };
    check(flash_omni_norm(vec(x), update ? vec(delta) : nullptr, update ? vec(bias) : nullptr,
                          vec(table) + (update ? 0 : 256), packed.get(), rows, nullptr));
    check(cudaDeviceSynchronize());
    for (int row = 0; row < rows; ++row) {
        double mean = 0, var = 0;
        for (int j = 0; j < 1024; ++j) {
            int i = row * 1024 + j;
            double v = initial[i] + (update ? table[j] * (delta[i] + bias[j]) : 0);
            compare(x[i], v, "residual");
            mean += v / 1024;
            var += v * v / 1024;
        }
        for (int j = 0; j < 1024; ++j) {
            int i = row * 1024 + j;
            double z = (x[i] - mean) / std::sqrt(var - mean * mean + 1.e-6);
            compare(unpack(packed.get(), i, 1024), z * (1 + table[2048 + j]) + table[1024 + j],
                    "normalization");
        }
    }
}

void activation() {
    constexpr int rows = 5;
    auto x = inputs(rows * 2048), bias = inputs(2048);
    auto packed = buffer<__nv_bfloat16>(rows * 6144);
    check(flash_omni_gelu(reinterpret_cast<float4*>(x.get()), reinterpret_cast<float4*>(bias.get()),
                          packed.get(), rows, nullptr));
    check(cudaDeviceSynchronize());
    for (int i = 0; i < rows * 2048; ++i) {
        double a = x[i] + bias[i % 2048];
        double expected =
            a * 0.5 * (1 + std::tanh(std::sqrt(2 / std::numbers::pi) * (a + 0.044715 * a * a * a)));
        compare(unpack(packed.get(), i, 2048), expected, "GELU");
    }
}
// The CPU materializes the replicated input and the full stride-two
// transposed convolution, then crops and downsamples the result.
void vocoder(int length) {
    constexpr int batch = 2, channels = 3;
    auto x = inputs(batch * channels * length), up = inputs(12), down = inputs(12);
    auto params = buffer<float2>(channels);
    auto y = buffer<float>(batch * channels * length);
    for (int j = 0; j < channels; ++j)
        params[j] = {1.5f + j, 0.5f + j};
    check(flash_omni_snake(x.get(), y.get(), params.get(), up.get(), down.get(), batch, channels,
                           length, nullptr));
    check(cudaDeviceSynchronize());

    for (int row = 0; row < batch * channels; ++row) {
        std::vector<double> filtered(2 * length + 30);
        for (int j = 0; j < length + 10; ++j) {
            double value = x[row * length + std::clamp(j - 5, 0, length - 1)];
            for (int k = 0; k < 12; ++k)
                filtered[j * 2 + k] += 2 * up[k] * value;
        }
        auto [frequency, gain] = params[row % channels];
        for (auto& value : filtered) {
            double wave = std::sin(frequency * value);
            value += gain * wave * wave;
        }
        for (int j = 0; j < length; ++j) {
            double expected = 0;
            for (int k = 0; k < 12; ++k)
                expected += down[k] * filtered[15 + std::clamp(j * 2 - 5 + k, 0, length * 2 - 1)];
            compare(y[row * length + j], expected, "vocoder activation");
        }
    }
}
} // namespace

int main() {
    try {
        modulation(false);
        modulation(true);
        activation();
        for (int length : {1, 255, 256, 257, 530})
            vocoder(length);
        for (int frames : {16, 24, 50})
            for (int neighbor : {-1, 0, 1})
                attention(frames, neighbor);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
