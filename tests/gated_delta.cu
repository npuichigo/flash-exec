// Compare both decode widths to a CPU recurrence, independently of
// the projection library. Alternate slot order and reject every other
// proposal so that both history wraparound and state rollback matter.
#include "models/qwen35/delta.cuh"
#include <algorithm>
#include <array>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

namespace {
using namespace flash::qwen35;

template <class T> auto buffer(size_t n) {
    T* data;
    check(cudaMallocManaged(&data, n * sizeof(T)));
    return std::unique_ptr<T[], decltype(&cudaFree)>(data, cudaFree);
}

void compare(float value, float expected, float tolerance, const char* name) {
    if (!(std::abs(value - expected) <= tolerance * (1 + std::abs(expected))))
        throw std::runtime_error(std::string(name) + " mismatch: " + std::to_string(value) +
                                 " versus " + std::to_string(expected));
}

float swish(float x) {
    return x / (1.f + std::exp(-x));
}

struct Reference {
    std::vector<float> history, matrix;
    explicit Reference(int slots) : history(slots * 4 * channels), matrix(slots * groups * d * d) {}

    void step(Segment s, int i, const B* projected, Layer w, const B* actual, const float* committed,
              bool keep) {
        int row = s.first + i, pos = s.position + i;
        auto input = projected + row * gd_width;
        auto past = history.data() + s.slot * 4 * channels;
        for (int h = 0; h < groups; ++h) {
            std::array<float, d> q, k, v, y;
            for (int a = 0; a < 3; ++a) {
                auto& dst = a == 0 ? q : a == 1 ? k : v;
                float squares = 0.f;
                for (int j = 0; j < d; ++j) {
                    int col = a * values + h * d + j;
                    float x = float(input[col]) * float(w.conv[3 * channels + col]);
                    for (int lag = 0; lag < 3; ++lag) {
                        int prior = pos + lag - 3;
                        if (prior >= 0)
                            x = std::fma(past[(prior % 4) * channels + col],
                                         float(w.conv[lag * channels + col]), x);
                    }
                    past[(pos % 4) * channels + col] = input[col];
                    dst[j] = float(B(swish(x)));
                    squares += dst[j] * dst[j];
                }
                if (a < 2)
                    for (float& x : dst)
                        x /= std::sqrt((squares + eps) * (a == 0 ? d : 1));
            }
            float rate = std::log1p(std::exp(float(input[4 * values + groups + h]) + w.bias[h]));
            float decay = std::exp(-std::exp(w.a[h]) * rate);
            float beta = 1.f / (1.f + std::exp(-float(input[4 * values + h])));
            float squares = 0.f;
            for (int j = 0; j < d; ++j) {
                int base = ((s.slot * groups + h) * d + j) * d;
                float prediction = 0, out = 0;
                for (int m = 0; m < d; ++m)
                    prediction += matrix[base + m] * k[m];
                float residual = (v[j] - decay * prediction) * beta;
                for (int m = 0; m < d; ++m) {
                    float x = decay * matrix[base + m] + residual * k[m];
                    if (keep) matrix[base + m] = x;
                    if (i == 0) compare(committed[base + m], x, 0.0003f, "committed state");
                    out += x * q[m];
                }
                y[j] = float(B(out));
                squares += y[j] * y[j];
            }
            for (int j = 0; j < d; ++j) {
                int col = h * d + j;
                float expected =
                    y[j] / std::sqrt(squares / d + eps) * w.gate_norm[j] * swish(input[channels + col]);
                compare(float(actual[row * values + col]), expected, 0.02f, "gated output");
            }
        }
    }
};

template <int width> void exercise() {
    constexpr int slots = 3, rows = slots * width;
    auto state = buffer<float>(slots * groups * d * d);
    auto history = buffer<B>(slots * 4 * channels);
    auto pending = buffer<Pending>(slots * groups * 2);
    auto input = buffer<B>(rows * gd_width), out = buffer<B>(rows * values);
    auto segments = buffer<Segment>(slots);
    auto cursors = buffer<Cursor>(slots);
    auto conv = buffer<B>(channels * 4);
    auto gain = buffer<float>(d), bias = buffer<float>(groups), a = buffer<float>(groups);
    std::mt19937 rng(1493);
    std::uniform_real_distribution<float> random(-1.f, 1.f);
    for (int i = 0; i < channels * 4; ++i)
        conv[i] = B(random(rng));
    for (int i = 0; i < d; ++i)
        gain[i] = 1.f + random(rng);
    for (int i = 0; i < groups; ++i) {
        a[i] = random(rng);
        bias[i] = random(rng);
    }
    Layer w{};
    w.conv = conv.get();
    w.a = a.get();
    w.bias = bias.get();
    w.gate_norm = gain.get();
    Reference ref(slots);
    std::fill_n(state.get(), ref.matrix.size(), 0.f);
    std::fill_n(history.get(), ref.history.size(), B(0.f));
    for (int i = 0; i < slots; ++i)
        cursors[i] = {1, 0, 0, 1, 0};
    Recurrent cache{state.get(), history.get(), width == 2 ? pending.get() : nullptr};
    for (int step = 0; step < 7; ++step) {
        for (int i = 0; i < rows * gd_width; ++i)
            input[i] = B(random(rng));
        for (int i = 0; i < slots; ++i) {
            int slot = (step + i) % slots;
            segments[i] = {slot, i * width, width, cursors[slot].position, i};
        }
        decode_delta<width><<<slots * groups, StateRow::decode_threads>>>(
            input.get(), segments.get(), w, cursors.get(), cache, out.get());
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        for (int i = 0; i < slots; ++i) {
            auto seg = segments[i];
            auto& c = cursors[seg.slot];
            c.accepted = width == 2 ? 1 + (step + seg.slot) % 2 : 1;
            c.phase ^= 1;
            c.position += c.accepted;
            for (int j = 0; j < width; ++j)
                ref.step(seg, j, input.get(), w, out.get(), state.get(), j < c.accepted);
        }
    }
}
} // namespace

int main() {
    try {
        exercise<1>();
        exercise<2>();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
