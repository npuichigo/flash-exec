// Compare both decode widths to a CPU recurrence, independently of
// the projection library. Rotate slots and switch the block layout
// while updates are pending. One slot always accepts the proposal,
// another always rejects it and the third alternates.
#include "models/qwen35/delta_decode.cuh"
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

    void step(Segment s, int i, const B* projected, Layer w, const B* actual, bool keep) {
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
    void check_state(int slot, Recurrent cache, int pending) const {
        for (int h = 0; h < groups; ++h) {
            int index = slot * groups + h;
            for (int v = 0; v < d; ++v)
                for (int k = 0; k < d; ++k) {
                    size_t offset = (index * d + v) * d + k;
                    float value = cache.state[offset];
                    for (int i = 0; i < pending; ++i) {
                        auto& term = cache.pending[index * DeltaLog::capacity + i];
                        value = std::fma(term.key[k], term.delta[v], value * term.decay);
                    }
                    compare(value, matrix[offset], 0.0003f, "accepted state");
                }
        }
    }
};

template <int width> void exercise() {
    constexpr int slots = 3, padded = slots + 1, rows = padded * width;
    auto state = buffer<float>(slots * groups * d * d);
    auto history = buffer<B>(slots * 4 * channels);
    auto pending = buffer<Pending>(slots * groups * DeltaLog::capacity);
    auto signals = buffer<DeltaInputs<2>>(padded * groups);
    auto input = buffer<B>(rows * gd_width), out = buffer<B>(rows * values);
    auto segments = buffer<Segment>(padded);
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
        cursors[i] = {1, 0, 0, {}};
    Recurrent cache{state.get(), history.get(), width == 2 ? pending.get() : nullptr};
    segments[slots] = {-1, slots * width, width, -1, -1};
    for (int step = 0; step < 17; ++step) {
        std::fill_n(out.get(), rows * values, B(NAN));
        for (int i = 0; i < rows * gd_width; ++i)
            input[i] = B(random(rng));
        for (int i = 0; i < slots; ++i) {
            int slot = (step + i) % slots;
            segments[i] = {slot, i * width, width, cursors[slot].position, i};
        }
        if (width == 2 && step % 2) {
            filter_pairs<<<padded * groups, 3 * d>>>(input.get(), segments.get(), w, history.get(),
                                                     signals.get());
            check(cudaGetLastError());
            advance_pairs<<<dim3(d / state_rows, padded * groups), state_rows * StateRow::lanes>>>(
                signals.get(), segments.get(), cursors.get(), cache, out.get());
            check(cudaGetLastError());
            gate_pairs<<<rows * groups, d>>>(out.get(), input.get(), w.gate_norm, segments.get(),
                                             cursors.get(), signals.get(), cache);
        } else {
            decode_delta<width><<<padded * groups, StateRow::decode_threads>>>(
                input.get(), segments.get(), w, cursors.get(), cache, out.get());
        }
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        for (int j = slots * width * values; j < rows * values; ++j)
            compare(float(out[j]), 0.f, 0.f, "padding");
        for (int i = 0; i < slots; ++i) {
            auto seg = segments[i];
            auto& c = cursors[seg.slot];
            int accepted = 1;
            if constexpr (width == 2) {
                if (seg.slot == 1 || (seg.slot == 2 && step % 2)) ++accepted;
                c.updates = c.updates.after(accepted);
                if (c.updates.count < 0 || c.updates.count > DeltaLog::capacity)
                    throw std::runtime_error("invalid update count");
            }
            c.position += accepted;
            for (int j = 0; j < width; ++j)
                ref.step(seg, j, input.get(), w, out.get(), j < accepted);
            ref.check_state(seg.slot, cache, c.updates.count);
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
