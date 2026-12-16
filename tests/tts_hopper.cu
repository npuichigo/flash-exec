#include "../src/models/qwen3_tts/native/runtime.cuh"
#include "../src/cuda/projections.cuh"
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

namespace {
using namespace flash::qwen3_tts::native;
using flash::gpu::Decoder1024;
using flash::gpu::NormInput;

// Round the input once before computing independent FP32 dot products on the CPU.
struct Tensor {
    std::vector<float> host;
    BF* device;
    Tensor(Storage& pool, std::mt19937& rng, int count, float range)
        : host(count), device(pool.alloc<BF>(count)) {
        std::uniform_real_distribution<float> uniform(-range, range);
        std::vector<BF> data(count);
        for (int i = 0; i < count; ++i) {
            data[i] = BF(uniform(rng));
            host[i] = float(data[i]);
        }
        check(cudaMemcpy(device, data.data(), count * sizeof(BF), cudaMemcpyHostToDevice));
    }
};

float dot(const Tensor& x, const Tensor& w, int row, int column, int k) {
    const auto* a = x.host.data() + row * k;
    const auto* b = w.host.data() + column * k;
    float total = 0;
    for (int j = 0; j < k; ++j)
        total += a[j] * b[j];
    return float(BF(total));
}

template <class Reference>
void compare(const char* name, const BF* actual, int rows, int width, Reference expected) {
    std::vector<BF> data(rows * width);
    check(cudaMemcpy(data.data(), actual, data.size() * sizeof(BF), cudaMemcpyDeviceToHost));
    double error = 0, energy = 0;
    for (int i = 0; i < rows * width; ++i) {
        float x = expected(i / width, i % width), y = float(data[i]);
        error += (x - y) * (x - y);
        energy += x * x;
        if (!std::isfinite(y) || std::abs(x - y) > 0.05f + 0.02f * std::abs(x))
            throw std::runtime_error(std::string(name) + " mismatch at " + std::to_string(i));
    }
    double relative = std::sqrt(error / energy);
    if (!(relative < 0.01))
        throw std::runtime_error(std::string(name) + " relative RMS " + std::to_string(relative));
}

template <int K>
void residual(Storage& pool, Stream& stream, Decoder1024& projections, const Tensor& weights,
              std::mt19937& rng, int rows, NormInput precision) {
    Tensor input(pool, rng, rows * K, 1.f), gain(pool, rng, 1024, 2.f);
    Tensor state(pool, rng, rows * 1024, 1.f);
    auto* norm = pool.alloc<BF>(rows * 1024);
    projections.residual<K>(stream, input.device, weights.device, state.device, gain.device, norm,
                            rows);
    check(cudaGetLastError());
    stream.sync();

    std::vector<float> inv(rows);
    for (int i = 0; i < rows; ++i) {
        float sum = 0;
        for (int j = 0; j < 1024; ++j) {
            float& x = state.host[i * 1024 + j];
            x = float(BF(x + dot(input, weights, i, j, K)));
            sum += x * x;
        }
        inv[i] = 1.f / std::sqrt(sum / 1024.f + 1.e-6f);
    }
    compare("residual", state.device, rows, 1024,
            [&](int i, int j) { return state.host[i * 1024 + j]; });
    compare("RMSNorm", norm, rows, 1024, [&](int i, int j) {
        float value = state.host[i * 1024 + j] * inv[i];
        if (precision == NormInput::bf16) value = float(BF(value));
        return float(BF(value * gain.host[j]));
    });
}

void exercise(int rows) {
    Storage pool;
    Stream stream;
    auto* scratch = pool.alloc<float>(Decoder1024::scratch_floats);
    Decoder1024 projections(scratch);
    std::mt19937 rng(3 + rows);
    Tensor weights(pool, rng, 6144 * 1024, 0.04f), x(pool, rng, rows * 1024, 2.f);
    auto* qkv = pool.alloc<BF>(rows * 4096);
    auto* gate = pool.alloc<BF>(rows * 3072);
    Graph graph;
    graph.capture(stream, [&] {
        projections.qkv(stream, x.device, weights.device, qkv, rows);
        projections.swiglu(stream, x.device, weights.device, gate, rows);
    });
    check(cudaGraphLaunch(graph, stream));
    stream.sync();
    compare("QKV", qkv, rows, 4096, [&](int i, int j) { return dot(x, weights, i, j, 1024); });
    compare("SwiGLU", gate, rows, 3072, [&](int i, int j) {
        float g = dot(x, weights, i, j, 1024), up = dot(x, weights, i, j + 3072, 1024);
        return float(BF(float(BF(g / (1.f + std::exp(-g)))) * up));
    });
    residual<2048>(pool, stream, projections, weights, rng, rows, NormInput::fp32);
    residual<3072>(pool, stream, projections, weights, rng, rows, NormInput::fp32);
    Decoder1024 text(scratch, NormInput::bf16);
    residual<2048>(pool, stream, text, weights, rng, rows, NormInput::bf16);
    residual<3072>(pool, stream, text, weights, rng, rows, NormInput::bf16);
}
} // namespace

int main() {
    try {
        for (int rows : {3, 8, 17, 31, 32, 48, 63, 64})
            exercise(rows);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
