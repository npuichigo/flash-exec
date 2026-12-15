#include "../src/models/qwen3_tts/native/vocoder.cuh"
#include <array>
#include <iostream>

namespace {
using namespace flash::qwen3_tts::native;
using flash::speech::Route;
constexpr int channels = 96, lanes = 3, slots = 4;
using Routes = std::array<Route, lanes>;

void compare(const std::vector<BF>& expected, const BF* device, const char* name) {
    std::vector<BF> got(expected.size());
    check(cudaMemcpy(got.data(), device, got.size() * sizeof(BF), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < got.size(); ++i)
        if (float(got[i]) != float(expected[i]))
            throw std::runtime_error(std::string(name) + " mismatch at " + std::to_string(i));
}

// A different tap and input channel for every output. Small integers
// make the reference exact and expose both time and channel permutations.
template <int D> void exercise(int rows) {
    constexpr int C = channels, depth = 6 * D;
    Storage pool;
    Math math(pool);
    std::vector<BF> weights(7 * C * C, BF(0)), history(slots * depth * C, BF(-81));
    for (int c = 0; c < C; ++c)
        weights[(c * 7 + c % 7) * C + (c + 1) % C] = BF(1);
    auto upload = [](BF* to, const std::vector<BF>& from) {
        check(cudaMemcpy(to, from.data(), from.size() * sizeof(BF), cudaMemcpyHostToDevice));
    };
    auto w = pool.alloc<BF>(weights.size());
    auto past = pool.alloc<BF>(history.size());
    upload(w, weights);
    upload(past, history);
    auto zero = pool.alloc<BF>(C);
    check(cudaMemsetAsync(zero, 0, C * sizeof(BF), math.stream));
    Snake identity(zero, zero);
    auto routes = pool.alloc<Route>(lanes);
    const int n = lanes * rows * C;
    auto x = pool.alloc<BF>(n);
    auto skip = pool.alloc<BF>(n);
    auto out = pool.alloc<BF>(n);
    upload(skip, std::vector<BF>(n, BF(2)));
    VocoderScratch scratch(pool, 2 * lanes * (rows + 7 * D) * C + 18 * C);
    Graph graph;
    graph.capture(math.stream, [&] {
        scratch.convolve<C, D>(math, x, skip, zero, out, past, routes, rows, lanes,
                               {identity, w, zero, identity});
    });
    int turn = 0;
    auto replay = [&](Routes batch) {
        std::vector<BF> input(n), expected(n);
        for (int i = 0; i < n; ++i)
            input[i] = BF((i + 11 * turn) % 113 - 55);
        ++turn;
        upload(x, input);
        check(cudaMemcpy(routes, batch.data(), sizeof(batch), cudaMemcpyHostToDevice));
        // Poison the shared input and projection workspace with BF16 NaNs
        // on every replay. Stale values must never satisfy a zero prefix.
        check(cudaMemsetAsync(scratch.work, 0xff, scratch.capacity * sizeof(BF), math.stream));
        check(cudaGraphLaunch(graph, math.stream));
        math.stream.sync();
        for (auto& v : input)
            v = BF(float(v) + 2);
        for (int lane = 0; lane < lanes; ++lane) {
            auto route = batch[lane];
            auto tail = history.data() + route.slot * depth * C;
            auto at = [&](int t, int c) {
                if (t >= 0) return input[(lane * rows + t) * C + c];
                return route.begin ? tail[(t + depth) * C + c] : BF(0);
            };
            for (int t = 0; t < rows; ++t)
                for (int c = 0; c < C; ++c)
                    expected[(lane * rows + t) * C + c] = at(t + (c % 7 - 6) * D, (c + 1) % C);
            for (int j = 0; j < depth; ++j)
                for (int c = 0; c < C; ++c)
                    tail[j * C + c] = at(rows + j - depth, c);
        }
        compare(input, x, "residual");
        compare(expected, out, "convolution");
        compare(history, past, "history");
    };
    replay({{{0, 1, 3}, {0, 1, 0}, {0, 1, 2}}});
    replay({{{1, 2, 2}, {1, 2, 3}, {0, 1, 0}}});
    replay({{{1, 2, 0}, {0, 1, 1}, {2, 3, 3}}});
}
} // namespace

int main() {
    try {
        exercise<1>(67);
        exercise<3>(160);
        exercise<9>(32);
        exercise<9>(1920);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
