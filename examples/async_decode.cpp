// Two consecutive steps for a single request with a known output length.
// Use Engine::generate for dynamic batching, cancellation and EOS.
#include "flash/models/qwen3/model.hpp"
#include "await_readback.hpp"
#include "count_up.hpp"
#include <array>
#include <iostream>
#include <string_view>
#include <thread>
#include <vector>

using namespace flash;

namespace {
struct Slot {
    Runner& runner;
    explicit Slot(Runner& r, int length) : runner(r) {
        if (!runner.reserve(0, length)) throw std::runtime_error("cannot reserve KV storage");
    }
    Slot(const Slot&) = delete;
    ~Slot() { runner.release(0); }
};

void with_window(Runner& runner, Batch current, Batch next, auto deliver) {
    auto retire = [&](Batch, Samples ids) { deliver(ids); };
    Frames::Window frames(runner, 2, retire);
    frames.submit(current);
    frames.submit(next);
    while (!frames.empty()) {
        if (!frames.poll()) std::this_thread::yield();
    }
}

void decode(Runner& runner, std::span<const int> prompt, bool use_await) {
    // Both batches borrow these arrays. Keep them and the KV slot alive
    // until the two readbacks complete, including on the failure path.
    int n = int(prompt.size());
    Slot slot(runner, n + 1);
    std::vector<Row> rows;
    for (int i = 0; i < n; ++i)
        rows.push_back({0, i, prompt[i]});
    Row feedback{0, n, Row::previous};
    const int last = n - 1, first = 0;
    Batch current{rows, {&last, 1}};
    Batch next{{&feedback, 1}, {&first, 1}};

    int delivered = 0;
    auto deliver = [&](Samples ids) {
        if (ids.size() != 1) throw std::runtime_error("expected one token");
        std::cout << "Readback " << ++delivered << " received ID " << ids.front() << '\n';
    };
    if (use_await)
        example::with_await(runner, current, next, deliver);
    else
        with_window(runner, current, next, deliver);
    if (delivered != 2) throw std::runtime_error("missing readback");
}
} // namespace

int main(int argc, char** argv) try {
    bool use_await = argc > 1 && std::string_view(argv[1]) == "--await";
    int path = use_await ? 2 : 1;
    if (argc == path) {
        example::CountUp runner;
        decode(runner, std::array{10}, use_await);
        return 0;
    }
    if (argc != path + 1 || std::string_view(argv[path]).starts_with("-"))
        throw std::invalid_argument("usage: async-decode [--await] [QWEN3.fxq]");
    qwen::Weights weights(argv[path]);
    if (weights.shape.vocab <= 9625) throw std::invalid_argument("expected the Qwen3 vocabulary");
    auto runner = qwen::make_runner(weights, {.slots = 1, .context = 16, .rows = 8});
    if (runner->prompt_runner())
        throw std::invalid_argument("this example needs a single compute stream");
    // "The capital of France is" using the Qwen3 tokenizer.
    decode(*runner, std::array{785, 6722, 315, 9625, 374}, use_await);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
