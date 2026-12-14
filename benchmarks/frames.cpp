// Fixed-position decode. Hold KV length and tokens constant while measuring
// submission and time until the host can consume the resulting IDs.
#include "flash/frames.hpp"
#include "flash/qwen.hpp"
#include <array>
#include <chrono>
#include <iostream>

using namespace flash;
using Clock = std::chrono::steady_clock;
struct Completion {
    std::optional<Samples> ids;
    std::exception_ptr error;
};
struct Receiver {
#ifndef FLASH_DIRECT
    using receiver_concept = ex::receiver_tag;
#endif
    Completion& result;
    void set_value(Samples s) noexcept { result.ids = s; }
    void set_error(std::exception_ptr e) noexcept { result.error = std::move(e); }
};

struct Times {
    std::vector<double> submit, ready;
    void add(Clock::time_point start, Clock::time_point sent, Clock::time_point end) {
        submit.push_back(std::chrono::duration<double, std::micro>(sent - start).count());
        ready.push_back(std::chrono::duration<double, std::micro>(end - start).count());
    }
    void report(const char* name) {
        std::sort(submit.begin(), submit.end());
        std::sort(ready.begin(), ready.end());
        auto half = ready.size() / 2;
        std::cout << name << " submit_p50_us=" << submit[half] << " ready_p50_us=" << ready[half]
                  << " ready_p95_us=" << ready[ready.size() * 95 / 100] << '\n';
    }
};

Samples measure(Runner& runner, Frames& frames, Batch b, bool sender, Times* times) {
    Completion result;
    Clock::time_point sent;
    auto start = Clock::now();
    if (sender) {
        auto state = ex::connect(frames.step(0, b), Receiver{result});
        ex::start(state);
        sent = Clock::now();
        while (!result.ids && !result.error)
            frames.poll(0);
        if (result.error) std::rethrow_exception(result.error);
    } else {
        runner.launch(0, b);
        sent = Clock::now();
        while (!(result.ids = runner.poll(0))) {
        }
    }
    auto end = Clock::now();
    if (times) times->add(start, sent, end);
    return *result.ids;
}

int main(int argc, char** argv) try {
    if (argc != 5) throw std::invalid_argument("usage: frames MODEL.fxq BATCH PREFIX REPEATS");
    int batch = std::stoi(argv[2]), prefix = std::stoi(argv[3]), repeats = std::stoi(argv[4]);
    if (batch < 1 || batch > 32 || prefix < 0 || prefix > 4096 / batch || repeats < 1)
        throw std::invalid_argument("use 1-32 slots, at most 4096 prompt rows and positive repeats");
    qwen::Weights weights(argv[1]);
    Limits limits{batch, prefix + 1, batch * std::max(1, prefix), 1};
    std::vector<Row> prompt, decode;
    std::vector<int> select;
    for (int i = 0; i < batch; ++i) {
        for (int t = 0; t < prefix; ++t)
            prompt.push_back({i, t, (t + i) % weights.shape.vocab});
        decode.push_back({i, prefix, (prefix + i) % weights.shape.vocab});
        select.push_back(i);
    }
    auto raw = qwen::make_runner(weights, limits, qwen::Path::raw);
    auto lazy = qwen::make_runner(weights, limits, qwen::Path::sender);
    for (int slot = 0; slot < batch; ++slot)
        if (!raw->reserve(slot, prefix + 1) || !lazy->reserve(slot, prefix + 1))
            throw std::runtime_error("insufficient KV budget");
    Frames direct(*raw), composed(*lazy);
    if (prefix) {
        measure(*raw, direct, {prompt, {}}, false, nullptr);
        measure(*lazy, composed, {prompt, {}}, false, nullptr);
    }
    std::array<Times, 4> times;
    std::vector<int> expected;
    size_t differing = 0;
    // Rotate order to balance drift and warm up both graph caches.
    for (int round = -3; round < repeats; ++round) {
        for (int j = 0; j < 4; ++j) {
            int k = (round + 3 + j) % 4;
            auto ids = measure(k < 2 ? *raw : *lazy, k < 2 ? direct : composed, {decode, select}, k % 2,
                               round < 0 ? nullptr : &times[k]);
            if (ids.size() != select.size()) throw std::runtime_error("incomplete samples");
            if (expected.empty()) expected.assign(ids.begin(), ids.end());
            if (!std::equal(ids.begin(), ids.end(), expected.begin())) ++differing;
        }
    }
    raw->drain();
    lazy->drain();
    for (int slot = 0; slot < batch; ++slot) {
        raw->release(slot);
        lazy->release(slot);
    }
    std::cout << "batch=" << batch << " prefix=" << prefix << " repeats=" << repeats
              << " differing_frames_including_warmup=" << differing << '\n';
    times[0].report("raw/launch");
    times[1].report("raw/frame");
    times[2].report("sender/launch");
    times[3].report("sender/frame");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
