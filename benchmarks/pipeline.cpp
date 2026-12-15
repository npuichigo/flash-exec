// Compare the production frame window with a direct FIFO over the same two
// runners. All inputs live until the last readback, including on errors.
#include "flash/frames.hpp"
#include "flash/models/qwen3/model.hpp"
#include "prompts.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <thread>

namespace {
using namespace flash;
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

struct Step {
    std::vector<Row> rows;
    std::vector<int> select;
    Batch batch() const { return {rows, select}; }
};

std::vector<Step> plan(std::span<const Tokens> inputs, int length) {
    std::vector<Step> steps(length);
    for (int slot = 0; slot < int(inputs.size()); ++slot) {
        int pos = 0;
        for (int word : inputs[slot])
            steps.front().rows.push_back({slot, pos++, word});
        steps.front().select.push_back(int(steps.front().rows.size()) - 1);
        for (int i = 1; i < length; ++i) {
            steps[i].rows.push_back({slot, pos++, Row::previous});
            steps[i].select.push_back(slot);
        }
    }
    return steps;
}

struct Output {
    int batch;
    Tokens ids;
    Clock::time_point first;
    void append(Samples words) {
        if (int(words.size()) != batch) throw std::runtime_error("incomplete readback");
        if (ids.empty()) first = Clock::now();
        ids.insert(ids.end(), words.begin(), words.end());
    }
    uint64_t hash() const {
        uint64_t value = 14695981039346656037ULL;
        for (int i = 0; i < batch; ++i)
            for (int j = i; j < int(ids.size()); j += batch)
                value = (value ^ unsigned(ids[j])) * 1099511628211ULL;
        return value;
    }
};

void direct(Runner& runner, std::span<const Step> steps, int depth, Output& out) {
    int submitted = 0, retired = 0;
    while (retired < int(steps.size())) {
        while (submitted < int(steps.size()) && submitted - retired < depth) {
            runner.launch(submitted % depth, steps[submitted].batch());
            ++submitted;
        }
        if (auto words = runner.poll(retired % depth)) {
            out.append(*words);
            ++retired;
        } else
            std::this_thread::yield();
    }
}

void composed(Runner& runner, std::span<const Step> steps, int depth, Output& out) {
    Frames::Window window(runner, depth, [&](Batch, Samples words) { out.append(words); });
    size_t next = 0;
    while (next < steps.size() || !window.empty()) {
        while (next < steps.size() && !window.full())
            window.submit(steps[next++].batch());
        if (!window.poll()) std::this_thread::yield();
    }
}

struct Trial {
    Runner& runner;
    int depth;
    bool copy, sender;
};
} // namespace

int main(int argc, char** argv) try {
    if (argc != 7)
        throw std::invalid_argument("usage: bench-pipeline MODEL PROMPTS BATCH LENGTH ROUNDS SEED");
    int batch = bench::integer(argv[3]), length = bench::integer(argv[4]);
    int rounds = bench::integer(argv[5]);
    std::mt19937 rng(bench::integer(argv[6], 0));
    if (batch > 128 || length > 4096 || rounds % 2)
        throw std::invalid_argument("use up to 128 prompts, 4096 steps and an even round count");
    qwen::Weights weights(argv[1]);
    auto prompts = bench::prompts(argv[2], weights.shape.vocab, 128);
    if (batch > int(prompts.size())) throw std::invalid_argument("too few prompts");
    auto input = std::span<const Tokens>(prompts);
    auto steps = plan(batch == 1 ? input.first(1) : input.last(batch), length);
    Limits limits{batch, length + 127, int(steps.front().rows.size())};
    auto options = qwen::Options::from_environment();
    if (options.prefill_sms) throw std::invalid_argument("this benchmark needs a single compute lane");
    std::array<std::unique_ptr<Runner>, 2> runners;
    std::vector<Trial> trials;
    for (bool copy : {false, true}) {
        options.copy_stream = copy;
        auto& runner = runners[copy];
        runner = qwen::make_runner(weights, limits, options);
        for (int i = 0; i < batch; ++i)
            if (!runner->reserve(i, limits.context)) throw std::runtime_error("insufficient cache");
        for (int depth : {1, 2})
            for (bool sender : {false, true})
                trials.push_back({*runner, depth, copy, sender});
    }
    std::array<int, 8> order{0, 1, 2, 3, 4, 5, 6, 7};
    Output out{batch};
    out.ids.reserve(batch * length);
    std::cout << "batch,steps,seed,round,position,readback,depth,api,first_ms,end_ms,hash\n"
              << std::fixed << std::setprecision(6);
    for (int round = -4; round < rounds; ++round) {
        if (round % 2 == 0)
            std::shuffle(order.begin(), order.end(), rng);
        else
            std::reverse(order.begin(), order.end());
        int position = 0;
        for (int index : order) {
            auto [runner, depth, copy, sender] = trials[index];
            out.ids.clear();
            auto start = Clock::now();
            try {
                (sender ? composed : direct)(runner, steps, depth, out);
            } catch (...) {
                runner.drain();
                throw;
            }
            auto end = Clock::now();
            if (int(out.ids.size()) != batch * length) throw std::runtime_error("missing output");
            if (round >= 0)
                std::cout << batch << ',' << length << ',' << argv[6] << ',' << round << ',' << position
                          << ',' << (copy ? "copy" : "compute") << ',' << depth << ','
                          << (sender ? "sender" : "direct") << ','
                          << Milliseconds(out.first - start).count() << ','
                          << Milliseconds(end - start).count() << ',' << out.hash() << '\n';
            ++position;
        }
    }
    for (auto& runner : runners)
        for (int i = 0; i < batch; ++i)
            runner->release(i);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
