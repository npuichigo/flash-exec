#include "flash/models/qwen3/model.hpp"
#include "../benchmarks/mixed_prompt.hpp"
#include "task.hpp"
#include <iostream>

using namespace flash;

// Reorder slots and alternate frame indices. The single-token case must
// keep the same graph and readback layout as a mixed prompt batch.
void decode(Runner& runner, int n, int frame, bool reorder = false) {
    bench::CapitalStep prompt, next;
    for (int i = 0; i < n; ++i) {
        if (!runner.reserve(i, 32)) throw std::runtime_error("page reservation");
        prompt.capital(i, i % 2);
        next.rows.push_back({n - 1 - i, 5, Row::previous});
        next.select.push_back(i);
        next.expected.push_back(13);
    }
    if (reorder) std::swap(next.select.front(), next.select.back());
    auto& v = *runner.verification();
    runner.launch(1 - frame, {prompt.rows, prompt.select});
    runner.launch(frame, {next.rows, next.select});
    prompt.check(runner, 1 - frame);
    if (v.mode(1 - frame) != Verification::Mode::ordinary)
        throw std::runtime_error("unexpected prompt mode");
    if (reorder || n > 32) {
        if (v.mode(frame) != Verification::Mode::ordinary)
            throw std::runtime_error("expected ordinary decode");
        next.check(runner, frame);
    } else {
        if (v.mode(frame) != Verification::Mode::wait_for_count)
            throw std::runtime_error("expected verification");
        std::optional<Samples> result;
        while (!(result = runner.poll(frame)))
            std::this_thread::yield();
        auto lengths = v.accepted(frame);
        if (v.width() != 4 || result->size() != size_t(n * v.width()) || lengths.size() != size_t(n))
            throw std::runtime_error("incorrect suffix readback shape");
        for (int i = 0; i < n; ++i)
            if ((*result)[i * v.width()] != 13 || lengths[i] != 1)
                throw std::runtime_error("wrong token or unexpected proposal acceptance");
    }
    for (int i = 0; i < n; ++i)
        runner.release(i);
}

// Repeated "1,2,3,4," gives the verifier a full block to accept. Stop,
// cancel and run out of tokens in the middle of that same block.
void clip_block(const qwen::Weights& weights) {
    Limits limits{.slots = 4, .context = 256, .rows = 160};
    qwen::Options options{.suffix = true};
    Engine engine(qwen::make_runner(weights, limits, options), limits, weights.shape.vocab);
    Tokens prompt;
    for (int i = 0; i < 4; ++i)
        prompt.insert(prompt.end(), {16, 11, 17, 11, 18, 11, 19, 11});
    prompt.insert(prompt.end(), {16, 11});
    std::stop_source stop;
    Tokens seen;
    test::Task full(engine, {prompt, 9});
    test::Task capped(engine, {prompt, 2});
    test::Task eos(engine, {prompt, 9, 18});
    test::Task cancelled(engine, {prompt, 9, -1, stop.get_token(), [&](int id) {
                                      seen.push_back(id);
                                      if (seen.size() == 3) stop.request_stop();
                                  }});
    {
        Engine::Group group(engine);
        full.start();
        capped.start();
        eos.start();
        cancelled.start();
    }
    if (full.get() != (Tokens{17, 11, 18, 11, 19, 11, 16, 11, 17}) ||
        capped.get() != (Tokens{17, 11}) || eos.get() != (Tokens{17, 11, 18}) ||
        !cancelled.get().empty() || seen != (Tokens{17, 11, 18}))
        throw std::runtime_error("incorrect clipping inside a verified block");
}

void stream(const qwen::Weights& weights, bool graphs) {
    // More physical memory than the eight real slots can address. Each
    // prompt is split into fragments by the row limit.
    Limits limits{.slots = 8, .context = 2048, .rows = 8};
    qwen::Options options{.graphs = graphs, .copy_stream = graphs, .kv_tokens = 32768, .suffix = true};
    Engine engine(qwen::make_runner(weights, limits, options), limits, weights.shape.vocab);
    for (int round = 0; round < 4; ++round) {
        std::stop_source stop;
        Tokens seen;
        test::Task a(engine, {{785, 6722, 315, 9625, 374}, 12, -1, {}, {}, {13}});
        test::Task b(engine, {{785, 6722, 315, 9856, 374}, 12, -1, stop.get_token(), [&](int id) {
                                  seen.push_back(id);
                                  stop.request_stop();
                              }});
        test::Task c(engine, {{785, 6722, 315, 9856, 374}, 2});
        {
            Engine::Group group(engine);
            a.start();
            b.start();
            c.start();
        }
        if (a.get() != (Tokens{12095, 13}) || !b.get().empty() || seen != Tokens{19846} ||
            c.get() != (Tokens{19846, 13}))
            throw std::runtime_error("incorrect stop, cancellation or reuse");
    }
}

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    qwen::Weights weights(argv[1]);
    clip_block(weights);
    stream(weights, false);
    stream(weights, true);
    Limits limits{.slots = 33, .context = 256, .rows = 165};
    qwen::Options options{.mma = 2, .suffix = true};
    auto runner = qwen::make_runner(weights, limits, options);
    if (!runner->verification()) throw std::runtime_error("missing verifier");
    int turn = 0;
    for (int n : {1, 8, 5, 33, 32, 17, 29, 8, 33, 31, 2, 32})
        decode(*runner, n, turn++ % 2);
    decode(*runner, 5, 1, true);
    runner->drain();
    std::cout << "Qwen3 suffix verification, cancellation and reuse passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
