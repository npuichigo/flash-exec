// Exercise page splitting through the actual Qwen3-0.6B runner. With just
// two slots the temporary storage for whole pages would be too small.
#include "../benchmarks/mixed_prompt.hpp"
#include <flash/models/qwen3.hpp>
#include <array>
#include <iostream>

using namespace flash;

namespace {
// Match the geography prompts in tools/bench.py. The final token of
// each prompt asks for the capital of either France or Japan.
void question(bench::CapitalStep& step, int slot, int length) {
    int pos = 0;
    auto add = [&](int id) { step.rows.push_back({slot, pos++, id}); };
    for (int id : {14582, 220, 15 + slot, 13})
        add(id);
    constexpr int filler[]{44983, 911, 1879, 53142, 13};
    for (int i = 0; pos < length - 6; ++i)
        add(filler[i % 5]);
    for (int id : {198, 785, 6722, 315, slot ? 6323 : 9625, 374})
        add(id);
    step.select.push_back(int(step.rows.size()) - 1);
    step.expected.push_back(slot ? 26194 : 12095);
}

void tight_pool(const qwen::Weights& weights, std::optional<int> prompt_lane) {
    // Each request can reach three pages. Four pages let the two start
    // together, but the second must sometimes wait for the first to retire.
    constexpr Limits limits{.slots = 2, .context = 768, .rows = 384};
    qwen::Options options{.kv_tokens = 1024, .prefill_sms = prompt_lane};
    Engine engine(qwen::make_runner(weights, limits, options), limits, weights.shape.vocab);
    auto ask = [&](int slot, int length) {
        bench::CapitalStep input;
        question(input, slot, length);
        Request request{{}, limits.context - length + 1, 13};
        for (auto row : input.rows)
            request.prompt.push_back(row.token);
        return engine.generate(std::move(request));
    };
    for (int length : {256, 512, 257, 511, 256}) {
        auto tokens = ex::sync_wait(ex::when_all(ask(0, length), ask(1, 256)));
        if (!tokens || std::get<0>(*tokens) != Tokens({12095, 13}) ||
            std::get<1>(*tokens) != Tokens({26194, 13}))
            throw std::runtime_error("incorrect reply in a four-page pool");
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    constexpr Limits limits{.slots = 2, .context = 2048, .rows = 4096};
    qwen::Options options{.kv_tokens = 0};
    qwen::Weights weights(argv[1]);
    auto runner = qwen::make_runner(weights, limits, options);
    for (int length : {256, 257, 384, 511, 512, 768, 1023, 1024, 1536, 2045}) {
        // Vary the logical spans under the same graph and reverse the
        // rows while the first frame still owns its readback buffer.
        std::array<int, 2> spans{length, length % 2 ? length : 127};
        bench::CapitalStep first, next;
        for (int i : {0, 1}) {
            if (runner->reserve_prefix(i, spans[i], spans[i] + 1) < spans[i])
                throw std::runtime_error("prompt reservation");
            question(first, i, spans[i]);
            next.rows.push_back({1 - i, spans[1 - i], Row::previous});
            next.select.push_back(i);
            next.expected.push_back(13); // period after the city
        }
        runner->launch(0, {first.rows, first.select});
        // A prompt ending exactly on a page boundary now needs another
        // page. Its original frame still owns the first map snapshot.
        for (int i : {0, 1})
            if (!runner->reserve_prefix(i, spans[i] + 1, spans[i] + 1))
                throw std::runtime_error("decode reservation");
        runner->launch(1, {next.rows, next.select});
        first.check(*runner, 0);
        next.check(*runner, 1);
        for (int i : {0, 1})
            runner->release(i);
    }
    runner->drain();
    runner.reset();
    tight_pool(weights, std::nullopt);
    tight_pool(weights, 0); // independent prompt and decode streams
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
