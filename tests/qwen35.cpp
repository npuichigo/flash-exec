// Use the actual exported MTP weights. Observe the verifier through the same
// public Runner interface that the engine uses, including on prompt splits.
#include "flash/models/qwen35.hpp"
#include <array>
#include <cassert>
#include <iostream>
#include <string_view>
#include <vector>

using namespace flash;
namespace {
Tokens capital(int country) {
    // "What is the capital of ...? Reply only with the city name." (thinking disabled)
    return {248045, 846,  198, 3710, 369,    279, 6511,   314,   country, 30,     17308, 1132,   440,
            279,    3177, 803, 13,   248046, 198, 248045, 74455, 198,     248068, 271,   248069, 271};
}
constexpr int eos = 248046;

struct Observed : Runner {
    Runner& model;
    int pairs = 0, rejections = 0;
    explicit Observed(Runner& gpu) : model(gpu) {}
    bool reserve(int i, int n) override { return model.reserve(i, n); }
    void release(int i) noexcept override { model.release(i); }
    Runner* prompt_runner() noexcept override { return model.prompt_runner(); }
    bool pack_prompts() const noexcept override { return model.pack_prompts(); }
    Verification* verification() noexcept override { return model.verification(); }
    void launch(int frame, Batch batch) override { model.launch(frame, batch); }
    std::optional<Samples> poll(int frame) override {
        auto result = model.poll(frame);
        if (result) {
            auto* verifier = verification();
            assert(verifier && verifier->width() == 2);
            for (int n : verifier->accepted(frame)) {
                if (n == 1)
                    ++rejections;
                else if (n == 2)
                    ++pairs;
                else
                    throw std::runtime_error("invalid acceptance");
            }
        }
        return result;
    }
    void drain() noexcept override { model.drain(); }
};

// Split precisely inside the four-tap convolution. Reuse both the slots
// and the same captured shapes with the segment lengths permuted.
void split_prompts(Runner& prompt) {
    std::array prompts{capital(9338), capital(32208), capital(9564)};
    const int size = int(prompts.front().size());
    std::array<int, 3> expected{57590, 43, 91149};
    for (int rep = 0; rep < 3; ++rep) {
        for (bool final : {false, true}) {
            std::vector<Row> rows;
            std::vector<int> selected;
            for (int slot = 0; slot < 3; ++slot) {
                int split = (slot + rep) % 3 + 1;
                for (int i = final ? split : 0; i < (final ? size : split); ++i)
                    rows.push_back({slot, i, prompts[slot][i]});
                if (final) selected.push_back(int(rows.size()) - 1);
            }
            prompt.launch(0, {rows, selected});
            std::optional<Samples> result;
            while (!(result = prompt.poll(0))) {
            }
            assert(result->size() == selected.size());
            for (size_t i = 0; i < result->size(); ++i)
                assert((*result)[i] == expected[i]);
        }
    }
}

// Two different live widths share a decode graph. Submit both frames
// before reading either, then check each destination in reverse order.
void decode_frames(const char* path, bool mtp) {
    constexpr int slots = 23; // The last bucket clips to the allocation.
    constexpr int countries[] = {6124, 26707, 33741, 32208};
    constexpr int first[] = {51076, 95546, 34369, 43};
    constexpr int second[] = {15560, 654, 14517, 284};
    auto model = qwen35::make_runner(path, {slots, 64, 640}, {.mtp = mtp});
    auto* prompt = model->prompt_runner();
    auto* verifier = model->verification();
    int width = mtp ? 2 : 1;
    for (int split : {11, 15, 10, 13, 17, 19, 18}) {
        std::vector<Row> input, rows[2];
        std::vector<int> selected, select[2];
        for (int slot = 0; slot < slots; ++slot) {
            auto tokens = capital(countries[slot % 4]);
            for (int pos = 0; pos < int(tokens.size()); ++pos)
                input.push_back({slot, pos, tokens[pos]});
            selected.push_back(int(input.size()) - 1);
        }
        prompt->launch(0, {input, selected});
        prompt->drain();
        auto initial = prompt->poll(0);
        assert(initial && initial->size() == slots);
        for (int i = 0; i < slots; ++i) {
            int slot = (i * 5 + split) % slots;
            assert((*initial)[slot] == first[slot % 4]);
            int id = i >= split;
            select[id].push_back(int(rows[id].size()));
            rows[id].push_back({slot, int(input.size()) / slots, Row::previous});
        }
        for (int id : {0, 1})
            model->launch(id, {rows[id], select[id]});
        model->drain();
        for (int id : {1, 0}) {
            auto ids = model->poll(id);
            assert(ids && ids->size() == rows[id].size() * width);
            if (mtp) {
                assert(verifier->state_ready(id));
                assert(verifier->accepted(id).size() == rows[id].size());
            }
            for (size_t i = 0; i < rows[id].size(); ++i) {
                int country = rows[id][i].slot % 4;
                assert((*ids)[i * width] == second[country]);
                if (mtp) {
                    int n = verifier->accepted(id)[i];
                    assert(n == 1 || n == 2);
                    if (n == 2) assert((*ids)[i * width + 1] == (country == 3 ? 5782 : eos));
                }
            }
        }
    }
}

// Three 26-token prompts would round up to 80 rows. Cap the workspace
// at 79 and vary the real length under one graph across slot reuse.
void padded_prompts(const char* path) {
    Limits limits{3, 64, 79};
    auto engine = qwen35::load(path, limits);
    for (int rep = 0; rep < 4; ++rep) {
        auto question = capital(9338);
        if (rep % 2) question.insert(question.begin() + 3, 220); // leading space
        auto batch =
            ex::when_all(engine.generate({question, 8, eos}), engine.generate({capital(9564), 8, eos}),
                         engine.generate({capital(32208), 8, eos}));
        auto result = ex::sync_wait(ex::starts_on(engine.get_scheduler(), std::move(batch)));
        assert(result);
        auto& [paris, city, lisbon] = *result;
        assert(paris == (Tokens{57590, eos}));
        assert(city == (Tokens{91149, eos}));
        assert(lisbon == (Tokens{43, 284, 5782, eos}));
    }
}

void mixed(const char* path) {
    Limits limits{3, 192, 11};
    // The shortlist contains digits, commas and spaces but excludes EOS.
    // That forces a rejection after Paris and still allows number pairs.
    auto model = qwen35::make_runner(path, limits, {.draft_vocab = 256});
    Observed observed(*model);
    {
        Engine e(observed, limits, qwen35::vocabulary_size);
        // Count from 1 to 150. This exercises an accepted candidate across
        // frame reuse as well as a rejected candidate on other sequences.
        Tokens count{248045, 846, 198,    5423,  279,  24959,  220,  16,     310,   220,  16,
                     20,     15,  303,    7459,  1906, 18101,  539,  264,    30644, 321,  264,
                     3433,   13,  18037,  6849,  440,  279,    1118, 7308,   321,   3165, 1396,
                     7308,   13,  3054,   524,   958,  1970,   466,  24792,  2978,  287,  13,
                     248046, 198, 248045, 74455, 198,  248068, 271,  248069, 271};
        for (int rep = 0; rep < 3; ++rep) {
            Tokens seen;
            auto batch =
                ex::when_all(e.generate({capital(9338), 12, eos}),
                             e.generate({count, 95, -1, {}, [&](int token) { seen.push_back(token); }}),
                             e.generate({capital(32208), 8, eos}));
            auto result = ex::sync_wait(ex::starts_on(e.get_scheduler(), std::move(batch)));
            assert(result);
            auto& [paris, numbers, lisbon] = *result;
            assert(paris == (Tokens{57590, eos}));
            assert(lisbon == (Tokens{43, 284, 5782, eos}));
            assert(numbers == seen && numbers.size() == 95);
            for (int j = 0; j < 9; ++j) {
                assert(numbers[3 * j] == 16 + j && numbers[3 * j + 1] == 11 &&
                       numbers[3 * j + 2] == 220);
            }
        }
        // A stop in the middle of an accepted block is inclusive.
        auto cutoff = ex::sync_wait(e.generate({count, 64, -1, {}, {}, {18}}));
        assert(cutoff && std::get<0>(*cutoff) == (Tokens{16, 11, 220, 17, 11, 220, 18}));
    }
    assert(observed.pairs > 0 && observed.rejections > 0);
    std::cout << "Accepted " << observed.pairs << " candidates, rejected " << observed.rejections
              << '\n';
}
void autoregressive(const char* path) {
    Limits limits{3, 64, 96};
    auto model = qwen35::make_runner(path, limits, {.mtp = false});
    split_prompts(*model->prompt_runner());
    Engine engine(*model, limits, qwen35::vocabulary_size);
    auto reply = ex::sync_wait(engine.generate({capital(9564), 8, eos}));
    assert(reply && std::get<0>(*reply) == (Tokens{91149, eos}));
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) return 2;
    // Run each case separately when instrumentation exhausts device memory.
    bool ran = false;
    auto run = [&](std::string_view name, auto test) {
        if (argc == 3 && name != argv[2]) return;
        test(argv[1]);
        ran = true;
    };
    run("mixed", mixed);
    run("prompts", padded_prompts);
    run("frames-ar", [](const char* path) { decode_frames(path, false); });
    run("frames-mtp", [](const char* path) { decode_frames(path, true); });
    run("ar", autoregressive);
    return ran ? 0 : 2;
}
