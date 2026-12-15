#include <flash/models/qwen3/model.hpp>
#include "../benchmarks/mixed_prompt.hpp"
#include <iostream>
#include <string_view>

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 3) return 2;
    using namespace flash;
    using bench::CapitalStep;
    std::string_view mode = argc == 3 ? argv[2] : "";
    bool prepare = mode == "--prepare" || mode == "--prepare-raw";
    if (!prepare && !mode.empty() && mode != "--mma") return 2;
    Limits limits{.slots = 25, .context = prepare ? 1024 : 512, .rows = prepare ? 1009 : 301};
    qwen::Options options;
    if (mode == "--mma" || mode == "--prepare-raw") options.mma = 2;
    if (mode == "--prepare-raw") options.path = qwen::Path::raw;
    options.prepare_mixed = prepare;
    options.lookahead_layers = prepare ? 6 : 0;
    options.kv_tokens = 0;
    options.trace = true;
    auto runner = qwen::make_runner(qwen::Weights(argv[1]), limits, options);

    // Vary decode prefix, prompt offsets and selected count. The row limit
    // clips the last bucket. Prepared graphs should replay on first use.
    int turn = 0;
    std::vector<int> widths{65, 76, 95, 96, 67, 257, 285, 301, 270};
    if (prepare)
        widths.insert(widths.end(), {129, 192, 225, 224, 321, 448, 512, 513, 576, 577, 641, 768, 769,
                                     895, 896, 897, 1009});
    for (int n : widths) {
        for (int i = 0; i < limits.slots; ++i)
            if (!runner->reserve(i, limits.context)) throw std::runtime_error("page reservation");
        auto [first, mixed] = bench::mixed_prompt(n, 8 + turn % 2, turn % 2);
        ++turn;
        runner->launch(0, {first.rows, first.select});
        runner->launch(1, {mixed.rows, mixed.select});
        first.check(*runner, 0);
        // Reuse the first frame and consume the newly admitted slot's ID
        // while its predecessor still owns the other readback buffer.
        CapitalStep next{{{10, 5, Row::previous}}, {0}, {13}};
        runner->launch(0, {next.rows, next.select});
        mixed.check(*runner, 1);
        next.check(*runner, 0);
        for (int i = 0; i < limits.slots; ++i)
            runner->release(i);
    }
    // Reuse a single-page graph across changing active rows. Reorder
    // decode relative to prefill so feedback must follow the slot.
    for (int n : {17, 22, 25, 19}) {
        CapitalStep first, next;
        for (int i = 0; i < n; ++i) {
            if (!runner->reserve(i, 6)) throw std::runtime_error("page reservation");
            first.capital(i, i % 2);
            next.rows.push_back({n - i - 1, 5, Row::previous});
            next.select.push_back(i);
            next.expected.push_back(13);
        }
        runner->launch(0, {first.rows, first.select});
        runner->launch(1, {next.rows, next.select});
        first.check(*runner, 0);
        next.check(*runner, 1);
        for (int i = 0; i < n; ++i)
            runner->release(i);
    }
    runner->drain();
    std::cout << "mixed decode, partial prompt and slot reuse passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
