// Time construction and the first five uses of each mixed graph width.
// Keep the preceding prompt and the checks on its answers outside the timer.
#include "mixed_prompt.hpp"
#include <flash/models/qwen3/model.hpp>
#include <chrono>
#include <iomanip>
#include <iostream>

namespace {
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

struct Timing {
    int pass;
    bool prepared;
    int width, use;
    double construction, submission, completion;
};

void measure(const flash::qwen::Weights& weights, int pass, bool prepared, std::vector<Timing>& times) {
    constexpr flash::Limits limits{.slots = 25, .context = 1024, .rows = 1009};
    flash::qwen::Options options{.lookahead_layers = 6, .kv_tokens = 0, .prepare_mixed = prepared};
    auto start = Clock::now();
    auto runner = flash::qwen::make_runner(weights, limits, options);
    double construction = Milliseconds(Clock::now() - start).count();

    // The 60-row step warms the common sampling and readback paths
    // without touching a mixed bucket. Use exact bucket edges thereafter.
    for (int width :
         {60, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640, 704, 768, 896, 1009}) {
        for (int use = 1; use <= 5; ++use) {
            for (int slot = 0; slot < limits.slots; ++slot)
                if (!runner->reserve(slot, limits.context))
                    throw std::runtime_error("page reservation failed");
            auto [first, mixed] = flash::bench::mixed_prompt(width, 8, use % 2);
            runner->launch(0, {first.rows, first.select});
            first.check(*runner, 0);

            auto begin = Clock::now();
            runner->launch(1, {mixed.rows, mixed.select});
            auto submitted = Clock::now();
            mixed.check(*runner, 1);
            auto end = Clock::now();

            if (pass >= 0 && width != 60)
                times.push_back({pass, prepared, width, use, construction,
                                 Milliseconds(submitted - begin).count(),
                                 Milliseconds(end - begin).count()});
            for (int slot = 0; slot < limits.slots; ++slot)
                runner->release(slot);
        }
    }
    runner->drain();
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("usage: bench-mixed QWEN3_0.6B.fxq");
    flash::qwen::Weights weights(argv[1]);
    std::vector<Timing> times;
    // Warm both policies, then alternate the order across six pairs.
    measure(weights, -1, true, times);
    measure(weights, -1, false, times);
    for (int pair = 0; pair < 6; ++pair) {
        measure(weights, pair * 2, pair % 2 == 1, times);
        measure(weights, pair * 2 + 1, pair % 2 == 0, times);
    }

    std::cout << std::fixed << std::setprecision(6)
              << "pass,prepared,width,use,construction_ms,submit_ms,complete_ms\n";
    for (const auto& t : times)
        std::cout << t.pass << ',' << t.prepared << ',' << t.width << ',' << t.use << ','
                  << t.construction << ',' << t.submission << ',' << t.completion << '\n';
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
