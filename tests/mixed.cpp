#include <flash/models/qwen3/model.hpp>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace flash;

struct Step {
    std::vector<Row> rows;
    std::vector<int> select;
    std::vector<int> expected;

    void capital(int slot, bool germany) {
        int pos = 0;
        for (int id : {785, 6722, 315, germany ? 9856 : 9625, 374})
            rows.push_back({slot, pos++, id});
        select.push_back(int(rows.size()) - 1);
        expected.push_back(germany ? 19846 : 12095);
    }

    void check(Runner& runner, int frame) const {
        for (;;) {
            auto result = runner.poll(frame);
            if (!result) continue;
            if (!std::ranges::equal(*result, expected))
                throw std::runtime_error("wrong answer or readback width in mixed batch");
            return;
        }
    }
};
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2 && (argc != 3 || std::string_view(argv[2]) != "--mma")) return 2;
    using namespace flash;
    Limits limits{.slots = 25, .context = 512, .rows = 301};
    qwen::Options options;
    if (argc == 3) options.mma = 2;
    options.kv_tokens = 0;
    options.trace = true;
    auto runner = qwen::make_runner(qwen::Weights(argv[1]), limits, options);

    // Warm, capture and replay two widths. The row limit clips the second
    // bucket. Vary the decode prefix, prompt offsets and selected count.
    int turn = 0;
    for (int n : {65, 76, 95, 96, 67, 257, 285, 301, 270}) {
        for (int i = 0; i < limits.slots; ++i)
            if (!runner->reserve(i, limits.context)) throw std::runtime_error("page reservation");
        Step first, mixed;
        int active = 8 + turn % 2;
        for (int i = 0; i < active; ++i) {
            first.capital(i, i % 2);
            mixed.rows.push_back({i, 5, Row::previous});
            mixed.select.push_back(i);
            mixed.expected.push_back(13); // period following the city
        }
        // Slot 9 is partway through a prompt and has no sample this step.
        for (int j = 0; j < n - active - 5; ++j)
            mixed.rows.push_back({9, j, 198});
        mixed.capital(10, turn++ % 2);
        runner->launch(0, {first.rows, first.select});
        runner->launch(1, {mixed.rows, mixed.select});
        first.check(*runner, 0);
        // Reuse the first frame and consume the newly admitted slot's ID
        // while its predecessor still owns the other readback buffer.
        Step next{{{10, 5, Row::previous}}, {0}, {13}};
        runner->launch(0, {next.rows, next.select});
        mixed.check(*runner, 1);
        next.check(*runner, 0);
        for (int i = 0; i < limits.slots; ++i)
            runner->release(i);
    }
    // Reuse a single-page graph across changing active rows. Reorder
    // decode relative to prefill so feedback must follow the slot.
    for (int n : {17, 22, 25, 19}) {
        Step first, next;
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
