#pragma once
#include <flash/batch.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace flash::bench {
// Greedy Qwen3-0.6B completions for the capitals of France and Germany.
struct CapitalStep {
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
            if (result->size() != expected.size())
                throw std::runtime_error("wrong readback width for " + std::to_string(rows.size()) +
                                         " rows");
            for (size_t i = 0; i < expected.size(); ++i)
                if ((*result)[i] != expected[i])
                    throw std::runtime_error("wrong token for " + std::to_string(rows.size()) +
                                             " rows in slot " + std::to_string(rows[select[i]].slot) +
                                             ", expected " + std::to_string(expected[i]) + ", got " +
                                             std::to_string((*result)[i]));
            return;
        }
    }
};

inline std::pair<CapitalStep, CapitalStep> mixed_prompt(int n, int active, bool germany) {
    if (active < 1 || active > 9 || n <= active + 5)
        throw std::invalid_argument("need up to nine decodes and two prompt spans");
    CapitalStep first, mixed;
    for (int i = 0; i < active; ++i) {
        first.capital(i, i % 2);
        mixed.rows.push_back({i, 5, Row::previous});
        mixed.select.push_back(i);
        mixed.expected.push_back(13); // period following the city
    }
    // Slot 9 is partway through a prompt and has no sample this step.
    for (int j = 0; j < n - active - 5; ++j)
        mixed.rows.push_back({9, j, 198});
    mixed.capital(10, germany);
    return {std::move(first), std::move(mixed)};
}
} // namespace flash::bench
