#pragma once
#include "flash/batch.hpp"
#include <array>
#include <vector>

namespace example {
// Deterministic feedback for the CPU-only examples. Issue updates the slot
// immediately. The caller still has to poll to see the result on the host.
struct CountUp : flash::Runner {
    std::array<int, 2> previous{};
    std::vector<int> output[flash::max_frames];

    void launch(int frame, flash::Batch batch) override {
        output[frame].clear();
        for (int index : batch.select) {
            auto row = batch.rows[index];
            int& token = previous.at(row.slot);
            if (row.token != flash::Row::previous) token = row.token;
            output[frame].push_back(++token);
        }
    }
    std::optional<flash::Samples> poll(int frame) override { return flash::Samples(output[frame]); }
    void drain() noexcept override {}
};
} // namespace example
