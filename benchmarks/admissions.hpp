#pragma once
#include "flash/batch.hpp"
#include <chrono>
#include <vector>

namespace bench {
// The timer submits on a single thread. The engine reserves slots in the
// same FIFO order. Record only successful reservations on the worker.
struct Admissions final : flash::Runner {
    using Clock = std::chrono::steady_clock;
    struct Entry {
        Clock::time_point at;
        int slot;
    };
    flash::Runner& model;
    std::vector<Entry> admitted;
    Admissions(flash::Runner& gpu, size_t count) : model(gpu) { admitted.reserve(count); }
    bool reserve(int i, int positions) override {
        if (!model.reserve(i, positions)) return false;
        admitted.push_back({Clock::now(), i});
        return true;
    }
    void release(int i) noexcept override { model.release(i); }
    bool pack_prompts() const noexcept override { return model.pack_prompts(); }
    Runner* prompt_runner() noexcept override { return model.prompt_runner(); }
    flash::Verification* verification() noexcept override { return model.verification(); }
    void launch(int id, flash::Batch b) override { model.launch(id, b); }
    std::optional<flash::Samples> poll(int id) override { return model.poll(id); }
    void drain() noexcept override { model.drain(); }
};
} // namespace bench
