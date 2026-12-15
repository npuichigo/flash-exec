#pragma once
#include "flash/batch.hpp"
#include <chrono>
#include <semaphore>
#include <stdexcept>
#include <vector>

namespace bench {
// The timer submits on a single thread. The engine reserves slots in the
// same FIFO order. Record only successful reservations on the worker.
struct Admissions final : flash::Runner {
    using Clock = std::chrono::steady_clock;
    struct Entry {
        Clock::time_point at;
        int slot;
        Clock::time_point released{};
    };
    // A separate prompt runner bypasses launch() on the decode runner.
    // Count the literal rows at either boundary, before any graph padding.
    struct Prefill final : flash::Runner {
        flash::Runner* runner{};
        size_t steps{}, rows{};
        void record(size_t n) {
            steps += n > 0;
            rows += n;
        }
        void launch(int id, flash::Batch b) override {
            runner->launch(id, b);
            record(b.rows.size());
        }
        std::optional<flash::Samples> poll(int id) override { return runner->poll(id); }
        void drain() noexcept override { runner->drain(); }
    } prefill;
    flash::Runner& model;
    std::vector<Entry> admitted;
    std::vector<size_t> active;
    std::binary_semaphore drained{0};
    size_t remaining{}, steps{}, rows{};

    Admissions(flash::Runner& gpu, size_t count, size_t slots) : model(gpu), active(slots) {
        admitted.reserve(count);
    }
    // Only the refill experiment measures release and decode occupancy.
    // Release can follow the last reply when work ran ahead of an EOS.
    void begin(size_t requests) {
        admitted.clear();
        remaining = requests;
        steps = rows = 0;
        prefill.steps = prefill.rows = 0;
    }
    void wait() {
        if (!drained.try_acquire_for(std::chrono::seconds(30)))
            throw std::runtime_error("slots still leased after the last reply");
    }
    bool reserve(int i, int positions) override {
        if (!model.reserve(i, positions)) return false;
        if (remaining) active[i] = admitted.size();
        admitted.push_back({Clock::now(), i});
        return true;
    }
    void release(int i) noexcept override {
        model.release(i);
        if (remaining) {
            admitted[active[i]].released = Clock::now();
            if (!--remaining) drained.release();
        }
    }
    bool pack_prompts() const noexcept override { return model.pack_prompts(); }
    bool ready_for_lookahead() override { return model.ready_for_lookahead(); }
    Runner* prompt_runner() noexcept override {
        prefill.runner = model.prompt_runner();
        return prefill.runner ? &prefill : nullptr;
    }
    flash::Verification* verification() noexcept override { return model.verification(); }
    void launch(int id, flash::Batch b) override {
        model.launch(id, b);
        if (remaining) {
            size_t n = 0;
            for (auto& row : b.rows)
                n += row.token == flash::Row::previous;
            steps += n > 0;
            rows += n;
            prefill.record(b.rows.size() - n);
        }
    }
    std::optional<flash::Samples> poll(int id) override { return model.poll(id); }
    void drain() noexcept override { model.drain(); }
};
} // namespace bench
