#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace flash::speech {
// Slot addresses persistent state. The row within a replay is temporary.
// Decoder steps use begin. A waveform consumes the range [begin, end).
struct Route {
    std::int64_t begin, end, slot;
};

struct Result {
    int token = 0;
    std::span<float> audio{};
    int rows = 0;
};

using Mask = std::uint64_t;
constexpr Mask bit(int slot) noexcept {
    return Mask{1} << slot;
}

// Preserve stage order and serve the oldest offer at each stage.
struct Fifo {
    auto operator()(size_t lane, int, std::uint64_t order) const noexcept {
        return std::pair{lane, order};
    }
};

// A request can be ready at several stages at once. Each coroutine
// records its next operation directly in its slot. The tick selects
// compatible rows, and only a mask survives each launch. There is no
// handoff, copy of request state or queue of steps between stages.
// The drivers can replay multiple stages on the same CUDA stream.
template <class Driver, size_t N> class Plan {
    struct Work {
        int key, begin, end;
        std::uint64_t order;
    };
    struct Stage {
        Mask ready = 0; // slot has offered a step
        Mask rows = 0;  // immutable mapping for this replay
        Mask busy = 0;  // result not yet consumed
        bool done = false;
    };
    std::vector<std::array<Work, N>> slots_;
    std::array<Driver*, N> drivers_;
    std::array<Stage, N> stages_{};
    std::array<Route, 64> batch_;
    std::uint64_t order_ = 0;
    std::exception_ptr failure_;

    int pick(size_t lane, Mask rows, const auto& rank) const {
        auto priority = [&](int slot) { return rank(lane, slot, slots_[slot][lane].order); };
        int first = std::countr_zero(rows);
        for (rows &= rows - 1; rows; rows &= rows - 1) {
            int slot = std::countr_zero(rows);
            if (priority(slot) < priority(first)) first = slot;
        }
        return first;
    }

    Mask select(size_t lane, Mask ready, int key, const auto& rank) const {
        Mask matches = 0;
        for (; ready; ready &= ready - 1) {
            int slot = std::countr_zero(ready);
            if (slots_[slot][lane].key == key) matches |= bit(slot);
        }
        int limit = drivers_[lane]->max_rows(key);
        if (limit < 1) throw std::invalid_argument("no speech graph for this batch");
        if (std::popcount(matches) <= limit) return matches;

        // A large window may fit fewer rows than the slot table. Keep
        // unselected offers in place with their original arrival order.
        Mask selected = 0;
        while (limit--) {
            Mask row = bit(pick(lane, matches, rank));
            selected |= row;
            matches &= ~row;
        }
        return selected;
    }

  public:
    explicit Plan(int count, std::array<Driver*, N> drivers) : drivers_(drivers) {
        if (count < 1 || count > 64) throw std::invalid_argument("invalid speech slot count");
        slots_.resize(count);
    }
    Plan(const Plan&) = delete;

    void offer(size_t lane, int slot, int key, int begin, int end = 0) {
        if (failure_) std::rethrow_exception(failure_);
        auto& cell = slots_.at(slot).at(lane);
        auto& stage = stages_[lane];
        if ((stage.ready | stage.busy) & bit(slot))
            throw std::logic_error("speech step already pending");
        cell = {key, begin, end, order_++};
        stage.ready |= bit(slot);
    }

    // The best ready row selects the shape. Compatible rows can ride
    // along even if less urgent. Keep the row map in slot order for take().
    template <class Rank = Fifo> void dispatch(Rank rank = {}) {
        struct Choice {
            size_t lane;
            int slot;
        };
        std::array<Choice, N> choices;
        size_t n = 0;
        for (size_t lane = 0; lane < N; ++lane) {
            auto& s = stages_[lane];
            if (!s.ready || s.busy) continue;
            choices[n++] = {lane, pick(lane, s.ready, rank)};
        }
        auto ready = std::span(choices).first(n);
        if constexpr (!std::is_same_v<Rank, Fifo>) {
            std::ranges::sort(ready, {}, [&](Choice c) {
                return rank(c.lane, c.slot, slots_[c.slot][c.lane].order);
            });
        }
        for (auto [lane, anchor] : ready) {
            auto& s = stages_[lane];
            int key = slots_[anchor][lane].key;
            s.rows = select(lane, s.ready, key, rank);
            size_t count = 0;
            for (Mask m = s.rows; m; m &= m - 1) {
                int slot = std::countr_zero(m);
                auto& next = slots_[slot][lane];
                batch_[count++] = {next.begin, next.end, slot};
            }
            s.ready &= ~s.rows;
            s.busy = s.rows;
            s.done = false;
            drivers_[lane]->launch(key, std::span<Route>(batch_.data(), count));
        }
    }

    Mask retire() {
        Mask changed = 0;
        for (size_t i = 0; i < N; ++i) {
            auto& s = stages_[i];
            if (!s.busy || s.done || !drivers_[i]->ready()) continue;
            s.done = true;
            changed |= s.busy;
        }
        return changed;
    }

    std::optional<Result> take(size_t lane, int slot) {
        if (failure_) std::rethrow_exception(failure_);
        if (size_t(slot) >= slots_.size()) throw std::out_of_range("invalid speech slot");
        auto& s = stages_.at(lane);
        if (!s.done || !(s.busy & bit(slot))) return {};
        // Rows were packed in increasing slot order. Count lower set
        // bits to find the output without storing a second result table.
        auto r = drivers_[lane]->row(std::popcount(s.rows & (bit(slot) - 1)));
        r.rows = std::popcount(s.rows);
        s.busy &= ~bit(slot);
        return r;
    }

    void shutdown(std::exception_ptr e) noexcept {
        for (auto* driver : drivers_)
            driver->drain();
        failure_ = e;
    }
};
} // namespace flash::speech
