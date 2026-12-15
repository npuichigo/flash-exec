#pragma once
#include <algorithm>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace flash::speech {

// One row of a replay. Slot indexes the persistent state, independently
// of where the request lands in the compacted batch. A decoder only
// needs the position. A waveform stage uses both ends of a code range.
struct Route {
    std::int64_t begin, end, slot;
};

struct Result {
    int token = 0;
    std::span<float> audio{};
    int rows = 0;
};

// Each coroutine can have one outstanding step on this stage. New steps
// accumulate while the previous replay runs. The oldest step chooses the
// graph, then all compatible rows join it. A busy decode loop consequently
// cannot starve a new prompt or a different window size.
template <class Driver> class Stage {
    enum class State { idle, pending, running, ready };
    struct Entry {
        State state{};
        int key{};
        std::uint64_t order{};
        Route route{};
        Result result{};
    };
    Driver& driver_;
    std::vector<Entry> entries_;
    std::vector<Route> batch_;
    std::uint64_t next_ = 0;
    int ready_ = 0;
    std::exception_ptr failure_;

  public:
    explicit Stage(Driver& driver, int slots) : driver_(driver) {
        if (slots < 1) throw std::invalid_argument("empty speech stage");
        entries_.resize(slots);
        batch_.reserve(slots);
    }
    Stage(const Stage&) = delete;

    void enqueue(int slot, int key, int begin, int end = 0) {
        if (failure_) std::rethrow_exception(failure_);
        auto& entry = entries_.at(slot);
        if (entry.state != State::idle) throw std::logic_error("speech step already pending");
        entry = {State::pending, key, next_++, {begin, end, slot}};
    }

    // First retire the whole batch, then let each pipeline resume. All
    // consumers finish with the borrowed output before the next dispatch.
    bool retire() {
        if (batch_.empty() || !driver_.ready()) return false;
        for (size_t i = 0; i < batch_.size(); ++i) {
            auto& entry = entries_[batch_[i].slot];
            entry.result = driver_.row(i);
            entry.result.rows = static_cast<int>(batch_.size());
            entry.state = State::ready;
        }
        ready_ = static_cast<int>(batch_.size());
        batch_.clear();
        return true;
    }

    std::optional<Result> take(int slot) {
        if (failure_) std::rethrow_exception(failure_);
        auto& entry = entries_.at(slot);
        if (entry.state != State::ready) return std::nullopt;
        entry.state = State::idle;
        --ready_;
        return entry.result;
    }

    bool dispatch() {
        if (!batch_.empty() || ready_) return false;
        const Entry* first = nullptr;
        for (auto& e : entries_)
            if (e.state == State::pending && (!first || e.order < first->order)) first = &e;
        if (!first) return false;
        for (auto& e : entries_) {
            if (e.state != State::pending || e.key != first->key) continue;
            e.state = State::running;
            batch_.push_back(e.route);
        }
        driver_.launch(first->key, std::span<const Route>(batch_));
        return true;
    }

    // A device error can affect every row, even after a partial launch.
    // Drain before failing the waiters and rejecting new continuations.
    void shutdown(std::exception_ptr e) noexcept {
        driver_.drain();
        failure_ = e;
    }
};
} // namespace flash::speech
