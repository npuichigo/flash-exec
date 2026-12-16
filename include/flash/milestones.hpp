#pragma once
#include "frames.hpp"
#include <atomic>

namespace flash {

// The producer is a CPU thread or a GPU writing a mapped, naturally
// aligned counter with system-scope release stores. The consumer owns the
// waiting senders and polls them, so their continuations always run there.
class Milestones {
    struct Target {
        int count;
        bool accept_end;
    };
    struct Driver {
        alignas(std::atomic_ref<int>::required_alignment) int storage = 0;
        int* progress = &storage;
        std::atomic<bool> ended{false};
        Target target[max_frames]{};
        void launch(int id, Target next) {
            if (next.count < 0) throw std::invalid_argument("negative milestone");
            target[id] = next;
        }
        std::optional<int> poll(int id) const {
            // A producer can finish between the two loads. In that case
            // we check the final value on the next poll.
            bool done = ended.load(std::memory_order_acquire);
            int value = std::atomic_ref<int>(*progress).load(std::memory_order_acquire);
            if (value >= target[id].count || (done && target[id].accept_end)) return value;
            if (done) throw std::runtime_error("producer ended before milestone");
            return std::nullopt;
        }
        void drain() noexcept {}
    } driver_;
    FrameQueue<Driver, Target, int> queue_{driver_};

  public:
    Milestones() = default;
    explicit Milestones(int& mapped) noexcept { driver_.progress = &mapped; }
    // Single writer. Finish exactly once, including on producer failure.
    void publish(int n) noexcept {
        std::atomic_ref<int>(*driver_.progress).store(n, std::memory_order_release);
    }
    void finish() noexcept { driver_.ended.store(true, std::memory_order_release); }
    bool finished() const noexcept { return driver_.ended.load(std::memory_order_acquire); }
    auto after(int n, int id = 0) { return queue_.step(id, {n, false}); }
    // A variable-length stream can end with a short final chunk. A value
    // below n is the final count. The producer sender still owns errors.
    auto after_or_end(int n, int id = 0) { return queue_.step(id, {n, true}); }
    void poll(int id = 0) noexcept { queue_.poll(id); }
};
} // namespace flash
