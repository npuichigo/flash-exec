#pragma once
#include "flash/frames.hpp"
#include "flash/progress.hpp"

namespace example {
using namespace flash;

// A frame sender starts lazily. spawn_future starts it immediately and gives
// us a single-use sender for the eventual readback. Launch order matters.
inline ex::task<void> read_two(Frames& frames, ex::simple_counting_scope& scope, Batch current,
                               Batch next, auto deliver) {
    auto first = ex::spawn_future(frames.step(0, current), scope.get_token());
    auto second = ex::spawn_future(frames.step(1, next), scope.get_token());

    deliver(co_await std::move(first));
    deliver(co_await std::move(second));
}

// The caller owns the progress loop. Joining even on error keeps both
// batches, the runner and the slot alive until the last readback finishes.
inline void with_await(Runner& runner, Batch current, Batch next, auto deliver) {
    Frames frames(runner);
    ex::simple_counting_scope scope;
    auto decode = read_two(frames, scope, current, next, std::move(deliver));
    auto work = exec::finally(std::move(decode), scope.join());
    try {
        drive_until_complete(ex::starts_on(ex::inline_scheduler{}, std::move(work)), [&]() noexcept {
            frames.poll(0);
            frames.poll(1);
        });
    } catch (...) {
        frames.shutdown(std::current_exception());
        throw;
    }
}
} // namespace example
