#pragma once
#include "flash/continuous.hpp"

namespace bench {
// Vary only the number of available requests. A wave waits for every
// client in the group. Continuous refill sees the whole backlog at once.
// Resume the coroutine inline on completion, so even the wave barrier
// needs no round trip through the main thread.
template <size_t Slots, class Make, class Consume>
stdexec::task<void> refill(flash::Engine::Scheduler worker, size_t count, bool waves, Make make,
                           Consume consume) {
    for (size_t base = 0; base < count;) {
        size_t n = waves ? std::min(Slots, count - base) : count;
        co_await flash::generate_n<Slots>(
            worker, n, [&](size_t i) { return make(base + i); },
            [&](size_t i, flash::Tokens ids) { consume(base + i, std::move(ids)); });
        base += n;
    }
}
} // namespace bench
