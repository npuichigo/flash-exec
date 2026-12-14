#pragma once
#include "flash/continuous.hpp"

namespace bench {
// Vary only the number of available requests. A wave waits for every
// client in the group. Continuous refill sees the whole backlog at once.
// Resume the coroutine inline on completion, so even the wave barrier
// needs no round trip through the main thread.
template <size_t Slots, class Make, class Consume>
stdexec::task<void> refill(flash::Engine::Scheduler worker, size_t count, bool waves, Make make,
                           Consume consume, size_t clients = 0) {
    const size_t width = clients ? clients : Slots;
    for (size_t base = 0; base < count;) {
        size_t n = waves ? std::min(width, count - base) : count;
        auto next = [&](size_t i) { return make(base + i); };
        auto store = [&](size_t i, flash::Tokens ids) { consume(base + i, std::move(ids)); };
        if (clients)
            co_await flash::generate_n(worker, n, clients, next, store);
        else
            co_await flash::generate_n<Slots>(worker, n, next, store);
        base += n;
    }
}
} // namespace bench
