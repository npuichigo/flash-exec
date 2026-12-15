#pragma once
#include "plan.hpp"

namespace flash::speech {
// Passed across the C boundary once, alongside the slot's input.
// Each model interprets its own schedule when it connects the sender.
struct Admission {
    int budget, schedule;
};

// One publication can admit several prepared slots, cancel several
// outstanding requests and close intake. The producer owns a slot until
// publish. It cannot offer that slot again until finish releases it.
struct Changes {
    Mask admit = 0, cancel = 0;
    bool closed = false;
    std::array<Admission, 64> requests{};

    void publish(Mask ready, Mask stop, const Admission* arrivals, bool close) noexcept {
        for (Mask m = ready; m; m &= m - 1) {
            int slot = std::countr_zero(m);
            requests[slot] = arrivals[slot];
        }
        admit |= ready;
        // A cancellation that raced the previous finish must never
        // apply to a new user of the same slot.
        cancel = (cancel & ~ready) | stop;
        closed |= close;
    }
    explicit operator bool() const noexcept { return admit || cancel || closed; }
};
} // namespace flash::speech
