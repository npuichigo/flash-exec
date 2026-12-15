#pragma once
#include "plan.hpp"

namespace flash::speech {
// One publication can admit several prepared slots, cancel several
// outstanding requests and close intake. The producer owns a slot until
// publish. It cannot offer that slot again until finish releases it.
struct Changes {
    Mask admit = 0, cancel = 0;
    bool closed = false;
    std::array<int, 64> budgets{};

    void publish(Mask ready, Mask stop, const int* limits, bool close) noexcept {
        for (Mask m = ready; m; m &= m - 1) {
            int slot = std::countr_zero(m);
            budgets[slot] = limits[slot];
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
