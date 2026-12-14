#pragma once
#include "flash/batch.hpp"
#include <exception>

namespace bench {
// Only the optional benchmark build inspects this marker. Select once,
// before the worker starts. Neither policy branches on the mode per step.
struct JoinControl : flash::Runner {
    bool manual = false;
    bool selected = false;
};

struct ManualJoin {
    bool published = false;
    bool updated = false;
    auto join(auto publish) { return publish; }
    void complete() noexcept { published = true; }
    bool poll(flash::Verification& verifier, int id) {
        if (!updated) updated = verifier.state_ready(id);
        return published && updated;
    }
    void stop(std::exception_ptr) noexcept {}
};
} // namespace bench
