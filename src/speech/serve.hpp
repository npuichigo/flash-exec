#pragma once
#include "active.hpp"
#include <exception>
#include <memory>
#include <vector>

namespace flash::speech {

// One progress thread for every request and stage in a service. A row
// stays leased until the joined sender completes, including the last
// waveform delivery. The inbox wakes the same thread for new arrivals,
// cancellation and shutdown.
template <class Service, class Inbox, class... Stages>
void serve(int slots, Service& service, Inbox& inbox, Stages&... stages) {
    using Work = decltype(service.admit(0));
    std::vector<Work> active(slots);
    int live = 0;
    bool admitting = true;
    try {
        for (;;) {
            if (inbox.changed()) {
                admitting = true;
                for (int i = 0; i < slots; ++i)
                    if (active[i] && service.cancelled(i)) active[i]->cancel();
            }

            (stages.retire(), ...);
            for (int i = 0; i < slots; ++i) {
                auto& job = active[i];
                if (!job || !job->poll()) continue;
                service.finish(i, *job);
                job.reset();
                --live;
                admitting = true;
            }

            if (admitting) {
                for (int i = 0; i < slots; ++i) {
                    if (active[i]) continue;
                    active[i] = service.admit(i);
                    if (!active[i]) break;
                    ++live;
                }
                admitting = false;
            }

            if (!live && service.closed()) return;
            (stages.dispatch(), ...);
            inbox.wait(live == 0);
        }
    } catch (...) {
        // A broken graph is a service failure. A consumer exception instead
        // reaches only the receiver of its own request via when_all.
        auto error = std::current_exception();
        (stages.shutdown(error), ...);
        for (auto& job : active) {
            if (!job) continue;
            job->cancel();
            while (!job->poll()) {
            }
        }
        throw;
    }
}
} // namespace flash::speech
