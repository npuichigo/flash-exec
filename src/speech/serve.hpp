#pragma once
#include "active.hpp"
#include "plan.hpp"
#include <exception>
#include <memory>
#include <vector>

namespace flash::speech {

// One progress thread for every request and stage in a service. A row
// stays leased until the joined sender completes, including the last
// waveform delivery. The inbox wakes the same thread for new arrivals,
// cancellation and shutdown.
template <class Service, class Inbox, class Planner>
void serve(int slots, Service& service, Inbox& inbox, Planner& plan) {
    using Work = decltype(service.admit(0));
    std::vector<Work> active(slots);
    int live = 0;
    Mask resume = 0;
    bool admitting = true;
    try {
        for (;;) {
            if (inbox.changed()) {
                admitting = true;
                for (int i = 0; i < slots; ++i)
                    if (active[i] && service.cancelled(i)) {
                        active[i]->cancel();
                        resume |= bit(i);
                    }
            }

            resume |= inbox.resume();
            resume |= plan.retire();
            for (; resume; resume &= resume - 1) {
                int i = std::countr_zero(resume);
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
                    if (active[i]->result.done) resume |= bit(i);
                    ++live;
                }
                admitting = false;
            }

            if (!live && service.closed()) return;
            plan.dispatch();
            service.dispatch();
            if (resume) continue;
            inbox.wait(live == 0);
        }
    } catch (...) {
        // A broken graph is a service failure. A consumer exception instead
        // reaches only the receiver of its own request via when_all.
        auto error = std::current_exception();
        plan.shutdown(error);
        for (auto& job : active) {
            if (!job) continue;
            job->cancel();
            while (!job->poll()) {
                service.dispatch();
                inbox.resume();
            }
        }
        throw;
    }
}
} // namespace flash::speech
