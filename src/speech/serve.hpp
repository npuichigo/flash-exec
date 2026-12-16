#pragma once
#include "active.hpp"
#include "arrivals.hpp"
#include <exception>
#include <memory>
#include <vector>

namespace flash::speech {

// One progress thread for every request and stage in a service. A row
// stays leased until the joined sender completes, including the last
// waveform delivery. The inbox wakes the same thread for new arrivals,
// cancellation and shutdown.
template <class Service, class Inbox, class Planner, class Dispatch>
void serve(int slots, Service& service, Inbox& inbox, Planner& plan, Dispatch dispatch) {
    using Work = decltype(service.admit(0, Admission{}));
    std::vector<Work> active(slots);
    int live = 0;
    bool closed = false;
    try {
        for (;;) {
            auto input = inbox.take();
            Mask resume = 0;
            closed |= input.closed;
            for (Mask m = input.admit | input.cancel; m; m &= m - 1) {
                int slot = std::countr_zero(m);
                auto& job = active.at(slot);
                if (input.admit & bit(slot)) {
                    if (job) throw std::logic_error("speech slot already active");
                    job = service.admit(slot, input.requests[slot]);
                    if (job->result.done) resume |= bit(slot);
                    ++live;
                }
                if (job && (input.cancel & bit(slot))) {
                    job->cancel();
                    resume |= bit(slot);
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
            }

            if (!live && closed) return;
            dispatch(active);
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

template <class Service, class Inbox, class Planner>
void serve(int slots, Service& service, Inbox& inbox, Planner& plan) {
    serve(slots, service, inbox, plan, [&](const auto&) {
        plan.dispatch();
        service.dispatch();
    });
}
} // namespace flash::speech
