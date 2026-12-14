#pragma once
#include "flash/engine.hpp"
#include <exec/timed_thread_scheduler.hpp>
#include <chrono>
#include <span>

namespace bench {
// A timer stands in for a transport that produces requests at independent
// times. The composed path starts one operation per arrival. In the control,
// the arrival callback starts a separate operation for the reply.
template <class Make, class Consume>
void online(flash::Engine::Scheduler worker, exec::timed_thread_scheduler clock,
            std::chrono::steady_clock::time_point origin, std::span<const int> due, bool callback,
            Make make, Consume consume) {
    namespace ex = stdexec;
    std::vector<std::exception_ptr> errors(due.size());
    std::vector<unsigned char> completed(due.size());
    ex::simple_counting_scope arrivals;
    std::optional<ex::simple_counting_scope> replies;
    if (callback) replies.emplace();
    std::exception_ptr failed;
    try {
        for (size_t i = 0; i < due.size(); ++i) {
            auto incoming = exec::schedule_at(clock, origin + std::chrono::microseconds(due[i]));
            auto submit = [&, i] { return worker.generate(make(i)); };
            auto complete = [&, i](flash::Tokens ids) {
                consume(i, std::move(ids));
                completed[i] = 1;
            };
            auto fail = [&, i](std::exception_ptr e) noexcept { errors[i] = std::move(e); };
            if (!callback) {
                auto request = std::move(incoming) | ex::let_value(submit) | ex::then(complete);
                ex::spawn(std::move(request) | ex::upon_error(fail), arrivals.get_token());
            } else {
                auto dispatch = std::move(incoming) | ex::then([&replies, submit, complete, fail] {
                                    ex::spawn(submit() | ex::then(complete) | ex::upon_error(fail),
                                              replies->get_token());
                                });
                ex::spawn(std::move(dispatch) | ex::upon_error(fail), arrivals.get_token());
            }
        }
    } catch (...) {
        failed = std::current_exception();
    }
    // No callback may still be starting a reply when we close its scope.
    ex::sync_wait(arrivals.join());
    if (callback) ex::sync_wait(replies->join());
    if (failed) std::rethrow_exception(failed);
    for (auto& error : errors)
        if (error) std::rethrow_exception(error);
    if (std::find(completed.begin(), completed.end(), 0) != completed.end())
        throw std::runtime_error("arrival or generation stopped");
}
} // namespace bench
