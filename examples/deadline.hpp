#pragma once
#include "flash/engine.hpp"
#include <exec/timed_thread_scheduler.hpp>
#include <exec/when_any.hpp>
#include <chrono>
#include <optional>

namespace example {
// Share the timer context across requests. A timeout is a successful empty
// reply. Caller cancellation and engine failures keep their own channels.
inline auto generate_until(flash::Engine::Scheduler worker, flash::Request request,
                           exec::timed_thread_scheduler timer,
                           std::chrono::steady_clock::time_point deadline) {
    using Reply = std::optional<flash::Tokens>;
    auto answer = worker.generate(std::move(request)) |
                  stdexec::then([](flash::Tokens ids) { return Reply{std::move(ids)}; });
    auto timeout = exec::schedule_at(timer, deadline) | stdexec::then([] { return Reply{}; });
    return exec::when_any(std::move(answer), std::move(timeout));
}
} // namespace example
