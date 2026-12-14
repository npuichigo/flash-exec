#pragma once
#include "milestones.hpp"
#include <exec/finally.hpp>
#include <exec/repeat_n.hpp>
#include <chrono>
#include <future>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace flash {
struct Joined {
    using receiver_concept = ex::receiver_tag;
    std::promise<void>* result;
    void set_value() noexcept { result->set_value(); }
    void set_error(std::exception_ptr e) noexcept { result->set_exception(e); }
    void set_stopped() noexcept {
        result->set_exception(std::make_exception_ptr(std::runtime_error("operation stopped")));
    }
};

// At a progress boundary the caller must keep polling until the operation
// completes, even on error. A blocking sync_wait here would stop the driver.
template <class Work, class Poll> void drive_until_complete(Work work, Poll poll) {
    static_assert(std::is_nothrow_invocable_v<Poll&>);
    std::promise<void> done;
    auto result = done.get_future();
    auto op = ex::connect(std::move(work), Joined{&done});
    ex::start(op);
    while (result.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        poll();
        std::this_thread::yield();
    }
    result.get();
}

struct NoPoll {
    void operator()() const noexcept {}
};
template <class Work, class Poll = NoPoll>
void drive_progress(Milestones& ready, Work work, Poll poll = {}) {
    static_assert(std::is_nothrow_invocable_v<Poll&>);
    drive_until_complete(std::move(work), [&]() noexcept {
        poll();
        ready.poll();
    });
}

template <class Consume> auto deliveries(Milestones& milestones, int count, Consume consume) {
    if (count < 1) throw std::invalid_argument("empty progress sequence");
    return ex::just(0) |
           ex::let_value([&milestones, count, consume = std::move(consume)](int& next) mutable {
               return ex::just() |
                      ex::let_value([&milestones, &next] { return milestones.after(next + 1); }) |
                      ex::then(
                          [&next, consume = std::move(consume)](int) mutable { consume(next++); }) |
                      exec::repeat_n(count);
           });
}

// The producer must finish using the mapped counter before returning.
// A final signal also wakes an observer after producer failure.
template <class Producer> auto until_finished(Milestones& milestones, Producer producer) {
    auto finish = ex::just() | ex::then([&milestones]() noexcept { milestones.finish(); });
    return exec::finally(std::move(producer), std::move(finish));
}

// Launch on the worker. The caller owns the operation and drives the
// milestone queue on its progress thread.
template <class Scheduler, class Produce, class Consume>
auto with_progress(Scheduler scheduler, Milestones& milestones, int count, Produce produce,
                   Consume consume) {
    auto producer = ex::schedule(scheduler) | ex::then(std::move(produce));
    return ex::when_all(until_finished(milestones, std::move(producer)),
                        deliveries(milestones, count, std::move(consume)));
}

// Launch on the calling thread, which already owns the CUDA context.
// Only the progress pump crosses schedulers. Starting this sender may
// block in the producer, so use it at an application submission boundary.
template <class Scheduler, class Produce, class Consume>
auto observe_on(Scheduler scheduler, Milestones& milestones, int count, Produce produce,
                Consume consume) {
    auto sequence = deliveries(milestones, count, std::move(consume));
    auto observer =
        ex::schedule(scheduler) | ex::then([&milestones, sequence = std::move(sequence)]() mutable {
            drive_progress(milestones, std::move(sequence));
        });
    auto producer = ex::just() | ex::then(std::move(produce));
    return ex::when_all(std::move(observer), until_finished(milestones, std::move(producer)));
}
} // namespace flash
