#pragma once
#include "engine.hpp"
#include <exec/repeat_until.hpp>
#include <exec/variant_sender.hpp>

namespace flash {
namespace detail {
// All successful completions run on the engine thread. Only that thread
// claims new indices, including when several requests finish in one frame.
template <class Make, class Consume> struct Requests {
    Engine::Scheduler worker;
    size_t count;
    Make make;
    Consume consume;
    size_t next = 0;

    auto one(size_t i) {
        return worker.generate(make(i)) | ex::then([this, i](Tokens ids) {
                   consume(i, std::move(ids));
                   return next == count;
               });
    }

    auto take() {
        using Step = exec::variant_sender<decltype(one(0)), decltype(ex::just(true))>;
        if (next == count) return Step{ex::just(true)};
        return Step{one(next++)};
    }

    auto client() {
        return ex::just() | ex::let_value([this] { return take(); }) | exec::repeat_until();
    }

    template <size_t... I> auto run(std::index_sequence<I...>) {
        return ex::when_all((static_cast<void>(I), client())...);
    }
};

// The number of children of when_all is a compile-time property. A scope
// provides the same lifetime for a runtime-sized group of repeat senders.
// A client owns one operation across all its requests. Only the engine
// worker touches the callables, error and stopped flag.
struct ClientEnv {
    using start_scheduler_type = ex::inline_scheduler;
};

template <class Work> ex::task<void, ClientEnv> run_clients(Work work, size_t limit) {
    auto token = co_await ex::read_env(ex::get_stop_token);
    ex::counting_scope clients;
    auto cancel = [&]() noexcept { clients.request_stop(); };
    ex::stop_callback_for_t<decltype(token), decltype(cancel)> on_stop(token, cancel);
    std::exception_ptr failure;
    bool stopped = false;
    auto fail = [&](std::exception_ptr e) noexcept {
        if (!failure) failure = std::move(e);
        cancel();
    };
    auto stop = [&]() noexcept {
        stopped = true;
        cancel();
    };
    try {
        for (size_t i = 0; i < std::min(limit, work.count); ++i) {
            if (failure || stopped || token.stop_requested()) break;
            ex::spawn(work.client() | ex::upon_error(fail) | ex::upon_stopped(stop),
                      clients.get_token());
        }
    } catch (...) {
        fail(std::current_exception());
    }
    // Even a partially constructed group must drain before work is destroyed.
    co_await clients.join();
    if (failure) std::rethrow_exception(failure);
    if (stopped || token.stop_requested()) co_await ex::just_stopped();
}
} // namespace detail

// Start up to InFlight requests together. Each completion immediately starts
// the next available request. make(index) and consume(index, tokens) must be
// short, nonblocking functions. Results can arrive out of input order.
// The sender owns both callables, borrows the engine via a weak scheduler,
// and completes once all clients finish. Errors and stops cancel siblings.
template <size_t InFlight, class Make, class Consume>
[[nodiscard]] auto generate_n(Engine::Scheduler worker, size_t count, Make make, Consume consume) {
    static_assert(InFlight > 0);
    using Work = detail::Requests<Make, Consume>;
    auto requests =
        ex::just(Work{worker, count, std::move(make), std::move(consume)}) |
        ex::let_value([](Work& work) { return work.run(std::make_index_sequence<InFlight>{}); });
    return ex::starts_on(worker, std::move(requests));
}

// Choose concurrency at runtime. This overload allocates a coroutine frame
// and one scoped operation per client. Both costs are independent of the
// number of requests once count reaches max_in_flight.
template <class Make, class Consume>
[[nodiscard]] auto generate_n(Engine::Scheduler worker, size_t count, size_t max_in_flight, Make make,
                              Consume consume) {
    if (!max_in_flight) throw std::invalid_argument("need at least one client");
    using Work = detail::Requests<Make, Consume>;
    auto clients =
        detail::run_clients(Work{worker, count, std::move(make), std::move(consume)}, max_in_flight);
    return ex::starts_on(worker, std::move(clients));
}
} // namespace flash
