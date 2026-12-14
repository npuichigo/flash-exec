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
} // namespace flash
