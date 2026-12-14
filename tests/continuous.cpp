#include "flash/continuous.hpp"
#include "../examples/count_up.hpp"
#include <cassert>
#include <future>
#include <iostream>

using namespace flash;
namespace {
template <bool runtime, class Make, class Consume>
auto generate_pair(Engine::Scheduler worker, size_t count, Make make, Consume consume) {
    if constexpr (runtime)
        return generate_n(worker, count, 2, std::move(make), std::move(consume));
    else
        return generate_n<2>(worker, count, std::move(make), std::move(consume));
}

// Two pending entries suffice for a much larger workload. The slow first
// request must still be running when the second client is refilled.
template <bool runtime> void refill() {
    example::CountUp gpu;
    Engine engine(gpu, {2, 16, 3}, 100, 2);
    auto worker = engine.get_scheduler();
    const auto owner = std::get<0>(
        *ex::sync_wait(ex::schedule(worker) | ex::then([] { return std::this_thread::get_id(); })));
    for (size_t count : {0, 1, 2, 3, 1319}) {
        size_t started = 0, finished = 0, active = 0;
        std::vector<bool> seen(count);
        auto graph = generate_pair<runtime>(
            worker, count,
            [&](size_t i) {
                assert(owner == std::this_thread::get_id());
                assert(started == i && active < 2);
                ++started;
                ++active;
                if (i == 2) assert(!seen[0] && seen[1]);
                return Request{{int(i % 60)}, i ? 1 : 12};
            },
            [&](size_t i, Tokens ids) {
                assert(owner == std::this_thread::get_id());
                assert(!seen.at(i) && active);
                assert(ids.size() == (i ? 1 : 12) && ids.back() == int(i % 60 + ids.size()));
                seen[i] = true;
                --active;
                ++finished;
            });
        assert(!started && !finished);
        auto done = ex::sync_wait(std::move(graph));
        assert(done && started == count && finished == count && active == 0);
    }
}

struct Receiver {
    using receiver_concept = ex::receiver_tag;
    std::promise<bool>& result;
    ex::inplace_stop_token stop;
    auto get_env() const noexcept { return ex::prop{ex::get_stop_token, stop}; }
    void set_value() noexcept { result.set_value(true); }
    void set_stopped() noexcept { result.set_value(false); }
    void set_error(std::exception_ptr e) noexcept { result.set_exception(e); }
};

template <bool runtime> void stop_group() {
    using namespace std::chrono_literals;
    example::CountUp gpu;
    Engine engine(gpu, {2, 16, 2}, 100, 2);
    for (bool pre : {false, true}) {
        std::promise<void> queued;
        std::promise<bool> done;
        ex::inplace_stop_source source;
        size_t calls = 0;
        auto work = generate_pair<runtime>(
            engine.get_scheduler(), 100,
            [&](size_t) {
                if (++calls == 2) queued.set_value();
                return Request{{1}, 3};
            },
            [](size_t, Tokens) { assert(false); });
        auto op = ex::connect(std::move(work), Receiver{done, source.get_token()});
        // Park both jobs in the inbox. Outer cancellation must reach the
        // children and drain the join without waiting for admission.
        Engine::Group hold(engine);
        if (pre) source.request_stop();
        ex::start(op);
        if (!pre) {
            assert(queued.get_future().wait_for(2s) == std::future_status::ready);
            source.request_stop();
        }
        auto outcome = done.get_future();
        assert(outcome.wait_for(2s) == std::future_status::ready);
        assert(!outcome.get() && calls == (pre ? 0 : 2));
    }
}

void runtime_limit() {
    example::CountUp gpu;
    Engine engine(gpu, {2, 16, 2}, 100);
    for (size_t limit : {0, 1, 2, 7, 64, 1024}) {
        size_t active = 0, peak = 0, done = 0;
        try {
            auto work = generate_n(
                engine.get_scheduler(), 73, limit,
                [&, value = std::make_unique<int>(1)](size_t) {
                    peak = std::max(peak, ++active);
                    return Request{{*value}, 2};
                },
                [&](size_t, Tokens ids) {
                    assert(ids == (Tokens{2, 3}));
                    --active;
                    ++done;
                });
            assert(limit && ex::sync_wait(std::move(work)));
            assert(!active && peak == std::min(limit, done) && done == 73);
        } catch (const std::invalid_argument&) {
            assert(!limit && !peak && !done);
        }
    }
}

template <bool runtime> void failures() {
    example::CountUp gpu;
    Engine e(gpu, {2, 16, 2}, 100, 2);
    for (int mode = 0; mode < 4; ++mode) {
        std::stop_source stop;
        size_t calls = 0;
        auto graph = generate_pair<runtime>(
            e.get_scheduler(), 100,
            [&](size_t i) {
                ++calls;
                if (i == 3 && !mode) throw std::runtime_error("factory");
                if (i == 3 && mode == 1) stop.request_stop();
                return Request{{i == 3 && mode == 2 ? -1 : 1}, 3, -1, stop.get_token()};
            },
            [&](size_t i, Tokens) {
                if (i == 3 && mode == 3) throw std::runtime_error("consumer");
            });
        try {
            auto done = ex::sync_wait(std::move(graph));
            assert(mode == 1 && !done);
        } catch (const std::invalid_argument&) {
            assert(mode == 2);
        } catch (const std::runtime_error& err) {
            assert((mode == 0 && std::string_view(err.what()) == "factory") ||
                   (mode == 3 && std::string_view(err.what()) == "consumer"));
        }
        assert(calls >= 4 && calls < 10);
        auto next = ex::sync_wait(e.generate({{12}, 2}));
        assert(next && std::get<0>(*next) == (Tokens{13, 14}));
    }
}

template <bool runtime> void expired() {
    example::CountUp gpu;
    auto worker = [&] {
        Engine e(gpu, {2, 8, 2}, 100);
        return e.get_scheduler();
    }();
    bool called = false;
    auto work = generate_pair<runtime>(
        worker, 4,
        [&](size_t) {
            called = true;
            return Request{{1}, 1};
        },
        [](size_t, Tokens) {});
    auto result = ex::sync_wait(std::move(work));
    assert(!result && !called);
    assert(!ex::sync_wait(worker.generate({{1}, 1})));
}
} // namespace
int main() {
    refill<false>();
    refill<true>();
    failures<false>();
    failures<true>();
    expired<false>();
    expired<true>();
    stop_group<false>();
    stop_group<true>();
    runtime_limit();
    std::cout << "Continuous refill, failure, cancellation and shutdown passed\n";
}
