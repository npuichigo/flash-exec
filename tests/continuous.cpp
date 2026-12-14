#include "flash/continuous.hpp"
#include "../examples/count_up.hpp"
#include <cassert>
#include <iostream>

using namespace flash;
namespace {
// Two pending entries suffice for a much larger workload. The slow first
// request must still be running when the second client is refilled.
void refill() {
    example::CountUp gpu;
    Engine engine(gpu, {2, 16, 3}, 100, 2);
    auto worker = engine.get_scheduler();
    const auto owner = std::get<0>(
        *ex::sync_wait(ex::schedule(worker) | ex::then([] { return std::this_thread::get_id(); })));
    for (size_t count : {0, 1, 2, 3, 1319}) {
        size_t started = 0, finished = 0, active = 0;
        std::vector<bool> seen(count);
        auto graph = generate_n<2>(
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

void failures() {
    example::CountUp gpu;
    Engine e(gpu, {2, 16, 2}, 100, 2);
    for (int mode = 0; mode < 4; ++mode) {
        std::stop_source stop;
        size_t calls = 0;
        auto graph = generate_n<2>(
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

void expired() {
    example::CountUp gpu;
    auto worker = [&] {
        Engine e(gpu, {2, 8, 2}, 100);
        return e.get_scheduler();
    }();
    bool called = false;
    auto work = generate_n<2>(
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
    refill();
    failures();
    expired();
    std::cout << "Continuous refill, failure, cancellation and shutdown passed\n";
}
