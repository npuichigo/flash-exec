#include "flash/engine.hpp"
#include "../examples/count_up.hpp"
#include <exec/repeat_n.hpp>
#include <exec/single_thread_context.hpp>
#include <array>
#include <cassert>
#include <future>
#include <semaphore>
using namespace flash;
using namespace std::chrono_literals;

namespace {
struct Receiver {
    using receiver_concept = ex::receiver_tag;
    std::promise<bool>& outcome;
    ex::inplace_stop_token stop{};
    auto get_env() const noexcept { return ex::prop{ex::get_stop_token, stop}; }
    void set_value() noexcept { outcome.set_value(true); }
    void set_stopped() noexcept { outcome.set_value(false); }
};

void lifetime() {
    example::CountUp gpu;
    example::CountUp second;
    auto engine = std::make_unique<Engine>(gpu, Limits{1, 12, 1}, 100);
    auto scheduler = engine->get_scheduler();
    Engine other(second, {1, 12, 1}, 100);
    assert(scheduler == engine->get_scheduler() && scheduler != other.get_scheduler());
    auto s = ex::schedule(scheduler);
    assert(ex::get_completion_scheduler<ex::set_value_t>(ex::get_env(s)) == scheduler);

    ex::inplace_stop_source stop;
    stop.request_stop();
    std::promise<bool> cancelled;
    auto op = ex::connect(s, Receiver{cancelled, stop.get_token()});
    ex::start(op);
    assert(!cancelled.get_future().get());
    engine.reset();
    assert(!ex::sync_wait(s));
    assert(!ex::sync_wait(ex::schedule(scheduler)));
    assert(scheduler != other.get_scheduler());
}

struct Batches : Runner {
    int requests = 0, launches = 0;
    Tokens result[max_frames];
    void launch(int id, Batch batch) override {
        ++launches;
        requests += int(batch.select.size());
        result[id].clear();
        for (int i : batch.select)
            result[id].push_back(batch.rows[i].token + 1);
    }
    std::optional<Samples> poll(int id) override { return Samples(result[id]); }
    void drain() noexcept override {}
};

template <size_t... I> auto eight(Engine& engine, std::index_sequence<I...>) {
    return ex::when_all(engine.generate({{int(I)}, 1})...);
}

void grouped_start() {
    for (int slots : {1, 3, 8}) {
        Batches gpu;
        Engine engine(gpu, {slots, 10, 8}, 100);
        for (int rep = 1; rep <= 20; ++rep) {
            auto requests = eight(engine, std::make_index_sequence<8>{});
            auto graph = ex::starts_on(engine.get_scheduler(), std::move(requests));
            assert(gpu.requests == (rep - 1) * 8);
            auto result = ex::sync_wait(std::move(graph));
            assert(result && std::get<0>(*result) == Tokens{1} && std::get<7>(*result) == Tokens{8});
            assert(gpu.requests == rep * 8);
            assert(gpu.launches == rep * ((8 + slots - 1) / slots));
        }
    }
}

// Another scheduler can do expensive host work and send its result back to
// this worker. A continuation may start another request from either thread.
void transfer() {
    example::CountUp gpu;
    Engine e(gpu, {1, 12, 1}, 100);
    auto worker = e.get_scheduler();
    exec::single_thread_context cpu;
    auto caller = std::this_thread::get_id();
    std::thread::id owner, host;
    auto work = ex::schedule(worker) | ex::let_value([&] {
                    owner = std::this_thread::get_id();
                    return e.generate({{10}, 2});
                }) |
                ex::continues_on(cpu.get_scheduler()) | ex::then([&](Tokens result) {
                    host = std::this_thread::get_id();
                    return result.back();
                }) |
                ex::continues_on(worker) | ex::let_value([&](int& id) {
                    assert(std::this_thread::get_id() == owner);
                    return e.generate({{id}, 2});
                });
    assert(owner == std::thread::id{});
    auto answer = ex::sync_wait(std::move(work));
    assert(answer && std::get<0>(*answer) == (Tokens{13, 14}));
    assert(owner != host && owner != caller && host != caller);
}

void concurrent_submit() {
    example::CountUp gpu;
    Engine e(gpu, {2, 32, 2}, 100);
    auto worker = e.get_scheduler();
    auto owner = std::get<0>(
        *ex::sync_wait(ex::schedule(worker) | ex::then([] { return std::this_thread::get_id(); })));
    int count = 0;
    {
        std::array<std::jthread, 8> threads;
        for (auto& t : threads) {
            t = std::jthread([&] {
                for (int i = 0; i < 50; ++i) {
                    auto work = ex::schedule(worker) | ex::then([&] {
                                    assert(std::this_thread::get_id() == owner);
                                    ++count;
                                });
                    assert(ex::sync_wait(std::move(work)));
                }
            });
        }
    }
    assert(count == 400);
}

void fair_progress() {
    example::CountUp gpu;
    Engine e(gpu, {1, 64, 1}, 100);
    int ticks = 0, first = -1, last = -1;
    auto loop = ex::schedule(e.get_scheduler()) | ex::then([&] { ++ticks; }) | exec::repeat_n(1000);
    Request request{{10}, 32};
    request.on_token = [&](int) {
        if (first < 0) first = ticks;
        last = ticks;
    };
    auto both = ex::when_all(std::move(loop), e.generate(std::move(request)));
    // The two branches start together on the worker. A recursive inline
    // schedule or draining the entire FIFO per turn would starve readback.
    auto done = ex::sync_wait(ex::starts_on(e.get_scheduler(), std::move(both)));
    assert(done && std::get<0>(*done).size() == 32);
    assert(ticks == 1000 && first > 0 && first < last && last < ticks);
}

struct FailedDevice : example::CountUp {
    std::binary_semaphore entered{0}, resume{0};
    std::optional<Samples> poll(int) override {
        entered.release();
        resume.acquire();
        throw std::runtime_error("readback failed");
    }
};
void device_fault() {
    FailedDevice gpu;
    Engine e(gpu, {1, 12, 1}, 100);
    auto active = std::async(std::launch::async, [&] {
        try {
            (void)ex::sync_wait(e.generate({{1}, 3}));
            assert(false);
        } catch (const std::runtime_error&) {
        }
    });
    assert(gpu.entered.try_acquire_for(3s));
    std::promise<bool> pending;
    auto op = ex::connect(ex::schedule(e.get_scheduler()), Receiver{pending});
    ex::start(op);
    gpu.resume.release();
    assert(!pending.get_future().get());
    active.get();
    assert(!ex::sync_wait(ex::schedule(e.get_scheduler())));
}
} // namespace
int main() {
    lifetime();
    grouped_start();
    transfer();
    concurrent_submit();
    fair_progress();
    device_fault();
}
