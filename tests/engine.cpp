#include "task.hpp"
#include "../examples/deadline.hpp"
#include "flash/engine.hpp"
#include "flash/frames.hpp"
#include "flash/milestones.hpp"
#include "flash/paged.hpp"
#include "flash/progress.hpp"
#include <exec/single_thread_context.hpp>
#include <atomic>
#include <cassert>
#include <future>
#include <iostream>
#include <semaphore>

using namespace flash;
using namespace std::chrono_literals;

struct Mock : Runner {
    std::binary_semaphore entered{0}, proceed{0};
    bool gate = false, fail = false;
    std::atomic<int> launches{0};
    std::vector<int> result[max_frames];
    int feedback[32]{};
    std::atomic<bool> hold{false};
    std::atomic<int> permits{0};
    std::atomic<int> retired{0};
    bool drained = false;
    std::vector<std::vector<Row>> trace;

    void launch(int frame, Batch b) override {
        trace.emplace_back(b.rows.begin(), b.rows.end());
        result[frame].clear();
        for (int i : b.select) {
            auto row = b.rows[i];
            int token = row.token == Row::previous ? feedback[row.slot] : row.token;
            feedback[row.slot] = token + 1;
            result[frame].push_back(token + 1);
        }
        ++launches;
    }
    void drain() noexcept override { drained = true; }
    std::optional<Samples> poll(int frame) override {
        if (hold && retired >= permits) return std::nullopt;
        if (gate) {
            gate = false;
            entered.release();
            proceed.acquire();
        }
        if (fail) throw std::runtime_error("device failed");
        ++retired;
        return Samples(result[frame]);
    }
};

using test::Receive;
using test::Task;

void token_stops() {
    Mock m;
    Engine e(m, {1, 16, 4, 2}, 50);
    for (int eos : {-1, 5}) {
        Tokens stream;
        Task t(e, {{2}, 12, eos, {}, [&](int id) { stream.push_back(id); }, {40, 6}});
        t.start();
        auto output = t.get();
        assert(output == (eos < 0 ? Tokens{3, 4, 5, 6} : Tokens{3, 4, 5}));
        assert(output == stream);
    }
    for (int id : {-1, 50}) {
        Task bad(e, {{1}, 3, -1, {}, {}, {id}});
        bad.start();
        bad.fails();
    }
}

void batching() {
    Mock m;
    m.gate = true;
    Engine e(m, {2, 10, 3, 1}, 100, 2);
    Tokens stream;
    Task a(e, {{1, 2}, 4, 5, {}, [&](int t) { stream.push_back(t); }});
    assert(m.launches == 0);
    a.start();
    assert(m.entered.try_acquire_for(3s));
    Task b(e, {{4, 5, 6, 7}, 2}), c(e, {{9}, 1}), full(e, {{10}, 1});
    b.start();
    c.start();
    full.start();
    full.fails();
    m.proceed.release();
    assert(a.get() == Tokens({3, 4, 5}));
    assert(stream == Tokens({3, 4, 5}));
    assert(b.get() == Tokens({8, 9}));
    assert(c.get() == Tokens({10}));
    assert(m.trace.size() == 4);
    assert(m.trace[1].size() == 3 && m.trace[1][0].position == 2);
    assert(m.trace[3][0].slot == 1 && m.trace[3][1].position == 0);
}

// The second prompt is deliberately blocked. Decode must make progress,
// yet it cannot consume the second slot until its prompt retires.
void independent_phases() {
    struct Split : Mock {
        Mock prompts;
        bool pack_prompts() const noexcept override { return true; }
        Runner* prompt_runner() noexcept override { return &prompts; }
        void launch(int frame, Batch b) override {
            for (auto r : b.rows) {
                assert(r.token == Row::previous);
                if (r.position == 3) {
                    assert(prompts.retired >= r.slot + 1);
                    feedback[r.slot] = prompts.feedback[r.slot];
                }
            }
            Mock::launch(frame, b);
        }
    } device;
    device.prompts.hold = true;
    device.prompts.permits = 1;
    {
        Engine e(device, {2, 12, 3}, 100);
        Task first(e, {{1, 2, 3}, 4}), second(e, {{7, 8, 9}, 3});
        {
            Engine::Group group(e);
            first.start();
            second.start();
        }
        assert(first.get() == Tokens({4, 5, 6, 7}));
        assert(device.prompts.launches == 2 && device.prompts.retired == 1);
        device.prompts.permits = 2;
        assert(second.get() == Tokens({10, 11, 12}));
    }
    assert(device.drained && device.prompts.drained);
    Split broken;
    broken.prompts.fail = true;
    {
        Engine e(broken, {2, 12, 3}, 100);
        Task a(e, {{1, 2, 3}, 4});
        a.start();
        a.fails();
    }
    assert(broken.drained && broken.prompts.drained);
}

void deferred_prefill() {
    // Start two sends on different token completions. One live request
    // keeps decoding while both new arrivals wait for the same prompt pass.
    struct Split : Mock {
        struct Prompts : Mock {
            Split* owner{};
            std::vector<int> after;
            void launch(int id, Batch b) override {
                after.push_back(owner->launches);
                Mock::launch(id, b);
                for (int i : b.select)
                    owner->feedback[b.rows[i].slot] = feedback[b.rows[i].slot];
            }
        } prompts;
        Split() { prompts.owner = this; }
        Runner* prompt_runner() noexcept override { return &prompts; }
    };
    for (int steps : {0, 2, 50}) {
        Split device;
        Limits l{.slots = 3, .context = 16, .rows = 6, .depth = 1, .prefill_delay_steps = steps};
        {
            Engine e(device, l, 100);
            Task b(e, {{20, 21}, 1}), c(e, {{30}, 1});
            Task a(e, {{10}, 5, -1, {}, [&](int token) {
                           if (token == 11) b.start();
                           if (token == 12) c.start();
                       }});
            a.start();
            assert(a.get() == Tokens({11, 12, 13, 14, 15}));
            assert(b.get() == Tokens({22}));
            assert(c.get() == Tokens({31}));
        }
        if (steps == 0)
            assert(device.prompts.after == std::vector<int>({0, 0, 1}));
        else {
            assert(device.prompts.after == std::vector<int>({0, std::min(steps, 4)}));
            assert(device.prompts.trace[1].size() == 3);
        }
    }

    // The first two requests finish prefill together. Once the short
    // request retires the next batch drops from two decode rows to one.
    // The waiting prompt must start even with unused delay steps.
    for (int minimum : {0, 1, 2, 3}) {
        Split device;
        Limits l{.slots = 3,
                 .context = 16,
                 .rows = 6,
                 .depth = 1,
                 .prefill_delay_steps = 3,
                 .prefill_delay_min_decode = minimum};
        {
            Engine e(device, l, 100);
            Task next(e, {{30}, 1});
            Task a(e, {{10}, 6, -1, {}, [&](int token) {
                           if (token == 11) next.start();
                       }});
            Task b(e, {{20}, 2});
            {
                Engine::Group group(e);
                a.start();
                b.start();
            }
            assert(a.get().size() == 6 && b.get().size() == 2);
            assert(next.get() == Tokens({31}));
        }
        int waited = minimum <= 1 ? 3 : minimum == 2 ? 1 : 0;
        assert(device.prompts.after == std::vector<int>({0, waited}));
    }

    // A partial prompt resumes on the very next step. A later arrival
    // can still stop while its first prefill is deferred.
    Mock device;
    Limits limits{.slots = 3, .context = 16, .rows = 3, .depth = 1, .prefill_delay_steps = 2};
    {
        Engine e(device, limits, 100);
        std::stop_source stop;
        Task b(e, {{20, 21, 22, 23}, 1}), c(e, {{30}, 1, -1, stop.get_token()});
        Task a(e, {{10}, 8, -1, {}, [&](int token) {
                       if (token == 11) b.start();
                       if (token == 15) c.start();
                       if (token == 16) stop.request_stop();
                   }});
        a.start();
        assert(a.get().size() == 8);
        assert(b.get() == Tokens({24}));
        assert(c.get().empty());
    }
    assert(device.trace.size() == 8);
    for (int i = 0; i < 8; ++i)
        assert(device.trace[i].size() == (i == 3 || i == 4 ? 3 : 1));

    // The first arrival fills the remaining rows exactly. The next one
    // already waited with that group and must not pay the delay twice.
    struct Packed : Mock {
        bool pack_prompts() const noexcept override { return true; }
    } packed;
    {
        Engine e(packed, limits, 100);
        Task b(e, {{20, 21}, 1}), c(e, {{30}, 1});
        Task a(e, {{10}, 8, -1, {}, [&](int token) {
                       if (token == 11) b.start();
                       if (token == 12) c.start();
                   }});
        a.start();
        assert(a.get().size() == 8);
        assert(b.get() == Tokens({22}));
        assert(c.get() == Tokens({31}));
    }
    assert(packed.trace[3].size() == 3);
    assert(packed.trace[4].size() == 2 && packed.trace[4].back().token == 30);

    limits.prefill_delay_min_decode = -1;
    try {
        limits.validate();
        assert(false);
    } catch (const std::invalid_argument&) {
    }
    limits.prefill_delay_min_decode = 0;
    limits.prefill_delay_steps = -1;
    try {
        limits.validate();
        assert(false);
    } catch (const std::invalid_argument&) {
    }
}

void cancellation() {
    Mock m;
    m.gate = true;
    Engine e(m, {1, 5, 1, 1}, 100);
    std::stop_source stop;
    Task active(e, {{1}, 3, -1, stop.get_token()});
    active.start();
    assert(m.entered.try_acquire_for(3s));
    Task queued(e, {{2}, 1, -1, stop.get_token()});
    queued.start();
    stop.request_stop();
    Task cold(e, {{3}, 1, -1, stop.get_token()});
    cold.start();
    assert(cold.get().empty());
    m.proceed.release();
    assert(active.get().empty() && queued.get().empty());
    assert(m.launches == 1);
    Task bad(e, {{3}, 1, -1, {}, [](int) { throw std::runtime_error("client"); }});
    bad.start();
    bad.fails();
    Task good(e, {{3}, 1});
    good.start();
    assert(good.get() == Tokens({4}));
}

void cancel_while_occupied() {
    Mock m;
    m.gate = true;
    Engine e(m, {1, 5, 1, 1}, 100, 1);
    std::stop_source stop;
    Task active(e, {{1}, 3});
    Task queued(e, {{2}, 1, -1, stop.get_token()});
    Task replacement(e, {{8}, 1});
    active.start();
    assert(m.entered.try_acquire_for(3s));
    queued.start();
    stop.request_stop();
    m.gate = true;
    m.proceed.release();
    assert(m.entered.try_acquire_for(3s));
    // The slot is still occupied, but cancellation has returned queue capacity.
    assert(queued.get().empty());
    replacement.start();
    m.proceed.release();
    assert(active.get() == Tokens({2, 3, 4}));
    assert(replacement.get() == Tokens({9}));
}

void errors() {
    Mock m;
    m.gate = m.fail = true;
    Engine e(m, {1, 4, 2}, 10);
    for (auto r : {Request{{}, 1}, Request{{10}, 1}, Request{{1}, 0}, Request{{1, 2}, 4}}) {
        Task invalid(e, r);
        invalid.start();
        invalid.fails();
    }
    assert(m.launches == 0);
    Task a(e, {{2}, 1}), b(e, {{3}, 1}), c(e, {{4}, 1});
    a.start();
    assert(m.entered.try_acquire_for(3s));
    b.start();
    m.proceed.release();
    a.fails();
    b.fails();
    c.start();
    c.fails();
}

void await_launches(Mock& m, int n) {
    auto deadline = std::chrono::steady_clock::now() + 3s;
    while (m.launches < n) {
        assert(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
}

// No frame can retire and no further launch can trigger a queue scan.
// Both a request stop and a sibling sender must be able to free the one
// queue entry before we let the device progress again.
void cancel_without_progress(int interval = 0) {
    Mock m;
    m.hold = true;
    Engine e(m, {1, 5, 1, 1, {}, interval}, 100, 1);
    Task active(e, {{1}, 1});
    active.start();
    await_launches(m, 1);
    std::stop_source stop;
    Task queued(e, {{2}, 1, -1, stop.get_token()});
    queued.start();
    stop.request_stop();
    assert(queued.get().empty());

    exec::timed_thread_context clock;
    auto race = example::generate_until(e.get_scheduler(), {{3}, 1}, clock.get_scheduler(),
                                        std::chrono::steady_clock::now()) |
                ex::then([](std::optional<Tokens> reply) {
                    assert(!reply);
                    return Tokens{-1};
                });
    std::promise<Tokens> result;
    auto done = result.get_future();
    auto op = ex::connect(std::move(race), Receive{&result});
    ex::start(op);
    assert(done.wait_for(3s) == std::future_status::ready);
    assert(done.get() == Tokens{-1});
    Task replacement(e, {{8}, 1});
    replacement.start();
    assert(m.launches == 1 && !m.retired);
    // Scheduling on the same worker also interrupts a long device wait.
    auto resume = ex::schedule(e.get_scheduler()) | ex::then([&] { m.hold = false; });
    assert(ex::sync_wait(std::move(resume)));
    assert(active.get() == Tokens{2} && replacement.get() == Tokens{9});
    assert(m.launches == 2);

    // Completion also cancels a timer that would otherwise keep us waiting.
    auto fast = example::generate_until(e.get_scheduler(), {{7}, 1}, clock.get_scheduler(),
                                        std::chrono::steady_clock::now() + 1min);
    auto answer = ex::sync_wait(std::move(fast));
    assert(answer && std::get<0>(*answer) == Tokens{8});
}

void timed_progress() {
    struct Delayed : Mock {
        int attempts = 0;
        std::optional<Samples> poll(int frame) override {
            if (++attempts == 1) return std::nullopt;
            return Mock::poll(frame);
        }
    } runner;
    try {
        Engine bad(runner, {1, 5, 1, 1, {}, -1}, 100);
        assert(false);
    } catch (const std::invalid_argument&) {
    }
    Limits limits{1, 5, 1, 1};
    assert(limits.poll_us == 50);
    Engine e(runner, limits, 100);
    Task request(e, {{4}, 1});
    request.start();
    // A timeout must resume device progress even with no other producers.
    assert(request.get() == Tokens{5});
    assert(runner.attempts == 2);
}

void parked_shutdown() {
    Mock runner;
    runner.hold = true;
    std::unique_ptr<Task> task;
    auto work = std::async(std::launch::async, [&] {
        Engine e(runner, {1, 5, 1, 1, {}, 10'000'000}, 100);
        task = std::make_unique<Task>(e, Request{{8}, 1});
        task->start();
        await_launches(runner, 1);
        // A schedule operation establishes that the worker is still live.
        assert(ex::sync_wait(ex::schedule(e.get_scheduler())));
    });
    assert(work.wait_for(3s) == std::future_status::ready);
    work.get();
    assert(runner.drained && task->get().empty());
}

void cancel_while_grouped() {
    Mock m;
    Engine e(m, {1, 5, 1, 1}, 100, 1);
    Engine::Group group(e);
    for (int i = 0; i < 32; ++i) {
        std::stop_source stop;
        Task request(e, {{2}, 1, -1, stop.get_token()});
        request.start();
        // A worker with no device work may be asleep between these signals.
        assert(ex::sync_wait(ex::schedule(e.get_scheduler())));
        stop.request_stop();
        assert(request.get().empty());
    }
    assert(!m.launches);
}

void plan_during_decode() {
    struct Deferred : Mock {
        bool ready = false;
        bool fault = false;
        int checks = 0;
        bool ready_for_lookahead() override {
            ++checks;
            if (fault) throw std::runtime_error("progress failed");
            return ready;
        }
    };
    {
        Deferred m;
        m.hold = true;
        Engine e(m, {2, 16, 4}, 100);
        Task a(e, {{1}, 2}), b(e, {{7, 8}, 1});
        a.start();
        await_launches(m, 1);
        // Cancellation and control senders must progress while neither
        // the planning marker nor the first readback has arrived.
        std::stop_source stop;
        Task cancelled(e, {{3}, 1, -1, stop.get_token()});
        cancelled.start();
        stop.request_stop();
        assert(cancelled.get().empty());
        b.start();
        auto signal = ex::schedule(e.get_scheduler()) | ex::then([&] {
                          assert(m.checks > 0 && m.launches == 1);
                          m.ready = true;
                      });
        assert(ex::sync_wait(std::move(signal)));
        await_launches(m, 2);
        assert(m.retired == 0 && m.trace[1].size() == 3);
        assert(m.trace[1][0].token == Row::previous && m.trace[1][1].token == 7);
        m.hold = false;
        assert(a.get() == Tokens({2, 3}) && b.get() == Tokens{9});
    }
    for (int depth : {1, 2}) {
        // A completed frame always opens the window, even if the
        // planning hint stays false. Depth one needs no hint.
        Deferred m;
        Engine e(m, {1, 16, 4, depth}, 100);
        Task t(e, {{3}, 2});
        t.start();
        assert(t.get() == Tokens({4, 5}));
        assert((m.checks > 0) == (depth == 2));
    }
    {
        Deferred m;
        m.fault = true;
        Engine e(m, {1, 16, 4}, 100);
        Task t(e, {{3}, 2});
        t.start();
        t.fails();
        assert(m.drained && m.launches == 1);
    }
}

void pipelined() {
    for (int mode : {0, 1, 2, 3}) {
        Mock m;
        m.hold = true;
        m.fail = mode == 3;
        Engine e(m, {1, 5, 1}, 100);
        std::stop_source stop;
        Tokens stream;
        Task active(e, {{2}, 4, 3, stop.get_token(), [&](int t) {
                            if (mode == 2) throw std::runtime_error("callback");
                            stream.push_back(t);
                        }});
        active.start();
        await_launches(m, 2);
        assert(m.trace[1][0].token == Row::previous && m.retired == 0);
        Task next(e, {{40}, 2});
        next.start();
        if (mode == 1) stop.request_stop();
        m.permits = 1;
        if (mode == 3) {
            active.fails();
            next.fails();
            assert(m.drained);
            continue;
        }
        if (mode == 0) assert(active.get() == Tokens({3}));
        if (mode == 2) active.fails();
        assert(m.launches == 2);
        m.hold = false;
        if (mode == 1) assert(active.get().empty());
        assert(next.get() == Tokens({41, 42}));
        assert(m.trace.size() == 4 && m.trace[2][0].position == 0);
        assert(stream == (mode == 0 ? Tokens{3} : Tokens{}));
    }
}

void shutdown_in_flight() {
    Mock m;
    m.hold = true;
    auto engine = std::make_unique<Engine>(m, Limits{1, 5, 2}, 100);
    Task a(*engine, {{2}, 4});
    a.start();
    await_launches(m, 2);
    engine.reset();
    assert(m.drained && a.get().empty());
}

void page_backpressure() {
    struct Limited final : Mock {
        Pages pages{3, 512, 512};
        std::atomic<int> freed{0};
        bool reserve(int slot, int tokens) override { return pages.acquire(slot, tokens); }
        void release(int slot) noexcept override {
            pages.release(slot);
            ++freed;
        }
        bool pack_prompts() const noexcept override { return true; }
    } m;
    m.hold = true;
    {
        Engine e(m, {3, 512, 256}, 100);
        // EOS on the first prediction. The second frame still owns both
        // pages, even after the first result has reached the client.
        Task a(e, {Tokens(256, 5), 4, 6}), b(e, {{40}, 2});
        a.start();
        await_launches(m, 2);
        b.start();
        m.permits = 1;
        assert(a.get() == Tokens{6});
        assert(m.freed == 0 && m.launches == 2);
        m.hold = false;
        assert(b.get() == Tokens({41, 42}));
    }
    assert(m.freed == 2 && m.pages.free.size() == 2);
}

void page_growth() {
    // Four physical pages. Two clients can each reach three. Both can
    // start, but giving both a second page would strand both clients.
    Pages p(3, 768, 1024);
    assert(p.reserve_prefix(0, 1, 768) == 256);
    assert(p.reserve_prefix(1, 1, 768) == 256);
    p.changed = false;
    assert(!p.reserve_prefix(2, 1, 768));
    assert(!p.changed && p.free.size() == 2 && !p.lengths[2]);
    // A short third request can finish within its first page.
    assert(p.reserve_prefix(2, 1, 256) == 256);
    p.release(2);
    const int first = p.map[0];
    assert(p.reserve_prefix(0, 257, 768) == 512);
    auto map = p.map;
    p.changed = false;
    assert(!p.reserve_prefix(1, 257, 768));
    assert(!p.changed && p.map == map && p.lengths[1] == 1);
    assert(p.reserve_prefix(0, 513, 768) == 768 && p.changed);
    assert(p.map[0] == first && p.free.empty());
    p.release(0);
    assert(p.reserve_prefix(1, 768, 768) == 768);
    p.release(1);
    assert(p.free.size() == 4);
}

void paged_batch() {
    struct Limited : Mock {
        Pages pages{2, 768, 1024};
        int misses = 0;
        int reserve_prefix(int i, int end, int limit) override {
            auto n = pages.reserve_prefix(i, end, limit);
            if (!n) ++misses;
            return n;
        }
        void release(int i) noexcept override { pages.release(i); }
        void launch(int frame, Batch input) override {
            for (auto row : input.rows)
                assert(row.position < pages.lengths[row.slot] * Pages::size);
            Mock::launch(frame, input);
        }
    };
    for (int depth : {1, 2}) {
        Limited m;
        {
            Engine e(m, {2, 768, 512, depth}, 1024);
            Task a(e, {Tokens(256, 5), 258}), b(e, {Tokens(256, 11), 258});
            {
                Engine::Group group(e);
                a.start();
                b.start();
            }
            auto x = a.get(), y = b.get();
            assert(x.size() == 258 && y.size() == x.size());
            for (int i = 0; i < 258; ++i)
                assert(x[i] == 6 + i && y[i] == 12 + i);
        }
        assert(m.trace.front().size() == 512 && m.misses > 0);
        assert(m.pages.high_water == 4 && m.pages.free.size() == 4);
    }
    // A split prompt can grow by several pages. A stopped sibling holds
    // its page until its last in-flight prompt frame retires.
    Limited m;
    m.hold = true;
    {
        Engine e(m, {2, 768, 512}, 1024);
        std::stop_source stop;
        Task a(e, {Tokens(513, 20), 2}), b(e, {Tokens(256, 7), 258, -1, stop.get_token()});
        {
            Engine::Group group(e);
            a.start();
            b.start();
        }
        await_launches(m, 2);
        stop.request_stop();
        m.hold = false;
        assert(b.get().empty());
        assert(a.get() == Tokens({21, 22}));
    }
    assert(m.pages.free.size() == 4);
}

void page_tiles() {
    Pages pages(3, 512, 768);
    assert(pages.acquire(2, 256) && pages.acquire(0, 257));
    assert(!pages.acquire(1, 1) && pages.free.empty());
    pages.release(2);
    assert(!pages.acquire(1, 512) && pages.free.size() == 1);
    assert(pages.acquire(1, 255) && pages.high_water == 3);
    std::vector<Row> rows{{1, 67, Row::previous}};
    for (int i = 240; i < 500; ++i)
        rows.push_back({0, i, 1});
    for (int sms : {1, 3, 132}) {
        PrefillPlan p(sms, 16, 3, 261, pages.width);
        std::vector<int> schedule(p.words()), hits(261 * 16);
        p.build(rows, schedule.data());
        assert(schedule[sms] == 64);
        auto* jobs = schedule.data() + sms + 1;
        for (int i = 0; i < schedule[sms]; ++i) {
            int h = jobs[i], offset = jobs[p.stride + i] * p.tile;
            int start = jobs[2 * p.stride + i], n = jobs[4 * p.stride + i];
            assert(jobs[3 * p.stride + i] == rows[start].slot * pages.width);
            assert(jobs[5 * p.stride + i] == rows[start].position + n);
            for (int j = offset; j < std::min(n, offset + p.tile); ++j)
                ++hits[(start + j) * 16 + h];
        }
        for (auto hit : hits)
            assert(hit == 1);
    }
}

void group_admission() {
    Mock m;
    Engine e(m, {3, 4, 6}, 100);
    Task a(e, {{1, 2}, 1}), b(e, {{4}, 1}), c(e, {{6}, 1});
    {
        Engine::Group group(e);
        a.start();
        {
            Engine::Group inner(e);
            b.start();
        }
        c.start();
        assert(m.launches == 0);
    }
    assert(a.get() == Tokens{3} && b.get() == Tokens{5} && c.get() == Tokens{7});
    assert(m.trace.size() == 1 && m.trace[0].size() == 4);
}

void stress() {
    Mock m;
    Engine e(m, {8, 8, 12}, 100);
    std::vector<std::thread> clients;
    for (int i = 0; i < 16; ++i) {
        clients.emplace_back([&, i] {
            for (int j = 0; j < 100; ++j) {
                Task task(e, {{i, i + 1, i + 2}, 3});
                task.start();
                assert(task.get() == Tokens({i + 3, i + 4, i + 5}));
            }
        });
    }
    for (auto& thread : clients)
        thread.join();
}

void compose_frame() {
    Mock m;
    Frames frames(m);
    Row row{0, 0, 4};
    int selected = 0;
    auto step = frames.step(0, {{&row, 1}, {&selected, 1}}) |
                ex::then([](Samples s) { return Tokens(s.begin(), s.end()); });
    std::promise<Tokens> result;
    auto op = ex::connect(std::move(step), Receive{&result});
    assert(m.launches == 0);
    ex::start(op);
    assert(m.launches == 1);
    frames.poll(0);
    assert(result.get_future().get() == Tokens({5}));
}

void compose() {
    Mock m;
    Engine e(m, {2, 10, 4}, 100);
    auto work = ex::when_all(e.generate({{1}, 3}), e.generate({{10}, 2})) |
                ex::then([](Tokens a, Tokens b) { return a.back() + b.back(); });
    auto answer = ex::sync_wait(std::move(work));
    assert(answer && std::get<0>(*answer) == 16);
}

void milestones() {
    struct Count {
        using receiver_concept = ex::receiver_tag;
        int& result;
        void set_value(int n) noexcept { result = n; }
        void set_error(std::exception_ptr) noexcept { result = -2; }
    };
    Milestones events;
    int a = -1, b = -1;
    auto one = ex::connect(events.after(1), Count{a});
    auto two = ex::connect(events.after(2, 1), Count{b});
    ex::start(one);
    ex::start(two);
    events.poll();
    assert(a == -1);
    std::thread writer([&] {
        events.publish(1);
        events.finish();
    });
    writer.join();
    // Publishing on the producer never runs the downstream work there.
    assert(a == -1 && b == -1);
    events.poll();
    events.poll(1);
    assert(a == 1 && b == -2);
    int last = -1;
    auto late = ex::connect(events.after(1), Count{last});
    ex::start(late);
    events.poll();
    assert(last == 1);

    // An optional tail observes the final count. A strict wait for the
    // same count must still reject a producer that closed too early.
    Milestones prefix;
    int tail = -1, strict = -1;
    auto short_read = ex::connect(prefix.after_or_end(8), Count{tail});
    auto exact = ex::connect(prefix.after(8, 1), Count{strict});
    ex::start(short_read);
    ex::start(exact);
    prefix.publish(5);
    prefix.poll();
    prefix.poll(1);
    assert(tail == -1 && strict == -1);
    prefix.finish();
    prefix.poll();
    prefix.poll(1);
    assert(tail == 5 && strict == -2);
}

void mapped_progress() {
    exec::single_thread_context worker;
    for (int test = 0; test < 8; ++test) {
        int fault = test % 4;
        bool observer_on_worker = test >= 4;
        auto caller = std::this_thread::get_id();
        alignas(std::atomic_ref<int>::required_alignment) int published = 0;
        Milestones milestones(published);
        int observed = 0;
        auto produce = [&] {
            assert((std::this_thread::get_id() == caller) == observer_on_worker);
            if (fault == 1) throw std::runtime_error("launch failed");
            std::atomic_ref<int>(published).store(fault == 2 ? 1 : 16, std::memory_order_release);
        };
        auto consume = [&](int index) {
            assert((std::this_thread::get_id() != caller) == observer_on_worker);
            if (fault == 3) throw std::runtime_error("consumer failed");
            assert(index == observed++);
        };
        if (observer_on_worker) {
            try {
                auto work = observe_on(worker.get_scheduler(), milestones, 16, produce, consume);
                auto done = ex::sync_wait(std::move(work));
                assert(done && !fault && observed == 16);
            } catch (const std::exception&) {
                assert(fault && observed == (fault == 2));
            }
            continue;
        }
        auto work = with_progress(worker.get_scheduler(), milestones, 16, produce, consume);
        std::promise<void> result;
        auto joined = result.get_future();
        auto op = ex::connect(std::move(work), Joined{&result});
        ex::start(op);
        auto until = std::chrono::steady_clock::now() + 3s;
        while (joined.wait_for(0s) != std::future_status::ready) {
            assert(std::chrono::steady_clock::now() < until);
            milestones.poll();
            std::this_thread::yield();
        }
        try {
            joined.get();
            assert(!fault && observed == 16);
        } catch (const std::exception&) {
            assert(fault && observed == (fault == 2));
        }
    }
}

int main() {
    token_stops();
    batching();
    independent_phases();
    deferred_prefill();
    cancellation();
    cancel_while_occupied();
    cancel_without_progress();
    cancel_without_progress(10'000'000);
    timed_progress();
    parked_shutdown();
    cancel_while_grouped();
    errors();
    plan_during_decode();
    pipelined();
    shutdown_in_flight();
    page_backpressure();
    page_growth();
    paged_batch();
    page_tiles();
    group_admission();
    milestones();
    stress();
    mapped_progress();
    compose_frame();
    compose();
    std::cout << "engine tests passed\n";
}
