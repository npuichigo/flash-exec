// Deterministic staged arrivals, late codec completions and failures.
// Use the real TTS sender graph, with a host driver for each batched replay.
#include "../src/models/qwen3_tts/pipeline.hpp"
#include "../src/speech/serve.hpp"
#include "../src/speech/delivery.hpp"
#include <cassert>
#include <chrono>
#include <iostream>
#include <latch>
#include <thread>

namespace {
using namespace flash::speech;
namespace tts = flash::qwen3_tts;
using Batch = std::vector<Route>;

struct Sim {
    bool audio;
    int max_size = 64;
    int max_rows(int key) const { return key == 5 ? max_size : 64; }
    std::vector<Batch> launches;
    std::vector<float> pcm;
    int delay = 0, fail = -1, drains = 0;
    explicit Sim(bool audio = false) : audio(audio) {}
    void launch(int, std::span<const Route> rows) {
        assert(!delay);
        launches.emplace_back(rows.begin(), rows.end());
        if (int(launches.size()) == fail) throw std::runtime_error("graph launch");
        delay = audio ? 5 : 1;
        if (!audio) return;
        pcm.resize(rows.size() * 4 * tts::samples_per_frame);
    }
    bool ready() {
        assert(delay);
        return --delay == 0;
    }
    Result row(size_t i) {
        auto r = launches.back()[i];
        if (!audio) return {int(r.begin)};
        auto samples = std::span(pcm.data() + i * 4 * tts::samples_per_frame,
                                 size_t(r.end - r.begin) * tts::samples_per_frame);
        std::ranges::fill(samples, float(r.slot));
        return {0, samples};
    }
    void drain() noexcept { ++drains; }
};
using Slots = Plan<Sim, 2>;

struct Talker {
    Slots& plan;
    int slot, length;
    void launch(int, int i) { plan.offer(0, slot, i != 0, i); }
    std::optional<int> poll(int) {
        auto r = plan.take(0, slot);
        if (!r) return {};
        return r->token == length ? tts::eos : r->token;
    }
    void drain() noexcept {}
};

struct Codec {
    Slots& plan;
    int slot;
    void launch(int, tts::Segment s) { plan.offer(1, slot, s.first != 0, s.first, s.end); }
    std::optional<std::span<float>> poll(int) {
        auto r = plan.take(1, slot);
        if (!r) return {};
        return r->audio;
    }
    void drain() noexcept {}
};

struct Sink {
    int id, slot, frames = 0;
    auto operator()(std::span<float> samples) {
        assert(samples.front() == slot && samples.back() == slot);
        if (id == 2) throw std::runtime_error("client");
        frames += int(samples.size()) / tts::samples_per_frame;
        return flash::ex::just();
    }
};

struct Request {
    Talker talker;
    Codec codec;
    Sink sink;
    tts::Playback playback{20};
    tts::Pipeline<Talker, Codec, Sink> pipeline;
    Request(Slots& plan, int slot, int id, int length, bool deadlines)
        : talker{plan, slot, length}, codec{plan, slot}, sink{id, slot},
          pipeline({128, 1, 4}, talker, codec, sink, deadlines ? &playback : nullptr) {}
    auto stream() { return pipeline.stream(); }
    void poll() noexcept { pipeline.poll(); }
};

struct Simulation {
    Slots& plan;
    int tick = 0, next = 0, current[2]{-1, -1}, complete = 0;
    bool refill = false;
    bool deadlines = false;

    Changes take() {
        Changes input;
        int id = next;
        for (int i : {0, 1}) {
            if (current[i] == 3 && tick == 32) input.cancel |= bit(i);
            if (current[i] < 0 && id < 5 && (!id || tick >= 3)) {
                input.admit |= bit(i);
                input.requests[i] = {id, id % 3};
                ++id;
            }
        }
        input.closed = id == 5;
        return input;
    }
    Mask resume() { return 0; }
    void dispatch() {}
    void wait(bool idle) {
        assert(!idle && tick < 500);
        ++tick;
    }
    std::unique_ptr<Active<Request>> admit(int slot, Admission request) {
        int id = request.budget;
        assert(request.schedule == id % 3);
        assert(id == next++);
        int lengths[] = {91, 4, 25, 51, 11};
        assert(current[slot] == -1);
        current[slot] = id;
        if (id == 4) refill = slot == 1 && current[0] == 0;
        return std::make_unique<Active<Request>>(plan, slot, id, lengths[id], deadlines);
    }

    void finish(int slot, Active<Request>& work) {
        int id = current[slot];
        current[slot] = -1;
        ++complete;
        auto& req = work.request;
        assert(id == req.sink.id);
        if (id == 2) {
            assert(work.result.error);
            try {
                std::rethrow_exception(work.result.error);
            } catch (const std::runtime_error& e) {
                assert(std::string_view(e.what()) == "client");
            }
        } else if (id == 3) {
            assert(work.result.stop.stop_requested() && req.sink.frames < req.talker.length);
        } else {
            assert(!work.result.error && req.sink.frames == req.talker.length);
        }
    }
};

void simulate(bool failure, bool deadlines = false) {
    Sim decode, wave(true);
    Slots plan(2, {&decode, &wave});
    Simulation s{plan};
    s.deadlines = deadlines;
    if (failure) decode.fail = 6;
    try {
        serve(2, s, s, plan);
        assert(!failure);
    } catch (const std::runtime_error& e) {
        assert(failure && std::string_view(e.what()) == "graph launch");
        assert(decode.drains == 1 && wave.drains == 1);
        return;
    }
    assert(s.complete == 5 && s.refill);
    assert(std::ranges::any_of(decode.launches,
                               [](auto& b) { return b.size() == 2 && b[0].begin != b[1].begin; }));
    assert(!decode.drains && !wave.drains);
}

void deadlines() {
    using namespace std::chrono_literals;
    using tts::Playback;
    Playback::Time start{};
    Playback early(20), late(20), waiting(20), buffered(20);
    early.delivered(start, 1);
    late.delivered(start + 5ms, 1);
    buffered.delivered(start, 3);
    assert(!early.due(start + 59ms) && early.due(start + 60ms));
    auto now = start + 65ms;
    assert(early.rank(now, true, 3) < late.rank(now, true, 2));
    assert(late.rank(now, true, 2) < waiting.rank(now, true, 1));
    assert(waiting.rank(now, true, 1) < waiting.rank(now, false, 0));
    assert(waiting.rank(now, false, 1) < early.rank(now, false, 0));
    assert(early.rank(now, false, 1) < buffered.rank(now, true, 0));
    assert(!waiting.due(now));

    // Both lanes are ready. An urgent codec row beats the older
    // prompt, carries a compatible listener and leaves the rest queued.
    struct Recorder : Sim {
        std::vector<int>& order;
        int lane;
        Recorder(std::vector<int>& log, int i) : order(log), lane(i) {}
        void launch(int key, std::span<const Route> rows) {
            order.push_back(lane);
            Sim::launch(key, rows);
        }
    };
    std::vector<int> order;
    Recorder decode(order, 0), codec(order, 1);
    codec.max_size = 2;
    Plan<Recorder, 2> plan(5, {&decode, &codec});
    Playback clocks[]{waiting, buffered, buffered, early, late};
    auto rank = [&](size_t lane, int slot, std::uint64_t seq) {
        return clocks[slot].rank(now, lane == 1, seq);
    };
    plan.offer(0, 0, 0, 0);
    plan.offer(1, 0, 1, 0);
    plan.offer(1, 1, 5, 1);
    plan.offer(1, 2, 5, 2);
    plan.offer(1, 4, 7, 4);
    plan.offer(1, 3, 5, 3);
    plan.dispatch(rank);
    assert((order == std::vector<int>{1, 0}));
    assert(plan.retire() == (bit(0) | bit(1) | bit(3)));
    assert(plan.take(0, 0)->token == 0);
    assert(plan.take(1, 3)->token == 3);
    assert(plan.take(1, 1)->token == 1);
    for (int slot : {4, 0, 2}) {
        plan.dispatch(rank);
        assert(plan.retire() == bit(slot));
        assert(plan.take(1, slot)->token == slot);
    }

    // Stack early deliveries on the existing buffer. After a gap,
    // restart playback at acceptance time instead of accruing debt.
    early.delivered(now, 1);
    assert(!early.due(start + 139ms) && early.due(start + 140ms));
    early.delivered(start + 200ms, 1);
    assert(!early.due(start + 259ms) && early.due(start + 260ms));
}

// Reproduce the two choices in docs/tick.md. The GPU drivers see
// only shapes and slot IDs. C's 16-frame window was ready first.
void illustrated_tick(bool deadlines) {
    using namespace std::chrono_literals;
    using tts::Playback;
    Playback clocks[]{Playback(20), Playback(20), Playback(20)};
    Playback::Time start{};
    clocks[0].delivered(start, 1);
    clocks[2].delivered(start, 16);
    auto now = start + 68ms;
    Sim talker, codec;
    Slots plan(3, {&talker, &codec});
    plan.offer(0, 0, 1, 11);
    plan.offer(0, 1, 1, 2);
    plan.offer(1, 2, 16, 16, 32);
    plan.offer(1, 1, 1, 0, 1);
    if (deadlines) {
        assert(clocks[0].due(now));
        plan.offer(1, 0, 1, 1, 2);
        plan.dispatch([&](size_t lane, int slot, std::uint64_t order) {
            return clocks[slot].rank(now, lane == 1, order);
        });
    } else {
        plan.dispatch();
    }
    const auto& gen = talker.launches.at(0);
    assert(gen.size() == 2 && gen[0].slot == 0 && gen[1].slot == 1);
    const auto& pcm = codec.launches.at(0);
    if (deadlines) {
        assert(pcm.size() == 2 && pcm[0].slot == 0 && pcm[1].slot == 1);
    } else {
        assert(pcm.size() == 1 && pcm[0].slot == 2);
    }
}

void ordering() {
    Sim device;
    Plan<Sim, 1> plan(64, {&device});
    plan.offer(0, 63, 5, 12);
    plan.offer(0, 0, 7, 21);
    plan.offer(0, 1, 5, 17);
    plan.dispatch();
    assert(plan.retire() == (bit(1) | bit(63)));
    assert(plan.take(0, 1)->token == 17);
    plan.offer(0, 1, 5, 18);
    plan.dispatch();
    assert(device.launches.size() == 1);
    auto r = plan.take(0, 63);
    assert(r->rows == 2 && r->token == 12);
    plan.dispatch();
    assert(plan.retire() == bit(0));
    assert(plan.take(0, 0)->token == 21);
    plan.dispatch();
    assert(plan.retire() == bit(1));
    assert(plan.take(0, 1)->token == 18);
    plan.dispatch();
    assert(device.launches.size() == 3);
}

void limited_replay() {
    // High slots arrived first. A refill cannot jump ahead of waiting
    // requests even when it uses the same window size.
    Sim device;
    device.max_size = 2;
    Plan<Sim, 1> plan(64, {&device});
    plan.offer(0, 55, 5, 13);
    plan.offer(0, 0, 7, 10);
    plan.offer(0, 63, 5, 14);
    plan.offer(0, 1, 5, 11);
    plan.offer(0, 2, 5, 12);
    plan.dispatch();
    assert(plan.retire() == (bit(55) | bit(63)));
    assert(plan.take(0, 63)->token == 14);
    assert(plan.take(0, 55)->token == 13);
    plan.offer(0, 55, 5, 15);
    plan.dispatch();
    assert(plan.retire() == bit(0));
    assert(plan.take(0, 0)->token == 10);
    plan.dispatch();
    assert(plan.retire() == (bit(1) | bit(2)));
    assert(plan.take(0, 2)->token == 12);
    assert(plan.take(0, 1)->token == 11);
    plan.dispatch();
    assert(plan.retire() == bit(55));
    assert(plan.take(0, 55)->token == 15);
    assert(device.launches.size() == 4);
    device.max_size = 0;
    plan.offer(0, 5, 5, 16);
    try {
        plan.dispatch();
        assert(false);
    } catch (const std::invalid_argument&) {
        assert(device.launches.size() == 4);
    }
}

void independent() {
    Sim a, b, c;
    Plan<Sim, 3> plan(64, {&a, &b, &c});
    for (int i = 0; i < 64; ++i) {
        plan.offer(0, i, 1, i);
        if (i % 2) plan.offer(1, i, 2, 200 + i);
        if (i % 3 == 0) plan.offer(2, i, 3, 300 + i);
    }
    plan.dispatch();
    b.delay = 2;
    c.delay = 3;
    assert(plan.retire() == ~Mask{});
    for (int i = 63; i >= 0; --i) {
        auto row = plan.take(0, i);
        assert(row->rows == 64 && row->token == i);
        assert(!plan.take(1, i));
        plan.offer(0, i, 1, 100 + i);
    }
    plan.dispatch();
    assert(a.launches.size() == 2 && b.launches.size() == 1 && c.launches.size() == 1);
    assert(plan.retire() == ~Mask{});
    for (int i = 0; i < 64; ++i) {
        assert(plan.take(0, i)->token == 100 + i);
        if (i % 2) assert(plan.take(1, i)->token == 200 + i);
    }
    assert(std::popcount(plan.retire()) == 22);
    for (int i = 63; i >= 0; i -= 3)
        assert(plan.take(2, i)->token == 300 + i);
}
struct Listener {
    Delivery& callbacks;
    int slot;
    std::latch& release;
    std::thread::id owner = std::this_thread::get_id();
    int order = 0;

    flash::ex::task<void> emit(int id) {
        co_await callbacks.send(slot, [this, id] {
            assert(std::this_thread::get_id() != owner);
            if (!slot) release.wait();
            if (slot == 2) throw std::runtime_error("consumer");
            assert(order++ == id);
        });
        assert(std::this_thread::get_id() == owner);
    }
    auto stream() { return flash::ex::when_all(emit(0), emit(1)); }
    void poll() noexcept {}
};

void listeners() {
    std::mutex mutex;
    std::condition_variable wake;
    Returns returns{mutex, wake};
    Delivery pool(returns, 8);
    std::latch release(1);
    std::vector<std::unique_ptr<Active<Listener>>> jobs;
    for (int i = 0; i < 8; ++i)
        jobs.push_back(std::make_unique<Active<Listener>>(pool, i, release));
    // Four workers. Prioritize the last four slots for the first wave.
    // No more callbacks can start until the owner drains a return.
    pool.dispatch([](int slot, std::uint64_t) noexcept { return -slot; });
    {
        std::unique_lock lock(mutex);
        assert(wake.wait_for(lock, std::chrono::seconds(5), [&] { return returns.ready; }));
    }
    auto first = returns.drain();
    assert(first && !(first & 0xf));
    auto wait = [&](int from) {
        while (!std::all_of(jobs.begin() + from, jobs.end(), [](auto& j) { return j->poll(); })) {
            pool.dispatch();
            std::unique_lock lock(mutex);
            assert(wake.wait_for(lock, std::chrono::seconds(5), [&] { return returns.ready; }));
            lock.unlock();
            returns.drain();
        }
    };
    // Seven listeners finish while the first listener is still blocked.
    // The owner can cancel that slot and drain the outstanding callback.
    wait(1);
    assert(!jobs[0]->poll());
    jobs[0]->cancel();
    release.count_down();
    wait(0);
    for (int i = 1; i < 8; ++i) {
        assert(bool(jobs[i]->result.error) == (i == 2));
        if (i != 2) assert(jobs[i]->request.order == 2);
    }
}
} // namespace

int main() {
    deadlines();
    illustrated_tick(false);
    illustrated_tick(true);
    ordering();
    limited_replay();
    independent();
    listeners();
    // A cancellation that races the last completion belongs to the
    // outgoing occupant. A later publication resets that bit.
    Changes input;
    Admission requests[2]{{7, 1}, {8, 2}};
    input.publish(0, bit(1), nullptr, false);
    input.publish(bit(0) | bit(1), bit(0), requests, true);
    assert(input.closed && input.cancel == bit(0) && input.requests[1].budget == 8);
    assert(input.requests[0].schedule == 1 && input.requests[1].schedule == 2);
    simulate(false);
    simulate(true);
    simulate(false, true);
    simulate(true, true);
    std::cout << "Speech batching, staggered admission, refill and cancellation passed\n";
}
