// Deterministic staged arrivals, late codec completions and failures.
// Use the real TTS sender graph, with a host driver for each batched replay.
#include "../src/models/qwen3_tts/pipeline.hpp"
#include "../src/speech/serve.hpp"
#include "../src/speech/stage.hpp"
#include <cassert>
#include <iostream>

namespace {
using namespace flash::speech;
namespace tts = flash::qwen3_tts;
using Batch = std::vector<Route>;

struct Sim {
    bool audio;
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
using Queue = Stage<Sim>;

struct Talker {
    Queue& queue;
    int slot, length;
    void launch(int, int i) { queue.enqueue(slot, i != 0, i); }
    std::optional<int> poll(int) {
        auto r = queue.take(slot);
        if (!r) return {};
        return r->token == length ? tts::eos : r->token;
    }
    void drain() noexcept {}
};

struct Codec {
    Queue& queue;
    int slot;
    void launch(int, tts::Segment s) { queue.enqueue(slot, s.first != 0, s.first, s.end); }
    std::optional<std::span<float>> poll(int) {
        auto r = queue.take(slot);
        if (!r) return {};
        return r->audio;
    }
    void drain() noexcept {}
};

struct Sink {
    int id, slot, frames = 0;
    void operator()(std::span<float> samples) {
        assert(samples.front() == slot && samples.back() == slot);
        if (id == 2) throw std::runtime_error("client");
        frames += int(samples.size()) / tts::samples_per_frame;
    }
};

struct Request {
    Talker talker;
    Codec codec;
    Sink sink;
    tts::Pipeline<Talker, Codec, Sink> pipeline;
    Request(Queue& t, Queue& c, int slot, int id, int length)
        : talker{t, slot, length}, codec{c, slot}, sink{id, slot},
          pipeline({128, 1, 4}, talker, codec, sink) {}
};

struct Simulation {
    Queue& talker;
    Queue& codec;
    int tick = 0, next = 0, current[2]{-1, -1}, complete = 0;
    bool refill = false;

    bool changed() { return tick == 3 || tick == 32; }
    void wait(bool idle) {
        assert(!idle && tick < 500);
        ++tick;
    }
    bool cancelled(int slot) { return current[slot] == 3 && tick >= 32; }
    bool closed() { return next == 5; }

    std::unique_ptr<Active<Request>> admit(int slot) {
        if (closed() || (next && tick < 3)) return {};
        int lengths[] = {91, 4, 25, 51, 11};
        int id = next++;
        assert(current[slot] == -1);
        current[slot] = id;
        if (id == 4) refill = slot == 1 && current[0] == 0;
        return std::make_unique<Active<Request>>(talker, codec, slot, id, lengths[id]);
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

void simulate(bool failure) {
    Sim decode, wave(true);
    Queue talker(decode, 2), codec(wave, 2);
    Simulation s{talker, codec};
    if (failure) decode.fail = 6;
    try {
        serve(2, s, s, talker, codec);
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

void ordering() {
    Sim device;
    Queue q(device, 3);
    q.enqueue(2, 5, 12);
    q.enqueue(0, 7, 21);
    q.enqueue(1, 5, 17);
    assert(q.dispatch());
    assert(q.retire());
    assert(q.take(1)->token == 17);
    q.enqueue(1, 5, 18);
    assert(!q.dispatch());
    auto r = q.take(2);
    assert(r->rows == 2 && r->token == 12);
    assert(q.dispatch() && q.retire());
    assert(q.take(0)->token == 21);
    assert(q.dispatch() && q.retire());
    assert(q.take(1)->token == 18);
    assert(!q.dispatch());
}
} // namespace

int main() {
    ordering();
    simulate(false);
    simulate(true);
    std::cout << "Speech batching, staggered admission, refill and cancellation passed\n";
}
