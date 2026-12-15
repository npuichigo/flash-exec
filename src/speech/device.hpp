#pragma once
#include "graph.hpp"
#include "delivery.hpp"
#include "serve.hpp"
#include "../cuda/completion.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>

namespace flash::speech {

struct Inbox {
    cuda::Progress events;
    Returns returns{events.mutex, events.changed};
    Changes input;

    void publish(Mask ready, Mask stop, const Admission* arrivals, bool close) noexcept {
        std::lock_guard lock(events.mutex);
        input.publish(ready, stop, arrivals, close);
        events.changed.notify_one();
    }
    Changes take() noexcept {
        std::lock_guard lock(events.mutex);
        return std::exchange(input, {});
    }
    void wait(bool idle) noexcept {
        std::unique_lock lock(events.mutex);
        auto wake = [&] { return input || events.ready || returns.ready; };
        if (idle || !events.pending) {
            events.changed.wait(lock, wake);
        } else {
            events.timeout = !events.changed.wait_for(lock, std::chrono::milliseconds(50), wake);
        }
    }
    Mask resume() noexcept { return returns.drain(); }
};

// The submitting threads can wake the progress owner without calling CUDA.
// Keep this object alive until the worker and all submitters have exited.
extern "C" Inbox* speech_create() noexcept {
    try {
        return new Inbox;
    } catch (...) {
        return nullptr;
    }
}
extern "C" void speech_publish(Inbox* inbox, Mask ready, Mask stop, const Admission* arrivals,
                               int close) noexcept {
    inbox->publish(ready, stop, arrivals, close != 0);
}
extern "C" void speech_destroy(Inbox* inbox) noexcept {
    delete inbox;
}

struct Stats {
    int steps = 0, shared = 0, peak = 0;
    void add(int n) {
        ++steps;
        shared += n > 1;
        peak = std::max(peak, n);
    }
};

// Only delivery runs on the CPU workers. The tick calls finish and
// the optional diagnostic trace. It never calls back to request input.
struct Client {
    int (*deliver)(int, int, const float*, int);
    void (*finish)(int, const void*, const Stats*, const char*);
    void (*trace)(int, int, const Route*, int, int);
};

class Replays {
    int stage_, slots_;
    const Client& client_;
    std::span<const Graph> graphs_;
    const Graph* current_ = nullptr;
    cuda::Event event_;
    std::uint64_t active_ = 0, cancelled_ = 0;
    int remaining_ = 0;

    bool stopped() const noexcept { return (active_ & ~cancelled_) == 0; }

    void signal(std::int64_t value) noexcept {
        static_assert(std::atomic_ref<std::int64_t>::is_always_lock_free);
        if (auto* s = current_->sequence; s && s->stop)
            std::atomic_ref(*s->stop).store(value, std::memory_order_release);
    }

    void submit() {
        const auto& g = *current_;
        graph::check(cuGraphLaunch(g.replay, g.stream));
        if (remaining_ > 0 && --remaining_ == 0) graph::check(cuGraphLaunch(g.sequence->end, g.stream));
        event_.record(g.stream);
    }

  public:
    Replays(int stage, int slots, const Client& client, std::span<const Graph> graphs, Inbox& inbox)
        : stage_(stage), slots_(slots), client_(client), graphs_(graphs), event_{inbox.events} {}

    void reset(int slot) noexcept { cancelled_ &= ~bit(slot); }
    void cancel(int slot) noexcept {
        cancelled_ |= bit(slot);
        if (active_ && stopped()) signal(1);
    }

    int max_rows(int key) const noexcept {
        int limit = 0;
        for (const auto& g : graphs_)
            if (g.stage == stage_ && g.key == key) limit = std::max(limit, g.lanes);
        return limit;
    }

  protected:
    const Graph& select(int key, size_t count) const {
        const Graph* next = nullptr;
        for (const auto& g : graphs_)
            if (g.stage == stage_ && g.key == key && g.lanes >= int(count) &&
                (!next || g.lanes < next->lanes))
                next = &g;
        if (!next) throw std::invalid_argument("no speech graph for this batch");
        return *next;
    }

    // A model may factor a step into several graphs with different
    // batch sizes. They share a stream, a completion and one output map.
    void launch(const Graph& g, std::span<const Route> rows, std::span<const CUgraphExec> prefix) {
        const Graph* next = &g;
        current_ = next;
        std::copy(rows.begin(), rows.end(), next->control);
        // Slot [slots_] is a read-only source for padding on downstream
        // streams. With at least one live row, every padded write lands
        // strictly above it, in a different scratch slot for each lane.
        for (int i = int(rows.size()); i < next->lanes; ++i)
            next->control[i] = {0, 1, slots_ + i};
        for (auto replay : prefix)
            graph::check(cuGraphLaunch(replay, next->stream));
        if (auto* seq = next->sequence) {
            for (auto row : rows)
                active_ |= bit(int(row.slot));
            signal(stopped());
            if (seq->begin) {
                remaining_ = seq->steps;
                graph::check(cuGraphLaunch(seq->begin, next->stream));
            }
        }
        submit();
        if (client_.trace) client_.trace(stage_, next->key, rows.data(), int(rows.size()), next->lanes);
    }

  public:
    void launch(int key, std::span<const Route> rows) { launch(select(key, rows.size()), rows, {}); }

    bool ready() {
        if (!event_.ready(current_->stream)) return false;
        if (remaining_ && !stopped()) {
            submit();
            return false;
        }
        active_ = 0;
        remaining_ = 0;
        return true;
    }
    Result row(size_t i) const {
        if (!current_->samples) return {int(static_cast<const std::int64_t*>(current_->output)[i])};
        auto count = size_t(current_->samples);
        return {0, {static_cast<float*>(current_->output) + i * count, count}};
    }
    void drain() noexcept {
        if (current_) cuStreamSynchronize(current_->stream);
    }
};

// A sender offers one row. Its continuation reads the borrowed
// result on the tick thread before that stream can launch again.
template <size_t N, class Driver = Replays> struct Endpoint {
    Plan<Driver, N>& plan;
    size_t lane;
    int slot;
    Stats& stats;
    void offer(int key, int begin, int end = 0) { plan.offer(lane, slot, key, begin, end); }
    std::optional<Result> take() {
        auto result = plan.take(lane, slot);
        if (result) stats.add(result->rows);
        return result;
    }
    void drain() noexcept {} // The service owns all shared streams.
};

template <class Model> struct Service {
    Model& model;
    const Client& client;
    using Job = Active<typename Model::Request>;

    void dispatch() noexcept { model.delivery.dispatch(); }
    std::unique_ptr<Job> admit(int slot, Admission request) {
        return std::make_unique<Job>(model, client, slot, request);
    }
    void finish(int slot, Job& job) noexcept {
        auto& r = job.request;
        try {
            if (job.result.error) std::rethrow_exception(job.result.error);
            r.finish();
            client.finish(slot, &r.times, r.stats, nullptr);
        } catch (const std::exception& e) {
            client.finish(slot, nullptr, nullptr, e.what());
        } catch (...) {
            client.finish(slot, nullptr, nullptr, "unknown speech request failure");
        }
    }
};

template <class Model>
int run(Inbox* inbox, int slots, const Graph* graphs, int count, const Client* client,
        const typename Model::Options* options, char* error, size_t bytes) noexcept {
    try {
        if (!inbox || slots < 1 || slots > 64 || !graphs || count < 1 || count > 4096 || !client ||
            !client->deliver || !client->finish || !options)
            throw std::invalid_argument("invalid speech service");
        options->validate();
        std::span<const Graph> table(graphs, size_t(count));
        for (const auto& g : table) {
            if (!g.stream || !g.replay || !g.control || !g.output || g.lanes < 1 || g.lanes > slots ||
                g.samples < 0)
                throw std::invalid_argument("invalid speech graph");
            if (auto* s = g.sequence) {
                bool split = s->begin && s->end && s->steps > 0;
                bool whole = !s->begin && !s->end && s->steps == 1;
                if (!split && !whole) throw std::invalid_argument("invalid graph sequence");
            }
        }
        Model model(*options, slots, *client, table, *inbox);
        Service<Model> service{model, *client};
        model.run(slots, service, *inbox);
        return 0;
    } catch (const std::exception& e) {
        if (error && bytes) std::snprintf(error, bytes, "%s", e.what());
    } catch (...) {
        if (error && bytes) std::snprintf(error, bytes, "unknown speech service failure");
    }
    return -1;
}
} // namespace flash::speech
