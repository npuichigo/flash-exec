#include "graphs.hpp"
#include "mixed.hpp"
#include "pipeline.hpp"
#include "../../speech/device.hpp"

namespace flash::qwen3_tts {
namespace {
struct Driver : speech::Replays {
    using Replays::Replays;
    MixedTalker* talker = nullptr;
    void launch(int key, std::span<speech::Route> rows) {
        if (!talker) return Replays::launch(key, rows);
        auto step = talker->arrange(rows);
        if (!step.predict) return Replays::launch(0, rows);
        if (!step.combined) return Replays::launch(select(1, rows.size()), rows, {&step.predict, 1});
        CUgraphExec prefix[]{step.predict, step.embed};
        Replays::launch(*step.combined, rows, prefix);
    }
};

struct Batch {
    struct Options {
        qwen3_tts::Options generation;
        int history;
        int playback_reserve_ms;
        MixedTalker* mixed;
        void validate() const {
            generation.validate();
            if (playback_reserve_ms < -1) throw std::invalid_argument("invalid playback reserve");
            if (history < 0 || history > context) throw std::invalid_argument("invalid TTS history");
        }
    } options;

    speech::Delivery delivery;
    Driver generator, renderer;
    speech::Plan<Driver, 2> plan;
    std::span<const speech::Graph> graphs;

    Batch(Options opts, int slots, const speech::Client& c, std::span<const speech::Graph> table,
          speech::Inbox& inbox)
        : options(opts), delivery(inbox.returns, slots), generator(0, slots, c, table, inbox),
          renderer(1, slots, c, table, inbox), plan(slots, {&generator, &renderer}), graphs(table) {
        generator.talker = opts.mixed;
    }

    struct Decode : speech::Endpoint<2, Driver> {
        cuda::Timer& timer;
        Times& times;
        bool mixed;
        int step = 0;
        void launch(int, int i) {
            step = i;
            // All frames are compatible when the backend can merge prompts.
            offer(!mixed && i != 0, i);
        }
        std::optional<int> poll(int) {
            auto r = take();
            if (!r) return {};
            times.codes_done = timer.ms();
            times.frames = step;
            if (!step) times.prefill = times.codes_done;
            if (step == 1) times.first_frame = times.codes_done;
            return r->token;
        }
    };

    struct Render : speech::Endpoint<2, Driver> {
        Batch& owner;
        int offset = 0, length = 0;
        void launch(int, Segment s) {
            int begin = std::max(s.begin, s.first - owner.options.history);
            int width = 0;
            for (const auto& g : owner.graphs)
                if (g.stage == 1 && g.key >= s.end - begin && (!width || g.key < width)) width = g.key;
            if (!width) throw std::invalid_argument("no TTS graph for this window");
            offset = (s.first - begin) * samples_per_frame;
            length = (s.end - s.first) * samples_per_frame;
            offer(width, begin, s.end);
        }
        std::optional<std::span<float>> poll(int) {
            auto r = take();
            if (!r) return {};
            if (size_t(offset + length) > r->audio.size())
                throw std::runtime_error("short TTS codec output");
            return r->audio.subspan(offset, length);
        }
    };

    struct Request {
        const speech::Client& client;
        speech::Delivery& delivery;
        std::vector<float> audio_buffer;
        int slot;
        bool overlap;
        cuda::Timer timer;
        Times times{};
        speech::Stats stats[2];
        Decode decode;
        Render render;
        Playback playback;
        Pipeline<Decode, Render, Request> pipeline;
        Request(Batch& b, const speech::Client& c, int s, speech::Admission a)
            : client(c), delivery(b.delivery), slot(s), overlap(a.schedule != 0),
              decode{{b.plan, 0, s, stats[0]}, timer, times, b.options.mixed != nullptr},
              render{{b.plan, 1, s, stats[1]}, b}, playback(b.options.playback_reserve_ms),
              pipeline({a.budget, b.options.generation.first, b.options.generation.chunk}, decode,
                       render, *this, playback.enabled() ? &playback : nullptr) {
            if (a.budget > b.options.generation.limit) throw std::invalid_argument("TTS frame budget");
        }
        auto stream() { return pipeline.select(overlap); }
        void poll() noexcept { pipeline.poll(); }
        auto operator()(std::span<float> pcm) {
            audio_buffer.assign(pcm.begin(), pcm.end());
            auto send = delivery.send(slot, [this] {
                if (!times.chunks++) times.first_audio = timer.ms();
                if (client.deliver(slot, 0, audio_buffer.data(), int(audio_buffer.size())))
                    throw std::runtime_error("TTS audio consumer stopped");
                return playback.enabled() ? Playback::Clock::now() : Playback::Time{};
            });
            // Delivery returns to the owner before mutating scheduling state.
            int frames = int(pcm.size()) / samples_per_frame;
            return std::move(send) | ex::then([this, frames](Playback::Time at) noexcept {
                       playback.delivered(at, frames);
                   });
        }
        void finish() {
            times.done = timer.ms();
            times.truncated = pipeline.truncated();
        }
    };

    void run(int slots, speech::Service<Batch>& service, speech::Inbox& inbox) {
        if (options.playback_reserve_ms < 0) return speech::serve(slots, service, inbox, plan);
        speech::serve(slots, service, inbox, plan, [&](const auto& active) {
            auto now = Playback::Clock::now();
            auto rank = [&](size_t lane, int slot, std::uint64_t order) noexcept {
                return active[slot]->request.playback.rank(now, lane == 1, order);
            };
            plan.dispatch(rank);
            delivery.dispatch(
                [&](int slot, std::uint64_t order) noexcept { return rank(1, slot, order); });
        });
    }
};
} // namespace

extern "C" int speech_run(speech::Inbox* inbox, int slots, const speech::Graph* graphs, int count,
                          const speech::Client* client, const Batch::Options* options, char* error,
                          size_t bytes) noexcept {
    return speech::run<Batch>(inbox, slots, graphs, count, client, options, error, bytes);
}
} // namespace flash::qwen3_tts
