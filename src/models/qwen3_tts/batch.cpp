#include "graphs.hpp"
#include "pipeline.hpp"
#include "../../speech/device.hpp"

namespace flash::qwen3_tts {
namespace {
struct Batch {
    struct Options {
        qwen3_tts::Options generation;
        int history;
        void validate() const {
            generation.validate();
            if (history < 0 || history > context) throw std::invalid_argument("invalid TTS history");
        }
    } options;

    speech::Replays generator, renderer;
    speech::Queue talker, codec;
    std::span<const speech::Graph> graphs;

    Batch(Options opts, int slots, const speech::Client& c, std::span<const speech::Graph> table,
          speech::Inbox& inbox)
        : options(opts), generator(0, slots, c, table, inbox), renderer(1, slots, c, table, inbox),
          talker(generator, slots), codec(renderer, slots), graphs(table) {}

    struct Decode : speech::Endpoint {
        cuda::Timer& timer;
        Times& times;
        int step = 0;
        void launch(int, int i) {
            step = i;
            queue.enqueue(slot, i != 0, i);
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

    struct Render : speech::Endpoint {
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
            queue.enqueue(slot, width, begin, s.end);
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
        int slot;
        cuda::Timer timer;
        Times times{};
        speech::Stats stats[2];
        Decode decode;
        Render render;
        Pipeline<Decode, Render, Request> pipeline;
        Request(Batch& b, const speech::Client& c, int s, int limit)
            : client(c), slot(s), decode{{b.talker, s, stats[0]}, timer, times},
              render{{b.codec, s, stats[1]}, b},
              pipeline({limit, b.options.generation.first, b.options.generation.chunk}, decode, render,
                       *this) {
            if (limit > b.options.generation.limit) throw std::invalid_argument("TTS frame budget");
        }
        void operator()(std::span<float> pcm) {
            if (!times.chunks++) times.first_audio = timer.ms();
            if (client.deliver(slot, 0, pcm.data(), int(pcm.size())))
                throw std::runtime_error("TTS audio consumer stopped");
        }
        void finish() { times.done = timer.ms(); }
    };

    void run(int slots, speech::Service<Batch>& service, speech::Inbox& inbox) {
        speech::serve(slots, service, inbox, talker, codec);
    }
};
} // namespace

extern "C" int speech_run(speech::Inbox* inbox, int slots, const speech::Graph* graphs, int count,
                          const speech::Client* client, const Batch::Options* options, char* error,
                          size_t bytes) noexcept {
    return speech::run<Batch>(inbox, slots, graphs, count, client, options, error, bytes);
}
} // namespace flash::qwen3_tts
