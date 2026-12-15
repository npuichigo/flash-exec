#include "delivery.hpp"
#include "../../speech/device.hpp"

namespace flash::qwen25_omni {
namespace {
struct Batch {
    using Options = Limits;
    Limits limits;
    speech::Replays text, speech_codes, waveform;
    speech::Queue thinker, talker, renderer;

    Batch(Limits options, int slots, const speech::Client& client,
          std::span<const speech::Graph> graphs, speech::Inbox& inbox)
        : limits(options), text(0, slots, client, graphs, inbox),
          speech_codes(1, slots, client, graphs, inbox), waveform(2, slots, client, graphs, inbox),
          thinker(text, slots), talker(speech_codes, slots), renderer(waveform, slots) {}

    struct Decode : speech::Endpoint {
        const cuda::Timer& timer;
        double &first, &end;
        int& count;
        double* start = nullptr;

        void launch(int, int step) {
            if (!step && start) *start = timer.ms();
            queue.enqueue(slot, step != 0, step);
        }
        std::optional<int> poll(int) {
            auto result = take();
            if (!result) return {};
            end = timer.ms();
            if (!count++) first = end;
            return result->token;
        }
    };

    struct Render : speech::Endpoint {
        Batch& batch;
        const cuda::Timer& timer;
        Timings& times;

        // The stage owns a window through the last denoising step, so
        // no other request can reuse its scratch space in the meantime.
        int steps(Window) const { return 1; }
        void cancel() noexcept { batch.waveform.cancel(slot); }
        void launch(int, Denoise step) {
            auto w = step.window;
            if (!times.chunks) times.render_start = timer.ms();
            int width = w.first ? batch.limits.window : batch.limits.first_window;
            queue.enqueue(slot, width, w.begin, w.end);
        }
        std::optional<std::span<float>> poll(int) {
            auto result = take();
            if (!result) return {};
            return result->audio;
        }
    };

    struct Request {
        const speech::Client& client;
        int slot;
        cuda::Timer timer;
        Timings times{};
        speech::Stats stats[3];
        Crossfade crossfade;
        Decode thinker, talker;
        Render renderer;
        Pipeline<Decode, Render, Request> pipeline;

        Request(Batch& b, const speech::Client& c, int s, int budget)
            : client(c), slot(s), thinker{{b.thinker, s, stats[0]},
                                          timer,
                                          times.first_text,
                                          times.text_done,
                                          times.text_tokens},
              talker{{b.talker, s, stats[1]}, timer,
                     times.first_code,        times.codes_done,
                     times.speech_codes,      &times.talk_start},
              renderer{{b.renderer, s, stats[2]}, b, timer, times},
              pipeline({b.limits.text, budget, b.limits.first_window, b.limits.window}, thinker, talker,
                       renderer, *this) {
            if (budget > b.limits.codes) throw std::invalid_argument("Omni speech budget");
            b.waveform.reset(s);
        }

        void text(int token) {
            if (client.deliver(slot, token, nullptr, 0))
                throw std::runtime_error("text consumer stopped");
        }
        void audio(Window w, std::span<float> pcm) {
            auto samples = crossfade(w, pcm);
            if (!times.chunks++) times.first_audio = timer.ms();
            if (client.deliver(slot, 0, samples.data(), int(samples.size())))
                throw std::runtime_error("audio consumer stopped");
        }
        void finish() {
            times.done = timer.ms();
            --times.text_tokens;
            --times.speech_codes;
        }
    };

    void run(int slots, speech::Service<Batch>& service, speech::Inbox& inbox) {
        speech::serve(slots, service, inbox, thinker, talker, renderer);
    }
};
} // namespace

extern "C" int speech_run(speech::Inbox* inbox, int slots, const speech::Graph* graphs, int count,
                          const speech::Client* client, const Limits* options, char* error,
                          size_t bytes) noexcept {
    return speech::run<Batch>(inbox, slots, graphs, count, client, options, error, bytes);
}
} // namespace flash::qwen25_omni
