#include "delivery.hpp"
#include "../../speech/device.hpp"

namespace flash::qwen25_omni {
namespace {
struct Batch {
    using Options = Limits;
    Limits limits;
    std::vector<int> wider;
    speech::Delivery delivery;
    speech::Replays text, speech_codes, waveform;
    speech::Plan<speech::Replays, 3> plan;

    Batch(Limits options, int slots, const speech::Client& client,
          std::span<const speech::Graph> graphs, speech::Inbox& inbox)
        : limits(options), delivery(inbox.returns, slots), text(0, slots, client, graphs, inbox),
          speech_codes(1, slots, client, graphs, inbox), waveform(2, slots, client, graphs, inbox),
          plan(slots, {&text, &speech_codes, &waveform}) {
        // Each waveform width can have several captured lane counts.
        for (const auto& g : graphs)
            if (g.stage == 2 && g.key > limits.window) wider.push_back(g.key);
        std::ranges::sort(wider);
        wider.erase(std::unique(wider.begin(), wider.end()), wider.end());
    }

    struct Decode : speech::Endpoint<3> {
        const cuda::Timer& timer;
        double &first, &end;
        int& count;
        double* start = nullptr;

        void launch(int, int step) {
            if (!step && start) *start = timer.ms();
            offer(step != 0, step);
        }
        std::optional<int> poll(int) {
            auto result = take();
            if (!result) return {};
            end = timer.ms();
            if (!count++) first = end;
            return result->token;
        }
    };

    struct Render : speech::Endpoint<3> {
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
            offer(w.width, w.begin, w.end);
        }
        std::optional<std::span<float>> poll(int) {
            auto result = take();
            if (!result) return {};
            return result->audio;
        }
    };

    struct Request {
        const speech::Client& client;
        speech::Delivery& delivery;
        std::vector<float> audio_buffer;
        std::vector<int> tokens;
        Milestones available;
        int slot;
        Schedule schedule;
        cuda::Timer timer;
        Timings times{};
        speech::Stats stats[3];
        Crossfade crossfade;
        Decode thinker, talker;
        Render renderer;
        Pipeline<Decode, Render, Request> pipeline;

        Request(Batch& b, const speech::Client& c, int s, speech::Admission a)
            : client(c), delivery(b.delivery), slot(s), schedule(static_cast<Schedule>(a.schedule)),
              thinker{{b.plan, 0, s, stats[0]},
                      timer,
                      times.first_text,
                      times.text_done,
                      times.text_tokens},
              talker{{b.plan, 1, s, stats[1]}, timer,
                     times.first_code,         times.codes_done,
                     times.speech_codes,       &times.talk_start},
              renderer{{b.plan, 2, s, stats[2]}, b, timer, times},
              pipeline({b.limits.text, a.budget, b.limits.first_window, b.limits.window}, thinker,
                       talker, renderer, *this, b.wider) {
            if (a.budget > b.limits.codes) throw std::invalid_argument("Omni speech budget");
            b.waveform.reset(s);
            tokens.reserve(b.limits.text);
        }

        // Keep text callbacks off the Thinker's dependency path. Only
        // token IDs cross the boundary, bounded by the request's limit.
        void text(int id) {
            tokens.push_back(id);
            available.publish(int(tokens.size()));
        }
        ex::task<void> write_text() {
            auto stop = co_await ex::read_env(ex::get_stop_token);
            for (int i = 0;; ++i) {
                int count = co_await available.after_or_end(i + 1);
                if (stop.stop_requested() || i >= count) co_return;
                co_await delivery.send(slot, [this, id = tokens[i]] {
                    if (client.deliver(slot, id, nullptr, 0))
                        throw std::runtime_error("text consumer stopped");
                });
            }
        }
        auto stream() {
            return ex::when_all(until_finished(available, pipeline.select(schedule)), write_text());
        }
        void poll() noexcept {
            pipeline.poll();
            available.poll();
        }
        auto audio(Window w, std::span<float> pcm) {
            // The graph can reuse the pinned batch as soon as we yield.
            audio_buffer.assign(pcm.begin(), pcm.end());
            return delivery.send(slot, [this, w] {
                auto samples = crossfade(w, audio_buffer);
                if (!times.chunks++) times.first_audio = timer.ms();
                if (client.deliver(slot, 0, samples.data(), int(samples.size())))
                    throw std::runtime_error("audio consumer stopped");
            });
        }
        void finish() {
            times.done = timer.ms();
            --times.text_tokens;
            --times.speech_codes;
        }
    };

    void run(int slots, speech::Service<Batch>& service, speech::Inbox& inbox) {
        speech::serve(slots, service, inbox, plan);
    }
};
} // namespace

extern "C" int speech_run(speech::Inbox* inbox, int slots, const speech::Graph* graphs, int count,
                          const speech::Client* client, const Limits* options, char* error,
                          size_t bytes) noexcept {
    return speech::run<Batch>(inbox, slots, graphs, count, client, options, error, bytes);
}
} // namespace flash::qwen25_omni
