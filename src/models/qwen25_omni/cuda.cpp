// The caller owns the graphs, their tensor storage and three CUDA streams.
// A conditional renderer can also observe its pinned stop flag mid-replay.
#include "pipeline.hpp"
#include "../../cuda/completion.hpp"
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace flash::qwen25_omni {
using cuda::Clock;
using cuda::Event;
using cuda::Progress;
using cuda::Timer;
using graph::check;
constexpr int samples_per_code = 480;
constexpr int fade = 2 * samples_per_code;

struct DecodeGraphs {
    CUstream stream;
    CUgraphExec prefill, step;
    const std::int64_t* token;
};
struct AudioGraphs {
    CUstream stream;
    CUgraphExec begin, step, end;
    // Pinned words for begin, end and a stop flag. The graph copies
    // only the first two. A conditional loop reads the third in place.
    std::int64_t* control;
    float* samples;
    int size, steps;
};
struct Timings {
    double first_text, text_done, talk_start, first_code, codes_done, render_start, first_audio, done;
    int text_tokens, speech_codes, chunks;
};
struct Decoder {
    DecodeGraphs graphs;
    const Timer& timer;
    double &start, &first, &end;
    int& count;
    Event event;

    void launch(int, int step) {
        if (!step) start = timer.ms();
        check(cuGraphLaunch(step ? graphs.step : graphs.prefill, graphs.stream));
        event.record(graphs.stream);
    }
    std::optional<int> poll(int) {
        if (!event.ready(graphs.stream)) return std::nullopt;
        end = timer.ms();
        if (!count++) first = end;
        return static_cast<int>(*graphs.token);
    }
    void drain() noexcept { cuStreamSynchronize(graphs.stream); }
};

struct Renderer {
    const AudioGraphs* windows;
    const Timer& timer;
    Timings& times;
    Event event;
    int current = 0;

    int steps(Window w) const { return windows[w.first ? 1 : 0].steps; }
    void cancel() noexcept {
        static_assert(std::atomic_ref<std::int64_t>::is_always_lock_free);
        for (int i = 0; i < 2; ++i) {
            if (!windows[i].begin)
                std::atomic_ref(windows[i].control[2]).store(1, std::memory_order_release);
        }
    }
    void launch(int, Denoise step) {
        const auto& w = step.window;
        current = w.first ? 1 : 0;
        auto& graphs = windows[current];
        if (step.begin) {
            if (!times.chunks) times.render_start = timer.ms();
            graphs.control[0] = w.begin;
            graphs.control[1] = w.end;
            if (graphs.begin) check(cuGraphLaunch(graphs.begin, graphs.stream));
        }
        check(cuGraphLaunch(graphs.step, graphs.stream));
        if (step.end && graphs.end) check(cuGraphLaunch(graphs.end, graphs.stream));
        event.record(graphs.stream);
    }
    std::optional<std::span<float>> poll(int) {
        auto& graphs = windows[current];
        if (!event.ready(graphs.stream)) return std::nullopt;
        return std::span(graphs.samples, graphs.size);
    }
    void drain() noexcept { cuStreamSynchronize(windows[current].stream); }
};

using OnText = int (*)(int);
using OnAudio = int (*)(const float*, int);
struct Client {
    OnText on_text;
    OnAudio on_audio;
    const Timer& timer;
    Timings& times;
    std::array<float, fade> previous{};

    void text(int id) {
        if (on_text(id)) throw std::runtime_error("text consumer stopped");
    }
    void audio(Window w, std::span<float> pcm) {
        // Withhold 40 ms at each seam, then blend it with the next window.
        // The sample count stays exactly proportional to the number of codes.
        int begin = (w.first - w.begin) * samples_per_code;
        int end = (w.last - w.begin) * samples_per_code;
        if (w.first) {
            begin -= fade;
            for (int i = 0; i < fade; ++i)
                pcm[begin + i] = std::lerp(previous[i], pcm[begin + i], float(i + 1) / fade);
        }
        if (!w.final) {
            end -= fade;
            std::copy_n(pcm.data() + end, fade, previous.data());
        }
        if (!times.chunks++) times.first_audio = timer.ms();
        if (on_audio(pcm.data() + begin, end - begin))
            throw std::runtime_error("audio consumer stopped");
    }
};

extern "C" int flash_omni(const Limits* limits, const DecodeGraphs* text, const DecodeGraphs* speech,
                          const AudioGraphs* audio, OnText on_text, OnAudio on_audio, int schedule,
                          Timings* times, char* error, size_t bytes) noexcept {
    try {
        if (!limits || !text || !speech || !audio || !on_text || !on_audio || !times)
            throw std::invalid_argument("missing Omni argument");
        limits->validate();
        for (auto* d : {text, speech})
            if (!d->stream || !d->prefill || !d->step || !d->token)
                throw std::invalid_argument("incomplete decoder graphs");
        for (int i = 0; i < 2; ++i) {
            auto& a = audio[i];
            int width = i ? limits->window : limits->first_window;
            bool whole = !a.begin && !a.end && a.steps == 1;
            bool split = a.begin && a.end && a.steps > 0;
            if (!a.stream || (!whole && !split) || !a.step || !a.control || !a.samples ||
                a.size != width * samples_per_code)
                throw std::invalid_argument("invalid audio graphs or output size");
            if (whole) a.control[2] = 0;
        }

        *times = {};
        auto& t = *times;
        Timer timer;
        Progress progress;
        double start;
        Decoder thinker{*text, timer, start, t.first_text, t.text_done, t.text_tokens, {progress}};
        Decoder talker{*speech,      timer,          t.talk_start, t.first_code,
                       t.codes_done, t.speech_codes, {progress}};
        Renderer renderer{audio, timer, t, {progress}};
        Client client{on_text, on_audio, timer, t};
        Pipeline pipeline(*limits, thinker, talker, renderer, client);
        timer.start = Clock::now();
        pipeline.run(static_cast<Schedule>(schedule), [&]() noexcept { progress.wait(); });
        t.done = timer.ms();
        // Both decoders include the stop ID in the number of launches.
        --t.text_tokens;
        --t.speech_codes;
        return 0;
    } catch (const std::exception& e) {
        if (error && bytes) std::snprintf(error, bytes, "%s", e.what());
    } catch (...) {
        if (error && bytes) std::snprintf(error, bytes, "unknown Omni error");
    }
    return -1;
}
} // namespace flash::qwen25_omni
