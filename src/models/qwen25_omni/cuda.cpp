// The caller owns the graphs, their tensor storage and three CUDA streams.
// Only the progress thread touches the pinned mailboxes between replays.
#include "pipeline.hpp"
#include "flash/graph.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace flash::qwen25_omni {
using graph::check;
using Clock = std::chrono::steady_clock;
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
    std::int64_t* range;
    float* samples;
    int size, steps;
};
struct Timings {
    double first_text, text_done, talk_start, first_code, codes_done, render_start, first_audio, done;
    int text_tokens, speech_codes, chunks;
};
struct Timer {
    Clock::time_point start = Clock::now();
    double ms() const {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
};

// CUDA callbacks only wake the owner. All sender completions, subsequent
// launches and client callbacks run on the thread that submitted the request.
struct Progress {
    std::mutex mutex;
    std::condition_variable changed;
    int pending = 0, ready = 0;
    bool timeout = false;

    void wait() noexcept {
        if (!pending) return;
        std::unique_lock lock(mutex);
        timeout = !changed.wait_for(lock, std::chrono::milliseconds(50), [&] { return ready; });
    }
};

struct Event {
    Progress& progress;
    bool complete = false;

    static void CUDA_CB signal(void* data) noexcept {
        auto& self = *static_cast<Event*>(data);
        std::lock_guard lock(self.progress.mutex);
        self.complete = true;
        ++self.progress.ready;
        self.progress.changed.notify_one();
    }
    void record(CUstream stream) {
        check(cuLaunchHostFunc(stream, signal, this));
        ++progress.pending;
    }
    bool ready(CUstream stream) {
        {
            std::lock_guard lock(progress.mutex);
            if (std::exchange(complete, false)) {
                --progress.ready;
                --progress.pending;
                return true;
            }
        }
        // A CUDA context failure can prevent a host function from running.
        // Query only on timeout and never hold the callback's mutex here.
        if (progress.timeout) {
            auto status = cuStreamQuery(stream);
            if (status != CUDA_ERROR_NOT_READY) check(status);
        }
        return false;
    }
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
    void launch(int, Denoise step) {
        const auto& w = step.window;
        current = w.first ? 1 : 0;
        auto& graphs = windows[current];
        if (step.begin) {
            if (!times.chunks) times.render_start = timer.ms();
            graphs.range[0] = w.begin;
            graphs.range[1] = w.end;
            check(cuGraphLaunch(graphs.begin, graphs.stream));
        }
        check(cuGraphLaunch(graphs.step, graphs.stream));
        if (step.end) check(cuGraphLaunch(graphs.end, graphs.stream));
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
            if (!a.stream || !a.begin || !a.step || !a.end || !a.range || !a.samples || a.steps < 1 ||
                a.size != width * samples_per_code)
                throw std::invalid_argument("invalid audio graphs or output size");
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
