#include "pipeline.hpp"
#include "graphs.hpp"
#include "../../cuda/completion.hpp"
#include <cstdio>

namespace flash::qwen3_tts {
using graph::check;

struct Talker {
    const Generator& model;
    cuda::Event event;
    const cuda::Timer& timer;
    Times& times;
    int current = 0;
    void launch(int, int index) {
        current = index;
        check(cuGraphLaunch(index ? model.step : model.prefill, model.stream));
        event.record(model.stream);
    }
    std::optional<int> poll(int) {
        if (!event.ready(model.stream)) return std::nullopt;
        if (!current) times.prefill = timer.ms();
        if (current == 1) times.first_frame = timer.ms();
        times.frames = current;
        times.codes_done = timer.ms();
        return static_cast<int>(*model.token);
    }
    void drain() noexcept { cuStreamSynchronize(model.stream); }
};

struct Codec {
    std::span<const Wave> graphs;
    cuda::Event event;
    const Wave* current = nullptr;
    std::span<float> pcm;
    void launch(int, Segment s) {
        // The model is causal. Fill the unused right tail with the final
        // available code and return only the newly generated samples.
        // A stateful codec carries context on device and takes new rows only.
        s.begin = std::max(s.begin, s.first - graphs.front().history);
        auto it = std::find_if(graphs.begin(), graphs.end(),
                               [&](const Wave& g) { return g.width >= s.end - s.begin; });
        if (it == graphs.end()) throw std::invalid_argument("no codec graph fits the segment");
        current = &*it;
        current->range[0] = s.begin;
        current->range[1] = s.end;
        pcm = {current->samples + (s.first - s.begin) * samples_per_frame,
               static_cast<size_t>(s.end - s.first) * samples_per_frame};
        check(cuGraphLaunch(current->graph, current->stream));
        event.record(current->stream);
    }
    std::optional<std::span<float>> poll(int) {
        if (!event.ready(current->stream)) return std::nullopt;
        return pcm;
    }
    void drain() noexcept {
        if (current) cuStreamSynchronize(current->stream);
    }
};

extern "C" int flash_tts(const Options* options, const Generator* model, const Wave* graphs, int count,
                         Callback audio, int overlap, Times* times, char* error,
                         size_t bytes) noexcept {
    try {
        if (!options || !model || !graphs || count < 1 || count > 64 || !audio || !times ||
            !model->stream || !model->prefill || !model->step || !model->token)
            throw std::invalid_argument("incomplete TTS submission");
        options->validate();
        std::span<const Wave> windows(graphs, static_cast<size_t>(count));
        for (const auto& g : windows)
            if (!g.stream || !g.graph || !g.range || !g.samples || g.width < 1 || g.width > 8000 ||
                g.history < 0 || g.history > context || g.history != windows.front().history)
                throw std::invalid_argument("invalid TTS audio graph");
        *times = {};
        cuda::Timer timer;
        cuda::Progress progress;
        Talker talker{*model, {progress}, timer, *times};
        Codec codec{windows, {progress}};
        auto deliver = [&](std::span<float> pcm) {
            return ex::just() | ex::then([&, pcm] {
                       if (!times->chunks++) times->first_audio = timer.ms();
                       if (audio(pcm.data(), static_cast<int>(pcm.size())))
                           throw std::runtime_error("TTS audio consumer stopped");
                   });
        };
        Pipeline pipeline(*options, talker, codec, deliver);
        timer.start = cuda::Clock::now();
        pipeline.run(overlap != 0, [&]() noexcept { progress.wait(); });
        times->done = timer.ms();
        times->truncated = pipeline.truncated();
        return 0;
    } catch (const std::exception& e) {
        if (error && bytes) std::snprintf(error, bytes, "%s", e.what());
    } catch (...) {
        if (error && bytes) std::snprintf(error, bytes, "unknown TTS error");
    }
    return -1;
}
} // namespace flash::qwen3_tts
