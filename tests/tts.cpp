// Exercise EOS, backpressure, cancellation and causal windows without CUDA.
#include "../src/models/qwen3_tts/pipeline.hpp"
#include <cassert>
#include <iostream>
#include <string_view>
#include <vector>

using namespace flash::qwen3_tts;

namespace {
struct Talker {
    int length;
    int launched = 0, retired = 0, drains = 0;
    int invalid = -1, fail = -1;
    void launch(int, int index) {
        assert(index == retired && launched == retired);
        if (index == fail) throw std::runtime_error("launch");
        ++launched;
    }
    std::optional<int> poll(int) {
        assert(launched == retired + 1);
        const int index = retired++;
        if (index == invalid) return 2048;
        return index == length ? eos : index % 2048;
    }
    void drain() noexcept { ++drains; }
};

struct Codec {
    const Talker& talker;
    int delay;
    std::vector<float> pcm;
    int first_at = -1, end = 0, remaining = 0, drains = 0;
    bool bad_length = false, fail = false;

    void launch(int, Segment s) {
        assert(s.end > s.first && s.end < talker.retired);
        assert(s.first == end && s.begin == std::max(0, end - context));
        if (!end) first_at = talker.retired - 1;
        pcm.assign((s.end - end) * samples_per_frame, static_cast<float>(end));
        if (bad_length) pcm.pop_back();
        end = s.end;
        remaining = delay;
    }
    std::optional<std::span<float>> poll(int) {
        if (--remaining > 0) return std::nullopt;
        if (fail) throw std::runtime_error("codec");
        return std::span(pcm);
    }
    void drain() noexcept { ++drains; }
};

void check(int length, Options options, bool overlap, int delay) {
    Talker talker{length};
    Codec codec{talker, delay, {}};
    int frames = 0;
    auto accept = [&](std::span<float> pcm) {
        int expected = std::min(length - frames, frames ? options.chunk : options.first);
        assert(expected > 0 && pcm.size() == static_cast<size_t>(expected) * samples_per_frame);
        assert(pcm.front() == frames);
        frames += expected;
        return flash::ex::just();
    };
    Pipeline pipeline(options, talker, codec, accept);
    pipeline.run(overlap);
    assert(frames == length && talker.retired == length + 1);
    assert(codec.first_at == (overlap ? std::min(length, options.first) : length));
    assert(!talker.drains && !codec.drains);
}

void early_refill() {
    using namespace std::chrono_literals;
    Talker talker{23};
    Codec codec{talker, 1, {}};
    Playback playback(20);
    std::vector<int> widths;
    auto accept = [&](std::span<float> pcm) {
        // Force an expired first buffer and ample time on every refill.
        auto at = Playback::Clock::now() + (widths.empty() ? -1h : 1h);
        int frames = int(pcm.size()) / samples_per_frame;
        playback.delivered(at, frames);
        widths.push_back(frames);
        return flash::ex::just();
    };
    Pipeline pipeline({32, 1, 8}, talker, codec, accept, &playback);
    static_assert(flash::ex::sender<flash::ex::task<void>>);
    static_assert(flash::ex::sender<decltype(pipeline.stream())>);
    static_assert(flash::ex::sender<decltype(pipeline.select(true))>);
    pipeline.run(true);
    assert((widths == std::vector<int>{1, 1, 8, 8, 5}));
    assert(codec.end == talker.length);
}

void stalled_listener() {
    Talker talker{10};
    Codec codec{talker, 1, {}};
    flash::Milestones writable;
    int frames = 0;
    bool released = false;
    auto accept = [&](std::span<float> pcm) {
        frames += static_cast<int>(pcm.size() / samples_per_frame);
        return writable.after(1);
    };
    Pipeline pipeline({32, 1, 4}, talker, codec, accept);
    pipeline.run(true, [&]() noexcept {
        if (!released && talker.retired == talker.length + 1) {
            // First delivery is still suspended. Only the codec depends
            // on it, so the Talker has been able to reach EOS.
            assert(frames == 1 && codec.end == 1);
            writable.publish(1);
            released = true;
        }
        writable.poll();
    });
    assert(released && frames == talker.length);
}

void error(std::string_view expected) {
    Talker talker{40};
    Codec codec{talker, 2, {}};
    Options options{64, 1, 4};
    if (expected == "empty TTS reply") talker.length = 0;
    if (expected == "invalid TTS code") talker.invalid = 3;
    if (expected == "launch") talker.fail = 2;
    if (expected == "codec") codec.fail = true;
    if (expected == "invalid codec output length") codec.bad_length = true;
    if (expected == "TTS frame limit reached before EOS") {
        options.limit = 2;
        codec.delay = 10;
    }
    int calls = 0;
    auto accept = [&](std::span<float>) {
        ++calls;
        if (expected == "client") throw std::runtime_error("client");
        return flash::ex::just();
    };
    Pipeline pipeline(options, talker, codec, accept);
    try {
        pipeline.run(true);
        assert(false);
    } catch (const std::runtime_error& e) {
        assert(expected == e.what());
    }
    assert(talker.drains == 1 && codec.drains == 1);
    assert(talker.launched < talker.length + 1 || talker.length == 0);
    if (expected == "client") assert(calls == 1);
    if (expected == "TTS frame limit reached before EOS") assert(!calls);
}
} // namespace

int main() {
    early_refill();
    stalled_listener();
    for (bool overlap : {false, true})
        for (int delay : {1, 7})
            for (int length : {1, 2, 4, 5, 8, 16, 75, 191, 256})
                for (Options options : {Options{256, 1, 4}, Options{256, 3, 2}, Options{256, 64, 64}})
                    check(length, options, overlap, delay);
    for (auto name : {"empty TTS reply", "invalid TTS code", "launch", "codec", "client",
                      "invalid codec output length", "TTS frame limit reached before EOS"})
        error(name);
    for (Options bad : {Options{1, 1, 4}, Options{20, 0, 4}, Options{20, 1, 65}}) {
        try {
            bad.validate();
            assert(false);
        } catch (const std::invalid_argument&) {
        }
    }
    std::cout << "Streaming speech checks passed\n";
}
