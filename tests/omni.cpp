// Exercise the Qwen2.5-Omni sender graph without CUDA or model weights.
#include "../src/models/qwen25_omni/pipeline.hpp"
#include <cassert>
#include <iostream>
#include <string_view>
#include <vector>

using namespace flash::qwen25_omni;

namespace {
struct Decoder {
    int length, eos, delay;
    int launched = 0, retired = 0, remaining = 0, drains = 0;
    int fail_launch = -1, fail_poll = -1;
    const Decoder* producer = nullptr;
    int first_at = 0;

    void launch(int, int index) {
        assert(index == launched && launched == retired);
        if (producer) {
            // One more Thinker pass is needed than the number of hidden
            // states required by this Talker step, up to the final EOS.
            if (!index) first_at = producer->retired;
            assert(producer->retired >= std::min(index + 2, producer->length + 1));
        }
        if (index == fail_launch) throw std::runtime_error("launch");
        ++launched;
        remaining = delay;
    }
    std::optional<int> poll(int) {
        if (--remaining > 0) return std::nullopt;
        if (retired == fail_poll) throw std::runtime_error("poll");
        ++retired;
        return retired == length + 1 ? eos : retired;
    }
    void drain() noexcept { ++drains; }
};

struct Renderer {
    const Decoder& talker;
    float sample = 1;
    int calls = 0, drains = 0, first_at = 0;
    bool fail = false;
    bool cancelled = false;
    int delay = 1, remaining = 0;
    void cancel() noexcept { cancelled = true; }
    int steps(Window) const { return 3; }
    void launch(int, Denoise step) {
        if (fail) throw std::runtime_error("render");
        assert(step.begin == (calls % 3 == 0) && step.end == (calls % 3 == 2));
        if (!calls) first_at = talker.retired;
        assert(step.window.end <= std::min(talker.length, talker.retired));
        if (step.window.final) assert(talker.retired == talker.length + 1);
        remaining = delay;
        ++calls;
    }
    std::optional<std::span<float>> poll(int) {
        if (--remaining > 0) return std::nullopt;
        return std::span(&sample, 1);
    }
    void drain() noexcept { ++drains; }
};
struct Sink {
    Decoder& talker;
    std::vector<Window> windows;
    int tokens = 0;
    bool fail = false;
    int disconnect_at = 0;

    void text(int id) {
        assert(id == ++tokens);
        if (tokens == 1) assert(talker.launched == 0);
        if (tokens == disconnect_at) throw std::runtime_error("text client");
    }
    auto audio(Window w, std::span<float> samples) {
        if (fail) throw std::runtime_error("disconnected");
        assert(samples.size() == 1 && samples[0] == 1);
        windows.push_back(w);
        return flash::ex::just();
    }
};

void check(int length, Schedule schedule, int width, bool adaptive) {
    Decoder thinker{3, 151645, 3}, talker{length, 8294, 1};
    talker.producer = &thinker;
    Renderer wave{talker};
    Sink output{talker, {}};
    std::vector<int> wider;
    if (adaptive) {
        wider = {width + 4, 2 * width, 3 * width};
        wave.delay = 6;
    }
    Pipeline graph({8, 80, 8, width}, thinker, talker, wave, output, wider);
    graph.run(schedule);
    assert(output.tokens == 3 && thinker.retired == 4 && talker.retired == length + 1);
    assert(talker.first_at == (schedule == Schedule::overlap ? 2 : 4));
    assert(wave.first_at == (schedule == Schedule::serial ? length + 1 : std::min(length + 1, 9)));
    int sent = 0;
    for (auto w : output.windows) {
        assert(w.first == sent && w.last > w.first && w.last <= length);
        assert(w.begin >= 0 && w.begin <= w.first && w.end >= w.last && w.end <= length);
        int size = w.first ? width : 8;
        assert(w.width == size || (w.first && std::ranges::find(wider, w.width) != wider.end()));
        assert(w.end - w.begin == std::min(w.width, length));
        if (w.width > size) assert(w.end - w.begin == w.width);
        if (adaptive && width == 8 && length == 50 && w.first == 6)
            assert(w.width == (schedule == Schedule::serial ? 24 : 16));
        if (!w.final) assert(w.end - w.last == size / 4);
        if (w.first) assert(w.first - w.begin >= 2);
        sent = w.last;
    }
    assert(sent == length && output.windows.back().final);
    assert(wave.calls == 3 * static_cast<int>(output.windows.size()));
    assert(!thinker.drains && !talker.drains && !wave.drains && !wave.cancelled);
}

void failure(std::string_view fault, std::string_view expected, Schedule schedule) {
    Decoder thinker{4, 151645, 1}, talker{20, 8292, 2};
    Renderer wave{talker};
    Sink output{talker, {}};
    if (fault == "prefill") thinker.fail_launch = 0;
    if (fault == "hidden") thinker.fail_poll = 3;
    if (fault == "empty") thinker.length = 0;
    if (fault == "text limit") thinker.length = 9;
    if (fault == "speech limit") talker.length = 90;
    if (fault == "codec") talker.fail_poll = 5;
    if (fault == "mid-window") talker.fail_poll = 9;
    if (fault == "text client") {
        thinker.length = 20;
        thinker.delay = 2;
        talker.delay = 1;
        output.disconnect_at = 11;
    }
    if (fault == "silent") talker.length = 0;
    if (fault == "bad code") talker.eos = 8420;
    if (fault == "render") wave.fail = true;
    if (fault == "client") output.fail = true;
    Pipeline graph({fault == "text client" ? 24 : 8, 80, 8, 16}, thinker, talker, wave, output);
    try {
        graph.run(schedule);
        assert(false);
    } catch (const std::runtime_error& e) {
        assert(std::string_view(e.what()).find(expected) != std::string_view::npos);
    }
    assert(thinker.drains == 1 && talker.drains == 1 && wave.drains == 1);
    if (fault == "prefill" || fault == "empty") assert(talker.launched == 0);
    if (fault == "codec" || fault == "silent" || fault == "hidden") assert(wave.calls == 0);
    if (fault == "client" && schedule != Schedule::serial) assert(talker.launched < talker.length);
    if (fault == "mid-window") {
        assert(wave.calls < 3 && output.windows.empty());
        if (schedule != Schedule::serial) assert(wave.calls > 0 && wave.cancelled);
    }
    if (fault == "text client") {
        assert(wave.calls == (schedule == Schedule::overlap ? 1 : 0));
        assert(output.windows.empty());
    }
}
} // namespace

int main() {
    for (int length = 1; length <= 50; ++length)
        for (auto schedule : {Schedule::serial, Schedule::text_first, Schedule::overlap})
            for (int width : {8, 16, 32})
                for (bool adaptive : {false, true})
                    check(length, schedule, width, adaptive);
    for (auto schedule : {Schedule::serial, Schedule::text_first, Schedule::overlap}) {
        failure("prefill", "launch", schedule);
        failure("hidden", "poll", schedule);
        failure("codec", "poll", schedule);
        failure("mid-window", "poll", schedule);
        failure("text client", "text client", schedule);
        failure("empty", "empty Thinker", schedule);
        failure("silent", "empty Talker", schedule);
        failure("text limit", "text limit", schedule);
        failure("speech limit", "speech limit", schedule);
        failure("bad code", "invalid Talker", schedule);
        failure("render", "render", schedule);
        failure("client", "disconnected", schedule);
    }
    std::cout << "Omni streaming and serial delivery passed\n";
}
