#pragma once
#include "flash/progress.hpp"
#include "playback.hpp"
#include <exec/variant_sender.hpp>
#include <algorithm>
#include <span>

namespace flash::qwen3_tts {
inline constexpr int samples_per_frame = 1920;
inline constexpr int codebooks = 16;
inline constexpr int eos = 2150;
inline constexpr int context = 72;

struct Options {
    int limit, first, chunk;
    void validate() const {
        if (limit < 2 || limit > 8000 || first < 1 || chunk < 1 || first > 64 || chunk > 64)
            throw std::invalid_argument("invalid speech limit or chunk size");
    }
};

struct Segment {
    int begin, first, end;
};

// One step produces all 16 codebooks of a frame and predicts the first
// code of the next frame. Only its stop decision needs to cross the bus.
template <class Talker, class Codec, class Sink> class Pipeline {
    Options options_;
    FrameQueue<Talker, int, int> talker_;
    FrameQueue<Codec, Segment, std::span<float>> codec_;
    Milestones ready_;
    Sink& sink_;
    const Playback* playback_;
    bool truncated_ = false;

    ex::task<void> speak() {
        auto stop = co_await ex::read_env(ex::get_stop_token);
        for (int i = 0; i <= options_.limit; ++i) {
            if (stop.stop_requested()) co_return;
            int next = co_await talker_.step(0, i);
            if (stop.stop_requested()) co_return;
            if (i) ready_.publish(i);
            if (next == eos) {
                if (!i) throw std::runtime_error("empty TTS reply");
                co_return;
            }
            if (next < 0 || next >= 2048) throw std::runtime_error("invalid TTS code");
        }
        // Step i publishes frame i and predicts the first code of i+1.
        // The last permitted frame is complete. Discard only that lookahead
        // and let until_finished wake the codec to flush the final window.
        truncated_ = true;
    }

    ex::task<void> play() {
        auto stop = co_await ex::read_env(ex::get_stop_token);
        int first = 0;
        for (;;) {
            int target = first + (first ? options_.chunk : options_.first);
            // Reconsider a long window as frames arrive. An early refill
            // must use a complete captured width. Padding a partial
            // non-final window would advance the native codec's history.
            int refill = first + options_.first;
            int next = playback_ ? std::min(target, refill) : target;
            int count;
            for (;;) {
                count = co_await ready_.after_or_end(next);
                if (stop.stop_requested() || count == first) co_return;
                // EOS can coincide with the exact milestone. In that
                // case no later frame will wake this request again.
                if (!playback_ || count >= target || ready_.finished()) break;
                if (playback_->due(Playback::Clock::now())) {
                    target = refill;
                    break;
                }
                next = count + 1;
            }
            const int end = std::min(count, target);
            Segment span{std::max(0, first - context), first, end};
            auto pcm = co_await codec_.step(0, span);
            if (stop.stop_requested()) co_return;
            if (pcm.size() != static_cast<size_t>(end - first) * samples_per_frame)
                throw std::runtime_error("invalid codec output length");
            co_await sink_(pcm);
            if (count < target) co_return;
            first = end;
        }
    }

  public:
    Pipeline(Options options, Talker& talker, Codec& codec, Sink& sink,
             const Playback* playback = nullptr)
        : options_(options), talker_(talker), codec_(codec), sink_(sink), playback_(playback) {
        options.validate();
    }

    // Read after the reply completes. EOS on the last frame is a natural end.
    bool truncated() const noexcept { return truncated_; }
    auto stream() { return ex::when_all(until_finished(ready_, speak()), play()); }
    auto serial() {
        return until_finished(ready_, speak()) | ex::let_value([this] { return play(); });
    }

    // Choose just once per request. Both alternatives use the same
    // Talker and codec endpoints, so their rows can share a batch.
    auto select(bool overlap) {
        using Reply = exec::variant_sender<decltype(stream()), decltype(serial())>;
        return overlap ? Reply{stream()} : Reply{serial()};
    }

    // The batcher polls pipelines with a completed row before dispatching
    // another batch. A dedicated session drives just this pipeline.
    void poll() noexcept {
        talker_.poll(0);
        codec_.poll(0);
        ready_.poll();
    }

    template <class Wait = NoPoll> void run(bool overlap, Wait wait = {}) {
        static_assert(std::is_nothrow_invocable_v<Wait&>);
        try {
            drive_until_complete(ex::starts_on(ex::inline_scheduler{}, select(overlap)),
                                 [this, &wait]() noexcept {
                                     wait();
                                     poll();
                                 });
        } catch (...) {
            auto error = std::current_exception();
            talker_.shutdown(error);
            codec_.shutdown(error);
            throw;
        }
    }
};
} // namespace flash::qwen3_tts
