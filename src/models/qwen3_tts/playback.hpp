#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>
#include <tuple>

namespace flash::qwen3_tts {
// One clock per request, owned by the progress thread. Count audio only
// after the listener has accepted it. A late chunk starts a new buffer.
class Playback {
  public:
    using Clock = std::chrono::steady_clock;
    using Time = Clock::time_point;

  private:
    std::chrono::milliseconds reserve_;
    std::optional<Time> end_;

  public:
    explicit Playback(int reserve_ms) : reserve_(reserve_ms) {}
    bool enabled() const noexcept { return reserve_.count() >= 0; }

    void delivered(Time at, int frames) noexcept {
        // Each frame contains 1,920 samples at 24 kHz.
        if (enabled()) end_ = std::max(at, end_.value_or(at)) + std::chrono::milliseconds(80 * frames);
    }

    bool due(Time now) const noexcept { return end_ && now >= *end_ - reserve_; }

    // Only a codec row or a delivery can refill a listener now. Giving
    // every future Talker frame that priority can hold off new prompts.
    auto rank(Time now, bool audio, std::uint64_t order) const noexcept {
        enum Priority { refill, first_audio, first_frame, generate, buffered };
        if (due(now)) return std::tuple{audio ? refill : generate, *end_, order};
        if (!end_) return std::tuple{audio ? first_audio : first_frame, Time{}, order};
        return std::tuple{buffered, Time{}, order};
    }
};
} // namespace flash::qwen3_tts
