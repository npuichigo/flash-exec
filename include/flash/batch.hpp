#pragma once
#include <cmath>
#include <optional>
#include <stdexcept>
#include <span>

namespace flash {
inline constexpr int max_frames = 2;
struct Sampling {
    // Temperature zero selects argmax. The runner validates support for
    // positive temperatures and applies its own sampling distribution.
    float temperature = 0.f;
    float top_p = 1.f;
    unsigned seed = 0;
};
struct Limits {
    static constexpr int default_poll_us = 50;
    int slots;
    int context;
    int rows; // total input tokens per step, including decode
    int depth = max_frames;
    Sampling sampling{};
    // After an unsuccessful device poll, park for this many microseconds.
    // Submissions, queued stops and shutdown wake the worker early.
    // Use zero for active polling (yield and retry).
    int poll_us = default_poll_us;
    // Let new prompts accumulate while at most this many decode batches
    // launch. Never delay idle work or the rest of a split prompt.
    int prefill_delay_steps = 0;
    // Apply the delay only while at least this many requests will
    // decode on this step. Zero accepts any nonempty decode batch.
    int prefill_delay_min_decode = 0;

    void validate() const {
        if (slots < 1 || context < 1 || rows < slots || depth < 1 || depth > max_frames)
            throw std::invalid_argument("need context > 0, rows >= slots > 0 and depth 1 or 2");
        if (poll_us < 0) throw std::invalid_argument("negative device poll interval");
        if (prefill_delay_steps < 0) throw std::invalid_argument("negative prefill delay");
        if (prefill_delay_min_decode < 0)
            throw std::invalid_argument("negative decode count for prefill delay");
        if (!std::isfinite(sampling.temperature) || sampling.temperature < 0 ||
            !(sampling.top_p > 0 && sampling.top_p <= 1))
            throw std::invalid_argument("invalid temperature or top-p");
    }
};

struct Row {
    // Consume the latest sample from this slot on the device. A prompt
    // always starts with a literal, so reusing a slot needs no cache clear.
    static constexpr int previous = -1;
    int slot, position, token;
};

struct Batch {
    std::span<const Row> rows;
    std::span<const int> select;
    bool concurrent = false;               // the other phase has work in flight
    std::span<const int> random_streams{}; // one independent key per selected row, when sampling
};
using Samples = std::span<const int>;

// Optional second completion of a speculative decode. launch() queues both
// branches. poll() provides the verifier's padded, row-major token IDs.
// Only the accepted prefix of each row is valid. The slot remains leased
// until the GPU state update has also completed. A runner with lookahead
// tracks the exact position on device and provides scratch space for the
// tentative tail. Row::position only counts confirmed tokens plus one per
// outstanding verification. A separate prompt_runner returns ordinary IDs.
struct Verification {
    // The runner chooses a mode for each frame during launch. Ordinary
    // frames return one ID per selection, without an acceptance vector.
    // A verifier with device-side positions can overlap the next launch.
    // A host-side planner needs the count before it can advance positions.
    enum class Mode { ordinary, ahead, check_stop, wait_for_count };
    virtual ~Verification() = default;
    virtual int width() const noexcept = 0;
    virtual std::span<const int> accepted(int frame) const noexcept = 0;
    virtual bool state_ready(int frame) = 0;
    virtual Mode mode(int /*frame*/) const noexcept { return Mode::check_stop; }
};

// One submitting thread. Device state changes in launch order. Inputs are
// borrowed until completion; results live until this frame index is reused.
struct Runner {
    virtual ~Runner() = default;
    // Admission is all-or-nothing. On an empty device at least one valid
    // request must fit. Release only after the last frame using a slot.
    virtual bool reserve(int /*slot*/, int /*max_positions*/) { return true; }
    // The engine asks for one position on admission, then only calls again
    // when a step would cross the returned boundary. Return the number of
    // covered positions, or zero to defer without changing the lease.
    // Runners with fixed storage keep the original one-shot reservation.
    virtual int reserve_prefix(int slot, int /*positions*/, int max_positions) {
        return reserve(slot, max_positions) ? max_positions : 0;
    }
    virtual void release(int /*slot*/) noexcept {}
    virtual bool pack_prompts() const noexcept { return false; }
    // Advisory, only while a step is pending and the window has room.
    // False leaves time for more arrivals. The worker still polls for
    // completion and always plans immediately once the window empties.
    virtual bool ready_for_lookahead() { return true; }
    // Optional independent lane. The parent admits and owns all slots.
    // The child shares weights, feedback and KV, with separate scratch.
    virtual Runner* prompt_runner() noexcept { return nullptr; }
    virtual Verification* verification() noexcept { return nullptr; }
    virtual void launch(int frame, Batch input) = 0;
    virtual std::optional<Samples> poll(int frame) = 0;
    // Only for shutdown and faults. No more launches after this call.
    virtual void drain() noexcept = 0;
};
} // namespace flash
