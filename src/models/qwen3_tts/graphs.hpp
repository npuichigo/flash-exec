#pragma once
#include <cstddef>
#include <cuda.h>
#include <cstdint>

namespace flash::qwen3_tts {
// These handles and pinned mailboxes are borrowed for one synchronous
// submission. Their owner may reuse them once flash_tts returns.
struct Options;

struct Generator {
    CUstream stream;
    CUgraphExec prefill, step;
    const std::int64_t* token;
};
struct Wave {
    CUstream stream;
    CUgraphExec graph;
    std::int64_t* range;
    float* samples;
    int width, history;
};
struct Times {
    double prefill, first_frame, first_audio, codes_done, done;
    int frames, chunks;
    bool truncated;
};
using Callback = int (*)(const float*, int);
extern "C" int flash_tts(const Options*, const Generator*, const Wave*, int, Callback, int, Times*,
                         char*, size_t) noexcept;
} // namespace flash::qwen3_tts
