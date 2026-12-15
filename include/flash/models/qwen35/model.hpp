#pragma once
#include "flash/batch.hpp"
#include <memory>
#include <string>

namespace flash::qwen35 {
inline constexpr int vocabulary_size = 248320;

// Qwen3.5-0.8B text decoder. Both modes use the same BF16 target. The
// optional single MTP head proposes one token and may restrict its own
// projection to the first draft_vocab rows of the tied embedding.
struct Options {
    bool mtp = true;
    int draft_vocab = vocabulary_size; // multiple of eight, full vocabulary by default
    bool graphs = true;
    bool early_readback = true;      // publish verified IDs while the next draft is computed
    bool check_before_launch = true; // wait for possible EOS before another target pass
};

// The runner owns its FX35 weights and all caches. Each admitted slot
// reserves its full context. Only greedy, text-only decoding is supported.
std::unique_ptr<Runner> make_runner(const std::string& path, Limits limits, Options options = {});
} // namespace flash::qwen35
