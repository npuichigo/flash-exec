#pragma once
#include "flash/engine.hpp"
#include "qwen3/model.hpp"

namespace flash::qwen {
// Construct a complete single-device engine. Starting a sender borrows the
// engine. Destruction cancels and drains its requests before releasing KV.
inline Engine load(const std::string& checkpoint, Limits limits,
                   Options options = Options::from_environment(), int max_pending = 1024) {
    options.validate(limits);
    if (max_pending < 1) throw std::invalid_argument("queue capacity must be positive");
    Weights weights(checkpoint);
    return Engine(make_runner(weights, limits, options), limits, weights.shape.vocab, max_pending);
}

template <std::same_as<Path> P>
Engine load(const std::string& checkpoint, Limits limits, P path, int max_pending = 1024) {
    auto options = Options::from_environment();
    options.path = path;
    return load(checkpoint, limits, options, max_pending);
}
} // namespace flash::qwen
