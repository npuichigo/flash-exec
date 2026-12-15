#pragma once
#include "flash/engine.hpp"
#include "qwen35/model.hpp"

namespace flash::qwen35 {
inline Engine load(const std::string& checkpoint, Limits limits, Options options = {},
                   int max_pending = 1024) {
    if (max_pending < 1) throw std::invalid_argument("queue capacity must be positive");
    return Engine(make_runner(checkpoint, limits, options), limits, vocabulary_size, max_pending);
}
} // namespace flash::qwen35
