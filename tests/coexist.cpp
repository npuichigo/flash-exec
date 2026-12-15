#include "flash/models/qwen3.hpp"
#include <iostream>
#include <stdexcept>

using namespace flash;

// The test deliberately runs with an invalid FLASH_BACKEND. An explicit
// option must bypass both the process environment and the other engine.
int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    constexpr Limits limits{1, 32, 8};
    auto primary = qwen::load(argv[1], limits, {});
    qwen::Options other{.path = qwen::Path::raw, .graphs = false, .copy_stream = false};
#ifdef FLASH_TEST_NVEXEC
    other.lookahead_layers = 6;
    other.backend = qwen::Backend::nvexec;
    other.path = qwen::Path::sender;
#endif
    auto secondary = qwen::load(argv[1], limits, other);
    auto france = primary.generate({{785, 6722, 315, 9625, 374}, 2});
    auto germany = secondary.generate({{785, 6722, 315, 9856, 374}, 2});
    auto result = ex::sync_wait(ex::when_all(std::move(france), std::move(germany)));
    if (!result || std::get<0>(*result) != Tokens{12095, 13} ||
        std::get<1>(*result) != Tokens{19846, 13})
        throw std::runtime_error("unexpected answers from concurrent engines");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
