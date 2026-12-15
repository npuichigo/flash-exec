// Build this file either in-tree or as a standalone installed-package test.
#include <flash/models/qwen3.hpp>
#include <iostream>
#include <stdexcept>

namespace ex = stdexec;
using flash::Tokens;

ex::task<Tokens> collect(flash::TokenStream stream) {
    Tokens answer;
    while (auto token = co_await stream.next())
        answer.push_back(*token);
    co_return answer;
}

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    auto engine = flash::qwen::load(argv[1], {.slots = 2, .context = 32, .rows = 8});
    // A stream stops at the first matching ID with another decode outstanding.
    auto france = engine.stream({{785, 6722, 315, 9625, 374}, 16, 12095});
    auto germany = engine.stream({{785, 6722, 315, 9856, 374}, 2});
    auto both = ex::sync_wait(ex::when_all(collect(std::move(france)), collect(std::move(germany))));
    if (!both || std::get<0>(*both) != Tokens{12095} || std::get<1>(*both) != Tokens{19846, 13})
        throw std::runtime_error("unexpected streamed answers");
    // Both slots can serve new work after the early stop.
    auto follow = ex::sync_wait(ex::when_all(engine.generate({{785, 6722, 315, 9625, 374}, 2}),
                                             engine.generate({{785, 6722, 315, 9856, 374}, 2})));
    if (!follow || std::get<0>(*follow) != Tokens{12095, 13} ||
        std::get<1>(*follow) != Tokens{19846, 13})
        throw std::runtime_error("unexpected answers after slot reuse");
    std::cout << "Qwen3 stream, stop and reuse passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
