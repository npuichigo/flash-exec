// Two independent Qwen3 requests. The engine owns the CUDA work and the
// application awaits each token on the caller's scheduler.
#include "flash/models/qwen3.hpp"
#include <iostream>

namespace ex = stdexec;

ex::task<void> reply(flash::Engine& engine, int client, flash::Request request) {
    auto tokens = engine.stream(std::move(request));
    while (auto id = co_await tokens.next())
        std::cout << client << ' ' << *id << '\n';
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("usage: stream-tokens QWEN3.fxq");
    auto engine = flash::qwen::load(argv[1], {.slots = 2, .context = 32, .rows = 16});
    // "The capital of France is" and "The capital of Germany is".
    auto a = reply(engine, 1, {{785, 6722, 315, 9625, 374}, 2});
    auto b = reply(engine, 2, {{785, 6722, 315, 9856, 374}, 2});
    return ex::sync_wait(ex::when_all(std::move(a), std::move(b))) ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
