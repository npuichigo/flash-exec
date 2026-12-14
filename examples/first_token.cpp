// A real engine and a deterministic CPU backend. The same graph accepts
// engine.stream() from a CUDA model. The first read starts the generation.
#include "flash/engine.hpp"
#include "count_up.hpp"
#include <iostream>
#include <string_view>

using namespace flash;

ex::task<Tokens> collect(TokenStream& stream, int first) {
    Tokens ids{first};
    while (auto id = co_await stream.next())
        ids.push_back(*id);
    co_return ids;
}

int main(int argc, char** argv) {
    bool fail = argc == 2 && std::string_view(argv[1]) == "--fail";
    if (argc > 1 && !fail) return 2;
    example::CountUp runner;
    Engine engine(runner, {.slots = 2, .context = 16, .rows = 2}, 100);
    auto stream = engine.stream({{fail ? -1 : 10}, 4});
    bool started = false;
    auto replies = ex::starts_on(engine.get_scheduler(), stream.next()) |
                   ex::let_value([&](std::optional<int>& first) {
                       if (!first) throw std::runtime_error("empty reply");
                       started = true;
                       return ex::when_all(collect(stream, *first), engine.generate({{*first}, 2}));
                   });
    try {
        auto result = ex::sync_wait(std::move(replies));
        if (!result || fail || !started) return 1;
        auto& [a, b] = *result;
        if (a != Tokens{11, 12, 13, 14} || b != Tokens{12, 13}) return 1;
        std::cout << "First request   10 ->";
        for (int id : a)
            std::cout << ' ' << id;
        std::cout << "\nFollow-up       " << a.front() << " ->";
        for (int id : b)
            std::cout << ' ' << id;
        std::cout << '\n';
    } catch (const std::invalid_argument& error) {
        if (!fail || started) throw;
        std::cout << "First request rejected (" << error.what() << "). Follow-up skipped.\n";
    }
}
