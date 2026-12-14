// A real Engine with a tiny deterministic backend. Each token is its predecessor plus one.
#include "flash/engine.hpp"
#include "flash/progress.hpp"
#include "count_up.hpp"
#include <iostream>
#include <string_view>

using namespace flash;

int main(int argc, char** argv) {
    bool fail = argc == 2 && std::string_view(argv[1]) == "--fail";
    if (argc > 1 && !fail) return 2;
    example::CountUp runner;
    Engine engine(runner, {.slots = 2, .context = 16, .rows = 2}, 100);
    Milestones ready;
    int first_id = -1;
    bool started = false;
    Request request{{fail ? -1 : 10}, 4};
    request.on_token = [&](int id) {
        if (first_id != -1) return;
        first_id = id;
        ready.publish(1); // Publish the ID to the caller before it starts the next request.
    };

    auto text = engine.generate(std::move(request));
    auto follow_up = ready.after(1) | ex::let_value([&](int) {
        started = true;
        return engine.generate({{first_id}, 2});
    });
    auto both = ex::when_all(until_finished(ready, std::move(text)),
                             std::move(follow_up));

    Tokens a, b;
    auto collect = std::move(both) | ex::then([&](Tokens x, Tokens y) {
        a = std::move(x);
        b = std::move(y);
    });
    try {
        // The engine advances requests. The caller advances the milestone sender.
        drive_progress(ready, std::move(collect));
    } catch (const std::invalid_argument& error) {
        if (!fail || started) throw;
        std::cout << "First request rejected (" << error.what() << "). Follow-up skipped.\n";
        return 0;
    }
    if (fail || !started || a != Tokens{11, 12, 13, 14} || b != Tokens{12, 13}) return 1;
    std::cout << "First request   10 ->";
    for (int id : a) std::cout << ' ' << id;
    std::cout << "\nFollow-up       " << first_id << " ->";
    for (int id : b) std::cout << ' ' << id;
    std::cout << '\n';
}
