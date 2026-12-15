// One lazy sender for three real inferences. The prompt IDs are from
// Qwen3.5-0.8B's chat template with thinking disabled.
#include "flash/models/qwen35.hpp"
#include <iostream>

using namespace flash;

namespace {
constexpr int eos = 248046;
Request capital(int country) {
    // "What is the capital of <country>? Reply only with the city name."
    return {{248045, 846,  198, 3710, 369,    279, 6511,   314,   country, 30,     17308, 1132,   440,
             279,    3177, 803, 13,   248046, 198, 248045, 74455, 198,     248068, 271,   248069, 271},
            12,
            eos};
}

Request question(const Tokens& a, const Tokens& b) {
    // "Which of these two cities is in France?\n<a>\n<b>\nReply only with the city name."
    Tokens prompt{248045, 846, 198, 22365, 314, 1439, 1330, 9432, 369, 303, 9338, 30};
    for (auto* city : {&a, &b}) {
        if (city->size() < 2 || city->back() != eos) throw std::runtime_error("incomplete city name");
        prompt.push_back(198);
        prompt.insert(prompt.end(), city->begin(), city->end() - 1);
    }
    prompt.insert(prompt.end(), {198, 20206, 1132, 440, 279, 3177, 803, 13, 248046, 198, 248045, 74455,
                                 198, 248068, 271, 248069, 271});
    return {std::move(prompt), 12, eos};
}

auto choose_city(Engine& engine) {
    auto cities = ex::when_all(engine.generate(capital(9564)),  // Germany
                               engine.generate(capital(9338))); // France
    return ex::starts_on(engine.get_scheduler(), std::move(cities)) |
           ex::let_value([&engine](Tokens& a, Tokens& b) { return engine.generate(question(a, b)); });
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("usage: choose-city QWEN35.fxq");
    auto engine = qwen35::load(argv[1], {.slots = 2, .context = 128, .rows = 64});
    auto result = ex::sync_wait(choose_city(engine));
    if (!result) throw std::runtime_error("generation stopped");
    const auto& [answer] = *result;
    if (answer != Tokens{57590, eos}) {
        std::cerr << "Unexpected reply IDs";
        for (int id : answer)
            std::cerr << ' ' << id;
        return 1;
    }
    std::cout << "Paris\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
