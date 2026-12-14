#include "flash/inference.hpp"
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <sstream>
#ifdef FLASH_DIRECT
#include <latch>
#endif

using namespace flash;
using Clock = std::chrono::steady_clock;

namespace {
struct Answer {
    Tokens tokens;
    std::vector<double> times;
    std::exception_ptr error;
};

#ifndef FLASH_DIRECT
// The CLI submits all requests in a group, then joins once. The scope owns
// each connected operation, including during partial submission failure.
void submit(Engine& engine, std::vector<Request>& requests, std::vector<Answer>& answers) {
    ex::simple_counting_scope scope;
    std::exception_ptr failed;
    try {
        Engine::Group group(engine);
        for (size_t i = 0; i < requests.size(); ++i) {
            auto& out = answers[i];
            auto work = engine.generate(std::move(requests[i])) |
                        ex::then([&out](Tokens ids) noexcept { out.tokens = std::move(ids); }) |
                        ex::upon_error([&out](std::exception_ptr e) noexcept { out.error = e; });
            ex::spawn(std::move(work), scope.get_token());
        }
    } catch (...) {
        failed = std::current_exception();
    }
    ex::sync_wait(scope.join());
    if (failed) std::rethrow_exception(failed);
}
#else
// Dependency-free control used only by the Makefile's direct build.
struct Receiver {
    Answer& out;
    std::latch& done;
    void set_value(Tokens ids) noexcept {
        out.tokens = std::move(ids);
        done.count_down();
    }
    void set_error(std::exception_ptr e) noexcept {
        out.error = e;
        done.count_down();
    }
    void set_stopped() noexcept { done.count_down(); }
};
void submit(Engine& engine, std::vector<Request>& requests, std::vector<Answer>& answers) {
    std::latch done(requests.size());
    using Op = decltype(ex::connect(engine.generate({}), Receiver{answers[0], done}));
    std::vector<std::unique_ptr<Op>> ops;
    ops.reserve(requests.size());
    for (size_t i = 0; i < requests.size(); ++i)
        ops.emplace_back(
            new Op(ex::connect(engine.generate(std::move(requests[i])), Receiver{answers[i], done})));
    {
        Engine::Group group(engine);
        for (auto& op : ops)
            ex::start(*op);
    }
    done.wait();
}
#endif

void run(Engine& engine, std::vector<Request>& requests) {
    std::vector<Answer> answers(requests.size());
    Clock::time_point start;
    for (size_t i = 0; i < requests.size(); ++i) {
        auto& r = requests[i];
        if (r.max_new < 1 || r.max_new > 40960) throw std::invalid_argument("bad length");
        auto& times = answers[i].times;
        times.reserve(r.max_new);
        r.on_token = [&](int) {
            times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        };
    }
    start = Clock::now();
    submit(engine, requests, answers);
    for (auto& answer : answers) {
        if (answer.error) std::rethrow_exception(answer.error);
        if (answer.tokens.empty()) throw std::runtime_error("request stopped");
    }
    for (auto& answer : answers) {
        std::cout << "{\"ids\":[";
        for (size_t j = 0; j < answer.tokens.size(); ++j)
            std::cout << (j ? "," : "") << answer.tokens[j];
        std::cout << "],\"ms\":[";
        for (size_t j = 0; j < answer.times.size(); ++j)
            std::cout << (j ? "," : "") << answer.times[j];
        std::cout << "]}\n";
    }
    std::cout.flush();
}

int number(std::string_view input) {
    int value;
    auto end = input.data() + input.size();
    auto [p, error] = std::from_chars(input.data(), end, value);
    if (error != std::errc{} || p != end) throw std::invalid_argument("expected an integer");
    return value;
}

Engine load_engine(const std::string& checkpoint, Limits l, qwen::Path path) {
    if (!std::getenv("FLASH_TRACE")) return qwen::load(checkpoint, l, path);
    qwen::Weights weights(checkpoint);
    {
        auto plan = qwen::describe(weights.shape, path);
        for (const auto& region : plan.regions) {
            std::cerr << region.name << " ops=" << region.operations << " axes=";
            if (region.axes & Trace::rows) std::cerr << " rows";
            if (region.axes & Trace::samples) std::cerr << " samples";
            std::cerr << " waits=";
            for (int i : region.waits)
                std::cerr << " " << plan.regions[i].name;
            std::cerr << " inputs=";
            for (auto& name : region.inputs)
                std::cerr << " " << name;
            std::cerr << " outputs=";
            for (auto& name : region.outputs)
                std::cerr << " " << name;
            std::cerr << '\n';
        }
        auto layout = qwen::scratch(plan, weights.shape, l);
        std::cerr << "scratch_elements=" << layout.size;
        for (auto& [name, offset] : layout.offset)
            std::cerr << " " << name << "@" << offset;
        std::cerr << '\n';
    }
    return Engine(qwen::make_runner(weights, l, path), l, weights.shape.vocab);
}
} // namespace

int main(int argc, char** argv) try {
#ifdef FLASH_EXEC_QWEN35
    bool hybrid = argc > 1 && std::string_view(argv[1]) == "--qwen35";
    qwen35::Options options;
    if (hybrid) {
        ++argv;
        --argc;
        if (argc > 1 && std::string_view(argv[1]) == "--no-mtp") {
            options.mtp = false;
            ++argv;
            --argc;
        } else if (argc > 2 && std::string_view(argv[1]) == "--draft-vocab") {
            options.draft_vocab = number(argv[2]);
            argv += 2;
            argc -= 2;
        }
    }
#endif
    if (argc != 5)
        throw std::invalid_argument("usage: flash-exec "
#ifdef FLASH_EXEC_QWEN35
                                    "[--qwen35 [--no-mtp | --draft-vocab N]] "
#endif
                                    "MODEL.fxq SLOTS CONTEXT MAX_ROWS");
    Limits l{number(argv[2]), number(argv[3]), number(argv[4])};
    if (const char* depth = std::getenv("FLASH_DEPTH")) l.depth = number(depth);
    l.validate();
    if (l.slots > 1024 || l.context > 40960 || l.rows > 16384)
        throw std::invalid_argument("invalid slots, context or token budget");
    auto engine = [&]() -> Engine {
#ifdef FLASH_EXEC_QWEN35
        if (hybrid) return qwen35::load(argv[1], l, options);
#endif
        return load_engine(argv[1], l, qwen::path_from_env());
    }();
    std::vector<Request> requests;
    for (std::string line; std::getline(std::cin, line);) {
        if (line.empty()) {
            if (!requests.empty()) run(engine, requests);
            requests.clear();
        } else {
            std::istringstream in(line);
            Request r{};
            if (!(in >> r.max_new)) throw std::invalid_argument("expected output length");
            for (std::string token; in >> token;)
                r.prompt.push_back(number(token));
            requests.push_back(std::move(r));
        }
    }
    if (!requests.empty()) run(engine, requests);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
