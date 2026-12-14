// Compare callback delivery against a suspended client coroutine on the same
// model and worker. Only one batch runs at a time, including the final KV
// release after EOS. Keep the GPU warm and balance all six orders per block.
#include "flash/inference.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <semaphore>
#include <sstream>

namespace {
using namespace flash;
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;
constexpr int batch = 8, length = 128;
using Prompts = std::array<Tokens, batch + 1>;

struct Trial {
    const Prompts& prompts;
    int size;
    std::array<int, batch> counts{};
    int ids[batch][length]{};
    Clock::time_point begin, first, end;

    void consume(int client, int token) {
        if (client == 0 && !counts[client]) first = Clock::now();
        ids[client][counts[client]++] = token;
    }
    Request request(int client) const {
        if (size == 1) return {prompts[0], 64, -1, {}, {}, {151645, 151643}};
        return {prompts[1 + client], length};
    }
    uint64_t hash() const {
        uint64_t value = 14695981039346656037ULL;
        for (int i = 0; i < size; ++i) {
            if (!counts[i] || (size == batch && counts[i] != length))
                throw std::runtime_error("unexpected reply length");
            for (int j = 0; j < counts[i]; ++j)
                value = (value ^ ids[i][j]) * 1099511628211ULL;
        }
        return value;
    }
};

struct Meter final : Runner {
    Runner& gpu;
    int remaining{}, frames{}, samples{};
    Clock::time_point recycled;
    std::binary_semaphore released{0};
    explicit Meter(Runner& r) : gpu(r) {
        if (gpu.prompt_runner()) throw std::invalid_argument("use one compute stream");
    }
    bool reserve(int i, int n) override { return gpu.reserve(i, n); }
    bool pack_prompts() const noexcept override { return gpu.pack_prompts(); }
    void launch(int id, Batch input) override {
        gpu.launch(id, input);
        samples += int(input.select.size());
        ++frames;
    }
    std::optional<Samples> poll(int id) override { return gpu.poll(id); }
    void release(int i) noexcept override {
        gpu.release(i);
        if (!--remaining) {
            recycled = Clock::now();
            released.release();
        }
    }
    void drain() noexcept override { gpu.drain(); }
};

ex::task<void> read(Engine& e, Request r, Trial& t, int client) {
    auto tokens = e.stream(std::move(r));
    while (auto id = co_await tokens.next())
        t.consume(client, *id);
}

// Pin the coroutine continuation either to the waiting caller's run loop or
// to the thread delivering a token. Both cases submit the same grouped batch.
template <class Scheduler> struct End {
    using receiver_concept = ex::receiver_tag;
    ex::run_loop& loop;
    Trial& trial;
    Scheduler scheduler;
    std::exception_ptr& error;
    auto get_env() const noexcept { return ex::prop{ex::get_start_scheduler, scheduler}; }
    template <class... T> void set_value(T&&...) noexcept {
        trial.end = Clock::now();
        loop.finish();
    }
    void set_error(std::exception_ptr e) noexcept {
        error = std::move(e);
        loop.finish();
    }
    void set_stopped() noexcept { loop.finish(); }
};

enum class Policy { callback, inline_task, caller_task, scheduled, native };
template <Policy mode, size_t... I> void run(Engine& engine, Trial& t, std::index_sequence<I...>) {
    ex::run_loop loop;
    auto scheduler = [&] {
        if constexpr (mode == Policy::caller_task)
            return loop.get_scheduler();
        else
            return ex::inline_scheduler{};
    }();
    std::exception_ptr error;
    auto generate = [&](int i) {
        auto request = t.request(i);
        if constexpr (mode == Policy::callback || mode == Policy::scheduled) {
            request.on_token = [&t, i](int id) { t.consume(i, id); };
            return engine.generate(std::move(request));
        } else {
            return read(engine, std::move(request), t, i);
        }
    };
    t.begin = Clock::now();
    auto work = ex::when_all(generate(I)...);
    End receiver{loop, t, scheduler, error};
    if constexpr (mode == Policy::scheduled) {
        auto op = ex::connect(ex::starts_on(engine.get_scheduler(), std::move(work)), receiver);
        ex::start(op);
        loop.run();
    } else {
        auto op = ex::connect(std::move(work), receiver);
        {
            Engine::Group group(engine);
            ex::start(op);
        }
        loop.run();
    }
    if (error) std::rethrow_exception(error);
    if (t.end == Clock::time_point{}) throw std::runtime_error("batch stopped");
}

template <Policy mode> void run(Engine& engine, Trial& t) {
    if (t.size == 1)
        run<mode>(engine, t, std::make_index_sequence<1>{});
    else
        run<mode>(engine, t, std::make_index_sequence<batch>{});
}

struct Session {
    Meter meter;
    Engine engine;
    Session(Runner& model, Limits limits, int vocab) : meter(model), engine(meter, limits, vocab) {}
};

template <size_t N>
void compare(Session& primary, std::optional<Session>& native, const Prompts& prompts, int n,
             int rounds, std::mt19937& rng, std::array<Policy, N> order) {
    constexpr int block = N == 3 ? 6 : 2;
    if (rounds < block || rounds % block)
        throw std::invalid_argument("rounds must include complete balanced blocks");
    const std::array names{"callback", "await_inline", "await_caller", native ? "custom" : "starts_on",
                           "nvexec"};
    for (int round = -3; round < rounds; ++round) {
        if (round % block == 0) std::shuffle(order.begin(), order.end(), rng);
        for (int pos = 0; pos < int(N); ++pos) {
            auto mode = order[(round + (round % 2 ? -pos : pos) + 6) % N];
            auto& [meter, engine] = mode == Policy::native ? native.value() : primary;
            Trial t{prompts, n};
            // A small page budget can admit the group in multiple waves.
            meter.remaining = n;
            meter.samples = meter.frames = 0;
            switch (mode) {
            case Policy::callback:
                run<Policy::callback>(engine, t);
                break;
            case Policy::inline_task:
                run<Policy::inline_task>(engine, t);
                break;
            case Policy::caller_task:
                run<Policy::caller_task>(engine, t);
                break;
            case Policy::scheduled:
            case Policy::native:
                run<Policy::scheduled>(engine, t);
                break;
            }
            if (!meter.released.try_acquire_for(std::chrono::seconds(30)))
                throw std::runtime_error("slots not released");
            if (round < 0) continue;
            std::cout << n << ',' << round << ',' << pos << ',' << names[int(mode)] << ','
                      << Milliseconds(t.first - t.begin).count() << ','
                      << Milliseconds(t.end - t.begin).count() << ','
                      << Milliseconds(meter.recycled - t.begin).count() << ',' << meter.frames << ','
                      << meter.samples << ',' << t.hash() << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    bool admission = argc > 1 && std::string_view(argv[1]) == "--admission";
    bool backends = argc > 1 && std::string_view(argv[1]) == "--nvexec";
    if (admission || backends) {
        ++argv;
        --argc;
    }
    if (argc < 3 || argc > 5)
        throw std::invalid_argument("usage: bench-stream [--admission|--nvexec] QWEN3.fxq PROMPTS "
                                    "[LONG_ROUNDS [SHORT_ROUNDS]]");
    Prompts prompts;
    std::ifstream file(argv[2]);
    for (auto& prompt : prompts) {
        std::string line;
        std::getline(file, line);
        std::istringstream tokens(line);
        for (int token; tokens >> token;)
            prompt.push_back(token);
        if (prompt.empty() || !tokens.eof() || prompt.size() > 64)
            throw std::invalid_argument("expected nine prompts of 1 to 64 token IDs");
    }
    qwen::Weights weights(argv[1]);
    Limits limits{batch, 256, 512, 2};
    // Each runner reads the backend once at construction. Finish selecting
    // both streams before starting either engine's progress thread.
    std::unique_ptr<Runner> first, second;
    if (backends) {
#ifdef FLASH_BENCH_NVEXEC
        if (setenv("FLASH_BACKEND", "custom", 1)) throw std::runtime_error("cannot select custom");
        first = qwen::make_runner(weights, limits);
        if (setenv("FLASH_BACKEND", "nvexec", 1)) throw std::runtime_error("cannot select nvexec");
        second = qwen::make_runner(weights, limits);
#else
        throw std::invalid_argument("--nvexec requires FLASH_EXEC_ENABLE_NVEXEC on Unix");
#endif
    } else {
        first = qwen::make_runner(weights, limits);
    }
    Session primary(*first, limits, weights.shape.vocab);
    std::optional<Session> native;
    if (second) native.emplace(*second, limits, weights.shape.vocab);
    std::mt19937 rng(628);
    std::cout << "requests,round,position,api,first_ms,end_ms,released_ms,frames,sampled,hash\n"
              << std::fixed << std::setprecision(6);
    auto run_cases = [&](auto order) {
        compare(primary, native, prompts, batch, argc > 3 ? std::stoi(argv[3]) : 48, rng, order);
        compare(primary, native, prompts, 1, argc > 4 ? std::stoi(argv[4]) : 1020, rng, order);
    };
    if (backends)
        run_cases(std::array{Policy::scheduled, Policy::native});
    else if (admission)
        run_cases(std::array{Policy::callback, Policy::scheduled});
    else
        run_cases(std::array{Policy::callback, Policy::inline_task, Policy::caller_task});
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
