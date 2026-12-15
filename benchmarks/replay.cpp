// Replay a closed workload or an independent trace of arrival timestamps.
// File I/O, model loading and warmup are outside the timed interval.
#include "flash/continuous.hpp"
#include "flash/models/qwen3/model.hpp"
#ifdef FLASH_EXEC_QWEN35
#include "flash/models/qwen35/model.hpp"
#endif
#include "prompts.hpp"
#include "admissions.hpp"
#include "arrivals.hpp"
#include "refill.hpp"
#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>

namespace {
using namespace flash;
using Clock = std::chrono::steady_clock;
constexpr int fixed_clients = 8;

struct Answer {
    Tokens ids;
    std::vector<long long> times;
    long long begin{}, end{};
    size_t order{};
};

void print_array(const auto& values) {
    std::cout << '[';
    bool first = true;
    for (auto value : values) {
        if (!first) std::cout << ',';
        std::cout << value;
        first = false;
    }
    std::cout << ']';
}

struct Schedule {
    std::vector<int> offsets;
    bool callback = false;
    int round = 0;
    bool refill = false, waves = false;
    int draft_vocab = 0;
    int clients = 0, repeat = 0;
    Limits limits{fixed_clients, 1020, 1024};
};

Schedule read_arrivals(const char* path, bool callback, size_t count) {
    Schedule result{{}, callback};
    if (!path) return result;
    std::ifstream file(path);
    for (std::string token; file >> token;)
        result.offsets.push_back(bench::integer(token, 0));
    if (file.bad() || result.offsets.size() != count ||
        !std::is_sorted(result.offsets.begin(), result.offsets.end()))
        throw std::invalid_argument("need one nondecreasing microsecond offset per prompt");
    return result;
}

void replay(Engine& engine, std::span<const Tokens> prompts, int cap, const Tokens& stops, bool warm,
            const Schedule& schedule, bench::Admissions* meter) {
    const auto limits = schedule.limits;
    std::vector<Answer> answers(prompts.size());
    for (auto& answer : answers)
        answer.times.reserve(cap);
    Clock::time_point start;
    auto now = [&] {
        return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
    };
    size_t submitted = 0;
    auto make = [&](size_t i) {
        auto& a = answers[i];
        a.order = submitted++;
        a.begin = now();
        auto token = [&, i](int) { answers[i].times.push_back(now()); };
        return Request{prompts[i], cap, -1, {}, token, stops};
    };
    auto consume = [&](size_t i, Tokens ids) {
        answers[i].end = now();
        answers[i].ids = std::move(ids);
    };
    size_t sender_bytes = 0;
    double seconds = 0, cpu_seconds = 0;
    auto run = [&](auto requests) {
        sender_bytes = sizeof(requests);
        auto cpu_start = std::clock();
        start = Clock::now();
        if (!ex::sync_wait(std::move(requests))) throw std::runtime_error("stopped");
        seconds = std::chrono::duration<double>(Clock::now() - start).count();
        auto cpu_end = std::clock();
        if (cpu_start == std::clock_t(-1) || cpu_end < cpu_start)
            throw std::runtime_error("process CPU clock unavailable");
        cpu_seconds = double(cpu_end - cpu_start) / CLOCKS_PER_SEC;
    };
    if (schedule.refill) {
        meter->begin(prompts.size());
        auto worker = engine.get_scheduler();
        auto work = bench::refill<fixed_clients>(worker, prompts.size(), schedule.waves, make, consume,
                                                 schedule.clients);
        run(ex::starts_on(ex::inline_scheduler{}, std::move(work)));
        meter->wait();
    } else if (schedule.offsets.empty()) {
        auto worker = engine.get_scheduler();
        if (schedule.clients)
            run(generate_n(worker, prompts.size(), schedule.clients, make, consume));
        else
            run(generate_n<fixed_clients>(worker, prompts.size(), make, consume));
    } else {
        exec::timed_thread_context timer;
        // Give the timer queue time to arm before the first arrival. Record
        // actual dispatch separately so late submissions remain visible.
        start = Clock::now() + std::chrono::milliseconds(25);
        bench::online(engine.get_scheduler(), timer.get_scheduler(), start, schedule.offsets,
                      schedule.callback, make, consume);
        const auto finished = std::max_element(answers.begin(), answers.end(), [](auto& a, auto& b) {
                                  return a.end < b.end;
                              })->end;
        seconds = finished * 1e-6;
    }
    size_t tokens = 0;
    for (auto& answer : answers) {
        auto& ids = answer.ids;
        if (ids.empty() || ids.size() != answer.times.size() || int(ids.size()) > cap ||
            (int(ids.size()) < cap && std::find(stops.begin(), stops.end(), ids.back()) == stops.end()))
            throw std::runtime_error("invalid sequence");
        tokens += ids.size();
    }
    if (warm) return;
    std::cout << std::setprecision(12) << "{\"seconds\":" << seconds
              << ",\"requests\":" << answers.size() << ",\"output_tokens\":" << tokens
              << ",\"slots\":" << limits.slots << ",\"context\":" << limits.context
              << ",\"rows\":" << limits.rows << ",\"max_tokens\":" << cap
              << ",\"draft_vocab\":" << schedule.draft_vocab << ",\"mode\":\""
              << (schedule.waves      ? "waves"
                  : sender_bytes      ? "continuous"
                  : schedule.callback ? "callback"
                                      : "composed")
              << "\"";
    std::cout << ",\"poll_us\":" << limits.poll_us << ",\"depth\":" << limits.depth
              << ",\"prefill_delay_steps\":" << limits.prefill_delay_steps
              << ",\"prefill_delay_min_decode\":" << limits.prefill_delay_min_decode;
    if (sender_bytes)
        std::cout << ",\"cpu_seconds\":" << cpu_seconds << ",\"sender_bytes\":" << sender_bytes
                  << ",\"clients\":" << (schedule.clients ? schedule.clients : fixed_clients)
                  << ",\"dynamic_clients\":" << (schedule.clients ? "true" : "false");
    if (schedule.repeat)
        std::cout << ",\"repeat\":" << schedule.repeat << ",\"warmup\":2,\"warmup_cap\":" << cap
                  << ",\"warmup_questions\":" << std::min(prompts.size(), size_t(limits.slots));
    if (schedule.refill || !sender_bytes) std::cout << ",\"round\":" << schedule.round;
    if (schedule.refill)
        std::cout << ",\"decode_steps\":" << meter->steps << ",\"decode_rows\":" << meter->rows
                  << ",\"prefill_steps\":" << meter->prefill.steps
                  << ",\"prefill_rows\":" << meter->prefill.rows;
    std::cout << "}\n";
    for (size_t i = 0; i < answers.size(); ++i) {
        auto& a = answers[i];
        std::cout << "{";
        if (schedule.refill || !schedule.offsets.empty()) {
            auto [time, slot, released] = meter->admitted.at(a.order);
            auto admit = std::chrono::duration_cast<std::chrono::microseconds>(time - start).count();
            if (admit < a.begin || admit > a.times.front())
                throw std::logic_error("invalid admission order");
            if (schedule.refill) {
                auto end =
                    std::chrono::duration_cast<std::chrono::microseconds>(released - start).count();
                if (end < a.end) throw std::logic_error("slot released before reply");
                std::cout << "\"release_us\":" << end << ',';
            } else {
                std::cout << "\"due_us\":" << schedule.offsets[i] << ',';
            }
            std::cout << "\"admit_us\":" << admit << ",\"slot\":" << slot << ',';
        }
        std::cout << "\"start_us\":" << a.begin << ",\"end_us\":" << a.end << ",\"ids\":";
        print_array(a.ids);
        std::cout << ",\"at_us\":";
        print_array(a.times);
        std::cout << "}\n";
    }
    if (!std::cout) throw std::runtime_error("output failed");
}
} // namespace

int main(int argc, char** argv) try {
    int pos = 1;
    Limits limits{fixed_clients, 1020, 1024};
    int clients = 0, repeat = 0;
    while (pos < argc) {
        std::string_view flag = argv[pos];
        if (flag == "--clients" && pos + 1 < argc) {
            clients = bench::integer(argv[pos + 1]);
            pos += 2;
        } else if (flag == "--limits" && pos + 3 < argc) {
            limits.slots = bench::integer(argv[pos + 1]);
            limits.context = bench::integer(argv[pos + 2]);
            limits.rows = bench::integer(argv[pos + 3]);
            pos += 4;
        } else if (flag == "--depth" && pos + 1 < argc) {
            limits.depth = bench::integer(argv[pos + 1]);
            pos += 2;
        } else if (flag == "--poll-us" && pos + 1 < argc) {
            limits.poll_us = bench::integer(argv[pos + 1], 0);
            pos += 2;
        } else if (flag == "--prefill-delay-steps" && pos + 1 < argc) {
            limits.prefill_delay_steps = bench::integer(argv[pos + 1], 0);
            pos += 2;
        } else if (flag == "--prefill-delay-min-decode" && pos + 1 < argc) {
            limits.prefill_delay_min_decode = bench::integer(argv[pos + 1], 0);
            pos += 2;
        } else if (flag == "--repeat" && pos + 1 < argc) {
            repeat = bench::integer(argv[pos + 1]);
            pos += 2;
        } else {
            break;
        }
    }
    limits.validate();
    if (limits.slots > 1024 || limits.context > 40960 || limits.rows > 16384)
        throw std::invalid_argument("invalid slots, context or token budget");
    const char* trace = nullptr;
    int pairs = 0;
    bool refill = pos + 1 < argc && std::string_view(argv[pos]) == "--compare-refill";
    if (refill) {
        pairs = bench::integer(argv[pos + 1]);
        pos += 2;
    } else if (pos + 2 < argc && std::string_view(argv[pos]) == "--compare-arrivals") {
        trace = argv[pos + 1];
        pairs = bench::integer(argv[pos + 2]);
        pos += 3;
    }
    bool callback = pos < argc && std::string_view(argv[pos]) == "--callback-arrivals";
    if (!pairs && pos + 1 < argc && (callback || std::string_view(argv[pos]) == "--arrivals")) {
        trace = argv[pos + 1];
        pos += 2;
    }
    if ((trace && (clients || repeat)) || (repeat && refill))
        throw std::invalid_argument("--clients is for closed workloads, --repeat for continuous only");
    if (!trace && (clients ? clients : fixed_clients) > limits.slots)
        throw std::invalid_argument("use --clients no greater than the number of slots");
    bool q35 = pos < argc && std::string_view(argv[pos]) == "--qwen35";
    if (q35) ++pos;
    if (argc - pos < 2 || argc - pos > (q35 ? 4 : 3)) {
        std::cerr << "usage: bench-replay [--limits SLOTS CONTEXT ROWS] [--clients N] [--depth 1|2] "
                     "[--poll-us US] [--prefill-delay-steps N] [--prefill-delay-min-decode N] "
                     "[--repeat N | --arrivals FILE | --callback-arrivals FILE | "
                     "--compare-arrivals FILE PAIRS | --compare-refill PAIRS] [--qwen35] "
                     "MODEL.fxq PROMPTS.ids [MAX_TOKENS [DRAFT_VOCAB]]\n";
        return 2;
    }
    const char* model = argv[pos];
    const int cap = argc - pos > 2 ? bench::integer(argv[pos + 2]) : 512;
    if (cap > limits.context) throw std::invalid_argument("output exceeds context");
    auto run = [&](std::unique_ptr<Runner> gpu, int vocab, Tokens stops, int draft = 0) {
        auto prompts = bench::prompts(argv[pos + 1], vocab, limits.context + 1 - cap);
        auto schedule = read_arrivals(trace, callback, prompts.size());
        schedule.refill = refill;
        schedule.draft_vocab = draft;
        schedule.clients = clients;
        schedule.repeat = repeat;
        schedule.limits = limits;
        bench::Admissions events(*gpu, prompts.size(), limits.slots);
        Runner& runner = trace || refill ? static_cast<Runner&>(events) : *gpu;
        Engine engine(runner, limits, vocab);
        auto warm = std::span(prompts).first(std::min(prompts.size(), size_t(limits.slots)));
        Schedule startup;
        startup.refill = refill;
        startup.clients = clients;
        startup.limits = limits;
        if (repeat) {
            // Match the full-length warmup used by the Qwen3 streaming client.
            for (int i = 0; i < 2; ++i)
                replay(engine, warm, cap, stops, true, startup, &events);
            for (int i = 0; i < repeat; ++i)
                replay(engine, prompts, cap, stops, false, schedule, &events);
            return;
        }
        replay(engine, warm, std::min(cap, 64), stops, true, startup, &events);
        if (!pairs) {
            events.admitted.clear();
            replay(engine, prompts, cap, stops, false, schedule, &events);
            return;
        }
        // Warm both paths. For large corpora bound closed-loop warmup.
        for (int round = refill ? -1 : -2; round < pairs; ++round) {
            for (int which = 0; which < 2; ++which) {
                schedule.round = round;
                bool control = (round % 2 != 0) != bool(which);
                schedule.callback = !refill && control;
                schedule.waves = refill && control;
                events.admitted.clear();
                auto subset = std::span(prompts);
                if (round < 0 && refill && subset.size() > 32) subset = subset.first(32);
                replay(engine, subset, cap, stops, round < 0, schedule, &events);
            }
        }
    };
    if (q35) {
#ifdef FLASH_EXEC_QWEN35
        int draft = argc - pos > 3 ? bench::integer(argv[pos + 3], 0) : qwen35::vocabulary_size;
        qwen35::Options opts;
        opts.mtp = draft != 0;
        if (opts.mtp) opts.draft_vocab = draft;
        run(qwen35::make_runner(model, limits, opts), qwen35::vocabulary_size, {248046, 248044}, draft);
#else
        throw std::runtime_error("Qwen3.5 requires a CUDA build with FLASH_EXEC_BUILD_QWEN35");
#endif
    } else {
        run(qwen::make_runner(qwen::Weights(model), limits), 151936, {151645, 151643});
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
