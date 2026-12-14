// Replay already tokenized requests through a fixed number of concurrent clients.
// File I/O, model loading and warmup are outside the timed interval.
#include "flash/continuous.hpp"
#include "flash/inference.hpp"
#include "prompts.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>

namespace {
using namespace flash;
using Clock = std::chrono::steady_clock;
constexpr Limits limits{8, 1020, 1024};

struct Answer {
    Tokens ids;
    std::vector<long long> times;
    long long begin, end;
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

void replay(Engine& engine, std::span<const Tokens> prompts, int cap, const Tokens& stops, bool warm) {
    std::vector<Answer> answers(prompts.size());
    for (auto& answer : answers)
        answer.times.reserve(cap);
    Clock::time_point start;
    auto now = [&] {
        return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
    };
    auto requests = generate_n<limits.slots>(
        engine.get_scheduler(), prompts.size(),
        [&](size_t i) {
            answers[i].begin = now();
            return Request{prompts[i], cap, -1, {}, [&, i](int) {answers[i].times.push_back(now()); },
                           stops};
        },
        [&](size_t i, Tokens ids) {
            answers[i].end = now();
            answers[i].ids = std::move(ids);
        });
    start = Clock::now();
    auto result = ex::sync_wait(std::move(requests));
    auto seconds = std::chrono::duration<double>(Clock::now() - start).count();
    if (!result) throw std::runtime_error("stopped");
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
              << ",\"slots\":" << limits.slots << ",\"sender_bytes\":" << sizeof(requests) << "}\n";
    for (auto& a : answers) {
        std::cout << "{\"start_us\":" << a.begin << ",\"end_us\":" << a.end << ",\"ids\":";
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
    bool q35 = pos < argc && std::string_view(argv[pos]) == "--qwen35";
    if (q35) ++pos;
    if (argc - pos < 2 || argc - pos > (q35 ? 4 : 3)) {
        std::cerr
            << "usage: bench-replay [--qwen35] MODEL.fxq PROMPTS.ids [MAX_TOKENS [DRAFT_VOCAB]]\n";
        return 2;
    }
    const char* model = argv[pos];
    const int cap = argc - pos > 2 ? bench::integer(argv[pos + 2]) : 512;
    if (cap > limits.context) throw std::invalid_argument("output exceeds context");
    auto run = [&](Engine engine, int vocab, Tokens stops) {
        auto prompts = bench::prompts(argv[pos + 1], vocab, limits.context + 1 - cap);
        auto warm = std::span(prompts).first(std::min(prompts.size(), size_t(limits.slots)));
        replay(engine, warm, std::min(cap, 64), stops, true);
        replay(engine, prompts, cap, stops, false);
    };
    if (q35) {
#ifdef FLASH_EXEC_QWEN35
        int draft = argc - pos > 3 ? bench::integer(argv[pos + 3], 0) : qwen35::vocabulary_size;
        qwen35::Options opts;
        opts.mtp = draft != 0;
        if (opts.mtp) opts.draft_vocab = draft;
        run(qwen35::load(model, limits, opts), qwen35::vocabulary_size, {248046, 248044});
#else
        throw std::runtime_error("Qwen3.5 requires a CUDA build with FLASH_EXEC_BUILD_QWEN35");
#endif
    } else {
        run(qwen::load(model, limits), 151936, {151645, 151643});
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
