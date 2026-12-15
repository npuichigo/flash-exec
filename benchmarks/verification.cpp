// Native fixed and stop-aware MTP measurements. The slowest first token,
// the joined result and the last device lease have distinct timestamps.
#include "flash/models/qwen35.hpp"
#include <array>
#include "prompts.hpp"
#include "manual_join.hpp"
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <semaphore>

namespace {
using namespace flash;
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;
using Prompts = std::vector<Tokens>;
constexpr Limits limits{8, 512, 1024};
constexpr int eos = 248046, end_of_text = 248044;
#ifdef FLASH_EXEC_MANUAL_VERIFICATION
constexpr bool manual_default = true;
#else
constexpr bool manual_default = false;
#endif

// The separate prompt runner produces one initial token per request. Count
// decode work on the parent, including any block that arrived after a stop.
struct Meter final : bench::JoinControl {
    Runner& model;
    int remaining{}, launches{}, rows{}, accepted{}, rejected{};
    Clock::time_point recycled;
    std::binary_semaphore released{0};
    Meter(Runner& gpu, bool control) : model(gpu) {
        manual = control;
        if (!gpu.prompt_runner()) throw std::invalid_argument("need a separate prompt runner");
    }
    void reset(int size) {
        remaining = size;
        launches = rows = accepted = rejected = 0;
    }
    bool reserve(int i, int n) override { return model.reserve(i, n); }
    void release(int i) noexcept override {
        model.release(i);
        if (!--remaining) {
            recycled = Clock::now();
            released.release();
        }
    }
    Runner* prompt_runner() noexcept override { return model.prompt_runner(); }
    bool pack_prompts() const noexcept override { return model.pack_prompts(); }
    Verification* verification() noexcept override { return model.verification(); }
    void launch(int frame, Batch batch) override {
        model.launch(frame, batch);
        ++launches;
        rows += int(batch.select.size());
    }
    std::optional<Samples> poll(int frame) override {
        auto ids = model.poll(frame);
        if (ids && verification()) {
            for (int n : verification()->accepted(frame)) {
                if (n == 2)
                    ++accepted;
                else if (n == 1)
                    ++rejected;
            }
        }
        return ids;
    }
    void drain() noexcept override { model.drain(); }
};

struct Config {
    const char* name;
    qwen35::Options options;
    std::unique_ptr<Runner> model;
    Meter meter;
    Engine engine;

    Config(const char* path, const char* label, qwen35::Options opts, bool manual = manual_default)
        : name(label), options(opts), model(qwen35::make_runner(path, limits, opts)),
          meter(*model, manual), engine(meter, limits, qwen35::vocabulary_size) {
        if (opts.mtp && meter.selected != manual)
            throw std::logic_error("engine did not select the requested join");
    }
};

enum Case { fixed1, fixed8, short1, short8, mixed };
constexpr const char* names[] = {"fixed1", "fixed8", "short1", "short8", "mixed"};

struct Trial {
    const Prompts& prompts;
    Case kind;
    int index;
    int cap = kind == short1 || kind == short8 ? 24 : 128;
    bool stop = kind != fixed1 && kind != fixed8;
    int inputs{};
    Clock::time_point begin, first, end;
    std::array<Tokens, limits.slots> replies;

    auto request(Engine& engine, size_t i) {
        constexpr int blend[]{0, 2, 4, 6, 8, 9, 10, 11};
        int j = kind == mixed ? blend[i] : kind == fixed1 || kind == short1 ? index : int(i);
        if (kind == short1 || kind == short8) j += 8;
        inputs += int(prompts[j].size());
        Request r{prompts[j], cap};
        if (stop) r.stop_ids = {eos, end_of_text};
        r.on_token = [this, seen = false](int) mutable {
            if (!seen) first = Clock::now();
            seen = true;
        };
        return engine.generate(std::move(r)) |
               ex::then([this, i](Tokens ids) { replies[i] = std::move(ids); });
    }

    template <size_t... I> void run(Config& c, std::index_sequence<I...>) {
        c.meter.reset(sizeof...(I));
        auto group = ex::when_all(request(c.engine, I)...);
        auto batch = ex::starts_on(c.engine.get_scheduler(), std::move(group)) |
                     ex::then([this] { end = Clock::now(); });
        begin = Clock::now();
        if (!ex::sync_wait(std::move(batch))) throw std::runtime_error("batch stopped");
        c.meter.released.acquire();
    }

    void measure(Config& c, int round, int position) {
        int size = kind == fixed1 || kind == short1 ? 1 : limits.slots;
        if (size == 1)
            run(c, std::make_index_sequence<1>{});
        else
            run(c, std::make_index_sequence<limits.slots>{});
        std::uint64_t hash = 14695981039346656037ULL;
        auto add = [&](int n) { hash = (hash ^ n) * 1099511628211ULL; };
        int emitted = 0;
        for (int i = 0; i < size; ++i) {
            const auto& ids = replies[i];
            if (ids.empty() || int(ids.size()) > cap ||
                (int(ids.size()) != cap && !(stop && (ids.back() == eos || ids.back() == end_of_text))))
                throw std::runtime_error("invalid reply length");
            emitted += int(ids.size());
            add(int(ids.size()));
            for (int id : ids)
                add(id);
        }
        auto& m = c.meter;
        int discarded = size + m.rows + m.accepted - emitted;
        if (discarded < 0 || (c.options.mtp && m.accepted + m.rejected != m.rows))
            throw std::runtime_error("inconsistent verification counters");
        if (round < 0) return;
        auto ms = [&](auto t) { return Milliseconds(t - begin).count(); };
        std::cout << (m.manual ? "manual" : "sender") << ','
                  << (c.options.mtp ? c.options.draft_vocab : 0) << ',' << round << ',' << position
                  << ',' << c.name << ',' << names[kind] << ',' << size << ',' << inputs << ','
                  << emitted << ',' << ms(first) << ',' << ms(end) << ',' << ms(m.recycled) << ','
                  << m.launches << ',' << m.rows << ',' << m.accepted << ',' << m.rejected << ','
                  << discarded << ',' << hash << '\n';
    }
};

template <size_t N>
void measure(const Prompts& prompts, std::array<Config*, N> variants, int rounds, unsigned seed) {
    constexpr int count = int(N);
    std::array cases{fixed1, fixed8, short1, short8, mixed};
    std::array<std::array<Config*, N>, 5> orders;
    orders.fill(variants);
    std::mt19937 rng(seed);
    std::cout << std::fixed << std::setprecision(6)
              << "join,draft_vocab,round,position,mode,case,requests,inputs,tokens,first_ms,end_ms,"
                 "released_ms,decode_batches,decode_rows,accepted,rejected,discarded,hash\n";
    for (int round = N == 2 ? -8 : -4; round < rounds; ++round) {
        std::shuffle(cases.begin(), cases.end(), rng);
        for (Case kind : cases) {
            auto& order = orders[kind];
            if (round % count == 0) std::shuffle(order.begin(), order.end(), rng);
            for (int pos = 0; pos < count; ++pos) {
                Trial trial{prompts, kind, (round % 8 + 8) % 8};
                trial.measure(*order[(round % count + count + pos) % count], round, pos);
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    bool reverse = argc > 1 && std::string_view(argv[1]) == "--reverse-joins";
    bool paired = reverse || (argc > 1 && std::string_view(argv[1]) == "--compare-joins");
    if (paired) {
        if (!manual_default)
            throw std::invalid_argument("configure with FLASH_EXEC_MANUAL_VERIFICATION=ON");
        ++argv;
        --argc;
    }
    if (argc < 3 || argc > 5) {
        std::cerr << "usage: bench-verify [--compare-joins | --reverse-joins] MODEL.fxq PROMPTS.ids "
                     "[ROUNDS [DRAFT_VOCAB]]\n";
        return 2;
    }
    auto prompts = bench::prompts(argv[2], qwen35::vocabulary_size, limits.context - 128);
    if (prompts.size() != 16) throw std::invalid_argument("expected 16 prompts");
    int rounds = argc > 3 ? bench::integer(argv[3]) : 16;
    int vocab = argc > 4 ? bench::integer(argv[4]) : qwen35::vocabulary_size;
    if (vocab > qwen35::vocabulary_size || vocab % 8)
        throw std::invalid_argument("draft vocabulary must be a multiple of 8 in [8, 248320]");
    if (paired) {
        Config first(argv[1], "mtp", {.draft_vocab = vocab}, reverse);
        Config second(argv[1], "mtp", {.draft_vocab = vocab}, !reverse);
        measure(prompts, std::array{&first, &second}, rounds, reverse ? 1237 : 4097);
        return 0;
    }
    Config ar(argv[1], "ar", {.mtp = false});
    Config mtp(argv[1], "mtp", {.draft_vocab = vocab});
    Config late(argv[1], "late", {.draft_vocab = vocab, .early_readback = false});
    Config ahead(argv[1], "ahead", {.draft_vocab = vocab, .check_before_launch = false});
    measure(prompts, std::array{&ar, &mtp, &late, &ahead}, rounds, 4097);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
