// A real heterogeneous join. Both branches are lazy and produce their own
// readiness signals. The caller owns the graph and the current CUDA context.
#include "flash/engine.hpp"
#include "flash/graph.hpp"
#include "flash/progress.hpp"
#include "flash/models/qwen3/green.hpp"
#include <exec/finally.hpp>
#include <exec/repeat_n.hpp>
#include <array>
#include <chrono>
#include <cstdio>
#include <future>

namespace {
using namespace flash;
using Clock = std::chrono::steady_clock;
constexpr int batch = 8;

struct Context {
    qwen::Weights weights;
    Limits limits{batch, 2048, 8192};
    qwen::Placement placement{};
    CUstream full_image{};
    CUgraphExec full_step{}, full_end{};
    std::unique_ptr<Runner> runner;
    Engine engine;

    Context(const char* file, CUstream stream)
        : weights(file),
          runner(qwen::on_stream(weights, limits, qwen::Path::sender, stream, placement)),
          engine(*runner, limits, weights.shape.vocab) {}
};

using qwen::Lanes;

// Optional, borrowed for a single run. Text and image write disjoint fields.
// All clocks are host observations relative to Trial::start, in milliseconds.
struct Chunk {
    int required, observed;
    double waiting, submitted, completed;
};
struct Profile {
    size_t capacity;
    Chunk* chunks;
    size_t sender_bytes, operation_bytes;
    double saved[batch], text_done;
};

struct Trial {
    Context& ctx;
    graph::Driver& driver;
    int chunk;
    const int* ids;
    int prompt, outputs;
    int* tokens;
    double* times;
    Clock::time_point start;
    int finished = 0;
    double image_ms = 0;
    std::array<int, batch> counts{};
    Milestones gates{};
    int delivered_tokens = 0;
    int policy = 0;
    bool elastic = false;
    std::atomic<bool> text_done{false};
    int full_image_steps = 0;
    Profile* profile = nullptr;

    double elapsed() const {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    auto generation(int index) {
        auto* p = ids + index * prompt;
        Request request{Tokens(p, p + prompt), outputs, -1, {}, [this, index](int) {
                            times[index * outputs + counts[index]++] = elapsed();
                            if (policy && ++delivered_tokens % batch == 0)
                                gates.publish(*std::min_element(counts.begin(), counts.end()));
                        }};
        return ctx.engine.generate(std::move(request)) | ex::then([this, index](Tokens result) {
                   if (int(result.size()) != outputs) throw std::runtime_error("incomplete generation");
                   std::copy(result.begin(), result.end(), tokens + index * outputs);
                   if (profile) profile->saved[index] = elapsed();
               });
    }
    template <size_t... I> auto text(std::index_sequence<I...>) {
        return ex::when_all(generation(int(I))...);
    }
    graph::Request next(int observed = 0) {
        // The preceding image event has already completed on this thread.
        // The alternate graphs address the same latent, index and output.
        if (elastic && finished && driver.stream != ctx.full_image &&
            text_done.load(std::memory_order_acquire)) {
            driver.stream = ctx.full_image;
            driver.step = ctx.full_step;
            driver.epilogue = ctx.full_end;
            full_image_steps = driver.steps - finished;
        }
        if (profile) {
            auto& record = profile->chunks[finished / chunk];
            record.observed = observed;
            record.submitted = elapsed();
            if (!policy) record.waiting = record.submitted;
        }
        return {finished, std::min(driver.steps, finished + chunk)};
    }
    void delivered(int through) {
        if (profile) profile->chunks[finished / chunk].completed = elapsed();
        finished = through;
        if (finished == driver.steps) {
            image_ms = elapsed();
            if (elastic) ctx.placement.full.store(true, std::memory_order_release);
        }
    }
    auto diffusion(graph::Queue& q) {
        int iterations = (driver.steps + chunk - 1) / chunk;
        return ex::just() | ex::let_value([this, &q] { return q.step(0, next()); }) |
               ex::then([this](int through) { delivered(through); }) | exec::repeat_n(iterations);
    }
    auto gated_diffusion(graph::Queue& q) {
        int iterations = (driver.steps + chunk - 1) / chunk;
        // Submit on the image thread only after a token milestone. The
        // paced variant spreads denoising over the requested generation.
        return ex::just() | ex::let_value([this] {
                   int offset = policy == 2 ? finished * (outputs - 1) / driver.steps : 0;
                   if (profile) {
                       auto& record = profile->chunks[finished / chunk];
                       record.required = 1 + offset;
                       record.waiting = elapsed();
                   }
                   return gates.after(1 + offset);
               }) |
               ex::let_value([this, &q](int observed) { return q.step(0, next(observed)); }) |
               ex::then([this](int through) { delivered(through); }) | exec::repeat_n(iterations);
    }
    void manual_image(bool already_started) {
        while (finished < driver.steps) {
            if (!already_started) driver.launch(0, next());
            std::optional<int> completed;
            while (!(completed = driver.poll(0)))
                std::this_thread::yield();
            delivered(*completed);
            already_started = false;
        }
    }
    // 0 text alone, 1 image alone, 2 serial, 3 manual overlap, 4 composed,
    // 5 gate on first token, 6 pace with subsequent tokens, 7 gate and
    // release the partition. 8, 9 and 10 are full-device controls for
    // first-token gating, text alone and serial execution, respectively.
    // Manual overlap uses the same group of text senders and graph chunks.
    // Only the join and diffusion driver change.
    void run(int mode) {
        ctx.placement.full.store(mode >= 8, std::memory_order_release);
        ctx.placement.full_decode_batches = 0;
        elastic = mode == 7;
        if (mode >= 7 && (!ctx.full_image || !ctx.full_step || !ctx.full_end))
            throw std::invalid_argument("missing full-device graphs");
        if (mode == 7 || mode == 8) mode = 5;
        if (mode == 9) mode = 0;
        if (mode == 10) mode = 2;
        graph::check(cuEventCreate(&driver.ready[0], CU_EVENT_DISABLE_TIMING));
        policy = mode >= 5 ? mode - 4 : 0;
        start = Clock::now();
        if (mode == 1) {
            manual_image(false);
            return;
        }
        std::promise<void> done;
        auto result = done.get_future();
        // Start the text children in one turn of the batch planner. The
        // image branch still starts and polls on the CUDA context owner.
        auto llm = ex::starts_on(ctx.engine.get_scheduler(), text(std::make_index_sequence<batch>{}));
        if (mode >= 4) {
            graph::Queue queue(driver);
            auto join = [&](auto work) {
                auto op = ex::connect(std::move(work), Joined{&done});
                if (profile) {
                    profile->sender_bytes = sizeof(work);
                    profile->operation_bytes = sizeof(op);
                }
                ex::start(op);
                while (finished != driver.steps &&
                       result.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                    if (policy) gates.poll();
                    queue.poll(0);
                    std::this_thread::yield();
                }
                result.get();
            };
            if (policy) {
                auto cleanup = ex::just() | ex::then([this]() noexcept {
                                   if (elastic) text_done.store(true, std::memory_order_release);
                                   if (profile) profile->text_done = elapsed();
                                   gates.finish();
                               });
                join(ex::when_all(exec::finally(std::move(llm), std::move(cleanup)),
                                  gated_diffusion(queue)));
            } else
                join(ex::when_all(std::move(llm), diffusion(queue)));
        } else {
            auto op = ex::connect(std::move(llm), Joined{&done});
            // Start graphics before text admission in both overlapping arms.
            if (mode == 3) driver.launch(0, next());
            ex::start(op);
            try {
                if (mode == 3) manual_image(true);
            } catch (...) {
                result.wait(); // operation state owns in-flight text requests
                throw;
            }
            result.get();
            if (mode == 2) manual_image(false);
        }
    }
};
} // namespace

extern "C" void* flash_lanes(int image_sms, CUstream* streams, int* observed, char* error,
                             size_t size) noexcept {
    try {
        auto lanes = std::make_unique<Lanes>();
        lanes->setup(image_sms, observed, std::getenv("FLASH_LOOPS") || std::getenv("FLASH_LOOP_ONLY"));
        std::copy_n(lanes->streams, 2, streams);
        return lanes.release();
    } catch (const std::exception& e) {
        std::snprintf(error, size, "%s", e.what());
        return nullptr;
    }
}

extern "C" void flash_lanes_close(Lanes* lanes) noexcept {
    delete lanes;
}

extern "C" void* flash_pair_init(const char* weights, CUstream stream, char* error,
                                 size_t size) noexcept {
    try {
        return new Context(weights, stream);
    } catch (const std::exception& e) {
        std::snprintf(error, size, "%s", e.what());
        return nullptr;
    }
}

extern "C" void flash_pair_close(Context* ctx) noexcept {
    delete ctx;
}

extern "C" void flash_pair_fallback(Context* ctx, CUstream stream, CUgraphExec step,
                                    CUgraphExec end) noexcept {
    ctx->full_image = stream;
    ctx->full_step = step;
    ctx->full_end = end;
}

extern "C" int flash_pair_inspect(Context* ctx, CUstream stream, CUgraphExec init, CUgraphExec step,
                                  CUgraphExec end, int steps, int mode, int chunk, const int* ids,
                                  int prompt, int outputs, int* tokens, double* times, double* stats,
                                  char* error, size_t size, Profile* profile) noexcept {
    try {
        if (!ctx || !init || !step || !end || mode < 0 || mode > 10 || chunk <= 0 || chunk > steps ||
            steps > 1000 || prompt <= 0 || outputs <= 0 || prompt > 2048 || outputs > 2048 - prompt)
            throw std::invalid_argument("invalid paired workload");
        if (profile) {
            const auto count = size_t((steps + chunk - 1) / chunk);
            if (mode < 4 || mode > 6 || !profile->chunks || profile->capacity < count)
                throw std::invalid_argument("invalid sender profile");
            std::fill_n(profile->chunks, count, Chunk{});
            profile->text_done = 0;
        }
        graph::Driver driver{stream, init, step, end, steps};
        Trial t{*ctx, driver, chunk, ids, prompt, outputs, tokens, times, {}};
        t.profile = profile;
        t.run(mode);
        stats[0] = t.elapsed();
        stats[1] = t.image_ms;
        if (mode >= 7) {
            stats[2] = ctx->placement.full_decode_batches;
            stats[3] = t.full_image_steps;
        }
        return 0;
    } catch (const std::exception& e) {
        cuStreamSynchronize(stream);
        if (ctx && ctx->full_image) cuStreamSynchronize(ctx->full_image);
        std::snprintf(error, size, "%s", e.what());
        return -1;
    }
}

extern "C" int flash_pair_run(Context* ctx, CUstream stream, CUgraphExec init, CUgraphExec step,
                              CUgraphExec end, int steps, int mode, int chunk, const int* ids,
                              int prompt, int outputs, int* tokens, double* times, double* stats,
                              char* error, size_t size) noexcept {
    return flash_pair_inspect(ctx, stream, init, step, end, steps, mode, chunk, ids, prompt, outputs,
                              tokens, times, stats, error, size, nullptr);
}
