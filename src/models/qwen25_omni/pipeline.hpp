#pragma once
#include "flash/progress.hpp"
#include <exec/variant_sender.hpp>
#include <algorithm>
#include <span>

namespace flash::qwen25_omni {
enum class Schedule : int { serial, overlap, text_first };

struct Limits {
    int text, codes, first_window, window;

    void validate() const {
        if (text < 2 || text > 32768 || codes < 2 || codes > 32768 || first_window < 8 ||
            first_window > window || window > 32768)
            throw std::invalid_argument("invalid Omni decode limits or audio window");
    }
};

// Decode [begin,end) with context, publish [first,last) once. All offsets
// count speech codes. The final window can slide left to avoid right padding.
struct Window {
    int begin, end, first, last, width;
    bool final;
};

struct Denoise {
    Window window;
    bool begin, end;
};

// Each branch can await a different GPU completion. Only counts cross
// the host boundary between stages. Embeddings and codes stay on device.
template <class Decoder, class Renderer, class Sink> class Pipeline {
    Limits limits_;
    std::span<const int> wider_;
    bool talker_done_ = false;
    FrameQueue<Decoder, int, int> thinker_, talker_;
    Renderer& waveform_;
    FrameQueue<Renderer, Denoise, std::span<float>> renderer_;
    Milestones features_, codes_;
    Sink& sink_;

    ex::task<void> think() {
        auto stop = co_await ex::read_env(ex::get_stop_token);
        for (int i = 0; i < limits_.text; ++i) {
            if (stop.stop_requested()) co_return;
            int id = co_await thinker_.step(0, i);
            if (stop.stop_requested()) co_return;
            // Prefill predicts the first ID. The next forward pass produces
            // its hidden state, including when that pass also predicts EOS.
            if (i) features_.publish(i);
            if (id == 151645) {
                if (!i) throw std::runtime_error("empty Thinker reply");
                co_return;
            }
            sink_.text(id);
        }
        throw std::runtime_error("Thinker reached the text limit before EOS");
    }

    ex::task<void> talk() {
        auto stop = co_await ex::read_env(ex::get_stop_token);
        bool tail = false;
        for (int i = 0; i < limits_.codes; ++i) {
            // After the final hidden state, the Talker consumes one text
            // EOS embedding and then padding for the rest of the utterance.
            if (!tail) tail = (co_await features_.after_or_end(i + 1)) <= i;
            if (stop.stop_requested()) co_return;
            int id = co_await talker_.step(0, i);
            if (stop.stop_requested()) co_return;
            if (id == 8292 || id == 8294) {
                if (!i) throw std::runtime_error("empty Talker reply");
                talker_done_ = true;
                co_return;
            }
            if (id < 0 || id >= 8193) throw std::runtime_error("invalid Talker speech code");
            codes_.publish(i + 1);
        }
        throw std::runtime_error("Talker reached the speech limit before EOS");
    }

    // Use a wider graph only when all its codes are ready. Before EOS
    // it also needs one code of lookahead. At EOS we can slide left.
    int next_width(int begin, int count) const noexcept {
        const int available = count - begin;
        int width = limits_.window;
        for (int candidate : wider_) {
            if (available <= width || candidate > count) break;
            if (!talker_done_ && available <= candidate) break;
            width = candidate;
        }
        return width;
    }

    ex::task<void> render() {
        auto stop = co_await ex::read_env(ex::get_stop_token);
        // A conditional graph can observe stop while this task is suspended.
        // Keep the registration alive until the last launch has retired.
        auto cancel = [this]() noexcept { waveform_.cancel(); };
        ex::stop_callback_for_t<decltype(stop), decltype(cancel)> forward(stop, cancel);
        int first = 0;
        for (;;) {
            // A short first window gets playback started. Larger subsequent
            // windows amortize the diffusion work over more new samples.
            const int minimum = first ? limits_.window : limits_.first_window;
            const int context = minimum / 4;
            int begin = std::max(0, first - context);
            // One extra code distinguishes an exact final window from a
            // nonterminal one. Otherwise the tail would need a second render.
            int count = co_await codes_.after_or_end(begin + minimum + 1);
            if (stop.stop_requested()) co_return;
            const int width = first ? next_width(begin, count) : minimum;
            bool final = count <= begin + width;
            if (final) begin = std::max(0, count - width);
            int end = final ? count : begin + width;
            Window window{begin, end, first, final ? end : end - context, width, final};
            // Await one submission at a time. This can be one RK4 step
            // or a graph that runs the whole window on the device.
            const int steps = waveform_.steps(window);
            for (int i = 0; i < steps; ++i) {
                Denoise step{window, i == 0, i + 1 == steps};
                auto samples = co_await renderer_.step(0, step);
                if (stop.stop_requested()) co_return;
                if (step.end) co_await sink_.audio(window, samples);
            }
            if (final) co_return;
            first = window.last;
        }
    }

  public:
    Pipeline(Limits limits, Decoder& thinker, Decoder& talker, Renderer& renderer, Sink& sink,
             std::span<const int> wider = {})
        : limits_(limits), wider_(wider), thinker_(thinker), talker_(talker), waveform_(renderer),
          renderer_(renderer), sink_(sink) {
        limits_.validate();
    }

    auto stream() {
        return ex::when_all(until_finished(features_, think()), until_finished(codes_, talk()),
                            render());
    }

    // Leave the GPU to the Thinker until the text reply is complete.
    // The waveform decoder can still consume partial speech.
    auto text_first() {
        return until_finished(features_, think()) |
               ex::let_value([this] { return ex::when_all(until_finished(codes_, talk()), render()); });
    }

    // Control for the overlap experiment. Only the launch dependencies change.
    auto serial() {
        return until_finished(features_, think()) |
               ex::let_value([this] { return until_finished(codes_, talk()); }) |
               ex::let_value([this] { return render(); });
    }

    auto select(Schedule schedule) {
        using Reply =
            exec::variant_sender<decltype(stream()), decltype(text_first()), decltype(serial())>;
        switch (schedule) {
        case Schedule::serial:
            return Reply{serial()};
        case Schedule::overlap:
            return Reply{stream()};
        case Schedule::text_first:
            return Reply{text_first()};
        default:
            throw std::invalid_argument("unknown Omni schedule");
        }
    }

    void poll() noexcept {
        thinker_.poll(0);
        talker_.poll(0);
        renderer_.poll(0);
        // A completed consumer may now await an already available prefix.
        // Deliver it before sleeping for another GPU event.
        features_.poll();
        codes_.poll();
    }

    template <class Wait = NoPoll> void run(Schedule schedule, Wait wait = {}) {
        static_assert(std::is_nothrow_invocable_v<Wait&>);
        try {
            drive_until_complete(ex::starts_on(ex::inline_scheduler{}, select(schedule)),
                                 [this, &wait]() noexcept {
                                     wait();
                                     poll();
                                 });
        } catch (...) {
            auto error = std::current_exception();
            thinker_.shutdown(error);
            talker_.shutdown(error);
            renderer_.shutdown(error);
            throw;
        }
    }
};
} // namespace flash::qwen25_omni
