#pragma once
#include "flash/frames.hpp"

namespace flash {

// A verification has two independent completion signals. The host can
// deliver tokens, check stop IDs and schedule more work after the first.
// Recycling a frame or a request slot requires both.
template <class Sink> class VerificationWindow {
    struct Source {
        Runner& runner;
        Verification& verifier;
        int frame;
        void launch(int, Batch) noexcept {} // both events are armed by the one GPU launch
        std::optional<Samples> poll(int branch) {
            if (branch == 0) return runner.poll(frame);
            if (verifier.state_ready(frame)) return Samples{};
            return std::nullopt;
        }
        void drain() noexcept {} // the window drains the shared runner once
    };

    struct Frame {
        Source source;
        Sink& sink;
        Batch batch;
        bool gate, checked = false, safe = false;
        std::exception_ptr error;

        void publish(Samples ids) {
            auto accepted = source.verifier.accepted(source.frame);
            const int width = source.verifier.width();
            if (accepted.size() != batch.select.size() || ids.size() != accepted.size() * width)
                throw std::runtime_error("invalid verification shape");
            for (int count : accepted)
                if (count < 1 || count > width) throw std::runtime_error("invalid verification length");
            sink.publish(batch, ids, accepted, width);
            checked = true;
        }

#if !defined(FLASH_DIRECT) && !defined(FLASH_EXEC_MANUAL_VERIFICATION)
        FrameQueue<Source, Batch, Samples> events{source};
        struct Finish {
            using receiver_concept = ex::receiver_tag;
            Frame& frame;
            void set_value() noexcept { frame.safe = true; }
            void set_error(std::exception_ptr e) noexcept { frame.error = e; }
            void set_stopped() noexcept { frame.error = std::make_exception_ptr(std::exception{}); }
        };

        static auto operation(Frame& f) {
            return ex::just() | ex::let_value([&f] {
                       f.source.runner.launch(f.source.frame, f.batch);
                       // Record a failure on either branch immediately. Waiting for
                       // when_all to report it could hang on a broken device. The
                       // worker drains the runner before completing the other branch.
                       auto failed = [&f](std::exception_ptr e) noexcept {
                           if (!f.error) f.error = std::move(e);
                       };
                       auto readback = f.events.step(0, f.batch) |
                                       ex::then([&f](Samples ids) { f.publish(ids); }) |
                                       ex::upon_error(failed);
                       auto state = f.events.step(1, f.batch) | ex::then([](Samples) {}) |
                                    ex::upon_error(failed);
                       return ex::when_all(std::move(readback), std::move(state));
                   });
        }
        decltype(ex::connect(operation(std::declval<Frame&>()), std::declval<Finish>())) op;
        Frame(Source s, Sink& listener, Batch b, bool wait)
            : source(s), sink(listener), batch(b), gate(wait),
              op(ex::connect(operation(*this), Finish{*this})) {}
        void start() {
            ex::start(op);
            if (error) std::rethrow_exception(error);
        }
        void poll() {
            events.poll(0);
            if (!error) events.poll(1);
            if (error) std::rethrow_exception(error);
        }
        void stop(std::exception_ptr e) noexcept { events.shutdown(e); }
#else
        bool state = false;
        Frame(Source s, Sink& listener, Batch b, bool wait)
            : source(s), sink(listener), batch(b), gate(wait) {}
        void start() { source.runner.launch(source.frame, batch); }
        void poll() {
            if (!checked)
                if (auto ids = source.poll(0)) publish(*ids);
            if (!state) state = source.poll(1).has_value();
            safe = state && checked;
        }
        void stop(std::exception_ptr) noexcept {}
#endif
    };

    Runner& runner_;
    Verification& verifier_;
    Sink& sink_;
    int depth_, oldest_ = 0, count_ = 0;
    std::optional<Frame> active_[max_frames];

  public:
    VerificationWindow(Runner& r, Verification& v, Sink& sink, int depth)
        : runner_(r), verifier_(v), sink_(sink), depth_(depth) {
        if (depth < 1 || depth > max_frames) throw std::invalid_argument("invalid frame depth");
        if (v.width() < 1) throw std::invalid_argument("invalid verifier width");
    }
    bool empty() const noexcept { return count_ == 0; }
    int next() const noexcept { return (oldest_ + count_) % depth_; }
    bool full() const noexcept {
        if (count_ == depth_) return true;
        if (empty()) return false;
        auto& newest = *active_[(oldest_ + count_ - 1) % depth_];
        return newest.gate && !newest.checked;
    }
    void submit(Batch batch) {
        int id = next();
        bool gate = verifier_.check_before_launch() && sink_.may_finish(batch, verifier_.width());
        auto& f = active_[id].emplace(Source{runner_, verifier_, id}, sink_, batch, gate);
        ++count_;
        f.start();
    }
    bool poll() {
        if (empty()) return false;
        auto& f = active_[oldest_];
        f->poll();
        if (!f->safe) return false;
        sink_.retire_leases(f->batch);
        f.reset();
        oldest_ = (oldest_ + 1) % depth_;
        --count_;
        return true;
    }
    void shutdown(std::exception_ptr reason) noexcept {
        runner_.drain();
        if (!reason && count_) reason = std::make_exception_ptr(std::exception{});
        for (auto& frame : active_) {
            if (frame) frame->stop(reason);
            frame.reset();
        }
        count_ = 0;
    }
};
} // namespace flash
