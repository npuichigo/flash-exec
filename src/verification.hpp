#pragma once
#include "flash/batch.hpp"
#include "flash/detail/completion.hpp"

namespace flash {

// A verification has two independent completion signals. The host can
// deliver tokens, check stop IDs and schedule more work after the first.
// Recycling a frame or a request slot requires both.
template <class Sink> class VerificationWindow {
    struct Frame {
        Runner& runner;
        Verification& verifier;
        int id;
        Sink& sink;
        Batch batch;
        bool gate, checked = false, safe = false;
        std::exception_ptr error;

        void publish(Samples ids) {
            auto accepted = verifier.accepted(id);
            const int width = verifier.width();
            if (accepted.size() != batch.select.size() || ids.size() != accepted.size() * width)
                throw std::runtime_error("invalid verification shape");
            for (int count : accepted)
                if (count < 1 || count > width) throw std::runtime_error("invalid verification length");
            sink.publish(batch, ids, accepted, width);
            checked = true;
        }

#if !defined(FLASH_DIRECT) && !defined(FLASH_EXEC_MANUAL_VERIFICATION)
        detail::Completion<Samples> readback;
        detail::Completion<> updated;
        struct Finish {
            using receiver_concept = ex::receiver_tag;
            Frame& frame;
            void set_value() noexcept { frame.safe = true; }
            void set_error(std::exception_ptr e) noexcept { frame.error = e; }
            void set_stopped() noexcept { frame.error = std::make_exception_ptr(std::exception{}); }
        };

        static auto operation(Frame& f) {
            return ex::just() | ex::let_value([&f] {
                       f.runner.launch(f.id, f.batch);
                       // A malformed result must fail immediately, even if the
                       // device never signals the other event.
                       auto publish = f.readback.wait() |
                                      ex::then([&f](Samples ids) { f.publish(ids); }) |
                                      ex::upon_error([&f](std::exception_ptr e) noexcept {
                                          f.error = std::move(e);
                                      });
                       return ex::when_all(std::move(publish), f.updated.wait());
                   });
        }
        decltype(ex::connect(operation(std::declval<Frame&>()), std::declval<Finish>())) op;
        Frame(Runner& r, Verification& v, int i, Sink& listener, Batch b, bool wait)
            : runner(r), verifier(v), id(i), sink(listener), batch(b), gate(wait),
              op(ex::connect(operation(*this), Finish{*this})) {}
        void start() {
            ex::start(op);
            if (error) std::rethrow_exception(error);
        }
        void poll() {
            if (readback.pending())
                if (auto ids = runner.poll(id)) readback.deliver(*ids);
            if (error) std::rethrow_exception(error);
            if (updated.pending() && verifier.state_ready(id)) updated.deliver();
        }
        void stop(std::exception_ptr e) noexcept {
            readback.fail(e);
            updated.fail(e);
        }
#else
        bool state = false;
        Frame(Runner& r, Verification& v, int i, Sink& listener, Batch b, bool wait)
            : runner(r), verifier(v), id(i), sink(listener), batch(b), gate(wait) {}
        void start() { runner.launch(id, batch); }
        void poll() {
            if (!checked)
                if (auto ids = runner.poll(id)) publish(*ids);
            if (!state) state = verifier.state_ready(id);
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
        auto& f = active_[id].emplace(runner_, verifier_, id, sink_, batch, gate);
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
