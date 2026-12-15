#pragma once
#include "flash/frames.hpp"

namespace flash {

namespace detail {
struct VerificationJoin {
    Completion<> updated;
    bool done = false;
    auto join(auto publish) { return ex::when_all(std::move(publish), updated.wait()); }
    void complete() noexcept { done = true; }
    bool poll(Verification& verifier, int id) {
        if (updated.pending() && verifier.state_ready(id)) updated.deliver();
        return done;
    }
    void stop(std::exception_ptr e) noexcept { updated.fail(e); }
};
} // namespace detail

// A verification has two independent completion signals. The host can
// deliver tokens, check stop IDs and schedule more work after the first.
// Recycling a frame or a request slot requires both.
template <class Sink, class Join = detail::VerificationJoin> class VerificationWindow {
    struct Frame {
        VerificationWindow& owner;
        int id;
        Batch batch;
        bool gate, checked = false;
        Join state;
        std::exception_ptr error;

        void publish(Samples ids) {
            auto accepted = owner.verifier_.accepted(id);
            const int width = owner.verifier_.width();
            if (accepted.size() != batch.select.size() || ids.size() != accepted.size() * width)
                throw std::runtime_error("invalid verification shape");
            for (int count : accepted)
                if (count < 1 || count > width) throw std::runtime_error("invalid verification length");
            owner.sink_.publish(batch, ids, accepted, width);
            checked = true;
        }

        struct Finish {
            using receiver_concept = ex::receiver_tag;
            Frame& frame;
            void set_value() noexcept { frame.state.complete(); }
            void set_error(std::exception_ptr e) noexcept { frame.error = e; }
            void set_stopped() noexcept { frame.error = std::make_exception_ptr(std::exception{}); }
        };

        static auto operation(Frame& f) {
            // Starting the ordinary frame sender queues both device branches.
            // Surface launch and readback failures even if state never arrives.
            auto publish =
                f.owner.readbacks_.step(f.id, f.batch) |
                ex::then([&f](Samples ids) { f.publish(ids); }) |
                ex::upon_error([&f](std::exception_ptr e) noexcept { f.error = std::move(e); });
            return f.state.join(std::move(publish));
        }
        decltype(ex::connect(operation(std::declval<Frame&>()), std::declval<Finish>())) op;
        Frame(VerificationWindow& w, int i, Batch b, bool wait)
            : owner(w), id(i), batch(b), gate(wait), op(ex::connect(operation(*this), Finish{*this})) {}
        void start() {
            ex::start(op);
            if (error) std::rethrow_exception(error);
        }
        bool poll() {
            owner.readbacks_.poll(id);
            if (error) std::rethrow_exception(error);
            return state.poll(owner.verifier_, id);
        }
    };

    Frames readbacks_;
    Verification& verifier_;
    Sink& sink_;
    int depth_, oldest_ = 0, count_ = 0;
    std::optional<Frame> active_[max_frames];

  public:
    VerificationWindow(Runner& r, Verification& v, Sink& sink, int depth)
        : readbacks_(r), verifier_(v), sink_(sink), depth_(depth) {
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
        auto& f = active_[id].emplace(*this, id, batch, gate);
        ++count_;
        f.start();
    }
    bool poll() {
        if (empty()) return false;
        auto& f = active_[oldest_];
        if (!f->poll()) return false;
        sink_.retire_leases(f->batch);
        f.reset();
        oldest_ = (oldest_ + 1) % depth_;
        --count_;
        return true;
    }
    void shutdown(std::exception_ptr reason) noexcept {
        if (!reason && count_) reason = std::make_exception_ptr(std::exception{});
        readbacks_.shutdown(reason);
        for (auto& frame : active_) {
            if (frame) frame->state.stop(reason);
            frame.reset();
        }
        count_ = 0;
    }
};
} // namespace flash
