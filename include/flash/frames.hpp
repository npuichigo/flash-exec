#pragma once
#include "batch.hpp"
#include "execution.hpp"
#include <exception>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace flash {

// A single-threaded progress context. Starting a sender enqueues the work.
// poll() also works when an adaptor has wrapped the downstream receiver.
template <class Driver, class Input, class Output> class FrameQueue {
    static_assert(std::is_nothrow_move_constructible_v<Output>);
    struct Pending {
        virtual void deliver(Output) noexcept = 0;
        virtual void fail(std::exception_ptr) noexcept = 0;
    };
    Driver& runner_;
    Pending* pending_[max_frames]{};
    bool closed_ = false;

    template <class R> struct Operation final : Pending {
#ifndef FLASH_DIRECT
        using operation_state_concept = ex::operation_state_tag;
#endif
        FrameQueue& owner;
        int id;
        Input batch;
        R receiver;
        Operation(FrameQueue& f, int i, Input b, R r)
            : owner(f), id(i), batch(b), receiver(std::move(r)) {}
        Operation(Operation&&) = delete;
        void start() noexcept {
            try {
                if (owner.closed_) throw std::logic_error("frame queue closed");
                if (id < 0 || id >= max_frames || owner.pending_[id])
                    throw std::logic_error("invalid or occupied frame");
                owner.runner_.launch(id, batch);
                owner.pending_[id] = this;
            } catch (...) {
                fail(std::current_exception());
            }
        }
        void deliver(Output s) noexcept override { ex::set_value(std::move(receiver), std::move(s)); }
        void fail(std::exception_ptr e) noexcept override {
            ex::set_error(std::move(receiver), std::move(e));
        }
    };

  public:
    explicit FrameQueue(Driver& r) : runner_(r) {}
    FrameQueue(const FrameQueue&) = delete;
    struct Step {
#ifndef FLASH_DIRECT
        using sender_concept = ex::sender_tag;
        using completion_signatures =
            ex::completion_signatures<ex::set_value_t(Output), ex::set_error_t(std::exception_ptr)>;
#endif
        FrameQueue& owner;
        int id;
        Input batch;
        template <class R> auto connect(R r) && { return Operation<R>(owner, id, batch, std::move(r)); }
    };
    Step step(int id, Input b) { return {*this, id, b}; }
    bool poll(int id) noexcept {
        if (id < 0 || id >= max_frames || !pending_[id]) return false;
        try {
            auto result = runner_.poll(id);
            if (!result) return false;
            std::exchange(pending_[id], nullptr)->deliver(std::move(*result));
        } catch (...) {
            std::exchange(pending_[id], nullptr)->fail(std::current_exception());
        }
        return true;
    }
    void shutdown(std::exception_ptr e) noexcept {
        if (std::exchange(closed_, true)) return;
        runner_.drain();
        for (auto& p : pending_)
            if (p) std::exchange(p, nullptr)->fail(e);
    }

    // Single-owner FIFO. Input spans must stay valid until consume(input, output)
    // returns or shutdown drains the driver. submit() starts a step immediately.
    // Only poll() can run consume, on the calling thread, in submission order.
    template <class Consume> class Window {
        FrameQueue queue_;
        int depth_, oldest_ = 0, count_ = 0;
        Consume consume_;
        std::exception_ptr failure_;

        struct Finish {
#ifndef FLASH_DIRECT
            using receiver_concept = ex::receiver_tag;
            void set_value() noexcept {}
#else
            Input input;
            void set_value(Output value) noexcept {
                try {
                    window.consume_(input, value);
                } catch (...) {
                    set_error(std::current_exception());
                }
            }
#endif
            Window& window;
            void set_error(std::exception_ptr e) noexcept {
                if (!window.failure_) window.failure_ = std::move(e);
            }
        };

        static auto connect(Window& window, int id, Input batch) {
            auto& frames = window.queue_;
#ifndef FLASH_DIRECT
            auto retire = [&window, batch](Output ids) { window.consume_(batch, ids); };
            auto ready = frames.step(id, batch) | ex::then(retire);
            return ex::connect(std::move(ready), Finish{window});
#else
            return ex::connect(frames.step(id, batch), Finish{batch, window});
#endif
        }
        // Connected stdexec operations can be immovable. Construct each one in its slot.
        struct Active {
            decltype(connect(std::declval<Window&>(), 0, std::declval<Input>())) op;
            Active(Window& w, int id, Input input) : op(connect(w, id, input)) {}
        };
        std::optional<Active> active_[max_frames];

      public:
        Window(Driver& driver, int depth, Consume consume)
            : queue_(driver), depth_(depth), consume_(std::move(consume)) {
            if (depth < 1 || depth > max_frames) throw std::invalid_argument("invalid frame depth");
        }
        Window(const Window&) = delete;
        ~Window() {
            // Errors can occur after the driver has enqueued part of a launch.
            if (!empty() || failure_) shutdown(failure_);
        }
        bool empty() const noexcept { return !count_; }
        bool full() const noexcept { return count_ == depth_; }
        int next() const noexcept { return (oldest_ + count_) % depth_; }

        void submit(Input input) {
            if (failure_) std::rethrow_exception(failure_);
            if (full()) throw std::logic_error("frame window full");
            int id = next();
            auto& work = active_[id].emplace(*this, id, input);
            ex::start(work.op);
            if (failure_) std::rethrow_exception(failure_);
            ++count_;
        }
        bool poll() {
            if (failure_) std::rethrow_exception(failure_);
            if (empty() || !queue_.poll(oldest_)) return false;
            if (failure_) std::rethrow_exception(failure_);
            active_[oldest_].reset();
            oldest_ = (oldest_ + 1) % depth_;
            --count_;
            return true;
        }
        void shutdown(std::exception_ptr reason = {}) noexcept {
            if (!reason && count_) reason = std::make_exception_ptr(std::exception{});
            queue_.shutdown(std::move(reason));
            for (auto& work : active_)
                work.reset();
            count_ = 0;
            failure_ = {};
        }
    };
};
using Frames = FrameQueue<Runner, Batch, Samples>;
} // namespace flash
