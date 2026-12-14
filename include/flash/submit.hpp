#pragma once
#include "device_op.hpp"
#include "execution.hpp"
#include <exception>

namespace flash::ops {
// Submission completes inline. Device results are delivered only by Frames.
struct Submitted {};

template <class F> struct Submission {
#ifndef FLASH_DIRECT
    using sender_concept = ex::sender_tag;
    using completion_signatures =
        ex::completion_signatures<ex::set_value_t(Submitted), ex::set_error_t(std::exception_ptr)>;
#endif
    DeviceOp<F> body;
    template <class R> struct Operation {
#ifndef FLASH_DIRECT
        using operation_state_concept = ex::operation_state_tag;
#endif
        DeviceOp<F> body;
        R receiver;
        void start() noexcept {
            try {
                body();
            } catch (...) {
                ex::set_error(std::move(receiver), std::current_exception());
                return;
            }
            ex::set_value(std::move(receiver), Submitted{});
        }
    };
    template <class R> auto connect(R r) && { return Operation<R>{std::move(body), std::move(r)}; }
};

struct Start {
    struct Receiver {
#ifndef FLASH_DIRECT
        using receiver_concept = ex::receiver_tag;
#endif
        std::exception_ptr& error;
        void set_value(Submitted) noexcept {}
        void set_error(std::exception_ptr e) noexcept { error = std::move(e); }
    };
    template <class F> void operator()(DeviceOp<F> op) const {
        std::exception_ptr error;
        auto state = ex::connect(Submission{std::move(op)}, Receiver{error});
        ex::start(state);
        if (error) std::rethrow_exception(error);
    }
};
} // namespace flash::ops
