#pragma once
#include "../execution.hpp"
#include <exception>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace flash::detail {
// A single in-flight completion on the progress thread. The connected
// operation owns its receiver. Detach it before invoking a continuation,
// which can start another operation in the same slot.
template <class... Values> class Completion {
    static_assert((std::is_nothrow_move_constructible_v<Values> && ...));
    struct Pending {
        virtual void deliver(Values...) noexcept = 0;
        virtual void fail(std::exception_ptr) noexcept = 0;
    };
    Pending* pending_ = nullptr;

    template <class Arm, class R> struct Operation final : Pending {
#ifndef FLASH_DIRECT
        using operation_state_concept = ex::operation_state_tag;
#endif
        Arm arm;
        R receiver;
        Operation(Arm a, R r) : arm(std::move(a)), receiver(std::move(r)) {}
        Operation(Operation&&) = delete;
        void start() noexcept {
            try {
                auto& slot = arm();
                if (slot.pending_) throw std::logic_error("completion already pending");
                slot.pending_ = this;
            } catch (...) {
                fail(std::current_exception());
            }
        }
        void deliver(Values... values) noexcept override {
            ex::set_value(std::move(receiver), std::move(values)...);
        }
        void fail(std::exception_ptr error) noexcept override {
            ex::set_error(std::move(receiver), std::move(error));
        }
    };

  public:
    Completion() = default;
    Completion(const Completion&) = delete;
    // An arm operation may enqueue work and must return its completion
    // slot. Only the owner may poll the device, after start returns.
    template <class Arm> struct Sender {
#ifndef FLASH_DIRECT
        using sender_concept = ex::sender_tag;
        using completion_signatures =
            ex::completion_signatures<ex::set_value_t(Values...), ex::set_error_t(std::exception_ptr)>;
#endif
        Arm arm;
        template <class R> auto connect(R r) && {
            return Operation<Arm, R>(std::move(arm), std::move(r));
        }
    };
    auto wait() {
        auto arm = [this]() -> Completion& { return *this; };
        return Sender<decltype(arm)>{arm};
    }
    bool pending() const noexcept { return pending_ != nullptr; }
    void deliver(Values... values) noexcept {
        std::exchange(pending_, nullptr)->deliver(std::move(values)...);
    }
    void fail(std::exception_ptr e) noexcept {
        if (pending_) std::exchange(pending_, nullptr)->fail(std::move(e));
    }
};
} // namespace flash::detail
