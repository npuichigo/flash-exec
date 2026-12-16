#pragma once
#include "plan.hpp"
#include "flash/execution.hpp"
#include "flash/detail/completion.hpp"
#include <exec/finally.hpp>
#include <exec/single_thread_context.hpp>
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <utility>

namespace flash::speech {

// Return a continuation to the thread that owns the slot. The connected
// operation is the list node. No allocation and no callback per poll.
struct Returns {
    struct Task {
        Task* next = nullptr;
        int slot;
        virtual void resume() noexcept = 0;
    };
    std::mutex& mutex;
    std::condition_variable& wake;
    Task* ready = nullptr;
    Task** tail = &ready;

    void post(Task* item) noexcept {
        std::lock_guard lock(mutex);
        *tail = item;
        tail = &item->next;
        wake.notify_one();
    }

    Mask drain() noexcept {
        Task* list;
        {
            std::lock_guard lock(mutex);
            list = std::exchange(ready, nullptr);
            tail = &ready;
        }
        Mask completed = 0;
        while (list) {
            auto* op = std::exchange(list, list->next);
            completed |= bit(op->slot);
            op->resume();
        }
        return completed;
    }

    struct Schedule;
    struct Scheduler {
        using scheduler_concept = ex::scheduler_tag;
        Returns* owner;
        int slot;
        bool operator==(const Scheduler&) const noexcept = default;
        Schedule schedule() const noexcept;
    };

    struct Schedule {
        using sender_concept = ex::sender_tag;
        using completion_signatures = ex::completion_signatures<ex::set_value_t()>;
        Scheduler scheduler;
        auto get_env() const noexcept {
            return ex::prop{ex::get_completion_scheduler<ex::set_value_t>, scheduler};
        }
        template <class R> struct Op : Task {
            using operation_state_concept = ex::operation_state_tag;
            Returns* owner;
            R receiver;
            Op(Scheduler s, R r) : owner(s.owner), receiver(std::move(r)) { this->slot = s.slot; }
            Op(Op&&) = delete;
            void start() noexcept { owner->post(this); }
            void resume() noexcept override { ex::set_value(std::move(receiver)); }
        };
        template <class R> auto connect(R r) const { return Op<R>{scheduler, std::move(r)}; }
    };
};
inline Returns::Schedule Returns::Scheduler::schedule() const noexcept {
    return {*this};
}
static_assert(ex::scheduler<Returns::Scheduler>);

// A worker is leased only for one callback. A slow listener cannot
// block all the other slots that might otherwise share its CPU thread.
// The tick owns these masks. A slot has at most one suspended text
// delivery and one suspended audio delivery. Never run both at once.
class Delivery {
    struct Call {
        detail::Completion<int> ready;
        std::uint64_t order = 0;
    };
    Returns& returns_;
    std::deque<exec::single_thread_context> workers_;
    std::vector<std::array<Call, 2>> calls_;
    Mask idle_, waiting_ = 0, busy_ = 0;
    std::uint64_t order_ = 0;

  public:
    Delivery(Returns& returns, int slots)
        : returns_(returns), workers_(std::min(slots, 4)), calls_(slots),
          idle_((Mask{1} << workers_.size()) - 1) {}

    template <class Fn> auto send(int slot, Fn callback) {
        // Advertise demand only when the sender starts. A cancelled or
        // discarded sender that never starts must not reserve a worker.
        auto arm = [this, slot]() -> detail::Completion<int>& {
            auto& [a, b] = calls_.at(slot);
            auto& next = a.ready.pending() ? b : a;
            if (next.ready.pending()) throw std::logic_error("too many callbacks for one slot");
            next.order = order_++;
            waiting_ |= bit(slot);
            return next.ready;
        };
        auto acquire = detail::Completion<int>::Sender<decltype(arm)>{arm};
        return std::move(acquire) | ex::let_value([this, slot, call = std::move(callback)](int worker) {
                   auto cpu = workers_[worker].get_scheduler();
                   auto owner = Returns::Scheduler{&returns_, slot};
                   auto deliver = ex::schedule(cpu) | ex::then(call) | ex::continues_on(owner);
                   auto release = ex::just() | ex::then([this, worker, slot]() noexcept {
                                      idle_ |= bit(worker);
                                      busy_ &= ~bit(slot);
                                  });
                   return exec::finally(std::move(deliver), std::move(release));
               });
    }

    void dispatch() noexcept {
        dispatch([](int, std::uint64_t order) noexcept { return order; });
    }

    void dispatch(const auto& rank) noexcept {
        auto oldest = [this](int slot) -> Call& {
            auto& [a, b] = calls_[slot];
            if (!b.ready.pending() || (a.ready.pending() && a.order < b.order)) return a;
            return b;
        };
        auto priority = [&](int slot) { return rank(slot, oldest(slot).order); };
        while (idle_ && (waiting_ & ~busy_)) {
            Mask candidates = waiting_ & ~busy_;
            int slot = std::countr_zero(candidates);
            while ((candidates &= candidates - 1)) {
                int next = std::countr_zero(candidates);
                if (priority(next) < priority(slot)) slot = next;
            }
            int worker = std::countr_zero(idle_);
            idle_ &= ~bit(worker);
            busy_ |= bit(slot);
            auto& [a, b] = calls_[slot];
            if (!a.ready.pending() || !b.ready.pending()) waiting_ &= ~bit(slot);
            oldest(slot).ready.deliver(worker);
        }
    }
};
} // namespace flash::speech
