#pragma once
#include "batch.hpp"
#include "execution.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <stop_token>
#include <thread>
#include <vector>
#include <utility>

namespace flash {

struct Request {
    std::vector<int> prompt;
    int max_new;
    int eos = -1;
    std::stop_token stop{};
    std::function<void(int)> on_token{}; // runs on the progress thread
    std::vector<int> stop_ids{};         // inclusive, in addition to eos
    int random_stream = 0;               // independent of slot allocation and batch order
};

using Tokens = std::vector<int>;

class Engine {
    // Operation state is owned by the caller until its terminal signal.
    struct Job {
        Request request;
        Tokens output;
        int position = 0;
        int issued = 0;
        explicit Job(Request r) : request(std::move(r)) {}
        virtual bool stopped() const noexcept = 0;
        virtual void value() noexcept = 0;
        virtual void error(std::exception_ptr) noexcept = 0;
        virtual void cancel() noexcept = 0;
    };

    template <class R> struct Operation final : Job {
#ifndef FLASH_DIRECT
        using operation_state_concept = ex::operation_state_tag;
#endif
        Engine& owner;
        R receiver;
        Operation(Engine& e, Request r, R recv)
            : Job(std::move(r)), owner(e), receiver(std::move(recv)) {}
        Operation(Operation&&) = delete;
        void start() noexcept { owner.submit(this); }
        bool stopped() const noexcept override {
#ifndef FLASH_DIRECT
            if (ex::get_stop_token(ex::get_env(receiver)).stop_requested()) return true;
#endif
            return request.stop.stop_requested();
        }
        void value() noexcept override { ex::set_value(std::move(receiver), std::move(output)); }
        void error(std::exception_ptr e) noexcept override {
            ex::set_error(std::move(receiver), std::move(e));
        }
        void cancel() noexcept override { ex::set_stopped(std::move(receiver)); }
    };

  public:
    struct Generation {
#ifndef FLASH_DIRECT
        using sender_concept = ex::sender_tag;
        using completion_signatures =
            ex::completion_signatures<ex::set_value_t(Tokens), ex::set_error_t(std::exception_ptr),
                                      ex::set_stopped_t()>;
#endif
        Engine& owner;
        Request request;
        template <class R> auto connect(R r) && {
            return Operation<R>(owner, std::move(request), std::move(r));
        }
    };

    // The reference overload borrows the driver through destruction.
    Engine(Runner& runner, Limits limits, int vocab, int max_pending = 1024);
    Engine(std::unique_ptr<Runner> runner, Limits limits, int vocab, int max_pending = 1024);
    ~Engine();
    [[nodiscard]] Generation generate(Request request) & { return {*this, std::move(request)}; }

    // Group already available work without adding a timer to online
    // admission. Only starting operations belongs in the scope, not waiting.
    class Group {
        Engine& owner;

      public:
        explicit Group(Engine& e) : owner(e) {
            std::lock_guard lock(owner.mutex_);
            ++owner.groups_;
        }
        Group(const Group&) = delete;
        ~Group() {
            {
                std::lock_guard lock(owner.mutex_);
                --owner.groups_;
            }
            owner.changed_.notify_one();
        }
    };

  private:
    struct Worker;
    std::unique_ptr<Runner> owned_;
    Limits limits_;
    int vocab_, max_pending_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Job*> pending_;
    unsigned groups_ = 0;
    std::atomic<bool> closing_{false};
    std::exception_ptr failed_;
    std::thread worker_;

    void submit(Job*) noexcept;
};
} // namespace flash
