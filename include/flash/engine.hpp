#pragma once
#include "batch.hpp"
#include "execution.hpp"
#include "token_stream.hpp"

#include <algorithm>
#include <atomic>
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
    friend class TokenStream;
    struct Inbox;
    // A schedule operation is its own queue entry. It cannot be destroyed
    // before completion, including while the engine is shutting down.
    struct Control {
        Control* next{};
        virtual void complete(bool running) noexcept = 0;
    };
    static void post(const std::weak_ptr<Inbox>&, Control*) noexcept;
    struct NotifyStop {
        Inbox* inbox;
        void operator()() const noexcept;
    };
    // Operation state is owned by the caller until its terminal signal.
    struct Job {
        Request request;
        Tokens output;
        int position = 0;
        int issued = 0;
        // Only queued operations need a wakeup. Active jobs observe stop
        // at frame boundaries and must drain their leases in either case.
        std::optional<std::stop_callback<NotifyStop>> request_stop;
        explicit Job(Request r) : request(std::move(r)) {}
        virtual void listen(NotifyStop wake) {
            if (request.stop.stop_possible()) request_stop.emplace(request.stop, wake);
        }
        virtual void unlisten() noexcept { request_stop.reset(); }
        virtual bool stopped() const noexcept = 0;
        virtual void value() noexcept = 0;
        virtual void error(std::exception_ptr) noexcept = 0;
        virtual void cancel() noexcept = 0;
    };

    template <class R> struct Operation final : Job {
        using operation_state_concept = ex::operation_state_tag;
        std::weak_ptr<Inbox> owner;
        R receiver;
        using Token = ex::stop_token_of_t<ex::env_of_t<R>>;
        std::optional<ex::stop_callback_for_t<Token, NotifyStop>> receiver_stop;
        Operation(std::weak_ptr<Inbox> e, Request r, R recv)
            : Job(std::move(r)), owner(std::move(e)), receiver(std::move(recv)) {}
        Operation(Operation&&) = delete;
        void start() noexcept { submit(owner, this); }
        void listen(NotifyStop wake) override {
            Job::listen(wake);
            auto token = ex::get_stop_token(ex::get_env(receiver));
            if (token.stop_possible()) receiver_stop.emplace(token, wake);
        }
        void unlisten() noexcept override {
            receiver_stop.reset();
            Job::unlisten();
        }
        bool stopped() const noexcept override {
            if (ex::get_stop_token(ex::get_env(receiver)).stop_requested()) return true;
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
        using sender_concept = ex::sender_tag;
        using completion_signatures =
            ex::completion_signatures<ex::set_value_t(Tokens), ex::set_error_t(std::exception_ptr),
                                      ex::set_stopped_t()>;
        std::weak_ptr<Inbox> owner;
        Request request;
        template <class R> auto connect(R r) && {
            return Operation<R>(std::move(owner), std::move(request), std::move(r));
        }
    };

    // The reference overload borrows the driver through destruction.
    Engine(Runner& runner, Limits limits, int vocab, int max_pending = 1024);
    Engine(std::unique_ptr<Runner> runner, Limits limits, int vocab, int max_pending = 1024);
    ~Engine();
    // Starting after shutdown completes with set_stopped, as does a pending read.
    [[nodiscard]] Generation generate(Request request) & { return {inbox_, std::move(request)}; }
    // Successful schedule completions run on the progress thread. Keep
    // continuations short and nonblocking. Hand expensive work to another
    // scheduler with continues_on. An expired scheduler reports stopped.
    class Scheduler {
        friend class Engine;
        std::weak_ptr<Inbox> owner;
        explicit Scheduler(const std::shared_ptr<Inbox>& inbox) noexcept : owner(inbox) {}

        template <class R> struct Posted final : Control {
            using operation_state_concept = ex::operation_state_tag;
            std::weak_ptr<Inbox> owner;
            R receiver;
            Posted(std::weak_ptr<Inbox> inbox, R r) : owner(std::move(inbox)), receiver(std::move(r)) {}
            Posted(Posted&&) = delete;
            void start() noexcept { post(owner, this); }
            void complete(bool running) noexcept override {
                if (!running || ex::get_stop_token(ex::get_env(receiver)).stop_requested())
                    ex::set_stopped(std::move(receiver));
                else
                    ex::set_value(std::move(receiver));
            }
        };
        struct Schedule;

      public:
        using scheduler_concept = ex::scheduler_tag;
        bool operator==(const Scheduler& other) const noexcept {
            return !owner.owner_before(other.owner) && !other.owner.owner_before(owner);
        }
        [[nodiscard]] Schedule schedule() const noexcept;
        // Submit from a continuation without retaining a reference to Engine.
        [[nodiscard]] Generation generate(Request request) const { return {owner, std::move(request)}; }
    };
    [[nodiscard]] Scheduler get_scheduler() const noexcept { return Scheduler(inbox_); }

    [[nodiscard]] TokenStream stream(Request request) & {
        return TokenStream(*this, std::move(request));
    }

    // Group already available work without adding a timer to online
    // admission. Only starting operations belongs in the scope, not waiting.
    class Group {
        std::shared_ptr<Inbox> owner;

      public:
        explicit Group(Engine&);
        Group(const Group&) = delete;
        ~Group();
    };

  private:
    struct Worker;
    std::unique_ptr<Runner> owned_;
    std::shared_ptr<Inbox> inbox_;
    std::thread worker_;

    // A lazy sender can be started after its engine has shut down.
    static void submit(const std::weak_ptr<Inbox>&, Job*) noexcept;
};

struct Engine::Scheduler::Schedule {
    using sender_concept = ex::sender_tag;
    using completion_signatures = ex::completion_signatures<ex::set_value_t(), ex::set_stopped_t()>;
    Scheduler scheduler;
    struct Attributes {
        Scheduler scheduler;
        Scheduler query(ex::get_completion_scheduler_t<ex::set_value_t>) const noexcept {
            return scheduler;
        }
    };
    Attributes get_env() const noexcept { return {scheduler}; }
    template <class R> auto connect(R r) const { return Posted<R>(scheduler.owner, std::move(r)); }
};
inline Engine::Scheduler::Schedule Engine::Scheduler::schedule() const noexcept {
    return {*this};
}
static_assert(ex::scheduler<Engine::Scheduler>);
} // namespace flash
