#pragma once
#include "flash/execution.hpp"
#include <exception>
#include <utility>

namespace flash::speech {
// Each admitted request owns its own stop source and connected sender.
// The enclosing service retains the operation until poll has unwound,
// including when a client callback or another stage requests cancellation.
struct Completion {
    ex::inplace_stop_source stop;
    std::exception_ptr error;
    bool done = false;

    struct Receiver {
        using receiver_concept = ex::receiver_tag;
        Completion& result;
        auto get_env() const noexcept { return ex::prop{ex::get_stop_token, result.stop.get_token()}; }
        void set_value() noexcept { result.done = true; }
        void set_error(std::exception_ptr e) noexcept {
            result.error = e;
            result.done = true;
        }
        void set_stopped() noexcept { result.done = true; }
    };
};

template <class Request> class Active {
    static auto connect(Request& request, Completion& result) {
        auto work = ex::starts_on(ex::inline_scheduler{}, request.pipeline.stream());
        return ex::connect(std::move(work), Completion::Receiver{result});
    }

  public:
    Completion result;
    Request request;

  private:
    decltype(connect(request, result)) operation_;

  public:
    template <class... Args>
    explicit Active(Args&&... args)
        : request(std::forward<Args>(args)...), operation_(connect(request, result)) {
        ex::start(operation_);
    }
    Active(const Active&) = delete;
    void cancel() noexcept { result.stop.request_stop(); }
    bool poll() noexcept {
        if (!result.done) request.pipeline.poll();
        return result.done;
    }
};
} // namespace flash::speech
