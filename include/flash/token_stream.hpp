#pragma once
#include "execution.hpp"
#include <exception>
#include <memory>
#include <optional>
#include <utility>

namespace flash {
class Engine;
struct Request;

// A single consumer of one generation. The first next() starts the request.
// A value contains a token, or nullopt after the last token. The sender also
// reports error and stopped. Destroying the stream cancels unfinished work.
class TokenStream {
    friend class Engine;
    struct State;
    struct Item {
        std::optional<int> token;
        std::exception_ptr error;
        bool stopped = false;
    };
    struct Reader {
        virtual void listen() = 0;
        virtual void complete(Item) noexcept = 0;
    };
    std::shared_ptr<State> state_;
    TokenStream(Engine&, Request);
    static void read(std::shared_ptr<State>, Reader&) noexcept;

    struct Stop {
        State* state;
        void operator()() const noexcept;
    };
    template <class R> struct Operation final : Reader {
        using operation_state_concept = ex::operation_state_tag;
        std::shared_ptr<State> state;
        R receiver;
        using Token = ex::stop_token_of_t<ex::env_of_t<R>>;
        std::optional<ex::stop_callback_for_t<Token, Stop>> callback;
        Operation(std::shared_ptr<State> s, R r) : state(std::move(s)), receiver(std::move(r)) {}
        Operation(Operation&&) = delete;
        void start() noexcept { read(state, *this); }
        void listen() override {
            callback.emplace(ex::get_stop_token(ex::get_env(receiver)), Stop{state.get()});
        }
        void complete(Item item) noexcept override {
            callback.reset();
            if (item.stopped)
                ex::set_stopped(std::move(receiver));
            else if (item.error)
                ex::set_error(std::move(receiver), std::move(item.error));
            else
                ex::set_value(std::move(receiver), std::move(item.token));
        }
    };

  public:
    struct Next {
        using sender_concept = ex::sender_tag;
        using completion_signatures =
            ex::completion_signatures<ex::set_value_t(std::optional<int>),
                                      ex::set_error_t(std::exception_ptr), ex::set_stopped_t()>;
        std::shared_ptr<State> state;
        template <class R> auto connect(R receiver) && {
            return Operation<R>{std::move(state), std::move(receiver)};
        }
    };

    TokenStream(TokenStream&&) noexcept = default;
    TokenStream& operator=(TokenStream&&) noexcept;
    ~TokenStream();

    // One read at a time. Completion runs on the engine thread or inline for
    // buffered results. Use continues_on for blocking or expensive consumers.
    [[nodiscard]] Next next() & noexcept { return {state_}; }
    void cancel() noexcept;
};
} // namespace flash
