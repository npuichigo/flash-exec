#include "flash/engine.hpp"
#include "task.hpp"
#include "../examples/count_up.hpp"
#include <atomic>
#include <cassert>
#include <chrono>
#include <future>
#include <iostream>
#include <limits>
#include <string_view>
#include <thread>

using namespace flash;
using namespace std::chrono_literals;

namespace {
struct Delayed final : example::CountUp {
    std::atomic<int> launched{0}, retired{0}, released{0};
    std::atomic<bool> hold{false}, fail{false};
    bool drained = false;
    void launch(int id, Batch input) override {
        CountUp::launch(id, input);
        ++launched;
    }
    std::optional<Samples> poll(int id) override {
        if (hold) return std::nullopt;
        if (fail) throw std::runtime_error("readback failure");
        ++retired;
        return CountUp::poll(id);
    }
    void release(int) noexcept override { ++released; }
    void drain() noexcept override { drained = true; }
};

template <class Exception> void expect(auto action) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    assert(false && "expected an exception");
}

void until(auto ready) {
    auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!ready()) {
        assert(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
}

std::optional<int> next(TokenStream& stream) {
    auto result = ex::sync_wait(stream.next());
    assert(result);
    return std::get<0>(*result);
}

ex::task<Tokens> read_all(TokenStream stream) {
    Tokens result;
    while (auto token = co_await stream.next())
        result.push_back(*token);
    co_return result;
}

void concurrent() {
    auto runner = std::make_unique<Delayed>();
    auto& mock = *runner;
    Engine engine(std::move(runner), {2, 1024, 4}, 2048);
    auto a = engine.stream({{9}, 512});
    auto b = engine.stream({{20}, 256, 23});
    assert(!mock.launched);
    auto result = ex::sync_wait(ex::when_all(read_all(std::move(a)), read_all(std::move(b))));
    assert(result);
    auto& [x, y] = *result;
    assert(x.size() == 512);
    for (int i = 0; i < 512; ++i)
        assert(x[i] == i + 10);
    assert(y == Tokens({21, 22, 23}));
    expect<std::logic_error>([&] { (void)next(a); });
}

// Holding a reader does not hold a GPU slot. A different request reuses it
// before the first client drains its buffered prefix.
void delayed_reader() {
    Delayed mock;
    Engine engine(mock, {1, 16, 2}, 100);
    auto stream = engine.stream({{1}, 12, 6});
    assert(next(stream) == 2);
    until([&] { return mock.released == 1; });
    auto result = ex::sync_wait(engine.generate({{30}, 4}));
    assert(result && std::get<0>(*result) == Tokens({31, 32, 33, 34}));
    for (int expected : {3, 4, 5, 6})
        assert(next(stream) == expected);
    assert(!next(stream) && !next(stream));
}

// This receiver deliberately stays connected while the driver is stalled.
struct Receiver {
    using receiver_concept = ex::receiver_tag;
    std::promise<int>& result;
    ex::inplace_stop_token stop;
    auto get_env() const noexcept { return ex::prop{ex::get_stop_token, stop}; }
    void set_value(std::optional<int> token) noexcept { result.set_value(token.value_or(-1)); }
    void set_error(std::exception_ptr error) noexcept { result.set_exception(std::move(error)); }
    void set_stopped() noexcept { result.set_value(-2); }
};

void cancellation() {
    for (std::string_view action : {"cancel", "receiver", "request", "destroy", "shutdown"}) {
        Delayed mock;
        mock.hold = true;
        auto engine = std::make_unique<Engine>(mock, Limits{1, 12, 2}, 100);
        std::stop_source request;
        ex::inplace_stop_source receiver;
        auto stream = std::optional(engine->stream({{10}, 8, -1, request.get_token()}));
        std::promise<int> promise;
        auto result = promise.get_future();
        auto op = ex::connect(stream->next(), Receiver{promise, receiver.get_token()});
        assert(!mock.launched);
        ex::start(op);
        until([&] { return mock.launched == 2; });
        expect<std::logic_error>([&] { (void)next(*stream); });
        if (action == "cancel") stream->cancel();
        if (action == "receiver") receiver.request_stop();
        if (action == "request") request.request_stop();
        if (action == "destroy") stream.reset();
        if (action == "shutdown") engine.reset();
        mock.hold = false;
        assert(result.wait_for(5s) == std::future_status::ready && result.get() == -2);
        assert(mock.launched == 2);
        if (stream) assert(!ex::sync_wait(stream->next()));
        if (engine) {
            auto more = engine->stream({{25}, 1});
            assert(next(more) == 26 && !next(more));
        } else {
            assert(mock.drained && mock.released == 1);
        }
    }
}

void cancel_before_admission() {
    Delayed mock;
    mock.hold = true;
    Engine engine(mock, {1, 12, 2, 1}, 100, 1);
    test::Task busy(engine, {{7}, 1});
    busy.start();
    until([&] { return mock.launched == 1; });
    for (std::string_view action : {"cancel", "receiver", "request", "destroy"}) {
        std::stop_source request;
        ex::inplace_stop_source receiver;
        auto stream = std::optional(engine.stream({{10}, 2, -1, request.get_token()}));
        std::promise<int> promise;
        auto result = promise.get_future();
        auto op = ex::connect(stream->next(), Receiver{promise, receiver.get_token()});
        ex::start(op);
        if (action == "cancel") stream->cancel();
        if (action == "receiver") receiver.request_stop();
        if (action == "request") request.request_stop();
        if (action == "destroy") stream.reset();
        assert(result.wait_for(3s) == std::future_status::ready && result.get() == -2);
        assert(mock.launched == 1 && !mock.retired);
    }
    mock.hold = false;
    assert(busy.get() == Tokens{8});
}

void errors() {
    Delayed mock;
    Engine engine(mock, {1, 16, 1}, 100);
    auto invalid = engine.stream({{101}, 3});
    expect<std::invalid_argument>([&] { (void)next(invalid); });
    assert(!mock.launched);
    auto cancelled = engine.stream({{1}, 12});
    cancelled.cancel();
    assert(!ex::sync_wait(cancelled.next()) && !mock.launched);
    Request request{{3}, 6};
    request.on_token = [](int id) {
        if (id == 6) throw std::runtime_error("handler");
    };
    auto partial = engine.stream(std::move(request));
    assert(next(partial) == 4 && next(partial) == 5);
    expect<std::runtime_error>([&] { (void)next(partial); });
    until([&] { return mock.released == 1; });
    mock.fail = true;
    auto failed = engine.stream({{5}, 4});
    expect<std::runtime_error>([&] { (void)next(failed); });
    auto after = engine.stream({{5}, 1});
    expect<std::runtime_error>([&] { (void)next(after); });
}

void late_start() {
    Delayed mock;
    auto engine = std::make_unique<Engine>(mock, Limits{1, 16, 1}, 100);
    auto generation = engine->generate({{1}, 3});
    auto stream = engine->stream({{1}, 3});
    auto read = stream.next();
    engine.reset();
    assert(!ex::sync_wait(std::move(generation)));
    assert(!ex::sync_wait(std::move(read)));
    assert(!ex::sync_wait(stream.next()));
    assert(!mock.launched);
}

void failed_sibling() {
    struct Join {
        using receiver_concept = ex::receiver_tag;
        std::promise<void>& done;
        void set_value(std::optional<int>, std::optional<int>) noexcept { std::terminate(); }
        void set_stopped() noexcept { std::terminate(); }
        void set_error(std::exception_ptr e) noexcept { done.set_exception(std::move(e)); }
    };
    Delayed mock;
    Engine engine(mock, {1, 16, 1}, 100);
    auto valid = engine.stream({{10}, 3});
    auto bad = engine.stream({{100}, 3});
    std::promise<void> done;
    auto result = done.get_future();
    auto op = ex::connect(ex::when_all(valid.next(), bad.next()), Join{done});
    {
        Engine::Group group(engine);
        // The invalid read cancels its sibling before the worker can admit it.
        ex::start(op);
    }
    expect<std::invalid_argument>([&] { result.get(); });
    assert(!mock.launched && !ex::sync_wait(valid.next()));
    auto more = engine.stream({{32}, 1});
    assert(next(more) == 33);
}

void invalid_configuration() {
    Delayed mock;
    for (auto l : {Limits{1, 0, 1}, Limits{0, 8, 1}, Limits{2, 8, 1}, Limits{1, 8, 1, 0},
                   Limits{1, 8, 1, 3}, Limits{1, 8, 1, 1, {-1}}, Limits{1, 8, 1, 2, {0.5f, 0}},
                   Limits{1, 8, 1, 1, {std::numeric_limits<float>::quiet_NaN()}}})
        expect<std::invalid_argument>([&] { Engine e(mock, l, 100); });
    expect<std::invalid_argument>([&] { Engine e(nullptr, {1, 4, 1}, 100); });
}
} // namespace

int main() {
    late_start();
    failed_sibling();
    invalid_configuration();
    concurrent();
    delayed_reader();
    cancellation();
    cancel_before_admission();
    errors();
    std::cout << "token stream tests passed\n";
}
