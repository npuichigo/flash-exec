#pragma once
#include "flash/engine.hpp"
#include <cassert>
#include <chrono>
#include <future>

namespace test {
using namespace flash;
using namespace std::chrono_literals;

struct Receive {
#ifndef FLASH_DIRECT
    using receiver_concept = ex::receiver_tag;
#endif
    std::promise<Tokens>* p;
    void set_value(Tokens t) noexcept { p->set_value(std::move(t)); }
    void set_error(std::exception_ptr e) noexcept { p->set_exception(e); }
    void set_stopped() noexcept { p->set_value({}); }
};

struct Task {
    std::promise<Tokens> result;
    decltype(ex::connect(std::declval<Engine::Generation>(), Receive{})) op;
    Task(Engine& e, Request r) : op(ex::connect(e.generate(std::move(r)), Receive{&result})) {}
    void start() { ex::start(op); }
    Tokens get() {
        auto f = result.get_future();
        assert(f.wait_for(3s) == std::future_status::ready);
        return f.get();
    }
    void fails() {
        try {
            get();
            assert(false);
        } catch (const std::exception&) {
        }
    }
};

} // namespace test
