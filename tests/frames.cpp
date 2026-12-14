// A deterministic driver makes host readiness independent of issue order.
#include "flash/frames.hpp"
#include <array>
#include <cassert>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
struct Driver {
    int launches = 0;
    int drains = 0;
    std::array<int, flash::max_frames> values{};
    std::array<bool, flash::max_frames> ready{};
    bool fail_launch = false, fail_poll = false;

    void launch(int id, int input) {
        values.at(id) = input + 1;
        ++launches;
        if (fail_launch) throw std::runtime_error("launch");
    }
    std::optional<int> poll(int id) {
        if (fail_poll) throw std::runtime_error("readback");
        if (!std::exchange(ready.at(id), false)) return std::nullopt;
        return values.at(id);
    }
    void drain() noexcept { ++drains; }
};
using Queue = flash::FrameQueue<Driver, int, int>;

template <class Exception> void expect(auto action, std::string_view message) {
    try {
        action();
    } catch (const Exception& error) {
        assert(message == error.what());
        return;
    }
    assert(false && "missing exception");
}

#ifndef FLASH_DIRECT
void rearm_on_completion() {
    // Completing a signal can immediately arm a new waiter on the same slot.
    using namespace flash;
    struct Receiver {
        using receiver_concept = ex::receiver_tag;
        int& value;
        void set_value(int n) noexcept { value = n; }
        void set_error(std::exception_ptr) noexcept { value = -1; }
        void set_stopped() noexcept { value = -2; }
    };
    detail::Completion<> ready;
    detail::Completion<int> ids;
    int result = 0;
    auto pair = ex::when_all(ready.wait(), ids.wait());
    auto next = std::move(pair) | ex::let_value([&](int& first) {
                    return ids.wait() | ex::then([&first](int second) { return first + second; });
                });
    auto op = ex::connect(std::move(next), Receiver{result});
    assert(!ids.pending() && !ready.pending());
    ex::start(op);
    assert(ids.pending() && ready.pending());
    int duplicate = 0;
    auto second = ex::connect(ids.wait(), Receiver{duplicate});
    ex::start(second);
    assert(duplicate == -1 && ids.pending());
    ready.deliver();
    assert(!ready.pending() && ids.pending() && result == 0);
    ids.deliver(2);
    assert(ids.pending() && result == 0);
    ids.deliver(3);
    assert(!ids.pending() && result == 5);
    ids.fail(std::make_exception_ptr(std::runtime_error("shutdown")));
    assert(result == 5);
}
#endif

void ordered_delivery() {
    Driver driver;
    std::vector<int> received;
    auto accept = [&](int input, int value) {
        assert(input + 1 == value);
        received.push_back(value);
    };
    using Window = Queue::Window<decltype(accept)>;
    for (int bad : {0, flash::max_frames + 1}) {
        expect<std::invalid_argument>([&] { Window w(driver, bad, accept); }, "invalid frame depth");
    }
    Window w(driver, 2, accept);
    assert(w.empty() && !w.poll() && w.next() == 0);
    w.submit(10);
    w.submit(11);
    assert(w.full() && received.empty() && driver.launches == 2);
    expect<std::logic_error>([&] { w.submit(12); }, "frame window full");
    driver.ready[1] = true;
    assert(!w.poll() && received.empty());
    driver.ready[0] = true;
    assert(w.poll() && received == std::vector<int>{11} && w.next() == 0);
    w.submit(12);
    assert(w.poll() && !w.poll());
    driver.ready[0] = true;
    assert(w.poll() && w.empty() && !w.poll());
    assert(received == std::vector<int>({11, 12, 13}));
    w.shutdown();
    w.shutdown();
    expect<std::logic_error>([&] { w.submit(13); }, "frame queue closed");
    assert(driver.drains == 1 && driver.launches == 3);
}

void failure_and_drain() {
    for (std::string_view which : {"launch", "readback", "consumer", "unwind"}) {
        Driver driver;
        int deliveries = 0;
        auto accept = [&](int, int) {
            ++deliveries;
            throw std::runtime_error("consumer");
        };
        expect<std::runtime_error>(
            [&] {
                Queue::Window<decltype(accept)> w(driver, 2, accept);
                w.submit(10);
                driver.fail_launch = which == "launch";
                w.submit(11);
                if (which == "unwind") throw std::runtime_error("unwind");
                driver.fail_poll = which == "readback";
                driver.ready[0] = true;
                w.poll();
            },
            which);
        assert(driver.drains == 1 && deliveries == int(which == "consumer"));
    }
    Driver driver;
    driver.fail_launch = true;
    auto unused = [](int, int) { assert(false); };
    expect<std::runtime_error>(
        [&] {
            Queue::Window<decltype(unused)> w(driver, 1, unused);
            w.submit(42);
        },
        "launch");
    assert(driver.drains == 1);
}
} // namespace

int main() {
#ifndef FLASH_DIRECT
    rearm_on_completion();
#endif
    ordered_delivery();
    failure_and_drain();
    std::cout << "frame tests passed\n";
}
