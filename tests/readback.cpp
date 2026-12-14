// Exercise the actual coroutine from the example without weights or CUDA.
// The later copy finishes first, so awaiting step 0 must not reorder delivery.
#include "../examples/await_readback.hpp"
#include <array>
#include <cassert>
#include <iostream>
#include <string_view>
#include <vector>

using namespace flash;

namespace {
struct Delayed final : Runner {
    int launches = 0, drains = 0, polls = 0;
    int values[2]{11, 12};
    std::array<bool, 2> pending{};
    std::string_view fault;
    void launch(int id, Batch batch) override {
        assert(id == launches && !polls);
        assert(batch.rows.front().token == (id == 0 ? 10 : Row::previous));
        ++launches;
        pending[id] = true;
        if (fault == "launch" && id == 1) throw std::runtime_error("launch");
    }
    std::optional<Samples> poll(int id) override {
        assert(launches == 2 && pending[id]);
        ++polls;
        if (id == 0 && polls == 1) return std::nullopt;
        if (id == 0 && fault == "first") throw std::runtime_error("first");
        if (id == 1 && fault == "second") throw std::runtime_error("second");
        if (id == 1 && fault == "handler" && polls < 5) return std::nullopt;
        pending[id] = false;
        return Samples(values + id, 1);
    }
    void drain() noexcept override {
        ++drains;
        pending = {};
    }
};

void check(std::string_view fault) {
    Delayed driver;
    driver.fault = fault;
    Row a{0, 0, 10}, b{0, 1, Row::previous};
    int index = 0;
    std::vector<int> received;
    auto deliver = [&](Samples ids) {
        received.push_back(ids.front());
        if (fault == "handler") throw std::runtime_error("handler");
    };
    bool failed = false;
    try {
        example::with_await(driver, {{&a, 1}, {&index, 1}}, {{&b, 1}, {&index, 1}}, deliver);
    } catch (const std::runtime_error& error) {
        failed = true;
        assert(fault == error.what());
    }
    assert(failed == !fault.empty());
    assert(driver.launches == 2 && !driver.pending[0] && !driver.pending[1]);
    assert(driver.drains == int(failed));
    if (fault == "handler") assert(driver.polls >= 5); // join the second copy on error
    if (fault.empty())
        assert(received == std::vector<int>({11, 12}));
    else if (fault == "first")
        assert(received.empty());
    else
        assert(received == std::vector<int>({11}));
}
} // namespace

int main() {
    for (auto fault : {"", "first", "second", "launch", "handler"})
        check(fault);
    std::cout << "coroutine readback tests passed\n";
}
