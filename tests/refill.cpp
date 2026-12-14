#include "../benchmarks/admissions.hpp"
#include "../benchmarks/refill.hpp"
#include "../examples/count_up.hpp"
#include <cassert>

using namespace flash;

namespace {
void compare(bool waves) {
    constexpr size_t count = 17;
    example::CountUp gpu;
    bench::Admissions meter(gpu, count, 2);
    Engine engine(meter, {2, 16, 3}, 100, 2);
    auto worker = engine.get_scheduler();
    auto thread = std::get<0>(
        *ex::sync_wait(ex::schedule(worker) | ex::then([] { return std::this_thread::get_id(); })));
    for (int pass = 0; pass < 2; ++pass) {
        size_t started = 0;
        std::array<bool, count> done{};
        std::array<bench::Admissions::Clock::time_point, count> finished{};
        auto make = [&](size_t i) {
            assert(std::this_thread::get_id() == thread && i == started);
            if (i == 2) assert(done[1] && done[0] == waves);
            ++started;
            return Request{{int(i)}, i ? 1 : 12};
        };
        auto consume = [&](size_t i, Tokens ids) {
            assert(!done[i] && std::this_thread::get_id() == thread);
            assert(ids.size() == (i ? 1 : 12) && ids.back() == int(i + ids.size()));
            done[i] = true;
            finished[i] = bench::Admissions::Clock::now();
        };
        meter.begin(count);
        auto work = bench::refill<2>(worker, count, waves, make, consume, pass ? 2 : 0);
        assert(started == 0);
        assert(ex::sync_wait(ex::starts_on(ex::inline_scheduler{}, std::move(work))));
        meter.wait();
        assert(started == count && meter.admitted.size() == count);
        assert(meter.steps == 11 && meter.rows == 11);
        std::array<bench::Admissions::Clock::time_point, 2> reusable{};
        for (size_t i = 0; i < count; ++i) {
            auto [at, slot, released] = meter.admitted[i];
            assert(done[i] && at <= finished[i] && finished[i] <= released);
            assert(reusable[slot] <= at);
            reusable[slot] = released;
        }
    }
}
} // namespace

int main() {
    compare(true);
    compare(false);
}
