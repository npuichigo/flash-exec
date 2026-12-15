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
        assert(meter.prefill.rows == count);
        assert(meter.prefill.steps >= (count + 1) / 2 && meter.prefill.steps <= count);
        std::array<bench::Admissions::Clock::time_point, 2> reusable{};
        for (size_t i = 0; i < count; ++i) {
            auto [at, slot, released] = meter.admitted[i];
            assert(done[i] && at <= finished[i] && finished[i] <= released);
            assert(reusable[slot] <= at);
            reusable[slot] = released;
        }
    }
}
void split_prompt() {
    struct Split : example::CountUp {
        example::CountUp prompts;
        Runner* prompt_runner() noexcept override { return &prompts; }
    } gpu;
    bench::Admissions meter(gpu, 1, 1);
    Engine engine(meter, {1, 8, 2}, 100);
    for (int n : {3, 1}) {
        meter.begin(1);
        auto reply = ex::sync_wait(engine.generate({Tokens(n, 17), 1}));
        assert(reply && std::get<0>(*reply) == Tokens({18}));
        meter.wait();
        assert(meter.steps == 0 && meter.rows == 0);
        assert(meter.prefill.steps == size_t((n + 1) / 2) && meter.prefill.rows == size_t(n));
    }
}
} // namespace

int main() {
    compare(true);
    compare(false);
    split_prompt();
}
