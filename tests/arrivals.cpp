#include "../benchmarks/arrivals.hpp"
#include "../examples/count_up.hpp"
#include <array>
#include <cassert>

using namespace flash;
namespace {
using Clock = std::chrono::steady_clock;
// Each arrival has its own life cycle. A single bad request must not
// prevent another arrival from starting or discard its successful reply.
void run(bool callback, int fault) {
    example::CountUp gpu;
    Engine engine(gpu, {2, 16, 4}, 100);
    auto worker = engine.get_scheduler();
    auto owner = std::get<0>(
        *ex::sync_wait(ex::schedule(worker) | ex::then([] { return std::this_thread::get_id(); })));
    exec::timed_thread_context timer;
    constexpr std::array offsets{0, 500, 500, 700, 2000};
    std::array<Tokens, offsets.size()> answers;
    std::array<Clock::time_point, offsets.size()> starts;
    std::stop_source stop;
    stop.request_stop();
    auto submit = [&](size_t i) {
        starts[i] = Clock::now();
        assert(owner != std::this_thread::get_id());
        if (i == 1 && fault == 1) throw std::runtime_error("factory");
        Request r{{int(i + 10)}, 3};
        if (i == 1 && fault == 2) r.prompt.clear();
        if (i == 1 && fault == 3) r.stop = stop.get_token();
        return r;
    };
    auto consume = [&](size_t i, Tokens ids) {
        assert(owner == std::this_thread::get_id());
        if (i == 1 && fault == 4) throw std::runtime_error("reply");
        assert(answers[i].empty());
        answers[i] = std::move(ids);
    };
    const auto origin = Clock::now() + std::chrono::milliseconds(2);
    try {
        bench::online(worker, timer.get_scheduler(), origin, offsets, callback, submit, consume);
        assert(!fault);
    } catch (const std::invalid_argument&) {
        assert(fault == 2);
    } catch (const std::runtime_error& e) {
        const char* expected[] = {"", "factory", "", "arrival or generation stopped", "reply"};
        assert(fault && std::string_view(e.what()) == expected[fault]);
    }
    for (size_t i = 0; i < offsets.size(); ++i) {
        assert(starts[i] >= origin + std::chrono::microseconds(offsets[i]));
        if (i == 1 && fault)
            assert(answers[i].empty());
        else
            assert(answers[i] == (Tokens{int(i + 11), int(i + 12), int(i + 13)}));
    }
}
} // namespace
int main() {
    for (bool control : {false, true})
        for (int fault = 0; fault <= 4; ++fault)
            run(control, fault);
}
