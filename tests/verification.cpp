#include "task.hpp"
#include "../benchmarks/manual_join.hpp"
#include <atomic>
#include <array>
#include <string_view>

using namespace flash;
using test::Task;
using namespace std::chrono_literals;

namespace {
enum class Fault { none, launch, read, state, missing, short_row, zero, too_many, bad_token };

// Each slot normally produces two consecutive IDs. Odd inputs produce
// just one, followed by deliberately invalid padding. The two completion
// events can be signalled in either order.
struct Fake final : bench::JoinControl, Verification {
    static inline bool control = false;
    Fake() { manual = control; }
    struct Block {
        Tokens ids, lengths;
        bool read = false, updated = false;
        bool ordinary = false;
    };
    Block blocks[max_frames];
    std::array<int, 2> next{};
    int stride = 2;
    bool gate = true;
    bool mixed = false;
    Tokens positions;
    Fault fault{};
    std::atomic<bool> ready{true}, state{true};
    std::atomic<int> launches{}, first_poll{}, updates{}, delivered{}, releases{}, drains{};
    Verification* verification() noexcept override { return this; }
    int width() const noexcept override { return stride; }
    Mode mode(int frame) const noexcept override {
        if (mixed) return blocks[frame].ordinary ? Mode::ordinary : Mode::wait_for_count;
        return gate ? Mode::check_stop : Mode::ahead;
    }
    Samples accepted(int frame) const noexcept override { return blocks[frame].lengths; }
    void launch(int frame, Batch batch) override {
        if (fault == Fault::launch) throw std::runtime_error("launch");
        Block& block = blocks[frame];
        assert(block.ids.empty() || (block.read && block.updated));
        block = {};
        if (mixed) {
            const auto row = batch.rows.front();
            positions.push_back(row.position);
            block.ordinary = row.token != Row::previous || row.position >= 5;
        }
        for (int i : batch.select) {
            const auto row = batch.rows[i];
            int& id = next[row.slot];
            if (row.token != Row::previous) id = row.token;
            bool pair = id % 2 == 0;
            block.ids.push_back(++id);
            if (block.ordinary) continue;
            block.ids.push_back(pair ? ++id : -100);
            block.lengths.push_back(pair ? 2 : 1);
        }
        switch (fault) {
        case Fault::missing:
            block.lengths.clear();
            break;
        case Fault::short_row:
            block.ids.pop_back();
            break;
        case Fault::zero:
            block.lengths[0] = 0;
            break;
        case Fault::too_many:
            block.lengths[0] = 3;
            break;
        case Fault::bad_token:
            block.ids[0] = -1;
            break;
        default:
            break;
        }
        ++launches;
    }
    std::optional<Samples> poll(int frame) override {
        if (!first_poll) first_poll = launches.load();
        if (fault == Fault::read) throw std::runtime_error("read");
        if (!ready) return std::nullopt;
        auto& block = blocks[frame];
        assert(!std::exchange(block.read, true));
        ++delivered;
        return Samples(block.ids);
    }
    bool state_ready(int frame) override {
        if (fault == Fault::state) throw std::runtime_error("state");
        if (!state) return false;
        assert(!std::exchange(blocks[frame].updated, true));
        ++updates;
        return true;
    }
    void release(int) noexcept override { ++releases; }
    void drain() noexcept override { ++drains; }
};

void wait_for(const std::atomic<int>& counter, int target) {
    auto deadline = std::chrono::steady_clock::now() + 3s;
    while (counter < target) {
        assert(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
}

void early_cut() {
    Fake gpu;
    gpu.state = false;
    Engine e(gpu, {1, 32, 4}, 100);
    assert(gpu.selected == Fake::control);
    Tokens seen;
    Task a(e, {{10}, 12, 11, {}, [&](int id) { seen.push_back(id); }});
    Task b(e, {{50}, 8, -1, {}, {}, {52}});
    {
        Engine::Group group(e);
        a.start();
        b.start();
    }
    assert(a.get() == Tokens{11});
    assert(seen == Tokens{11});
    assert(gpu.first_poll == 1 && gpu.launches == 1);
    assert(gpu.updates == 0 && gpu.releases == 0);
    gpu.state = true;
    assert(b.get() == (Tokens{51, 52}));
    wait_for(gpu.releases, 2);
    assert(gpu.updates == 2 && gpu.launches == 2 && gpu.delivered == 2);
}

void overlap(int interval = 0) {
    for (bool gate : {true, false}) {
        Fake gpu;
        gpu.gate = gate;
        gpu.state = false;
        Engine e(gpu, {1, 32, 4, 2, {}, interval}, 100);
        Task t(e, {{10}, 12, 14});
        t.start();
        wait_for(gpu.launches, 2);
        // A checked nonterminal block starts the next one without waiting
        // for the first GPU update. Neither frame can be recycled yet.
        wait_for(gpu.delivered, 1);
        assert(gpu.first_poll == (gate ? 1 : 2));
        assert(gpu.launches == 2 && gpu.releases == 0);
        auto update = ex::schedule(e.get_scheduler()) | ex::then([&] { gpu.state = true; });
        assert(ex::sync_wait(std::move(update)));
        assert(t.get() == (Tokens{11, 12, 13, 14}));
        wait_for(gpu.releases, 1);
        assert(gpu.launches == (gate ? 2 : 3));
    }
    Fake gpu;
    gpu.ready = false;
    Engine e(gpu, {1, 32, 4}, 100);
    Task t(e, {{8}, 4});
    t.start();
    wait_for(gpu.updates, 1);
    assert(gpu.first_poll == 2 && gpu.delivered == 0 && gpu.releases == 0);
    gpu.ready = true;
    assert(t.get() == (Tokens{9, 10, 11, 12}));
    wait_for(gpu.releases, 1);
    assert(gpu.launches == 2);
}

void switch_modes() {
    Fake gpu;
    gpu.mixed = true;
    Engine engine(gpu, {1, 8, 1, 2}, 100);
    Task a(engine, {{9}, 7});
    a.start();
    assert(a.get() == (Tokens{10, 11, 12, 13, 14, 15, 16}));
    wait_for(gpu.releases, 1);
    // Prompt and first verification can overlap. Later positions must
    // include every accepted token, even with no stop IDs to check.
    assert(gpu.first_poll == 2);
    assert(gpu.positions == (Tokens{0, 1, 3, 5, 6}));
}

void mixed_lengths() {
    for (int depth : {1, 2}) {
        Fake gpu;
        Engine e(gpu, {2, 32, 2, depth}, 100);
        Task a(e, {{11}, 6}), b(e, {{20}, 7, -1, {}, {}, {23}});
        {
            Engine::Group group(e);
            a.start();
            b.start();
        }
        assert(a.get() == (Tokens{12, 13, 14, 15, 16, 17}));
        assert(b.get() == (Tokens{21, 22, 23}));
        wait_for(gpu.releases, 2);
        assert(gpu.launches == 4);
        std::stop_source stop;
        Tokens seen;
        Task c(e, {{8}, 6, -1, stop.get_token(), [&](int id) {
                       seen.push_back(id);
                       stop.request_stop();
                   }});
        c.start();
        assert(c.get().empty() && seen == Tokens{9});
        Task bad(e, {{4}, 3, -1, {}, [](int) { throw std::runtime_error("callback"); }});
        bad.start();
        bad.fails();
        Task good(e, {{1}, 1});
        good.start();
        assert(good.get() == Tokens{2});
    }
}

void shutdown_and_errors() {
    for (Fault fault : {Fault::launch, Fault::read, Fault::state, Fault::zero, Fault::too_many,
                        Fault::missing, Fault::short_row, Fault::bad_token}) {
        Fake gpu;
        gpu.fault = fault;
        gpu.ready = fault != Fault::state;
        gpu.state = fault == Fault::state;
        Engine e(gpu, {1, 32, 1}, 100);
        Task a(e, {{1}, 5, 10}), b(e, {{3}, 4});
        a.start();
        a.fails();
        b.start();
        b.fails();
        assert(gpu.drains == 1 && gpu.releases == 1);
    }
    Fake gpu;
    gpu.ready = gpu.state = false;
    auto e = std::make_unique<Engine>(gpu, Limits{1, 32, 4}, 100);
    Task t(*e, {{10}, 8});
    t.start();
    wait_for(gpu.launches, 2);
    e.reset();
    assert(t.get().empty() && gpu.drains == 1 && gpu.releases == 1);
    gpu.stride = 0;
    try {
        Engine invalid(gpu, {1, 32, 4}, 100);
        assert(false);
    } catch (const std::invalid_argument&) {
    }
}
} // namespace

int main(int argc, char** argv) {
    Fake::control = argc == 2 && std::string_view(argv[1]) == "--manual";
    early_cut();
    switch_modes();
    overlap();
    overlap(10'000'000);
    mixed_lengths();
    shutdown_and_errors();
}
