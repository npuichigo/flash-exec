#include "flash/models/qwen3/model.hpp"
#include "flash/paged.hpp"
#include <cassert>
#include <iostream>

int main() {
    using flash::Trace;
    flash::qwen::Shape shape{1024, 3072, 16, 8, 28, 151936};
    auto t = flash::qwen::describe(shape, flash::qwen::Path::raw);
    auto lazy = flash::qwen::describe(shape);
    assert(t.regions.size() == lazy.regions.size() && t.nodes.size() == lazy.nodes.size());
    for (size_t i = 0; i < t.regions.size(); ++i) {
        auto& a = t.regions[i];
        auto& b = lazy.regions[i];
        assert(a.name == b.name && a.axes == b.axes && a.operations == b.operations);
        assert(a.inputs == b.inputs && a.outputs == b.outputs && a.waits == b.waits);
    }
    for (size_t i = 0; i < t.nodes.size(); ++i) {
        auto& a = t.nodes[i];
        auto& b = lazy.nodes[i];
        assert(a.name == b.name && a.region == b.region && a.dependencies == b.dependencies);
        assert(a.reads == b.reads && a.writes == b.writes);
    }
    assert(t.regions.size() == 3);
    const auto& trunk = t.regions[0];
    const auto& sample = t.regions[1];
    const auto& transfer = t.regions[2];
    assert(trunk.operations == 1 + 28 * 8 && sample.operations == 3);
    assert(trunk.inputs.contains("feedback") && trunk.outputs.contains("kv.27"));
    assert(trunk.outputs.contains("delta") && trunk.outputs.contains("residual"));
    assert(!trunk.outputs.contains("tmp"));
    assert(sample.inputs.contains("delta") && sample.inputs.contains("select"));
    assert(sample.outputs.contains("feedback") && sample.outputs.contains("result"));
    assert(sample.waits == std::set<int>{0} && transfer.waits == std::set<int>{1});
    assert(trunk.key(64, 1) == trunk.key(64, 8));
    assert(sample.key(64, 1) == sample.key(512, 1));
    assert(sample.key(64, 1) != sample.key(64, 8));

    // Mixed batches share a bounded set of backbone widths. The sampling
    // key above still uses the number of real predictions.
    using flash::PrefillPlan;
    static_assert(!PrefillPlan::mixed_bucket(96, 95));
    static_assert(PrefillPlan::mixed_bucket(513, 8192, true) == 576);
    static_assert(PrefillPlan::mixed_bucket(769, 8192, true) == 896);
    for (bool prepared : {false, true}) {
        int last = prepared ? 1024 : 512;
        for (int limit : {64, 65, 181, 512, 513, 769, 1009, 1024, 8192}) {
            std::set<int> widths;
            for (int n = 1; n <= limit; ++n) {
                auto width = PrefillPlan::mixed_bucket(n, limit, prepared);
                assert(width.has_value() == (n > 64 && n <= last));
                if (!width) continue;
                assert(n <= *width && *width <= limit);
                assert(PrefillPlan::mixed_bucket(*width, limit, prepared) == width);
                widths.insert(*width);
            }
            if (limit >= last) assert(widths.size() == (prepared ? 16 : 10));
        }
    }

    auto arena = flash::qwen::scratch(t, shape, {8, 2048, 512});
    auto& a = arena.offset;
    assert(a.at("x") == a.at("attn") && a.at("attn") == a.at("act"));
    assert(a.at("tmp") == a.at("delta") && a.at("tmp") == a.at("logits"));
    assert(a.at("residual") != a.at("tmp") && a.at("residual") != a.at("x"));
    assert(a.at("x") != a.at("tmp"));
    assert(arena.size == 512 * (1024 + 3072 + 6144));
    std::cout << "Qwen3 8 slots / 512 rows BF16 scratch bytes " << arena.size * 2 << "\n";
    Trace hazard;
    hazard.begin("producer");
    hazard.record("write", Trace::rows, {}, {"scratch"});
    hazard.begin("reader");
    hazard.record("read", Trace::fixed, {"scratch"}, {"other"});
    hazard.begin("reuse");
    hazard.record("overwrite", Trace::fixed, {}, {"scratch"});
    assert((hazard.nodes[2].dependencies == std::set<int>{0, 1}));
    assert(!hazard.regions[2].inputs.contains("scratch"));
    assert((hazard.regions[2].waits == std::set<int>{0, 1}));
    std::cout << "trace tests passed\n";
}
