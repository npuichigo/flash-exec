#pragma once
#include <algorithm>
#include <initializer_list>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace flash {
// One initialization-time traversal of the model. Buffers name physical
// storage, so overwriting scratch is ordered after its last readers too.
struct Trace {
    enum Axis : unsigned { fixed = 0, rows = 1, samples = 2 };
    struct Region {
        std::string name;
        std::set<std::string> inputs, outputs;
        std::set<int> waits;
        unsigned axes = fixed;
        int operations = 0;

        // Only shape parameters used by this region specialize its graph.
        std::pair<int, int> key(int n, int count) const {
            return {axes & rows ? n : 0, axes & samples ? count : 0};
        }
    };
    struct Node {
        std::string name;
        int region;
        std::set<int> dependencies;
        std::set<std::string> reads, writes;
    };
    std::vector<Region> regions;
    std::vector<Node> nodes;

    void begin(std::string name) {
        Region r{};
        r.name = std::move(name);
        regions.push_back(std::move(r));
    }
    using Names = std::initializer_list<std::string>;
    void record(std::string name, Axis axis, Names reads, Names writes) {
        if (regions.empty()) throw std::logic_error("operation outside region");
        int region = int(regions.size()) - 1;
        int id = int(nodes.size());
        nodes.push_back({std::move(name), region, {}, reads, writes});
        auto& r = regions.back();
        ++r.operations;
        r.axes |= axis;
        auto depend = [&](int prev) {
            if (prev < 0 || prev == id) return;
            nodes[id].dependencies.insert(prev);
            int producer = nodes[prev].region;
            if (producer != region) r.waits.insert(producer);
        };
        for (const auto& b : reads) {
            auto& use = usages[b];
            depend(use.writer);
            if (use.writer < 0 || nodes[use.writer].region != region) {
                r.inputs.insert(b);
                if (use.writer >= 0) regions[nodes[use.writer].region].outputs.insert(b);
            }
            use.readers.insert(id);
        }
        for (const auto& b : writes) {
            auto& use = usages[b];
            depend(use.writer);
            for (int prev : use.readers)
                depend(prev);
            use.readers.clear();
            use.writer = id;
        }
    }
    // Values that escape the forward (e.g. state consumed on a later tick).
    void retain(const std::string& name) {
        int writer = usages.at(name).writer;
        if (writer < 0) throw std::logic_error("retained value has no producer");
        regions[nodes[writer].region].outputs.insert(name);
        retained.insert(name);
    }
    struct Workspace {
        std::map<std::string, size_t> offset;
        size_t size = 0;
    };

    // Compute-stream scratch only. Walk backwards so repeated overwrites
    // of one logical name leave holes between uses. Include both inputs
    // and outputs during the call itself (e.g. GEMM cannot alias either).
    Workspace pack(const std::map<std::string, size_t>& sizes) const {
        std::map<std::string, std::set<std::string>> conflicts;
        std::set<std::string> live;
        for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
            auto during = live;
            for (auto& name : it->writes) {
                if (sizes.contains(name)) during.insert(name);
                live.erase(name);
            }
            for (auto& name : it->reads) {
                if (!sizes.contains(name)) continue;
                live.insert(name);
                during.insert(name);
            }
            for (auto& name : during)
                conflicts[name].insert(during.begin(), during.end());
        }
        if (!live.empty()) throw std::logic_error("persistent input cannot be scratch");
        std::vector<std::pair<size_t, std::string>> order;
        for (auto& [name, size] : sizes) {
            if (retained.contains(name) || !size || !conflicts.contains(name))
                throw std::logic_error("invalid scratch buffer");
            order.emplace_back(size, name);
        }
        std::sort(order.rbegin(), order.rend());
        struct Block {
            size_t offset;
            std::set<std::string> excluded;
        };
        std::vector<Block> blocks;
        Workspace workspace;
        for (auto& [size, name] : order) {
            auto block = std::find_if(blocks.begin(), blocks.end(),
                                      [&](auto& b) { return !b.excluded.contains(name); });
            if (block == blocks.end()) {
                blocks.push_back({workspace.size, {}});
                block = blocks.end() - 1;
                workspace.size += size;
            }
            block->excluded.insert(conflicts[name].begin(), conflicts[name].end());
            workspace.offset[name] = block->offset;
        }
        return workspace;
    }

  private:
    struct Use {
        int writer = -1;
        std::set<int> readers;
    };
    std::map<std::string, Use> usages;
    std::set<std::string> retained;
};
} // namespace flash
