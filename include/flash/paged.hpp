#pragma once
#include "batch.hpp"
#include <algorithm>
#include <cassert>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

namespace flash {
// One table shared by all layers. Reserve only the pages a request can
// reach. A pending request never holds a partial allocation.
struct Pages {
    static constexpr int size = 256;
    static int count(int tokens) { return (tokens + size - 1) / size; }
    int width, capacity;
    std::vector<int> map, free, lengths;
    bool changed = false;
    int high_water = 0;

    Pages(int slots, int context, int budget)
        : width(count(context)), capacity(budget ? std::min(slots * width, budget / size)
                                                 : slots * width),
          map(slots * width), lengths(slots) {
        if (capacity < width) throw std::invalid_argument("KV budget must fit a full context");
        free.resize(capacity);
        std::iota(free.rbegin(), free.rend(), 0);
    }

    bool acquire(int slot, int tokens) {
        int n = count(tokens);
        assert(!lengths[slot] && n > 0 && n <= width);
        if (n > int(free.size())) return false;
        lengths[slot] = n;
        for (int j = 0; j < n; ++j) {
            map[slot * width + j] = free.back();
            free.pop_back();
        }
        high_water = std::max(high_water, capacity - int(free.size()));
        changed = true;
        return true;
    }
    void release(int slot) {
        for (int j = lengths[slot] - 1; j >= 0; --j)
            free.push_back(map[slot * width + j]);
        lengths[slot] = 0;
    }
};

// The SM90 persistent scheduler consumes one list of query tiles per SM.
// A list entry covers one head and up to 128 consecutive queries of a
// single slot. The KV prefix may have been prepared in an earlier frame.
struct PrefillPlan {
    static constexpr int tile = 128;
    static constexpr int first_mixed = 65;

    // Ten widths on demand, or sixteen at startup. The final bucket can
    // be shorter than the nominal width when the row limit cuts it off.
    static constexpr std::optional<int> mixed_bucket(int rows, int limit, bool prepared = false) {
        if (rows < first_mixed || rows > (prepared ? 1024 : 512) || rows > limit) return std::nullopt;
        int step = rows <= 256 ? 32 : (rows <= 768 ? 64 : 128);
        return std::min(limit, (rows + step - 1) / step * step);
    }

    struct Tile {
        int index, start, slot, length, prefix;
        int cost() const { return prefix - length + std::min(length, (index + 1) * tile); }
    };
    int sms, heads, width, stride;
    std::vector<Tile> work;
    PrefillPlan(int sm_count, int num_heads, int slots, int rows, int page_stride)
        : sms(sm_count), heads(num_heads), width(page_stride),
          stride((slots + rows / tile) * heads) {
        work.reserve(stride / heads);
    }
    int words() const { return sms + 1 + 7 * stride; }
    void build(std::span<const Row> rows, int* dst, int first = 0) {
        work.clear();
        for (int i = first; i < int(rows.size());) {
            int end = i + 1;
            while (end < int(rows.size()) && rows[end].slot == rows[i].slot) ++end;
            for (int q = 0; q < end - i; q += tile)
                work.push_back({q / tile, i, rows[i].slot, end - i, rows[end - 1].position + 1});
            i = end;
        }
        std::sort(work.begin(), work.end(),
                  [](auto a, auto b) { return a.cost() > b.cost(); });
        int total = int(work.size()) * heads;
        if (total > stride) throw std::logic_error("non-contiguous query groups");
        // Distribute expensive and cheap tiles across SM queues in a zigzag.
        int idx = 0;
        int* jobs = dst + sms + 1;
        for (int sm = 0; sm < sms; ++sm) {
            dst[sm] = idx;
            for (int wave = 0; wave * sms < total; ++wave) {
                int t = wave * sms + (wave % 2 ? sms - sm - 1 : sm);
                if (t >= total) continue;
                auto job = work[t / heads];
                jobs[idx] = t % heads;
                jobs[stride + idx] = job.index;
                jobs[2 * stride + idx] = job.start;
                jobs[3 * stride + idx] = job.slot * width;
                jobs[4 * stride + idx] = job.length;
                jobs[5 * stride + idx] = job.prefix;
                jobs[6 * stride + idx] = job.slot;
                ++idx;
            }
        }
        dst[sms] = idx;
    }
};
} // namespace flash
