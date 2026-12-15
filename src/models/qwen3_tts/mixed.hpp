#pragma once
#include "../../speech/graph.hpp"
#include <algorithm>
#include <vector>

namespace flash::qwen3_tts {
struct TokenPosition {
    int slot, position;
};

// Prefix graphs produce embeddings. The main graph consumes one token per
// live frame and all real tokens per new prompt. Rows stay in slot order for
// delivery, even though the token buffer stores the live frames first.
struct MixedTalker {
    struct Step {
        CUgraphExec predict = nullptr;
        CUgraphExec embed = nullptr;
        const speech::Graph* combined = nullptr;
    };
    struct Bucket {
        int tokens;
        speech::Graph graph;
    };

    int capacity;
    const int* inputs;
    speech::Route *decode, *prompts;
    TokenPosition* tokens;
    std::vector<CUgraphExec> predictors, embeddings;
    std::vector<Bucket> buckets;

    Step arrange(std::span<speech::Route> rows) {
        auto live = [](auto row) { return row.begin != 0; };
        int frames = int(std::count_if(rows.begin(), rows.end(), live));
        if (!frames) return {}; // Plain prefill.
        Step step{predictors.at(frames - 1)};
        if (frames == int(rows.size())) {
            std::copy(rows.begin(), rows.end(), decode);
            return step;
        }

        int used = frames, d = 0, p = 0;
        for (auto& r : rows) {
            int slot = int(r.slot);
            int count = inputs[slot * (2 * capacity + 1)];
            if (live(r)) {
                // A frame numbered one follows the last prompt position.
                tokens[d] = {slot, count + int(r.begin) - 1};
                r.end = d + 1;
                decode[d++] = r;
            } else {
                for (int i = 0; i < count; ++i)
                    tokens[used++] = {slot, i};
                r.end = used;
                prompts[p++] = r;
            }
        }
        step.embed = embeddings.at(p - 1);
        for (auto& bucket : buckets) {
            if (bucket.tokens < used) continue;
            std::fill(tokens + used, tokens + bucket.tokens, TokenPosition{-1, 0});
            step.combined = &bucket.graph;
            return step;
        }
        throw std::logic_error("missing mixed prompt graph");
    }
};
} // namespace flash::qwen3_tts
