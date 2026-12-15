#pragma once
#include "flash/batch.hpp"
#include <optional>

namespace flash::qwen {
enum class Path { raw, sender };
enum class Backend { custom, nvexec };
enum class Attention { automatic, contiguous, flashinfer, fa3 };

// Explicit Options are local to the runner. Only from_environment reads the
// process settings used by the CLI and by calls that omit Options.
struct Options {
    Path path = Path::sender;
    Backend backend = Backend::custom;
    Attention attention = Attention::automatic; // FlashInfer on Hopper, contiguous elsewhere
    bool graphs = true;
    bool fast = true;
    bool high_priority = false;
    bool trace = false;
    bool copy_stream = true; // false queues asynchronous readback on the compute stream
    // Zero plans the next batch immediately. A positive value waits until
    // this many layers remain in the running step. Requires depth two to overlap.
    int lookahead_layers = 0;

    // Hopper. An empty budget uses available memory, zero reserves the entire
    // slot table. Positive budgets are in tokens rounded down to whole pages.
    std::optional<int> kv_tokens;
    bool buckets = true; // group decode batches and mixed FlashInfer prompts for graph reuse
    // Build mixed-prompt backbone graphs at startup, including widths up
    // to 1024 rows. The default captures through 512 rows on demand.
    bool prepare_mixed = false;
    bool pack = true;
    bool separate = true;
    int sharing = 4; // maximum query heads sharing each KV read
    // 0 uses FP32 probabilities. 1 uses shared BF16 probabilities for four
    // queries per KV read. 2 uses register BF16 probabilities for two or four.
    int mma = 0;
    int fa3_min = 0; // minimum padded decode batch, zero disables
    int xqa_min = 0;
    bool tune_gemm = false;
    // Verify up to three proposed continuations from each request's own
    // token history on small, greedy decode batches.
    bool suffix = false;

    // Empty uses one compute lane. Zero uses two ordinary streams. A positive
    // SM count partitions the device for concurrent prefill and decode.
    std::optional<int> prefill_sms;
    bool fixed_partition = false;
    bool full_prefill = false; // allow full-device prefill on borrowed streams

    static Options from_environment();
    void validate(Limits limits) const;
};

Path path_from_env();
} // namespace flash::qwen
