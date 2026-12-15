#pragma once
#include "model.hpp"
#include <atomic>
#include <cuda.h>

namespace flash::qwen {
// A closed batch with known prompt and output lengths can be bound once.
// Both graph templates borrow the runner's buffers. The stream outlives it.
struct Recording {
    std::unique_ptr<Runner> runner;
    CUgraph prefill{}, decode{};
    CUgraph signaled_prefill{}, signaled_decode{};
    int* progress{};
    std::vector<CUgraph> windows;
    std::vector<CUevent> tokens_ready;
    int* tokens{}; // pinned, time-major
    ~Recording();
};

std::unique_ptr<Recording> record(CUstream, const Weights&, Limits, const int* ids, int length,
                                  int outputs, int windows, bool compact = false);
// Each branch of this parent graph repeats just one captured model step.
void add_loops(Recording&, CUgraph parent, CUstream text, CUstream image, int prompt_length,
               CUgraph* dit, int steps, CUevent image_ready);
// The image executor grants the whole device at a step boundary. Only
// the text executor writes the counter, read after the request join.
struct Placement {
    std::atomic<bool> full{false};
    int full_decode_batches = 0;
};
std::unique_ptr<Runner> on_stream(const Weights&, Limits, Path, CUstream, Placement&);
void probe_sms(CUstream, int* observed);
} // namespace flash::qwen
