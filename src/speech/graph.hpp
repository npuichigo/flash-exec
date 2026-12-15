#pragma once
#include "stage.hpp"
#include <cuda.h>

namespace flash::speech {
// Optional repeated work on a single batch. A split sequence lets the
// host check stop between replays. A conditional graph reads stop on
// the device. Both flags refer to the whole batch, never one client.
struct Sequence {
    CUgraphExec begin, end;
    std::int64_t* stop;
    int steps;
};

// One shape captured by a model backend. Control and output are pinned
// host buffers with one row per lane, owned by the graph package. Token
// graphs publish one int64 per row. Audio graphs publish samples floats.
struct Graph {
    CUstream stream;
    CUgraphExec replay;
    Route* control;
    void* output;
    int stage, key, lanes, samples;
    const Sequence* sequence = nullptr;
};
} // namespace flash::speech
