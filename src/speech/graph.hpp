#pragma once
#include "stage.hpp"
#include <cuda.h>

namespace flash::speech {
// One shape captured by a model backend. Control and output are pinned
// host buffers with one row per lane, owned by the graph package. Token
// graphs publish one int64 per row. Audio graphs publish samples floats.
struct Graph {
    CUstream stream;
    CUgraphExec replay;
    Route* control;
    void* output;
    int stage, key, lanes, samples;
};
} // namespace flash::speech
