// A foreign CUDA graph is an ordinary asynchronous step. The caller keeps
// the stream, graph executables and graph-owned tensors alive until return.
#include "flash/graph_loop.hpp"
#include <cstdio>

using namespace flash::graph;

extern "C" int flash_graph_loop(CUstream stream, CUgraphExec init, CUgraphExec step, CUgraphExec end,
                                int steps, int depth, int mode, int chunk, int observer_us,
                                char* error, size_t bytes) noexcept {
    try {
        if (!init || !step || !end || steps <= 0 || depth < 1 || depth > flash::max_frames ||
            mode < 0 || mode > 2 || chunk <= 0 || chunk > steps || observer_us < 0)
            throw std::invalid_argument("invalid graph loop parameters");
        Driver driver{stream, init, step, end, steps};
        if (mode)
            for (int i = 0; i < depth; ++i) check(cuEventCreate(&driver.ready[i], CU_EVENT_DISABLE_TIMING));
        drive(driver, depth, mode, chunk, observer_us, [](int) {});
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(error, bytes, "%s", e.what());
        return -1;
    } catch (...) {
        std::snprintf(error, bytes, "unknown error");
        return -1;
    }
}
