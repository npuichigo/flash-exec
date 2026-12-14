#pragma once
#include "frames.hpp"
#include <cuda.h>
#include <stdexcept>

namespace flash::graph {
inline void check(CUresult status) {
    if (status == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(message ? message : "CUDA driver operation failed");
}
struct Request {
    int begin, end;
};
struct Driver {
    CUstream stream;
    CUgraphExec prologue, step, epilogue;
    int steps;
    CUevent ready[max_frames]{};
    int through[max_frames]{};
    const CUgraphExec* sequence{};

    void submit(Request r) {
        if (!r.begin && prologue) check(cuGraphLaunch(prologue, stream));
        for (int i = r.begin; i < r.end; ++i)
            check(cuGraphLaunch(sequence ? sequence[i] : step, stream));
        if (r.end == steps && epilogue) check(cuGraphLaunch(epilogue, stream));
    }
    void launch(int id, Request r) {
        submit(r);
        through[id] = r.end;
        check(cuEventRecord(ready[id], stream));
    }
    std::optional<int> poll(int id) {
        auto status = cuEventQuery(ready[id]);
        if (status == CUDA_ERROR_NOT_READY) return std::nullopt;
        check(status);
        return through[id];
    }
    void drain() noexcept { cuStreamSynchronize(stream); }
    ~Driver() {
        for (auto e : ready)
            if (e) cuEventDestroy(e);
    }
};

using Queue = FrameQueue<Driver, Request, int>;
} // namespace flash::graph
