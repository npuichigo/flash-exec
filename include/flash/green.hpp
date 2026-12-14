#pragma once
#include "recording.hpp"
#include <algorithm>
#include <stdexcept>

namespace flash::qwen {
// Streams must exist before any graphs are captured. The two workloads may
// either share the whole device or have disjoint SM allocations.
struct Lanes {
    Lanes() = default;
    Lanes(const Lanes&) = delete;
    CUgreenCtx green[2]{};
    CUstream streams[2]{};
    void setup(int second_sms, int* observed, bool require_green = false) {
        auto check = [](CUresult code) {
            if (code == CUDA_SUCCESS) return;
            const char* message = nullptr;
            cuGetErrorString(code, &message);
            throw std::runtime_error(message ? message : "CUDA green context setup failed");
        };
        CUdevice device;
        check(cuCtxGetDevice(&device));
        CUdevResource full{}, parts[2]{};
        check(cuDeviceGetDevResource(device, &full, CU_DEV_RESOURCE_TYPE_SM));
        if (second_sms) {
            unsigned groups = 1;
            check(cuDevSmResourceSplitByCount(&parts[1], &groups, &full, &parts[0], 0, second_sms));
            if (groups != 1 || !parts[0].sm.smCount)
                throw std::runtime_error("cannot split SMs between both streams");
        } else if (require_green) {
            // Give each graph branch its own green context, both with
            // access to every SM. This is the shared placement control.
            parts[0] = parts[1] = full;
        }
        for (int i = 0; i < 2; ++i) {
            if (second_sms || require_green) {
                CUdevResourceDesc desc;
                check(cuDevResourceGenerateDesc(&desc, &parts[i], 1));
                check(cuGreenCtxCreate(&green[i], desc, device, CU_GREEN_CTX_DEFAULT_STREAM));
                check(cuGreenCtxStreamCreate(&streams[i], green[i], CU_STREAM_NON_BLOCKING, 0));
            } else
                check(cuStreamCreate(&streams[i], CU_STREAM_NON_BLOCKING));
            auto* seen = observed + i * 1024;
            probe_sms(streams[i], seen);
            auto n = second_sms ? parts[i].sm.smCount : full.sm.smCount;
            if (std::count(seen, seen + 1024, 1) != n)
                throw std::runtime_error("SM coverage on graph replay differs from allocation");
        }
        if (second_sms)
            for (int i = 0; i < 1024; ++i)
                if (observed[i] && observed[i + 1024])
                    throw std::runtime_error("overlapping green contexts");
    }
    ~Lanes() {
        for (auto s : streams)
            if (s) {
                cuStreamSynchronize(s);
                cuStreamDestroy(s);
            }
        for (auto g : green)
            if (g) cuGreenCtxDestroy(g);
    }
};

} // namespace flash::qwen
