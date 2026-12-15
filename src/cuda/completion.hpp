#pragma once
#include "flash/graph.hpp"
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <utility>

namespace flash::cuda {
using Clock = std::chrono::steady_clock;

struct Timer {
    Clock::time_point start = Clock::now();
    double ms() const {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
};

// CUDA callbacks only wake the owner. The progress thread retires GPU
// work and submits the next launches. Batched services can independently
// schedule client delivery on other CPU threads.
struct Progress {
    std::mutex mutex;
    std::condition_variable changed;
    int pending = 0, ready = 0;
    bool timeout = false;

    void wait() noexcept {
        if (!pending) return;
        std::unique_lock lock(mutex);
        timeout = !changed.wait_for(lock, std::chrono::milliseconds(50), [&] { return ready; });
    }
};

struct Event {
    Progress& progress;
    bool complete = false;

    static void CUDA_CB signal(void* data) noexcept {
        auto& self = *static_cast<Event*>(data);
        std::lock_guard lock(self.progress.mutex);
        self.complete = true;
        ++self.progress.ready;
        self.progress.changed.notify_one();
    }
    void record(CUstream stream) {
        graph::check(cuLaunchHostFunc(stream, signal, this));
        ++progress.pending;
    }
    bool ready(CUstream stream) {
        {
            std::lock_guard lock(progress.mutex);
            if (std::exchange(complete, false)) {
                --progress.ready;
                --progress.pending;
                return true;
            }
        }
        // A CUDA context failure can prevent a host function from running.
        // Query only on timeout and never hold the callback's mutex here.
        if (progress.timeout) {
            auto status = cuStreamQuery(stream);
            if (status != CUDA_ERROR_NOT_READY) graph::check(status);
        }
        return false;
    }
};

} // namespace flash::cuda
