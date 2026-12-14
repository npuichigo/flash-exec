#pragma once
#include "graph.hpp"
#include <algorithm>
#include <chrono>
#include <thread>

namespace flash::graph {
using Clock = std::chrono::steady_clock;

// Baselines use the exact same executable graphs. Mode 0 queues them all
// with one boundary fence. Modes 1/2 compare direct and sender dispatch
// under an identical bound on outstanding feedback steps.
template <class Observe>
void drive(Driver& driver, int depth, int mode, int chunk, int observer_us, Observe observe) {
    if (mode == 0) {
        try {
            driver.submit({0, driver.steps});
            check(cuStreamSynchronize(driver.stream));
        } catch (...) {
            driver.drain();
            throw;
        }
        return;
    }
    int next = 0, completed = 0;
    auto finish = [&](Request, int through) { completed = through; };
    Queue::Window<decltype(finish)> frames(driver, depth, finish);
    try {
        while (completed < driver.steps) {
            // The direct comparison has fixed-size chunks except for the tail.
            auto full = [&] { return mode == 1 ? (next - completed) / chunk >= depth : frames.full(); };
            while (next < driver.steps && !full()) {
                Request r{next, next + std::min(chunk, driver.steps - next)};
                if (mode == 1)
                    driver.launch(next / chunk % depth, r);
                else
                    frames.submit(r);
                next = r.end;
            }
            observe(next);
            if (mode == 1) {
                if (auto through = driver.poll(completed / chunk % depth))
                    completed = *through;
                else {
                    std::this_thread::yield();
                    continue;
                }
            } else if (!frames.poll()) {
                std::this_thread::yield();
                continue;
            }
            // Optional controlled host service time, identical for both routes.
            if (observer_us) {
                auto until = Clock::now() + std::chrono::microseconds(observer_us);
                while (Clock::now() < until) {
                }
            }
        }
    } catch (...) {
        frames.shutdown(std::current_exception());
        throw;
    }
}
} // namespace flash::graph
