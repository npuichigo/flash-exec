// CUDA graph policy for fixed-length, non-cancellable batches. All policies
// use the same model kernels, pinned results and timing events.
#include "flash/graph_loop.hpp"
#include "flash/progress.hpp"
#include "flash/models/qwen3/recording.hpp"
#include <exec/single_thread_context.hpp>
#include <chrono>
#include <cstdio>
#include <unordered_map>

namespace {
using flash::graph::check;
using Clock = std::chrono::steady_clock;
constexpr int batch = 8;
enum Mode {
    text,
    image,
    serial,
    streams,
    forked,
    streams_after,
    forked_after,
    window_1,
    window_5,
    window_1_d1,
    callback,
    signal,
    callback_image_first,
    sender,
    consumer,
    conditional,
    inline_loop
};

struct Event {
    CUevent handle{};
    Event() { check(cuEventCreate(&handle, CU_EVENT_DEFAULT)); }
    ~Event() { cuEventDestroy(handle); }
};

struct Graph {
    CUgraph graph{};
    CUgraphExec exec{};
    Graph() { check(cuGraphCreate(&graph, 0)); }
    Graph(const Graph&) = delete;
    ~Graph() {
        if (exec) cuGraphExecDestroy(exec);
        cuGraphDestroy(graph);
    }
    CUgraphNode add(CUgraph child, CUgraphNode after = nullptr) {
        CUgraphNode node{};
        check(cuGraphAddChildGraphNode(&node, graph, after ? &after : nullptr, after ? 1 : 0, child));
        return node;
    }
    void marker(CUgraphNode parent, CUevent event) {
        CUgraphNode node{};
        check(cuGraphAddEventRecordNode(&node, graph, &parent, 1, event));
    }
    void build() { check(cuGraphInstantiate(&exec, graph, 0)); }
    void launch(CUstream s) { check(cuGraphLaunch(exec, s)); }
};

struct Windows {
    std::vector<std::unique_ptr<Graph>> graphs;
    std::vector<CUgraphExec> program;
    void build(const std::vector<CUgraph>& text_parts, CUgraph* dit, int steps, CUevent ready,
               int size) {
        int n = int(text_parts.size());
        for (int i = 0; i < n; i += size) {
            auto g = std::make_unique<Graph>();
            int end = std::min(i + size, n);
            CUgraphNode x{}, y{};
            for (int j = i; j < end; ++j)
                x = g->add(text_parts[j], x);
            if (!i) y = g->add(dit[0]);
            for (int j = i * steps / n; j < end * steps / n; ++j)
                y = g->add(dit[1], y);
            if (end == n) g->marker(g->add(dit[2], y), ready);
            g->build();
            program.push_back(g->exec);
            graphs.push_back(std::move(g));
        }
    }
};

// A launch can block its caller long after the first D2H has completed.
// Deliver the IDs from a CUDA host node. The callback never calls CUDA and
// never waits. A separate dependency chain keeps token delivery in order
// without making the next decode kernel wait for the consumer.
struct Notice {
    const int* pinned{};
    int* sink{};
    double* time{};
    Clock::time_point start;
    static void CUDA_CB deliver(void* data) noexcept {
        auto& n = *static_cast<Notice*>(data);
        std::copy_n(n.pinned, batch, n.sink);
        *n.time = std::chrono::duration<double, std::milli>(Clock::now() - n.start).count();
    }
};

void attach(CUgraph graph, const std::vector<CUevent>& events, Notice* notices, int first, int end) {
    size_t size = 0;
    check(cuGraphGetNodes(graph, nullptr, &size));
    std::vector<CUgraphNode> nodes(size);
    check(cuGraphGetNodes(graph, nodes.data(), &size));
    std::unordered_map<CUevent, CUgraphNode> ready;
    for (auto node : nodes) {
        CUgraphNodeType type;
        check(cuGraphNodeGetType(node, &type));
        if (type != CU_GRAPH_NODE_TYPE_EVENT_RECORD) continue;
        CUevent event;
        check(cuGraphEventRecordNodeGetEvent(node, &event));
        ready.emplace(event, node);
    }
    CUgraphNode prev{};
    for (int j = first; j < end; ++j) {
        CUDA_HOST_NODE_PARAMS params{Notice::deliver, notices + j};
        CUgraphNode parents[] = {ready.at(events[j]), prev};
        check(cuGraphAddHostNode(&prev, graph, parents, prev ? 2 : 1, &params));
    }
}

struct Pair {
    CUstream a, b;
    std::unique_ptr<flash::qwen::Recording> llm;
    Event begin, image_ready;
    std::vector<Notice> notices;
    Graph prompt, decode, diffusion, joint, gated, streamed, reversed, signaled, loops;
    Windows narrow, wide;
    std::optional<exec::single_thread_context> launcher;

    Pair(CUstream a, CUstream b, const char* file, const int* ids, int input, int output, CUgraph* dit,
         int steps)
        : a(a), b(b) {
        if (!a || !b || a == b || !file || !dit || !dit[0] || !dit[1] || !dit[2] || steps < 1 ||
            steps > 1000 || output > 512)
            throw std::invalid_argument("invalid graph inputs");
        flash::qwen::Weights weights(file);
        const bool compact = std::getenv("FLASH_LOOP_ONLY");
        try {
            int n = std::getenv("FLASH_WINDOWS") ? std::min(steps, output - 1) : 0;
            llm = flash::qwen::record(a, weights, {batch, 2048, 8192}, ids, input, output, n, compact);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("Qwen recording failed: ") + e.what());
        }
        if (compact || std::getenv("FLASH_LOOPS")) {
            // Driver 615.71.09 faulted while instantiating two parallel
            // WHILE nodes on ordinary streams. The shared control uses
            // separate full-device green contexts for both branches.
            CUgreenCtx x{}, y{};
            check(cuStreamGetGreenCtx(a, &x));
            check(cuStreamGetGreenCtx(b, &y));
            if (!x || !y || x == y)
                throw std::invalid_argument("parallel loops require distinct green contexts");
            flash::qwen::add_loops(*llm, loops.graph, a, b, input, dit, steps, image_ready.handle);
            loops.build();
        }
        if (compact) return;
        prompt.add(llm->prefill);
        decode.add(llm->decode);
        auto parent = diffusion.add(dit[0]);
        for (int i = 0; i < steps; ++i)
            parent = diffusion.add(dit[1], parent);
        parent = diffusion.add(dit[2], parent);
        diffusion.marker(parent, image_ready.handle);

        // Two roots, or one root with two outgoing edges after the first token.
        auto p = joint.add(llm->prefill);
        joint.add(llm->decode, p);
        joint.add(diffusion.graph);
        auto gate = gated.add(llm->prefill);
        gated.add(llm->decode, gate);
        gated.add(diffusion.graph, gate);
        for (auto* g : {&prompt, &decode, &diffusion, &joint, &gated})
            g->build();
        narrow.build(llm->windows, dit, steps, image_ready.handle, 1);
        wide.build(llm->windows, dit, steps, image_ready.handle, 5);
        if (llm->progress) {
            auto ready = signaled.add(llm->signaled_prefill);
            signaled.add(llm->signaled_decode, ready);
            signaled.add(diffusion.graph, ready);
            signaled.build();
        }
        if (std::getenv("FLASH_CALLBACK")) {
            // Earlier child nodes have their own copies of the two graphs.
            notices.resize(output);
            attach(llm->prefill, llm->tokens_ready, notices.data(), 0, 1);
            attach(llm->decode, llm->tokens_ready, notices.data(), 1, output);
            auto ready = streamed.add(llm->prefill);
            streamed.add(llm->decode, ready);
            streamed.add(diffusion.graph, ready);
            streamed.build();
            ready = reversed.add(llm->prefill);
            reversed.add(diffusion.graph, ready);
            reversed.add(llm->decode, ready);
            reversed.build();
        }
    }
    void drain() noexcept {
        cuStreamSynchronize(a);
        cuStreamSynchronize(b);
    }
    ~Pair() { drain(); }
    void run(int mode, int* ids, double* times, double* stats) {
        const bool looping = mode == conditional || mode == inline_loop;
        if (mode < text || mode > inline_loop || !(looping ? loops.exec : prompt.exec))
            throw std::invalid_argument("graph mode not enabled");
        const bool composed = mode == sender || mode == consumer || looping;
        if (composed && !llm->progress) throw std::logic_error("progress signal not enabled");
        if (composed && mode != inline_loop && !launcher) launcher.emplace();
        const bool window = mode >= window_1 && mode <= window_1_d1;
        const bool host_nodes = mode == callback || mode == callback_image_first;
        auto& program = mode == window_5 ? wide.program : narrow.program;
        flash::graph::Driver driver{a, nullptr, nullptr, nullptr, int(program.size())};
        int depth = mode == window_1_d1 ? 1 : 2;
        if (window) {
            if (program.empty()) throw std::logic_error("no segmented graphs captured");
            driver.sequence = program.data();
            for (int i = 0; i < depth; ++i)
                check(cuEventCreate(&driver.ready[i], CU_EVENT_DISABLE_TIMING));
        }
        auto start = Clock::now();
        auto submitted = start;
        const int outputs = int(llm->tokens_ready.size());
        int delivered = 0;
        auto observe = [&](int limit, bool wait) {
            while (delivered < limit) {
                auto event = llm->tokens_ready[delivered];
                auto rc = wait ? cuEventSynchronize(event) : cuEventQuery(event);
                if (rc == CUDA_ERROR_NOT_READY) return;
                check(rc);
                std::copy_n(llm->tokens + delivered * batch, batch, ids + delivered * batch);
                times[outputs + delivered] =
                    std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                ++delivered;
            }
        };
        stats[3] = 0;
        std::jthread observer;
        check(cuEventRecord(begin.handle, a));
        if (composed) {
            flash::Milestones ready(*llm->progress);
            ready.publish(0);
            auto launch = [&] {
                (looping ? loops : signaled).launch(a);
                submitted = Clock::now();
                check(cuStreamSynchronize(a));
            };
            auto copy = [&](int j) {
                std::copy_n(llm->tokens + j * batch, batch, ids + j * batch);
                times[outputs + j] =
                    std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            };
            if (mode == inline_loop) {
                loops.launch(a);
                submitted = Clock::now();
                // The compact submission returns early enough for this
                // caller to drive the mapped counter. Also check the stream
                // occasionally so failures cannot strand a waiting sender.
                unsigned polls = 0;
                CUresult status = CUDA_ERROR_NOT_READY;
                auto poll = [&]() noexcept {
                    if (status == CUDA_ERROR_NOT_READY && !(++polls % 256)) {
                        status = cuStreamQuery(a);
                        if (status != CUDA_ERROR_NOT_READY) ready.finish();
                    }
                };
                try {
                    flash::drive_progress(ready, flash::deliveries(ready, outputs, copy), poll);
                } catch (...) {
                    if (status != CUDA_ERROR_NOT_READY) check(status);
                    throw;
                }
                check(cuStreamSynchronize(a));
            } else if (mode != sender) {
                if (!flash::ex::sync_wait(
                        flash::observe_on(launcher->get_scheduler(), ready, outputs, launch, copy)))
                    throw std::runtime_error("observation stopped");
            } else {
                CUcontext current{};
                check(cuCtxGetCurrent(&current));
                auto on_worker = [&] {
                    check(cuCtxPushCurrent(current));
                    struct Pop {
                        ~Pop() {
                            CUcontext unused;
                            cuCtxPopCurrent(&unused);
                        }
                    } pop;
                    launch();
                };
                flash::drive_progress(ready, flash::with_progress(launcher->get_scheduler(), ready,
                                                                  outputs, on_worker, copy));
            }
        } else if (mode == signal) {
            if (!llm->progress) throw std::logic_error("progress signal not enabled");
            static_assert(std::atomic_ref<int>::is_always_lock_free);
            std::atomic_ref<int>(*llm->progress).store(0, std::memory_order_relaxed);
            observer = std::jthread([&](std::stop_token stop) {
                std::atomic_ref<int> progress(*llm->progress);
                while (delivered < outputs) {
                    if (delivered < progress.load(std::memory_order_acquire)) {
                        std::copy_n(llm->tokens + delivered * batch, batch, ids + delivered * batch);
                        times[outputs + delivered] =
                            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                        ++delivered;
                    } else if (stop.stop_requested()) {
                        if (progress.load(std::memory_order_acquire) <= delivered) return;
                    } else
                        std::this_thread::yield();
                }
            });
            signaled.launch(a);
        } else if (host_nodes) {
            if (notices.empty()) throw std::logic_error("host nodes not enabled");
            std::fill_n(times + outputs, outputs, 0.);
            for (int j = 0; j < outputs; ++j)
                notices[j] = {llm->tokens + j * batch, ids + j * batch, times + outputs + j, start};
            (mode == callback ? streamed : reversed).launch(a);
        } else if (window) {
            prompt.launch(a);
            // The same sender queue as the standalone diffusion loop. Check
            // for the first token as soon as the bounded launch returns.
            flash::graph::drive(driver, depth, 2, 1, 0, [&](int next) {
                if (submitted == start) submitted = Clock::now();
                int count = int(llm->windows.size());
                int launched = std::min(count, next * (mode == window_5 ? 5 : 1));
                // Events in future windows may still refer to a previous replay.
                observe(1 + launched * (outputs - 1) / count, false);
            });
        } else if (mode == forked || mode == forked_after) {
            (mode == forked ? joint : gated).launch(a);
        } else {
            if (mode == image || mode == streams) check(cuStreamWaitEvent(b, begin.handle, 0));
            if (mode != image) {
                prompt.launch(a);
                if (mode == streams_after) check(cuStreamWaitEvent(b, llm->tokens_ready.front(), 0));
                decode.launch(a);
                if (mode == serial) check(cuStreamWaitEvent(b, llm->tokens_ready.back(), 0));
            }
            if (mode != text) diffusion.launch(b);
        }
        if (!window && !composed) submitted = Clock::now();
        // Default policies use the launch thread for observation. The
        // signal and callback controls observe from independent threads.
        if (mode != image && !host_nodes && mode != signal && !composed) observe(outputs, true);
        if (!composed) check(cuStreamSynchronize(a));
        if (mode == signal) {
            observer.request_stop();
            observer.join();
            if (delivered != outputs) throw std::logic_error("missing GPU progress");
        }
        if (mode != image) stats[3] = times[outputs];
        if (mode != text && mode < forked_after && mode != forked) check(cuStreamSynchronize(b));
        stats[0] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        stats[1] = std::chrono::duration<double, std::micro>(submitted - start).count();
        auto stamp = [&](CUevent event) {
            float ms;
            check(cuEventElapsedTime(&ms, begin.handle, event));
            return double(ms);
        };
        if (looping) {
            // Event nodes are not supported inside a conditional body.
            // Every delivery is timed on the CPU by the progress sender.
            times[0] = stamp(llm->tokens_ready.front());
            times[outputs - 1] = stamp(llm->tokens_ready.back());
        } else if (mode != image) {
            for (size_t j = 0; j < llm->tokens_ready.size(); ++j)
                times[j] = stamp(llm->tokens_ready[j]);
        }
        if (mode != text) stats[2] = stamp(image_ready.handle);
    }
};
} // namespace

extern "C" void* flash_fork_init(CUstream a, CUstream b, const char* weights, const int* ids, int input,
                                 int output, CUgraph* dit, int steps, char* error,
                                 size_t bytes) noexcept {
    try {
        return new Pair(a, b, weights, ids, input, output, dit, steps);
    } catch (const std::exception& e) {
        std::snprintf(error, bytes, "%s", e.what());
        return nullptr;
    }
}

extern "C" int flash_fork_run(Pair* context, int mode, int* ids, double* times, double* stats,
                              char* error, size_t bytes) noexcept {
    try {
        context->run(mode, ids, times, stats);
        return 0;
    } catch (const std::exception& e) {
        context->drain();
        std::snprintf(error, bytes, "%s", e.what());
        return -1;
    }
}
extern "C" void flash_fork_close(Pair* context) noexcept {
    delete context;
}
