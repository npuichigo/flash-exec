#pragma once

#include <nvexec/stream_context.cuh>
#include <exception>
#include <stdexcept>

// nvexec has no public adaptor for importing a stream into a receiver. Keep
// all dependencies on its pinned internal API here. One provider lives for
// the entire runner so graph hits, cuBLAS and feedback share one ordered lane.
namespace flash {
class NvStream {
    nvexec::stream_context context;
    nvexec::stream_scheduler scheduler = context.get_scheduler();
    nvexec::_strm::stream_provider provider{scheduler.ctx_};

    template <class F> struct Receiver : nvexec::_strm::stream_receiver_base {
        nvexec::_strm::stream_provider* provider;
        F& callback;
        std::exception_ptr& error;
        auto get_env() const noexcept {
            return stdexec::prop{nvexec::_strm::get_stream_provider, provider};
        }
        void set_value() noexcept {
            try {
                callback();
            } catch (...) {
                error = std::current_exception();
            }
        }
        void set_error(cudaError_t e) noexcept {
            try {
                throw std::runtime_error(cudaGetErrorString(e));
            } catch (...) {
                error = std::current_exception();
            }
        }
    };

    // A stream receiver observes enqueue inline. The readback event in Gpu
    // remains the only result completion visible to the engine.
    template <class Sender, class F> void issue(Sender sender, F callback) {
        std::exception_ptr error;
        auto state = stdexec::connect(std::move(sender), Receiver<F>{{}, &provider, callback, error});
        stdexec::start(state);
        if (error) std::rethrow_exception(error);
    }

  public:
    cudaStream_t get() {
        if (provider.status_ != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(provider.status_));
        return provider.own_stream_.value();
    }

    template <class F> void submit(F body) { issue(stdexec::schedule(scheduler), body); }

    template <class F> static auto launch(size_t blocks, size_t threads, F fn) {
        return nvexec::launch(nvexec::_strm::launch_params{blocks, threads, 0}, fn);
    }

    template <class... Stages> void run(Stages... stages) {
        auto work = (stdexec::schedule(scheduler) | ... | std::move(stages));
        issue(std::move(work), [] {});
    }
};
} // namespace flash
