#include "flash/engine.hpp"
#include "flash/frames.hpp"
#include <memory>

namespace flash {

// Only the admission queue is shared with lazy senders. Neither a token
// handle nor a connected operation keeps the worker or GPU allocation alive.
struct Engine::Inbox {
    Limits limits_;
    int vocab_, max_pending_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Job*> pending_;
    unsigned groups_ = 0;
    std::atomic<bool> closing_{false};
    std::exception_ptr failed_;

    Inbox(Limits limits, int vocab, int max_pending)
        : limits_(limits), vocab_(vocab), max_pending_(max_pending) {}
    void submit(Job*);
};

Engine::Group::Group(Engine& e) : owner(e.inbox_) {
    std::lock_guard lock(owner->mutex_);
    ++owner->groups_;
}
Engine::Group::~Group() {
    {
        std::lock_guard lock(owner->mutex_);
        --owner->groups_;
    }
    owner->changed_.notify_one();
}

// Owned by the progress thread. Only admission and shutdown share a lock with
// submitters. Frame completions and token callbacks run outside that lock.
struct Engine::Worker {
    struct Slot {
        Job* job = nullptr;
        int outstanding = 0;
        bool reserved = false;
    };
    struct Frame {
        std::vector<Row> rows;
        std::vector<int> select;
        std::vector<int> random_streams;

        void reserve(const Limits& limits) {
            rows.reserve(limits.rows);
            select.reserve(limits.slots);
            if (limits.sampling.temperature > 0) random_streams.reserve(limits.slots);
        }
    };
    struct Readback {
        Worker& owner;
        void operator()(Batch batch, Samples ids) const { owner.retire(batch, ids); }
    };
    using Window = Frames::Window<Readback>;

    Inbox& engine;
    Runner& runner;
    const bool pack;
    std::vector<Slot> slots;
    std::deque<Job*> waiting;
    std::vector<Job*> cancelled;
    Frame ring[max_frames], prompt;
    Window frames;
    std::optional<Window> prefill;

    Worker(Inbox& e, Runner& r)
        : engine(e), runner(r), pack(r.pack_prompts()), slots(e.limits_.slots),
          frames(r, e.limits_.depth, Readback{*this}) {
        cancelled.reserve(e.max_pending_);
        for (int i = 0; i < e.limits_.depth; ++i)
            ring[i].reserve(e.limits_);
        if (auto* other = r.prompt_runner()) {
            prefill.emplace(*other, 1, Readback{*this});
            prompt.reserve(e.limits_);
        }
    }

    void retire(Batch f, Samples tokens) {
        if (tokens.size() != f.select.size()) throw std::runtime_error("wrong token count");
        // One lease per participating slot, including prompt-only chunks.
        int last = -1;
        for (auto row : f.rows) {
            if (row.slot != last) --slots[row.slot].outstanding;
            last = row.slot;
        }
        for (size_t k = 0; k < tokens.size(); ++k) {
            int t = tokens[k];
            if (t < 0 || t >= engine.vocab_) throw std::runtime_error("invalid sampled token");
            auto& slot = slots[f.rows[f.select[k]].slot];
            auto& j = slot.job;
            // A prior frame may have delivered EOS or a callback error.
            // Its slot remains leased until all later work has retired.
            if (!j) continue;
            if (j->stopped()) {
                if (!slot.outstanding) std::exchange(j, nullptr)->cancel();
                continue;
            }
            j->output.push_back(t);
            try {
                if (j->request.on_token) j->request.on_token(t);
            } catch (...) {
                std::exchange(j, nullptr)->error(std::current_exception());
                continue;
            }
            const auto& r = j->request;
            if (t == r.eos || int(j->output.size()) == r.max_new ||
                std::find(r.stop_ids.begin(), r.stop_ids.end(), t) != r.stop_ids.end())
                std::exchange(j, nullptr)->value();
        }
    }

    void release_finished() {
        for (int i = 0; i < engine.limits_.slots; ++i) {
            auto& slot = slots[i];
            if (slot.reserved && !slot.job && !slot.outstanding) {
                runner.release(i);
                slot.reserved = false;
            }
        }
    }

    bool admit() {
        release_finished();
        bool idle =
            frames.empty() && std::none_of(slots.begin(), slots.end(), [](auto& s) { return s.job; });
        std::unique_lock lock(engine.mutex_);
        if (idle)
            engine.changed_.wait(
                lock, [&] { return engine.closing_ || (!engine.groups_ && !engine.pending_.empty()); });
        if (engine.closing_) return false;
        if (engine.groups_) return true;
        for (int i = 0; i < engine.limits_.slots; ++i) {
            if (engine.pending_.empty()) break;
            auto& slot = slots[i];
            if (!slot.job && !slot.outstanding) {
                auto& r = engine.pending_.front()->request;
                if (!runner.reserve(i, int(r.prompt.size()) + r.max_new - 1)) {
                    if (idle) throw std::runtime_error("request exceeds device capacity");
                    break;
                }
                idle = false;
                slot.reserved = true;
                slot.job = engine.pending_.front();
                engine.pending_.pop_front();
            }
        }
        return true;
    }

    void plan(Frame& f) {
        f.rows.clear();
        f.select.clear();
        int prefills = 0;
        for (int i = 0; i < engine.limits_.slots; ++i) {
            auto& slot = slots[i];
            auto& j = slot.job;
            if (!j) continue;
            if (j->stopped()) {
                if (!slot.outstanding) std::exchange(j, nullptr)->cancel();
            } else if (!j->issued) {
                ++prefills;
            } else if (j->issued < j->request.max_new && (!prefill || !j->output.empty())) {
                // With separate streams the first read of shared KV and
                // feedback must follow the prompt's completion event.
                f.select.push_back(int(f.rows.size()));
                f.rows.push_back({i, j->position++, Row::previous});
                ++j->issued;
                ++slot.outstanding;
            }
        }
        if (!prefills || (prefill && prefill->full())) return;
        auto& destination = prefill ? prompt : f;
        for (int i = 0; i < engine.limits_.slots; ++i) {
            auto& slot = slots[i];
            auto* j = slot.job;
            if (!j || j->issued || j->stopped()) continue;
            const auto& input = j->request.prompt;
            int available = engine.limits_.rows - int(destination.rows.size());
            if (!available) break;
            int quota = pack ? available : available / prefills--;
            int end = std::min(int(input.size()), j->position + quota);
            for (; j->position < end; ++j->position)
                destination.rows.push_back({i, j->position, input[j->position]});
            ++slot.outstanding;
            if (end == int(input.size())) {
                ++j->issued;
                destination.select.push_back(int(destination.rows.size()) - 1);
            }
        }
    }

    void start(Window& window, Frame& f, bool concurrent) {
        if (engine.limits_.sampling.temperature > 0) {
            f.random_streams.clear();
            for (int selected : f.select)
                f.random_streams.push_back(slots[f.rows[selected].slot].job->request.random_stream);
        }
        window.submit({f.rows, f.select, concurrent, f.random_streams});
    }

    void cancel_waiting() {
        {
            std::lock_guard lock(engine.mutex_);
            std::erase_if(engine.pending_, [&](Job* j) {
                if (!j->stopped()) return false;
                cancelled.push_back(j);
                return true;
            });
        }
        for (auto* j : cancelled)
            j->cancel();
        cancelled.clear();
    }

    bool schedule() {
        auto& f = ring[frames.next()];
        plan(f);
        bool launch_prompt = prefill && prefill->empty() && !prompt.rows.empty();
        if (launch_prompt) start(*prefill, prompt, !frames.empty() || !f.rows.empty());
        if (!f.rows.empty()) start(frames, f, prefill && !prefill->empty());
        return launch_prompt || !f.rows.empty();
    }

    void run() noexcept {
        try {
            while (!engine.closing_) {
                if (prefill && prefill->poll()) {
                    prompt.rows.clear();
                    prompt.select.clear();
                }
                // Fill the window before checking the oldest token on the CPU.
                if (!frames.full()) {
                    if (!admit()) break;
                    if (schedule()) {
                        cancel_waiting();
                        continue;
                    }
                }
                if (!frames.poll()) std::this_thread::yield();
            }
        } catch (...) {
            std::lock_guard lock(engine.mutex_);
            engine.failed_ = std::current_exception();
        }
        shutdown();
    }

    void shutdown() noexcept {
        if (prefill) prefill->shutdown(engine.failed_);
        frames.shutdown(engine.failed_);
        {
            std::lock_guard lock(engine.mutex_);
            engine.pending_.swap(waiting);
        }
        auto complete = [&](Job* j) {
            if (engine.failed_)
                j->error(engine.failed_);
            else
                j->cancel();
        };
        for (int i = 0; i < engine.limits_.slots; ++i) {
            auto& slot = slots[i];
            if (slot.reserved) runner.release(i);
            if (slot.job) complete(slot.job);
        }
        for (auto* j : waiting)
            complete(j);
    }
};

Engine::Engine(Runner& runner, Limits limits, int vocab, int max_pending)
    : inbox_(std::make_shared<Inbox>(limits, vocab, max_pending)) {
    limits.validate();
    if (vocab < 1 || max_pending < 1)
        throw std::invalid_argument("vocabulary and queue capacity must be positive");
    // Allocate staging buffers before starting the thread. Configuration and
    // allocation failures then propagate to the constructor's caller.
    auto state = std::make_unique<Worker>(*inbox_, runner);
    worker_ = std::thread([state = std::move(state)] { state->run(); });
}

Engine::Engine(std::unique_ptr<Runner> runner, Limits limits, int vocab, int max_pending)
    : Engine(runner ? *runner : throw std::invalid_argument("null runner"), limits, vocab,
             max_pending) {
    owned_ = std::move(runner);
}

Engine::~Engine() {
    {
        std::lock_guard lock(inbox_->mutex_);
        inbox_->closing_ = true;
    }
    inbox_->changed_.notify_one();
    worker_.join();
}

void Engine::submit(const std::weak_ptr<Inbox>& owner, Job* job) noexcept {
    auto inbox = owner.lock();
    if (!inbox || inbox->closing_) return job->cancel();
    try {
        inbox->submit(job);
    } catch (...) {
        job->error(std::current_exception());
    }
}

void Engine::Inbox::submit(Job* job) {
    if (job->stopped()) return job->cancel();
    auto& r = job->request;
    if (r.prompt.empty() || r.max_new <= 0 ||
        r.prompt.size() + r.max_new - 1 > size_t(limits_.context) || r.eos < -1 || r.eos >= vocab_ ||
        std::any_of(
            r.stop_ids.begin(), r.stop_ids.end(), [this](int t) { return t < 0 || t >= vocab_; }) ||
        std::any_of(r.prompt.begin(), r.prompt.end(), [this](int t) { return t < 0 || t >= vocab_; }))
        throw std::invalid_argument("invalid tokens or context overflow");
    job->output.reserve(r.max_new);
    {
        std::unique_lock lock(mutex_);
        if (failed_) std::rethrow_exception(failed_);
        if (closing_) {
            lock.unlock();
            return job->cancel();
        }
        if (pending_.size() >= size_t(max_pending_)) throw std::runtime_error("engine queue full");
        pending_.push_back(job);
    }
    changed_.notify_one();
}
} // namespace flash
