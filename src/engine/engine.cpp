#include "flash/engine.hpp"
#include "flash/frames.hpp"
#include "verification.hpp"
#include <chrono>
#include <memory>
#include <semaphore>
#include <variant>
#ifdef FLASH_EXEC_MANUAL_VERIFICATION
#include "manual_join.hpp"
#endif

namespace flash {

// Only the admission queue is shared with lazy senders. Neither a token
// handle nor a connected operation keeps the worker or GPU allocation alive.
struct Engine::Inbox {
    Limits limits_;
    int vocab_, max_pending_;
    std::mutex mutex_;
    // Producers post a reason before waking a parked worker. A stop
    // callback can run synchronously, even with the queue locked.
    enum : unsigned { changed = 1, stopped = 2 };
    // Every transition from zero posts one permit. Only the worker clears
    // the bits, after taking that permit. Concurrent signals coalesce.
    std::atomic<unsigned> events_{0};
    std::binary_semaphore wake_{0};
    std::deque<Job*> pending_;
    // The lock protects the intrusive FIFO. The atomic head also lets a
    // busy worker skip that lock when no continuation needs service.
    std::atomic<Control*> first_{};
    Control* last_{};
    unsigned groups_ = 0;
    std::atomic<bool> closing_{false};
    std::exception_ptr failed_;

    Inbox(Limits limits, int vocab, int max_pending)
        : limits_(limits), vocab_(vocab), max_pending_(max_pending) {}
    void notify(unsigned event = changed) noexcept {
        if (!events_.fetch_or(event, std::memory_order_release)) wake_.release();
    }
    void submit(Job*);
    Control* pop_control() {
        if (!first_.load(std::memory_order_relaxed)) return nullptr;
        std::lock_guard lock(mutex_);
        auto* task = first_.load(std::memory_order_relaxed);
        first_.store(task->next, std::memory_order_relaxed);
        if (!task->next) last_ = nullptr;
        return task;
    }
};

void Engine::NotifyStop::operator()() const noexcept {
    inbox->notify(Inbox::stopped);
}

void Engine::post(const std::weak_ptr<Inbox>& owner, Control* task) noexcept {
    if (auto queue = owner.lock()) {
        std::unique_lock lock(queue->mutex_);
        if (!queue->closing_ && !queue->failed_) {
            if (queue->last_)
                queue->last_->next = task;
            else
                queue->first_.store(task, std::memory_order_relaxed);
            queue->last_ = task;
            lock.unlock();
            queue->notify();
            return;
        }
    }
    task->complete(false);
}

Engine::Group::Group(Engine& e) : owner(e.inbox_) {
    std::lock_guard lock(owner->mutex_);
    ++owner->groups_;
}
Engine::Group::~Group() {
    {
        std::lock_guard lock(owner->mutex_);
        --owner->groups_;
    }
    owner->notify();
}

// Owned by the progress thread. Only admission and shutdown share a lock with
// submitters. Frame completions and token callbacks run outside that lock.
struct Engine::Worker {
    struct Slot {
        Job* job = nullptr;
        int outstanding = 0;
        int reserved = 0; // positions already covered by the runner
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
    using Verified = VerificationWindow<Worker>;
#ifdef FLASH_EXEC_MANUAL_VERIFICATION
    using Manual = VerificationWindow<Worker, bench::ManualJoin>;
    std::variant<Window, Verified, Manual> decode_window;
#else
    std::variant<Window, Verified> decode_window;
#endif
    std::optional<Window> prefill;
    int deferred_steps = 0;

    Worker(Inbox& e, Runner& r)
        : engine(e), runner(r), pack(r.pack_prompts()), slots(e.limits_.slots),
          decode_window(std::in_place_type<Window>, r, e.limits_.depth, Readback{*this}) {
        cancelled.reserve(e.max_pending_);
        for (int i = 0; i < e.limits_.depth; ++i)
            ring[i].reserve(e.limits_);
        if (auto* check = r.verification()) {
#ifdef FLASH_EXEC_MANUAL_VERIFICATION
            if (auto* control = dynamic_cast<bench::JoinControl*>(&r); control && control->manual) {
                decode_window.emplace<Manual>(r, *check, *this, e.limits_.depth);
                control->selected = true;
            } else
#endif
                decode_window.emplace<Verified>(r, *check, *this, e.limits_.depth);
        }
        if (auto* other = r.prompt_runner()) {
            prefill.emplace(*other, 1, Readback{*this});
            prompt.reserve(e.limits_);
        }
    }

    // If EOS is enabled or this block could fill a budget, let its readback
    // decide whether to issue another verification. Fixed-length requests
    // keep both frames in flight until the tail.
    bool may_finish(Batch f, int width) const noexcept {
        for (int i : f.select) {
            const auto& slot = slots[f.rows[i].slot];
            auto* job = slot.job;
            const auto& r = job->request;
            // Each outstanding block already accounts for its first token.
            // The remaining tokens can bring this slot to the budget.
            if (r.eos >= 0 || !r.stop_ids.empty() ||
                r.max_new - job->issued <= 1LL * (width - 1) * slot.outstanding)
                return true;
        }
        return false;
    }

    void retire_leases(Batch f) noexcept {
        int last = -1;
        for (auto row : f.rows) {
            if (row.slot != last) --slots[row.slot].outstanding;
            last = row.slot;
        }
    }

    void deliver(Slot& slot, int token) {
        auto& j = slot.job;
        if (token < 0 || token >= engine.vocab_) throw std::runtime_error("invalid sampled token");
        if (j->stopped()) {
            if (!slot.outstanding) std::exchange(j, nullptr)->cancel();
            return;
        }
        j->output.push_back(token);
        try {
            if (j->request.on_token) j->request.on_token(token);
        } catch (...) {
            std::exchange(j, nullptr)->error(std::current_exception());
            return;
        }
        const auto& r = j->request;
        if (token == r.eos || int(j->output.size()) == r.max_new ||
            std::find(r.stop_ids.begin(), r.stop_ids.end(), token) != r.stop_ids.end())
            std::exchange(j, nullptr)->value();
    }

    void publish(Batch f, Samples tokens, std::span<const int> accepted, int width) {
        for (size_t k = 0; k < f.select.size(); ++k) {
            auto& slot = slots[f.rows[f.select[k]].slot];
            // A previous frame can have ended the request already.
            if (!slot.job) continue;
            int count = accepted.empty() ? 1 : accepted[k];
            // Planning already accounted for one token in this frame.
            slot.job->issued += count - 1;
            slot.job->position += count - 1;
            for (int j = 0; j < count && slot.job; ++j)
                deliver(slot, tokens[k * width + j]);
        }
    }

    void retire(Batch f, Samples tokens) {
        if (tokens.size() != f.select.size()) throw std::runtime_error("wrong token count");
        retire_leases(f);
        publish(f, tokens, {}, 1);
    }

    void release_finished() {
        for (int i = 0; i < engine.limits_.slots; ++i) {
            auto& slot = slots[i];
            if (slot.reserved && !slot.job && !slot.outstanding) {
                runner.release(i);
                slot.reserved = 0;
            }
        }
    }

    bool cover(int i, const Request& r, int positions) {
        auto& covered = slots[i].reserved;
        if (positions <= covered) return true;
        int end = runner.reserve_prefix(i, positions, int(r.prompt.size()) + r.max_new - 1);
        if (!end) return false;
        if (end < positions) throw std::logic_error("short position reservation");
        covered = end;
        return true;
    }

    bool admit(bool decode_empty) {
        release_finished();
        bool idle =
            decode_empty && std::none_of(slots.begin(), slots.end(), [](auto& s) { return s.job; });
        std::unique_lock lock(engine.mutex_);
        if (engine.closing_) return false;
        if (idle && !engine.first_.load(std::memory_order_relaxed) &&
            (engine.groups_ || engine.pending_.empty())) {
            lock.unlock();
            engine.wake_.acquire();
            consume_events();
            return true;
        }
        if (engine.groups_) return true;
        for (int i = 0; i < engine.limits_.slots; ++i) {
            if (engine.pending_.empty()) break;
            auto& slot = slots[i];
            if (!slot.job && !slot.outstanding) {
                auto* job = engine.pending_.front();
                if (job->stopped()) break;
                auto& r = job->request;
                if (!cover(i, r, 1)) {
                    if (idle) throw std::runtime_error("request exceeds device capacity");
                    break;
                }
                idle = false;
                slot.job = job;
                engine.pending_.pop_front();
                job->unlisten();
            }
        }
        return true;
    }

    void plan(Frame& f) {
        f.rows.clear();
        f.select.clear();
        int prefills = 0;
        bool partial = false;
        for (int i = 0; i < engine.limits_.slots; ++i) {
            auto& slot = slots[i];
            auto& j = slot.job;
            if (!j) continue;
            if (j->stopped()) {
                if (!slot.outstanding) std::exchange(j, nullptr)->cancel();
            } else if (!j->issued) {
                ++prefills;
                partial |= j->position != 0;
            } else if (j->issued < j->request.max_new && (!prefill || !j->output.empty())) {
                // With separate streams the first read of shared KV and
                // feedback must follow the prompt's completion event.
                if (!cover(i, j->request, j->position + 1)) continue;
                f.select.push_back(int(f.rows.size()));
                f.rows.push_back({i, j->position++, Row::previous});
                ++j->issued;
                ++slot.outstanding;
            }
        }
        if (prefill && prefill->full()) return;
        // Count requests that will decode on this turn, excluding waiting
        // prompts and leased slots that have already finished. Recheck on
        // each turn so a shrinking batch ends a delay immediately.
        if (prefills && !partial && !f.rows.empty() &&
            int(f.rows.size()) >= engine.limits_.prefill_delay_min_decode &&
            deferred_steps < engine.limits_.prefill_delay_steps) {
            ++deferred_steps;
            return;
        }
        deferred_steps = 0;
        if (!prefills) return;
        auto& destination = prefill ? prompt : f;
        for (int i = 0; i < engine.limits_.slots; ++i) {
            auto& slot = slots[i];
            auto* j = slot.job;
            if (!j || j->issued || j->stopped()) continue;
            const auto& input = j->request.prompt;
            int available = engine.limits_.rows - int(destination.rows.size());
            if (!available) {
                // A packed batch can end exactly between prompts. The
                // next one has already waited with this group.
                deferred_steps = engine.limits_.prefill_delay_steps;
                break;
            }
            int quota = pack ? available : available / prefills--;
            int end = std::min(int(input.size()), j->position + quota);
            if (!cover(i, j->request, end)) continue;
            for (; j->position < end; ++j->position)
                destination.rows.push_back({i, j->position, input[j->position]});
            ++slot.outstanding;
            if (end == int(input.size())) {
                ++j->issued;
                destination.select.push_back(int(destination.rows.size()) - 1);
            }
        }
    }

    void start(auto& window, Frame& f, bool concurrent) {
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
        for (auto* j : cancelled) {
            j->unlisten();
            j->cancel();
        }
        cancelled.clear();
    }

    void consume_events() {
        if (engine.events_.exchange(0, std::memory_order_acquire) & Inbox::stopped) cancel_waiting();
    }

    bool submit_batch(auto& decode) {
        auto& f = ring[decode.next()];
        plan(f);
        bool launch_prompt = prefill && prefill->empty() && !prompt.rows.empty();
        if (launch_prompt) start(*prefill, prompt, !decode.empty() || !f.rows.empty());
        if (!f.rows.empty()) start(decode, f, prefill && !prefill->empty());
        return launch_prompt || !f.rows.empty();
    }

    void run() noexcept {
        std::visit([this](auto& decode) { drive(decode); }, decode_window);
    }

    // Each window owns its completion policy. The progress loop treats
    // ordinary and speculative steps identically.
    void drive(auto& decode) noexcept {
        try {
            while (!engine.closing_) {
                if (engine.events_.load(std::memory_order_relaxed) && engine.wake_.try_acquire())
                    consume_events();
                // One continuation per turn keeps a self-rescheduling chain
                // from starving device progress or request admission.
                if (auto* task = engine.pop_control()) task->complete(true);
                if (prefill && prefill->poll()) {
                    prompt.rows.clear();
                    prompt.select.clear();
                }
                // A device can expose a point inside the running step at
                // which to plan its successor, ahead of token readback.
                const bool full = decode.full();
                if (!full && (decode.empty() || runner.ready_for_lookahead())) {
                    if (!admit(decode.empty())) break;
                    if (submit_batch(decode)) continue;
                }
                if (decode.poll() || engine.first_.load(std::memory_order_relaxed)) continue;
                // A verifier can publish IDs and unblock the next launch
                // before the state update lets us retire the old frame.
                if (full && !decode.full()) continue;
                if (decode.empty() && (!prefill || prefill->empty())) continue;
                const int us = engine.limits_.poll_us;
                if (!us)
                    std::this_thread::yield();
                else if (engine.wake_.try_acquire_for(std::chrono::microseconds(us)))
                    consume_events();
            }
        } catch (...) {
            std::lock_guard lock(engine.mutex_);
            engine.failed_ = std::current_exception();
        }
        if (prefill) prefill->shutdown(engine.failed_);
        decode.shutdown(engine.failed_);
        shutdown();
    }

    void shutdown() noexcept {
        {
            std::lock_guard lock(engine.mutex_);
            engine.pending_.swap(waiting);
        }
        while (auto* task = engine.pop_control())
            task->complete(false);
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
        for (auto* j : waiting) {
            j->unlisten();
            complete(j);
        }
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
    inbox_->notify();
    worker_.join();
}

void Engine::submit(const std::weak_ptr<Inbox>& owner, Job* job) noexcept {
    auto inbox = owner.lock();
    if (!inbox || inbox->closing_) return job->cancel();
    try {
        inbox->submit(job);
    } catch (...) {
        job->unlisten();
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
        if (closing_ || job->stopped()) {
            lock.unlock();
            return job->cancel();
        }
        if (pending_.size() >= size_t(max_pending_)) throw std::runtime_error("engine queue full");
        job->listen({this});
        pending_.push_back(job);
    }
    notify();
}
} // namespace flash
