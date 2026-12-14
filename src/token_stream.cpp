#include "flash/engine.hpp"
#include <mutex>
#include <span>
#include <stdexcept>

namespace flash {
// The engine already reserves max_new elements before admitting a request.
// Publish only the immutable prefix of that allocation. A slow reader cannot
// block a batch, allocate an unbounded queue or pin the KV slot after EOS.
struct TokenStream::State final : Engine::Job {
    std::weak_ptr<Engine::Inbox> inbox;
    std::mutex mutex;
    std::shared_ptr<State> active;
    Reader* pending = nullptr;
    std::span<const int> published;
    size_t consumed = 0;
    std::atomic<bool> finished{false};
    Item terminal;
    std::atomic<bool> abandoned{false};

    State(Engine& e, Request r) : Job(std::move(r)), inbox(e.inbox_) {
        request.on_token = [this, notify = std::move(request.on_token)](int id) {
            if (notify) notify(id);
            publish();
        };
    }

    bool stopped() const noexcept override {
        return abandoned.load(std::memory_order_relaxed) || request.stop.stop_requested();
    }

    // All notifications leave the lock before calling user code. A coroutine
    // may issue its next read, cancel or destroy the handle from complete().
    void publish() noexcept {
        Reader* reader;
        Item item;
        {
            std::lock_guard lock(mutex);
            published = output;
            reader = std::exchange(pending, nullptr);
            if (!reader) return;
            if (stopped()) {
                item.stopped = true;
            } else {
                item.token = published[consumed++];
            }
        }
        reader->complete(std::move(item));
    }

    void finish(Item result) noexcept {
        std::shared_ptr<State> keep_alive;
        Reader* reader;
        {
            std::lock_guard lock(mutex);
            finished = true;
            terminal = result;
            keep_alive = std::move(active);
            reader = std::exchange(pending, nullptr);
        }
        if (reader) reader->complete(std::move(result));
    }
    void value() noexcept override { finish({}); }
    void error(std::exception_ptr error) noexcept override { finish({{}, std::move(error)}); }
    void cancel() noexcept override { finish({{}, {}, true}); }
};

void TokenStream::Stop::operator()() const noexcept {
    if (state->abandoned.exchange(true) || state->finished.load(std::memory_order_relaxed)) return;
    if (auto queue = state->inbox.lock()) Engine::NotifyStop{queue.get()}();
}

TokenStream::TokenStream(Engine& e, Request r) : state_(std::make_shared<State>(e, std::move(r))) {}
TokenStream& TokenStream::operator=(TokenStream&& other) noexcept {
    if (this != &other) {
        cancel();
        state_ = std::move(other.state_);
    }
    return *this;
}
TokenStream::~TokenStream() {
    cancel();
}
void TokenStream::cancel() noexcept {
    if (state_) Stop{state_.get()}();
}

void TokenStream::read(std::shared_ptr<State> s, Reader& reader) noexcept {
    Item item;
    try {
        if (!s) throw std::logic_error("read from a moved token stream");
        std::unique_lock lock(s->mutex);
        if (s->pending) throw std::logic_error("only one read may be pending");
        reader.listen();
        if (s->stopped()) {
            item.stopped = true;
        } else if (s->consumed < s->published.size()) {
            item.token = s->published[s->consumed++];
        } else if (s->finished) {
            item = s->terminal;
        } else {
            s->pending = &reader;
            if (s->active) return;
            // The engine borrows a Job until its terminal signal. Keep it
            // alive even if the application discards its handle meanwhile.
            s->active = s;
            lock.unlock();
            Engine::submit(s->inbox, s.get());
            return;
        }
    } catch (...) {
        item.error = std::current_exception();
    }
    reader.complete(std::move(item));
}
} // namespace flash
