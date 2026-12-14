// The application thread owns the connected operation states. A single
// eventfd signals the transition from an empty queue to readable output.
#include "flash/inference.hpp"
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <span>
#include <sys/eventfd.h>
#include <system_error>
#include <unordered_map>
#include <unistd.h>

namespace {
using namespace flash;
struct Notice {
    int id, token;
};
constexpr int done = -1, stopped = -2, failed = -3;

struct Mailbox {
    std::mutex mutex;
    std::vector<Notice> ring;
    size_t head{}, count{};
    int fd;

    explicit Mailbox(size_t capacity) : ring(capacity), fd(eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)) {
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "eventfd");
    }
    ~Mailbox() { close(fd); }
    void post(int id, std::span<const int> tokens) noexcept {
        if (tokens.empty()) return;
        std::lock_guard lock(mutex);
        // Admission reserves space for every token and the terminal signal.
        if (tokens.size() > ring.size() - count) std::terminate();
        const bool wake = !count;
        for (int token : tokens) {
            ring[(head + count) % ring.size()] = {id, token};
            ++count;
        }
        if (wake) {
            int rc;
            do {
                rc = eventfd_write(fd, 1);
            } while (rc && errno == EINTR);
            if (rc) std::terminate();
        }
    }
    void post(int id, int token) noexcept { post(id, std::span(&token, 1)); }
    int drain(Notice* output, int capacity) noexcept {
        std::lock_guard lock(mutex);
        int n = std::min<size_t>(count, capacity);
        for (int i = 0; i < n; ++i)
            output[i] = ring[(head + i) % ring.size()];
        head = (head + n) % ring.size();
        count -= n;
        if (!count && n) {
            eventfd_t value;
            int rc;
            do {
                rc = eventfd_read(fd, &value);
            } while (rc && errno == EINTR);
            if (rc) return -1;
        }
        return n;
    }
};

struct Result {
#ifndef FLASH_DIRECT
    using receiver_concept = ex::receiver_tag;
#endif
    Mailbox* box;
    int id;
    Tokens* pending;
    void set_value(Tokens) noexcept {
        box->post(id, *pending);
        box->post(id, done);
    }
    void set_stopped() noexcept { box->post(id, stopped); }
    void set_error(std::exception_ptr e) noexcept {
        try {
            std::rethrow_exception(e);
        } catch (const std::exception& failure) {
            std::fprintf(stderr, "request %d failed: %s\n", id, failure.what());
        } catch (...) {
        }
        box->post(id, failed);
    }
};

struct Active {
    std::stop_source stop;
    Tokens pending;
    decltype(ex::connect(std::declval<Engine::Generation>(), Result{})) op;
    Active(Engine& engine, Mailbox& box, int id, Tokens prompt, int outputs, Tokens stops, int interval)
        : op(ex::connect(engine.generate({std::move(prompt), outputs, -1, stop.get_token(),
                                          [&box, id, interval, this, first = true](int t) mutable {
                                              if (first || interval == 1) {
                                                  first = false;
                                                  box.post(id, t);
                                              } else {
                                                  pending.push_back(t);
                                                  if (pending.size() == size_t(interval)) {
                                                      box.post(id, pending);
                                                      pending.clear();
                                                  }
                                              }
                                          },
                                          std::move(stops), id}),
                         Result{&box, id, &pending})) {
        if (interval > 1) pending.reserve(std::min(interval, outputs));
    }
};

struct Session {
    Limits limits;
    int capacity;
    Mailbox box;
    std::unordered_map<int, std::unique_ptr<Active>> active;
    // Stop the progress thread before releasing operation states and buffers.
    Engine engine;
    std::optional<Engine::Group> group;

    template <class Load>
    Session(Limits l, Load load)
        : limits(l), capacity(std::max(128, 2 * l.slots)), box(size_t(capacity) * (l.context + 1)),
          engine(load(capacity)) {}

    void submit(int id, const int* data, int n, int outputs, Tokens stops = {}, int interval = 1) {
        if (interval <= 0 || interval > 40960) throw std::invalid_argument("invalid stream interval");
        if (!data || n <= 0 || outputs <= 0 || n > limits.context || outputs > limits.context - n + 1)
            throw std::invalid_argument("invalid request size");
        if (active.size() >= size_t(capacity)) throw std::runtime_error("stream queue full");
        auto [it, ok] =
            active.try_emplace(id, std::make_unique<Active>(engine, box, id, Tokens(data, data + n),
                                                            outputs, std::move(stops), interval));
        if (!ok) throw std::invalid_argument("duplicate request id");
        ex::start(it->second->op);
    }
};
template <class Load>
void* open_stream(const char* model, Limits limits, int* fd, char* error, size_t bytes,
                  Load load) noexcept {
    try {
        limits.validate();
        if (!model || !fd || limits.slots > 1024 || limits.context > 40960 || limits.rows > 16384)
            throw std::invalid_argument("invalid stream limits or arguments");
        auto s = std::make_unique<Session>(limits, load);
        *fd = s->box.fd;
        return s.release();
    } catch (const std::exception& e) {
        if (error && bytes) std::snprintf(error, bytes, "%s", e.what());
        return nullptr;
    }
}
} // namespace

extern "C" void* flash_stream_open_top20(const char* model, int slots, int context, int rows, int depth,
                                         float temperature, float top_p, unsigned seed, int* fd,
                                         char* error, size_t bytes) noexcept {
    Limits limits{slots, context, rows, depth, {temperature, top_p, seed}};
    return open_stream(model, limits, fd, error, bytes, [&](int capacity) {
        return qwen::load(model, limits, qwen::path_from_env(), capacity);
    });
}
#ifdef FLASH_EXEC_QWEN35
extern "C" void* flash_stream_open_qwen35(const char* model, int slots, int context, int rows,
                                          int depth, int draft_vocab, int graphs, int early_readback,
                                          int check_before_launch, int* fd, char* error,
                                          size_t bytes) noexcept {
    Limits limits{slots, context, rows, depth};
    return open_stream(model, limits, fd, error, bytes, [&](int capacity) {
        qwen35::Options opts{draft_vocab != 0, draft_vocab ? draft_vocab : qwen35::vocabulary_size,
                             graphs != 0, early_readback != 0, check_before_launch != 0};
        return qwen35::load(model, limits, opts, capacity);
    });
}
#endif
extern "C" void* flash_stream_open(const char* model, int slots, int context, int rows, int depth,
                                   int* fd, char* error, size_t bytes) noexcept {
    return flash_stream_open_top20(model, slots, context, rows, depth, 0.f, 1.f, 0, fd, error, bytes);
}
extern "C" void flash_stream_close(Session* s) noexcept {
    delete s;
}

// Only the application event loop calls these functions. A batch groups
// requests already ready in the same loop turn and adds no timer.
extern "C" void flash_stream_group(Session* s, int begin) noexcept {
    if (begin)
        s->group.emplace(s->engine);
    else
        s->group.reset();
}
extern "C" int flash_stream_start(Session* s, int id, const int* data, int n, int outputs, char* error,
                                  size_t bytes) noexcept {
    try {
        s->submit(id, data, n, outputs);
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(error, bytes, "%s", e.what());
        return -1;
    }
}
extern "C" void flash_stream_stop(Session* s, int id) noexcept {
    if (auto it = s->active.find(id); it != s->active.end()) it->second->stop.request_stop();
}
extern "C" int flash_stream_start_chunked(Session* s, int id, const int* data, int n, int outputs,
                                          const int* stops, int count, int interval, char* error,
                                          size_t size) noexcept {
    try {
        if (count < 0 || (count && !stops)) throw std::invalid_argument("invalid stop token list");
        s->submit(id, data, n, outputs, count ? Tokens(stops, stops + count) : Tokens{}, interval);
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(error, size, "%s", e.what());
        return -1;
    }
}
extern "C" int flash_stream_start_until(Session* s, int id, const int* data, int n, int outputs,
                                        const int* stops, int count, char* error,
                                        size_t size) noexcept {
    try {
        if (!stops || count <= 0) throw std::invalid_argument("invalid stop token list");
        s->submit(id, data, n, outputs, Tokens(stops, stops + count));
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(error, size, "%s", e.what());
        return -1;
    }
}
extern "C" int flash_stream_take(Session* s, Notice* output, int capacity) noexcept {
    if (!output || capacity < 1) return -1;
    int n = s->box.drain(output, capacity);
    for (int j = 0; j < n; ++j)
        if (output[j].token < 0) s->active.erase(output[j].id);
    return n;
}
