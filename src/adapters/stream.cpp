// The application thread owns the connected operation states. A single
// eventfd signals the transition from an empty queue to readable output.
#include "flash/models/qwen3.hpp"
#ifdef FLASH_EXEC_QWEN35
#include "flash/models/qwen35.hpp"
#endif
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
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
    using receiver_concept = ex::receiver_tag;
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
// Flat C layout shared with _Config in flash_stream.py. Validate its size
// before reading fields. Only the constructor borrows this configuration.
struct Config {
    int slots, context, rows, depth, poll_us = Limits::default_poll_us;
    float temperature = 0, top_p = 1;
    unsigned seed = 0;
    int qwen35 = 0, draft_vocab = 0, graphs = 1, early_readback = 1, check_before_launch = 1;
    int prefill_delay_steps = 0;
    int prefill_delay_min_decode = 0;
};
} // namespace

extern "C" void* flash_stream_open_config(const char* model, const Config* config, size_t size, int* fd,
                                          char* error, size_t bytes) noexcept {
    try {
        constexpr size_t original = offsetof(Config, prefill_delay_steps);
        constexpr size_t with_delay = offsetof(Config, prefill_delay_min_decode);
        if (!model || !fd || !config ||
            (size != original && size != with_delay && size != sizeof(Config)))
            throw std::invalid_argument("invalid stream configuration or library version");
        Config c{};
        std::memcpy(&c, config, size);
        Limits limits{c.slots,
                      c.context,
                      c.rows,
                      c.depth,
                      {c.temperature, c.top_p, c.seed},
                      c.poll_us,
                      c.prefill_delay_steps,
                      c.prefill_delay_min_decode};
        limits.validate();
        if (c.slots > 1024 || c.context > 40960 || c.rows > 16384)
            throw std::invalid_argument("invalid stream limits");
        auto s = std::make_unique<Session>(limits, [&](int capacity) {
            if (!c.qwen35)
                return qwen::load(model, limits, qwen::Options::from_environment(), capacity);
#ifdef FLASH_EXEC_QWEN35
            if (c.temperature || c.top_p != 1)
                throw std::invalid_argument("Qwen3.5 requires greedy decoding");
            qwen35::Options opts{c.draft_vocab != 0,
                                 c.draft_vocab ? c.draft_vocab : qwen35::vocabulary_size, c.graphs != 0,
                                 c.early_readback != 0, c.check_before_launch != 0};
            return qwen35::load(model, limits, opts, capacity);
#else
            throw std::invalid_argument("use a CUDA build with FLASH_EXEC_BUILD_QWEN35=ON");
#endif
        });
        *fd = s->box.fd;
        return s.release();
    } catch (const std::exception& e) {
        if (error && bytes) std::snprintf(error, bytes, "%s", e.what());
        return nullptr;
    }
}

// Existing adapters use these signatures. All opens share validation and defaults.
extern "C" void* flash_stream_open_top20(const char* model, int slots, int context, int rows, int depth,
                                         float temperature, float top_p, unsigned seed, int* fd,
                                         char* error, size_t bytes) noexcept {
    Config c{slots, context, rows, depth, Limits::default_poll_us, temperature, top_p, seed};
    return flash_stream_open_config(model, &c, sizeof(c), fd, error, bytes);
}
#ifdef FLASH_EXEC_QWEN35
extern "C" void* flash_stream_open_qwen35(const char* model, int slots, int context, int rows,
                                          int depth, int draft_vocab, int graphs, int early_readback,
                                          int check_before_launch, int* fd, char* error,
                                          size_t bytes) noexcept {
    Config c{slots, context, rows, depth};
    c.qwen35 = 1;
    c.draft_vocab = draft_vocab;
    c.graphs = graphs;
    c.early_readback = early_readback;
    c.check_before_launch = check_before_launch;
    return flash_stream_open_config(model, &c, sizeof(c), fd, error, bytes);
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
