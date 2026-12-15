#include "../graphs.hpp"
#include "talker.cuh"
#include "codec.cuh"
#include <cstdio>

namespace flash::qwen3_tts::native {
struct Model {
    int device;
    Storage storage;
    std::unique_ptr<SpeechWeights> speech;
    std::unique_ptr<CodecWeights> codec;
    Model(int device, const Tensor* tensors, int count) : device(device) {
        Weights source(storage, tensors, count);
        speech = std::make_unique<SpeechWeights>(source);
        CodecLoader loader(source);
        codec = std::make_unique<CodecWeights>(loader);
        check(cudaStreamSynchronize(nullptr));
    }
};

struct Session {
    int device;
    Talker talker;
    Codec codec;
    Session(Model& model, int capacity, int limit, int a, int b, bool sample, int slots = 0)
        : device(model.device), talker(*model.speech, capacity, limit, sample, slots),
          codec(*model.codec, talker.seq.codes, limit, b, slots) {
        if (!slots) codec.capture(a, b);
    }
};

template <class Fn> int invoke(char* message, size_t size, Fn fn) noexcept {
    try {
        fn();
        return 0;
    } catch (const std::exception& e) {
        if (message && size) std::snprintf(message, size, "%s", e.what());
    } catch (...) {
        if (message && size) std::snprintf(message, size, "unknown CUDA backend error");
    }
    return -1;
}

template <class T> void release(T* obj) noexcept {
    if (!obj) return;
    int previous = -1;
    cudaGetDevice(&previous);
    cudaSetDevice(obj->device);
    delete obj;
    if (previous >= 0) cudaSetDevice(previous);
}

// Graphs and their buffers stay owned by Session. Python retains the model
// until the last dedicated or shared session has released its graphs.
extern "C" int tts_open(int device, const Tensor* tensors, int count, Model** result, char* error,
                        size_t bytes) noexcept {
    return invoke(error, bytes, [&] {
        if (!result || !tensors || count < 1 || count > 4096)
            throw std::invalid_argument("invalid checkpoint");
        Device guard(device);
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, device));
        if (properties.major < 8)
            throw std::invalid_argument("BF16 requires compute capability 8.0 or later");
        *result = new Model(device, tensors, count);
    });
}

extern "C" int tts_capture(Model* model, int capacity, int limit, int first, int chunk, int sample,
                           Session** result, Generator* generator, Wave* graphs, char* error,
                           size_t bytes) noexcept {
    return invoke(error, bytes, [&] {
        if (!model || !result || !generator || !graphs || capacity < 12 || capacity > 4096 ||
            limit < 2 || limit > 8000 || first < 1 || first > 64 || chunk < 1 || chunk > 64)
            throw std::invalid_argument("invalid native speech capture");
        Device guard(model->device);
        int a = std::min(first, chunk), b = std::max(first, chunk);
        auto owner = std::make_unique<Session>(*model, capacity, limit, a, b, sample != 0);
        auto& t = owner->talker;
        auto& c = owner->codec;
        *generator = {t.math.stream, t.begin, t.next, t.token};
        graphs[0] = {c.math.stream, c.small, c.range, c.host, a, 0};
        if (a != b) graphs[1] = {c.math.stream, c.large, c.range, c.host, b, 0};
        *result = owner.release();
    });
}

extern "C" int tts_capture_batch(Model* model, int capacity, int limit, int first, int chunk,
                                 int sample, int slots, Session** result, speech::Graph* graphs,
                                 int count, MixedTalker** mixed, char* error, size_t bytes) noexcept {
    return invoke(error, bytes, [&] {
        if (!model || !result || !graphs || capacity < 12 || capacity > 4096 || limit < 2 ||
            limit > 8000 || first < 1 || first > 64 || chunk < 1 || chunk > 64 || slots < 1 ||
            slots > 64 || slots * capacity > 65535 || count != slots * (first == chunk ? 3 : 4))
            throw std::invalid_argument("invalid native speech batch capture");
        Device guard(model->device);
        int a = std::min(first, chunk), b = std::max(first, chunk);
        auto owner = std::make_unique<Session>(*model, capacity, limit, a, b, sample != 0, slots);
        if (mixed && slots > 1) owner->talker.enable_mixing();
        for (int n = 1; n <= slots; ++n) {
            *graphs++ = owner->talker.capture(n, false);
            *graphs++ = owner->talker.capture(n, true);
            *graphs++ = owner->codec.capture_batch(n, a);
            if (a != b) *graphs++ = owner->codec.capture_batch(n, b);
        }
        if (mixed) *mixed = owner->talker.mixer.get();
        *result = owner.release();
    });
}

extern "C" int tts_device(int device, int* previous, char* error, size_t bytes) noexcept {
    return invoke(error, bytes, [&] {
        if (previous) check(cudaGetDevice(previous));
        check(cudaSetDevice(device));
    });
}

extern "C" int tts_prepare(Session* session, int slot, const int* words, const int* control, int count,
                           const float* draws, char* error, size_t bytes) noexcept {
    return invoke(error, bytes, [&] {
        if (!session) throw std::invalid_argument("missing native speech session");
        session->talker.prepare(words, control, count, draws, slot);
    });
}

extern "C" void tts_destroy(Session* session) noexcept {
    release(session);
}
extern "C" void tts_close(Model* model) noexcept {
    release(model);
}
} // namespace flash::qwen3_tts::native
