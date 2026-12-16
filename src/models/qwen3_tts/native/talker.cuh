#pragma once
#include "attention.cuh"
#include "predict.cuh"
#ifdef FLASH_TTS_HOPPER
#include "../../../cuda/projections.cuh"
#endif

namespace flash::qwen3_tts::native {
struct Layer {
    BF *input, *qkv, *qn, *kn, *out, *post, *gate, *down;
    Layer(const Weights& w, const std::string& key) {
        input = w.load(key + "input_layernorm.weight", {1024});
        const auto a = key + "self_attn.";
        qkv = w.pack(a, 1024, {{"q_proj", 2048}, {"k_proj", 1024}, {"v_proj", 1024}});
        qn = w.load(a + "q_norm.weight", {128});
        kn = w.load(a + "k_norm.weight", {128});
        out = w.load(a + "o_proj.weight", {1024, 2048});
        post = w.load(key + "post_attention_layernorm.weight", {1024});
        gate = w.pack(key + "mlp.", 1024, {{"gate_proj", 3072}, {"up_proj", 3072}});
        down = w.load(key + "mlp.down_proj.weight", {1024, 3072});
    }
};

struct Stack {
    std::vector<Layer> layers;
    BF* norm;
    Stack(const Weights& w, const std::string& key, int depth) {
        for (int i = 0; i < depth; ++i)
            layers.emplace_back(w, key + "layers." + std::to_string(i) + ".");
        norm = w.load(key + "norm.weight", {1024});
    }
};

struct SpeechWeights {
    Stack main, sub;
    BF *text, *projection, *up_bias, *resize, *down_bias;
    BF *embedding[16], *head[16];
    explicit SpeechWeights(const Weights& w)
        : main(w, "talker.model.", 28), sub(w, "talker.code_predictor.model.", 5) {
        text = w.load("talker.model.text_embedding.weight", {151936, 2048});
        projection = w.load("talker.text_projection.linear_fc1.weight", {2048, 2048});
        up_bias = w.load("talker.text_projection.linear_fc1.bias", {2048});
        resize = w.load("talker.text_projection.linear_fc2.weight", {1024, 2048});
        down_bias = w.load("talker.text_projection.linear_fc2.bias", {1024});
        embedding[0] = w.load("talker.model.codec_embedding.weight", {3072, 1024});
        head[0] = w.load("talker.codec_head.weight", {3072, 1024});
        for (int i = 1; i < 16; ++i) {
            std::string suffix = std::to_string(i - 1) + ".weight";
            embedding[i] =
                w.load("talker.code_predictor.model.codec_embedding." + suffix, {2048, 1024});
            head[i] = w.load("talker.code_predictor.lm_head." + suffix, {2048, 1024});
        }
    }
};

struct Cache {
    int stride;
    BF *keys, *values;
    Cache(Storage& pool, int depth, int length)
        : stride(length * 1024), keys(pool.alloc<BF>(size_t(depth) * stride)),
          values(pool.alloc<BF>(size_t(depth) * stride)) {}
};

class Talker {
    const SpeechWeights& w;
    int capacity, limit, slots;
    bool sample;
    Storage pool;
#ifdef FLASH_TTS_HOPPER
    gpu::Decoder1024 projections{pool.alloc<float>(gpu::Decoder1024::scratch_floats)};
#endif
    Cache main, sub;
    BF *x, *tmp, *norm, *qkv, *attn, *mlp, *hidden, *logits, *trig, *pad;
    float* accum;
    int* inputs;
    int* host;
    float* draws;
    BF* saved;
    TokenPosition* positions = nullptr;
    speech::Route* routes = nullptr;
    speech::Route* control = nullptr;
    std::vector<std::unique_ptr<Graph>> graphs;

  public:
    Math math;
    Sequence seq;
    Graph begin, next;
    I64* token;
    std::unique_ptr<MixedTalker> mixer;

    Talker(const SpeechWeights& weights, int n, int frames, bool sampling, int batch = 0)
        : w(weights), capacity(n), limit(frames), slots(std::max(batch, 1)), sample(sampling),
          main(pool, 28, (n + frames) * slots), sub(pool, 5, 16 * slots), math(pool) {
        int words = slots * (2 * n + 1);
        inputs = pool.alloc<int>(words);
        host = pool.alloc<int>(words, true);
        std::fill_n(host, words, 0);
        if (batch) {
            routes = pool.alloc<speech::Route>(slots);
            control = pool.alloc<speech::Route>(slots, true);
        }
        int random = slots * (frames + 1) * 16;
        draws = pool.alloc<float>(random, true);
        seq = {inputs,
               pool.alloc<int>(slots),
               inputs + 1,
               inputs + n + 1,
               pool.alloc<int>(slots * frames * 16),
               pool.alloc<I64>(slots),
               pool.alloc<float>(random),
               pool.alloc<unsigned char>(slots * 3072),
               n,
               frames,
               routes,
               batch ? pool.alloc<I64>(slots) : nullptr};
        int total = slots * n;
        x = pool.alloc<BF>(total * 1024);
        tmp = pool.alloc<BF>(total * 6144);
        norm = pool.alloc<BF>(total * 1024);
        qkv = pool.alloc<BF>(total * 4096);
        attn = pool.alloc<BF>(total * 2048);
        mlp = pool.alloc<BF>(total * 3072);
        hidden = pool.alloc<BF>(slots * 1024);
        saved = batch ? pool.alloc<BF>(slots * 1024) : hidden;
        logits = pool.alloc<BF>(slots * 3072);
        pad = pool.alloc<BF>(slots * 1024);
        accum = pool.alloc<float>(slots * 1024);
        token = pool.alloc<I64>(slots, true);
        int rows = std::max(n + frames, 16);
        trig = pool.alloc<BF>(rows * 128);
        frequencies<<<(rows + 3) / 4, 256, 0, math.stream>>>(trig, rows, 128, 1.e6f);
        math.stream.sync();
        if (!batch) {
            begin.capture(math.stream, [this] {
                upload(0);
                prefill(1);
            });
            next.capture(math.stream, [this] {
                predict(1);
                advance(1);
            });
        }
    }

    void enable_mixing() {
        int total = slots * capacity;
        mixer = std::make_unique<MixedTalker>();
        mixer->capacity = capacity;
        mixer->inputs = host;
        mixer->decode = pool.alloc<speech::Route>(slots, true);
        mixer->prompts = pool.alloc<speech::Route>(slots, true);
        mixer->tokens = pool.alloc<TokenPosition>(total, true);
        positions = pool.alloc<TokenPosition>(total);
        auto stream = cudaStream_t(math.stream);
        // Padded rows participate only in dense operations. No attention
        // block can use their cache or write their result into a slot.
        check(cudaMemsetAsync(x, 0, total * 1024 * sizeof(BF), stream));
        check(cudaMemsetAsync(attn, 0, total * 2048 * sizeof(BF), stream));
        check(cudaMemsetAsync(hidden, 0, slots * 1024 * sizeof(BF), stream));
        check(cudaMemsetAsync(seq.results, 0, slots * sizeof(I64), stream));
        math.stream.sync();
        for (int n = 1; n <= slots; ++n) {
            mixer->predictors.push_back(prefix(n, true));
            if (n < slots) mixer->embeddings.push_back(prefix(n, false));
        }
        // Keep nearby token counts together without capturing a graph for
        // each possible combination of frame count and prompt lengths.
        for (int size = 32;; size += size < 256 ? 32 : size / 2) {
            int rows = std::min(size, total);
            auto& g = *graphs.emplace_back(std::make_unique<Graph>());
            g.capture(stream, [&] {
                copy_routes(control, slots);
                check(cudaMemcpyAsync(positions, mixer->tokens, rows * sizeof(TokenPosition),
                                      cudaMemcpyHostToDevice, stream));
                Position pos{};
                pos.packed = positions;
                forward(w.main, main, rows, 1, pos, false);
                main_code(slots, false, slots);
            });
            mixer->buckets.push_back({rows, {stream, g, control, token, 0, 2, slots, 0}});
            if (rows == total) break;
        }
    }

    speech::Graph capture(int lanes, bool decode) {
        auto& graph = *graphs.emplace_back(std::make_unique<Graph>());
        auto stream = cudaStream_t(math.stream);
        graph.capture(stream, [&] {
            copy_routes(control, lanes);
            if (decode) {
                if (!mixer) predict(lanes);
                advance(lanes);
            } else
                prefill(lanes);
        });
        return {stream, graph, control, token, 0, int(decode), lanes, 0};
    }

    void prepare(const int* words, const int* control, int n, const float* random, int slot = 0) {
        if (!words || !control || !random || n < 4 || n > capacity || slot < 0 || slot >= slots)
            throw std::invalid_argument("invalid speech inputs");
        auto* prompt = host + slot * (2 * capacity + 1);
        prompt[0] = n;
        for (int i = 0; i < n; ++i) {
            if (words[i] < 0 || words[i] >= 151936) throw std::invalid_argument("invalid text token");
            prompt[1 + i] = words[i];
        }
        for (int i = 0; i < n - 3; ++i) {
            if (control[i] < 0 || control[i] >= 3072)
                throw std::invalid_argument("invalid voice control");
            prompt[1 + capacity + i] = control[i];
        }
        int count = (limit + 1) * 16;
        if (sample) std::copy_n(random, count, draws + slot * count);
        // Only write this slot's inputs. The same stream orders the
        // transfer before its next prefill, alongside live decodes.
        if (routes) upload(slot);
    }

  private:
    void copy_routes(const speech::Route* rows, int lanes) {
        check(cudaMemcpyAsync(routes, rows, lanes * sizeof(speech::Route), cudaMemcpyHostToDevice,
                              math.stream));
    }

    CUgraphExec prefix(int lanes, bool decode) {
        auto& g = *graphs.emplace_back(std::make_unique<Graph>());
        g.capture(math.stream, [&] {
            copy_routes(decode ? mixer->decode : mixer->prompts, lanes);
            if (decode)
                predict(lanes);
            else
                embed_text(lanes, true);
        });
        return g;
    }

    void upload(int slot) {
        auto stream = cudaStream_t(math.stream);
        int words = 2 * capacity + 1, count = (limit + 1) * 16;
        auto row = seq.at(slot);
        check(cudaMemcpyAsync(row.length, host + slot * words, words * sizeof(int),
                              cudaMemcpyHostToDevice, stream));
        if (sample)
            check(cudaMemcpyAsync(row.draws, draws + slot * count, count * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
        check(cudaMemsetAsync(row.frame, 0, sizeof(int), stream));
        check(cudaMemsetAsync(row.seen, 0, 3072, stream));
    }

    // Prepare the next projection's input while committing this residual.
    // A single row folds RMS into the next GEMV. The last down projection
    // leaves normalization to the head that selects the final real token.
    template <int K> void residual(const BF* input, const BF* weights, int rows, const BF* next) {
        if (rows > 2 && next) {
#ifdef FLASH_TTS_HOPPER
            if (gpu::Decoder1024::supports(rows))
                return projections.residual<K>(math.stream, input, weights, x, next, norm, rows);
#endif
            math.linear(input, weights, tmp, rows, K, 1024);
            residual_norm<<<rows, 32, 0, math.stream>>>(x, tmp, next, norm);
        } else {
            project<K, Act::residual>(math, input, weights, x, rows, 1024, tmp);
            if (rows == 2 && next) rms<1024><<<rows, 256, 0, math.stream>>>(x, next, norm, 1.e-6f);
        }
    }

    void forward(const Stack& stack, const Cache& kv, int lanes, int width, Position pos,
                 bool predictor) {
        int rows = lanes * width;
        pos.stride = kv.stride / slots;
        pos.routes = predictor ? nullptr : routes;
        pos.input_stride = 2 * capacity + 1;
        auto stream = cudaStream_t(math.stream);
        if (rows > 1) rms<1024><<<rows, 256, 0, stream>>>(x, stack.layers.front().input, norm, 1.e-6f);
        // A one-position predictor consumes every final row. Fold its
        // output normalization into the last residual update too.
        const BF* final_norm = predictor && width == 1 ? stack.norm : nullptr;
        size_t layer = 0;
        for (auto& block : stack.layers) {
            auto keys = kv.keys + size_t(layer) * kv.stride,
                 values = kv.values + size_t(layer) * kv.stride;
            if (rows == 1)
                fused_input<false><<<1024, 128, 0, stream>>>(x, block.input, block.qkv, qkv, 4096);
#ifdef FLASH_TTS_HOPPER
            else if (gpu::Decoder1024::supports(rows))
                projections.qkv(stream, norm, block.qkv, qkv, rows);
#endif
            else
                project<1024>(math, norm, block.qkv, qkv, rows, 4096);
            if (predictor) {
                if (width == 2)
                    predictor_attention<2><<<dim3(8, lanes), 256, 0, stream>>>(
                        qkv, keys, values, attn, block.qn, block.kn, trig, pos.offset);
                else
                    predictor_attention<1><<<dim3(8, lanes), 128, 0, stream>>>(
                        qkv, keys, values, attn, block.qn, block.kn, trig, pos.offset);
            } else {
                prepare_heads<<<dim3(32, width, lanes), 128, 0, stream>>>(qkv, keys, values, block.qn,
                                                                          block.kn, trig, pos);
                int shared = std::max(2048, width == 1 ? capacity + limit : width) * sizeof(float);
                attention<<<dim3(16, width, lanes), 256, shared, stream>>>(qkv, keys, values, attn,
                                                                           pos);
            }
            residual<2048>(attn, block.out, rows, block.post);
            if (rows == 1)
                fused_input<true><<<768, 128, 0, stream>>>(x, block.post, block.gate, mlp, 3072);
#ifdef FLASH_TTS_HOPPER
            else if (gpu::Decoder1024::supports(rows))
                projections.swiglu(stream, norm, block.gate, mlp, rows);
#endif
            else
                project<1024, Act::gate>(math, norm, block.gate, mlp, rows, 3072, tmp);
            ++layer;
            residual<3072>(mlp, block.down, rows,
                           layer < stack.layers.size() ? stack.layers[layer].input : final_norm);
        }
        if (!predictor) {
            const int* lengths = width == capacity ? seq.length : nullptr;
            if (pos.packed)
                rms<1024, true><<<slots, 256, 0, stream>>>(x, stack.norm, hidden, 1.e-6f, nullptr,
                                                           routes, 1, saved, slots);
            else if (routes)
                rms<1024, true><<<lanes, 256, 0, stream>>>(x, stack.norm, hidden, 1.e-6f, lengths,
                                                           routes, width, saved);
            else
                rms<1024><<<1, 256, 0, stream>>>(x, stack.norm, hidden, 1.e-6f, lengths);
        }
    }

    template <bool Residual>
    void choose(int lanes, int column, bool advance, Feedback feedback, int packed_slots = 0) {
        if (sample)
            select_code<true, Residual>
                <<<lanes, 256, 0, math.stream>>>(logits, seq, column, advance, feedback, packed_slots);
        else
            select_code<false, Residual>
                <<<lanes, 256, 0, math.stream>>>(logits, seq, column, advance, feedback, packed_slots);
    }

    void main_code(int lanes, bool advance, int packed_slots = 0) {
        project<1024>(math, hidden, w.head[0], logits, lanes, 2151);
        choose<false>(lanes, 0, advance, {}, packed_slots);
        check(cudaMemcpyAsync(token, routes ? seq.results : seq.token, lanes * sizeof(I64),
                              cudaMemcpyDeviceToHost, math.stream));
    }

    void residual_code(int lanes, int column) {
        if (lanes == 1) {
            auto* row = x + (column == 1 ? 1024 : 0);
            fused_input<false>
                <<<512, 128, 0, math.stream>>>(row, w.sub.norm, w.head[column], logits, 2048);
        } else {
            // The first column uses only the second row of each pair.
            if (column == 1)
                rms<1024, true>
                    <<<lanes, 256, 0, math.stream>>>(x, w.sub.norm, norm, 1.e-6f, nullptr, routes, 2);
            project<1024>(math, norm, w.head[column], logits, lanes, 2048);
        }
        choose<true>(lanes, column, false, {w.embedding[column], x, accum, pad});
    }

    void embed_text(int lanes, bool packed) {
        auto stream = cudaStream_t(math.stream);
        int rows = capacity * lanes;
        text_features<<<dim3(capacity, lanes), 256, 0, stream>>>(w.text, seq, attn);
        math.linear(attn, w.projection, tmp, rows, 2048, 2048);
        text_act<<<rows, 256, 0, stream>>>(tmp, w.up_bias);
        // In a mixed step, the predictor already filled the front of x.
        // Project into scratch and append just the real prompt positions.
        BF* projected = packed ? norm : x;
        math.linear(tmp, w.resize, projected, rows, 2048, 1024);
        prompt<<<dim3(capacity, lanes), 256, 0, stream>>>(seq, w.embedding[0], projected, x, pad,
                                                          w.down_bias, packed);
    }

    void prefill(int lanes) {
        embed_text(lanes, false);
        forward(w.main, main, lanes, capacity, {}, false);
        main_code(lanes, false);
    }

    void predict(int lanes) {
        auto stream = cudaStream_t(math.stream);
        start_frame<<<lanes, 256, 0, stream>>>(seq, saved, w.embedding[0], x, accum);
        for (int j = 1; j < 16; ++j) {
            forward(w.sub, sub, lanes, j == 1 ? 2 : 1, {nullptr, nullptr, j == 1 ? 0 : j}, true);
            residual_code(lanes, j);
        }
    }

    void advance(int lanes) {
        forward(w.main, main, lanes, 1, {seq.length, seq.frame, 0}, false);
        main_code(lanes, true);
    }
};
} // namespace flash::qwen3_tts::native
