#pragma once
#include "attention.cuh"
#include "predict.cuh"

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
    int capacity, limit;
    bool sample;
    Storage pool;
    Cache main, sub;
    BF *x, *tmp, *norm, *qkv, *attn, *mlp, *hidden, *logits, *trig, *pad;
    float* accum;
    int* inputs;
    int* host;
    float* draws;

  public:
    Math math;
    Sequence seq;
    Graph begin, next;
    I64* token;

    Talker(const SpeechWeights& weights, int n, int frames, bool sampling)
        : w(weights), capacity(n), limit(frames), sample(sampling), main(pool, 28, n + frames),
          sub(pool, 5, 16), math(pool) {
        inputs = pool.alloc<int>(2 * n + 1);
        host = pool.alloc<int>(2 * n + 1, true);
        std::fill_n(host, 2 * n + 1, 0);
        draws = pool.alloc<float>((frames + 1) * 16, true);
        seq = {inputs,
               pool.alloc<int>(1),
               inputs + 1,
               inputs + n + 1,
               pool.alloc<int>(frames * 16),
               pool.alloc<I64>(1),
               pool.alloc<float>((frames + 1) * 16),
               pool.alloc<unsigned char>(3072)};
        x = pool.alloc<BF>(n * 1024);
        tmp = pool.alloc<BF>(n * 6144);
        norm = pool.alloc<BF>(n * 1024);
        qkv = pool.alloc<BF>(n * 4096);
        attn = pool.alloc<BF>(n * 2048);
        mlp = pool.alloc<BF>(n * 3072);
        hidden = pool.alloc<BF>(1024);
        logits = pool.alloc<BF>(3072);
        pad = pool.alloc<BF>(1024);
        accum = pool.alloc<float>(1024);
        token = pool.alloc<I64>(1, true);
        int rows = std::max(n + frames, 16);
        trig = pool.alloc<BF>(rows * 128);
        frequencies<<<(rows + 3) / 4, 256, 0, math.stream>>>(trig, rows, 128, 1.e6f);
        math.stream.sync();
        begin.capture(math.stream, [this] { prefill(); });
        next.capture(math.stream, [this] { step(); });
    }

    void prepare(const int* words, const int* control, int n, const float* random) {
        if (!words || !control || !random || n < 4 || n > capacity)
            throw std::invalid_argument("invalid speech inputs");
        host[0] = n;
        for (int i = 0; i < n; ++i) {
            if (words[i] < 0 || words[i] >= 151936) throw std::invalid_argument("invalid text token");
            host[1 + i] = words[i];
        }
        for (int i = 0; i < n - 3; ++i) {
            if (control[i] < 0 || control[i] >= 3072)
                throw std::invalid_argument("invalid voice control");
            host[1 + capacity + i] = control[i];
        }
        if (sample) std::copy_n(random, (limit + 1) * 16, draws);
    }

  private:
    void forward(const Stack& stack, const Cache& kv, int rows, Position pos, bool predictor) {
        auto stream = cudaStream_t(math.stream);
        int layer = 0;
        for (auto& block : stack.layers) {
            auto keys = kv.keys + layer * kv.stride, values = kv.values + layer * kv.stride;
            if (rows == 1)
                fused_input<false><<<1024, 128, 0, stream>>>(x, block.input, block.qkv, qkv, 4096);
            else {
                rms<1024><<<rows, 256, 0, stream>>>(x, block.input, norm, 1.e-6f);
                project<1024>(math, norm, block.qkv, qkv, rows, 4096);
            }
            prepare_heads<<<dim3(32, rows), 128, 0, stream>>>(qkv, keys, values, block.qn, block.kn,
                                                              trig, pos);
            if (predictor)
                predictor_attention<<<dim3(16, rows), 128, 0, stream>>>(qkv, keys, values, attn,
                                                                        pos.offset + 1);
            else {
                int shared = std::max(2048, rows == 1 ? capacity + limit : rows) * sizeof(float);
                attention<<<dim3(16, rows), 256, shared, stream>>>(qkv, keys, values, attn, pos);
            }
            project<2048, Act::residual>(math, attn, block.out, x, rows, 1024, tmp);
            if (rows == 1)
                fused_input<true><<<768, 128, 0, stream>>>(x, block.post, block.gate, mlp, 3072);
            else {
                rms<1024><<<rows, 256, 0, stream>>>(x, block.post, norm, 1.e-6f);
                project<1024, Act::gate>(math, norm, block.gate, mlp, rows, 3072, tmp);
            }
            project<3072, Act::residual>(math, mlp, block.down, x, rows, 1024, tmp);
            ++layer;
        }
        if (!predictor)
            rms<1024><<<1, 256, 0, stream>>>(x, stack.norm, hidden, 1.e-6f,
                                             rows == capacity ? seq.length : nullptr);
    }

    template <bool Residual> void choose(int column, bool advance, Feedback feedback) {
        if (sample)
            select_code<true, Residual>
                <<<1, 256, 0, math.stream>>>(logits, seq, column, advance, feedback);
        else
            select_code<false, Residual>
                <<<1, 256, 0, math.stream>>>(logits, seq, column, advance, feedback);
    }

    void main_code(bool advance) {
        project<1024>(math, hidden, w.head[0], logits, 1, 2151);
        choose<false>(0, advance, {});
        check(cudaMemcpyAsync(token, seq.token, sizeof(I64), cudaMemcpyDeviceToHost, math.stream));
    }

    void residual_code(int column) {
        // Only the predictor consumes this normalized row, so fold
        // the final RMSNorm into the head projection. Its first pass
        // has two input rows and predicts from the second one.
        auto* row = x + (column == 1 ? 1024 : 0);
        fused_input<false><<<512, 128, 0, math.stream>>>(row, w.sub.norm, w.head[column], logits, 2048);
        choose<true>(column, false, {w.embedding[column], x, accum, pad});
    }

    void prefill() {
        auto stream = cudaStream_t(math.stream);
        check(cudaMemcpyAsync(inputs, host, (2 * capacity + 1) * sizeof(int), cudaMemcpyHostToDevice,
                              stream));
        if (sample)
            check(cudaMemcpyAsync(seq.draws, draws, (limit + 1) * 16 * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
        check(cudaMemsetAsync(seq.frame, 0, sizeof(int), stream));
        check(cudaMemsetAsync(seq.seen, 0, 3072, stream));
        text_features<<<capacity, 256, 0, stream>>>(w.text, seq, attn);
        math.linear(attn, w.projection, tmp, capacity, 2048, 2048);
        text_act<<<capacity, 256, 0, stream>>>(tmp, w.up_bias);
        math.linear(tmp, w.resize, x, capacity, 2048, 1024);
        prompt<<<capacity, 256, 0, stream>>>(seq, w.embedding[0], x, pad, w.down_bias);
        forward(w.main, main, capacity, {}, false);
        main_code(false);
    }

    void step() {
        auto stream = cudaStream_t(math.stream);
        start_frame<<<1, 256, 0, stream>>>(seq, hidden, w.embedding[0], x, accum);
        for (int j = 1; j < 16; ++j) {
            forward(w.sub, sub, j == 1 ? 2 : 1, {nullptr, nullptr, j == 1 ? 0 : j}, true);
            residual_code(j);
        }
        forward(w.main, main, 1, {seq.length, seq.frame, 0}, false);
        main_code(true);
    }
};
} // namespace flash::qwen3_tts::native
