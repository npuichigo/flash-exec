#include "flash/models/qwen3/model.hpp"
#include "flash/submit.hpp"
#include <algorithm>
#include <bit>
#include <cmath>

namespace flash::qwen {
namespace {
float fp(Word b) {
    return std::bit_cast<float>(uint32_t(b) << 16);
}
float bf(float x) {
    uint32_t u = std::bit_cast<uint32_t>(x);
    return fp((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
using Buffer = std::span<float>;

struct Cpu final : Runner {
    Weights model;
    Path path;
    Shape s;
    Limits lim;
    Batch batch;
    std::vector<float> arena, keys, values, scores;
    Buffer x, tmp, attn, act, delta, residual, logits;
    std::vector<int> outputs[max_frames], feedback;
    int frame = 0;

    Cpu(const Weights& w, Limits l, Path p) : model(w), path(p), s(w.shape), lim(l) {
        size_t n = l.rows;
        auto layout = scratch(describe(s, path), s, l);
        arena.resize(layout.size);
        auto view = [&](const char* name, size_t size) {
            return Buffer(arena).subspan(layout.offset.at(name), size);
        };
        x = view("x", n * s.hidden);
        tmp = view("tmp", n * std::max(s.packed(), 2 * s.ff));
        attn = view("attn", n * s.q());
        act = view("act", n * s.ff);
        delta = view("delta", n * s.hidden);
        residual = view("residual", n * s.hidden);
        logits = view("logits", size_t(l.slots) * s.vocab);
        keys.resize(size_t(s.layers) * l.slots * l.context * s.kv());
        values.resize(keys.size());
        scores.resize(l.context);
        feedback.resize(l.slots);
    }

    const Word* weights() const { return model.words().data(); }
    void launch(int id, Batch b) override {
        frame = id;
        batch = b;
        outputs[frame].clear();
        run(path, *this, s, b.rows.size(), b.select.size(), ops::Start{});
    }
    std::optional<Samples> poll(int id) override { return Samples(outputs[id]); }
    void drain() noexcept override {}

    void embed(const Word* w, int n) {
        for (int i = 0; i < n; ++i) {
            auto row = batch.rows[i];
            int t = row.token == Row::previous ? feedback[row.slot] : row.token;
            for (int j = 0; j < s.hidden; ++j)
                residual[i * s.hidden + j] = fp(w[size_t(t) * s.hidden + j]);
        }
    }

    void linear(const Buffer& in, const Word* w, Buffer& y, int n, int k, int m) {
#pragma omp parallel for if (m * k > 1000000) schedule(static)
        for (int j = 0; j < m; ++j) {
            for (int i = 0; i < n; ++i) {
                float sum = 0;
#pragma omp simd reduction(+ : sum)
                for (int t = 0; t < k; ++t)
                    sum += in[i * k + t] * fp(w[size_t(j) * k + t]);
                y[i * m + j] = bf(sum);
            }
        }
    }

    static void rms(const float* in, float* y, const Word* w, int d) {
        float sq = 0;
        for (int j = 0; j < d; ++j)
            sq += in[j] * in[j];
        float scale = 1.f / std::sqrt(sq / d + 1e-6f);
        for (int j = 0; j < d; ++j)
            y[j] = bf(bf(in[j] * scale) * fp(w[j]));
    }
    void norm(const Word* w, int n, bool add, bool last = false) {
        for (int i = 0; i < n; ++i) {
            int base = (last ? batch.select[i] : i) * s.hidden;
            if (add)
                for (int j = base; j < base + s.hidden; ++j)
                    residual[j] = bf(residual[j] + delta[j]);
            rms(residual.data() + base, x.data() + i * s.hidden, w, s.hidden);
        }
    }
    void final_norm(const Word* w, int n) { norm(w, n, true, true); }

    static void rotate(float* p, const Word* w, int pos) {
        rms(p, p, w, head);
        for (int j = 0; j < head / 2; ++j) {
            float angle = pos * std::pow(1e6f, -2.f * j / head);
            float c = bf(std::cos(angle)), sn = bf(std::sin(angle));
            float a = p[j], b = p[j + head / 2];
            p[j] = bf(bf(a * c) - bf(b * sn));
            p[j + head / 2] = bf(bf(b * c) + bf(a * sn));
        }
    }
    void attention(int layer, const Word* qw, const Word* kw, int n) {
        for (int i = 0; i < n; ++i) {
            auto [slot, pos, token] = batch.rows[i];
            float* q = tmp.data() + i * s.packed();
            float* k = q + s.q();
            size_t base = (size_t(layer) * lim.slots + slot) * lim.context * s.kv();
            for (int a = 0; a < s.kv_heads; ++a)
                rotate(k + a * head, kw, pos);
            std::copy_n(k, s.kv(), keys.data() + base + pos * s.kv());
            std::copy_n(k + s.kv(), s.kv(), values.data() + base + pos * s.kv());
            for (int a = 0; a < s.heads; ++a) {
                float* query = q + a * head;
                rotate(query, qw, pos);
                size_t offset = base + (a / (s.heads / s.kv_heads)) * head;
                float peak = -INFINITY;
                for (int t = 0; t <= pos; ++t) {
                    float dot = 0;
                    for (int j = 0; j < head; ++j)
                        dot += query[j] * keys[offset + t * s.kv() + j];
                    scores[t] = dot / std::sqrt(float(head));
                    peak = std::max(peak, scores[t]);
                }
                float denom = 0;
                for (int t = 0; t <= pos; ++t)
                    denom += (scores[t] = std::exp(scores[t] - peak));
                float* dst = attn.data() + i * s.q() + a * head;
                std::fill_n(dst, head, 0.f);
                for (int t = 0; t <= pos; ++t)
                    for (int j = 0; j < head; ++j)
                        dst[j] += scores[t] * values[offset + t * s.kv() + j];
                for (int j = 0; j < head; ++j)
                    dst[j] = bf(dst[j] / denom);
            }
        }
    }
    void swiglu(int n) {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < s.ff; ++j) {
                int p = i * 2 * s.ff + j;
                float gate = tmp[p];
                act[i * s.ff + j] = bf(bf(gate / (1 + std::exp(-gate))) * tmp[p + s.ff]);
            }
    }
    void sample_tokens(int n) {
        for (int i = 0; i < n; ++i) {
            auto p = logits.begin() + i * s.vocab;
            int id = std::max_element(p, p + s.vocab) - p;
            outputs[frame].push_back(id);
            feedback[batch.rows[batch.select[i]].slot] = id;
        }
    }
};
} // namespace
std::unique_ptr<Runner> make_runner(const Weights& w, Limits l, Options options) {
    options.validate(l);
    if (options.lookahead_layers) throw std::invalid_argument("layer lookahead requires CUDA");
    if (l.sampling.temperature != 0) throw std::invalid_argument("CPU supports greedy decoding only");
    return std::make_unique<Cpu>(w, l, options.path);
}
} // namespace flash::qwen
