#pragma once
#include "runtime.cuh"

namespace flash::qwen3_tts::native {
// Use time-major activations throughout. Reorder convolution filters
// once on upload so every dense projection is a row-major GEMM.
enum class Layout { identity, conv, transpose, alpha, inverse_beta };

__global__ void convert(BF* out, const float* in, int rows, int cols, int width, Layout layout) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols * width) return;
    int src = i;
    if (layout == Layout::conv) {
        int k = i / cols % width, c = i % cols, r = i / (width * cols);
        src = (r * cols + c) * width + k;
    } else if (layout == Layout::transpose) {
        int k = i / rows / cols, c = i / rows % cols, r = i % rows;
        src = (r * cols + c) * width + k;
    }
    BF value = bf(in[src]);
    // Snake uses the same channel scales at every sample in every replay.
    if (layout == Layout::alpha || layout == Layout::inverse_beta) {
        value = bf(__expf(f32(value)));
        if (layout == Layout::inverse_beta) value = bf(1.f / f32(value));
    }
    out[i] = value;
}

__global__ void centroids(BF* out, const BF* count, const BF* totals) {
    int i = blockIdx.x * 256 + threadIdx.x;
    out[i] = bf(f32(totals[i]) / fmaxf(f32(count[blockIdx.x]), 1.e-5f));
}

class CodecLoader {
    Storage staging;
    float* scratch;
    const Weights& weights;
    Stream stream;
    // Largest tensor is the first 1536 x 768 x 16 upsampler.
    static constexpr int capacity = 1536 * 768 * 16;
    void upload(BF* target, const std::string& name, std::initializer_list<int> dims, Layout layout) {
        auto data = weights.data<float>(name, dims);
        int count = 1;
        for (int d : dims)
            count *= d;
        if (count > capacity) throw std::invalid_argument("codec tensor too large");
        int width = dims.size() == 3 ? dims.begin()[2] : 1;
        int cols = dims.size() >= 2 ? dims.begin()[1] : 1;
        check(cudaMemcpyAsync(scratch, data, size_t(count) * sizeof(float), cudaMemcpyHostToDevice,
                              stream));
        convert<<<(count + 255) / 256, 256, 0, stream>>>(target, scratch, *dims.begin(), cols, width,
                                                         layout);
        check(cudaGetLastError());
    }

  public:
    explicit CodecLoader(const Weights& w) : scratch(staging.alloc<float>(capacity)), weights(w) {}
    BF* load(const std::string& name, std::initializer_list<int> dims,
             Layout layout = Layout::identity) {
        int count = 1;
        for (int d : dims)
            count *= d;
        BF* out = weights.storage.alloc<BF>(count);
        upload(out, "decoder." + name, dims, layout);
        return out;
    }

    BF* fuse(const std::string& prefix, std::initializer_list<const char*> parts) {
        BF* out = weights.storage.alloc<BF>(parts.size() * 1024 * 512);
        int i = 0;
        for (auto part : parts)
            upload(out + (i++) * 1024 * 512, "decoder." + prefix + part + ".weight", {1024, 512},
                   Layout::identity);
        return out;
    }

    BF* tables() {
        BF* table = weights.storage.alloc<BF>(16 * 2048 * 256);
        BF* sum = staging.alloc<BF>(2048 * 256);
        BF* count = staging.alloc<BF>(2048);
        for (int i = 0; i < 16; ++i) {
            std::string prefix = "decoder.quantizer.rvq_";
            prefix += i ? "rest.vq.layers." + std::to_string(i - 1) : "first.vq.layers.0";
            prefix += "._codebook.";
            upload(sum, prefix + "embedding_sum", {2048, 256}, Layout::identity);
            upload(count, prefix + "cluster_usage", {2048}, Layout::identity);
            centroids<<<2048, 256, 0, stream>>>(table + i * 2048 * 256, count, sum);
        }
        return table;
    }
    void finish() { stream.sync(); }
};

struct Affine {
    BF *weight, *bias;
    Affine(CodecLoader& l, const std::string& key, int out, int in = 0)
        : weight(in ? l.load(key + ".weight", {out, in}) : l.load(key + ".weight", {out})),
          bias(l.load(key + ".bias", {out})) {}
};

struct Conv {
    BF *weight, *bias;
    int inputs, outputs, width;
    Conv(CodecLoader& l, const std::string& key, int in, int out, int k, bool transpose = false)
        : weight(transpose ? l.load(key + ".conv.weight", {in, out, k}, Layout::transpose)
                           : l.load(key + ".conv.weight", {out, in, k}, Layout::conv)),
          bias(l.load(key + ".conv.bias", {out})), inputs(in), outputs(out), width(k) {}
};

struct AttentionLayer {
    BF *input, *qkv, *out, *gain, *post, *gate, *down, *scale;
    AttentionLayer(CodecLoader& l, const std::string& key) {
        input = l.load(key + "input_layernorm.weight", {512});
        qkv = l.fuse(key + "self_attn.", {"q_proj", "k_proj", "v_proj"});
        out = l.load(key + "self_attn.o_proj.weight", {512, 1024});
        gain = l.load(key + "self_attn_layer_scale.scale", {512});
        post = l.load(key + "post_attention_layernorm.weight", {512});
        gate = l.fuse(key + "mlp.", {"gate_proj", "up_proj"});
        down = l.load(key + "mlp.down_proj.weight", {512, 1024});
        scale = l.load(key + "mlp_layer_scale.scale", {512});
    }
};

struct Upsample {
    Conv up;
    BF *depth, *bias;
    Affine norm, expand, shrink;
    BF* gamma;
    Upsample(CodecLoader& l, const std::string& key)
        : up(l, key + "0", 1024, 1024, 2, true),
          depth(l.load(key + "1.dwconv.conv.weight", {1024, 1, 7})),
          bias(l.load(key + "1.dwconv.conv.bias", {1024})), norm(l, key + "1.norm", 1024),
          expand(l, key + "1.pwconv1", 4096, 1024), shrink(l, key + "1.pwconv2", 1024, 4096),
          gamma(l.load(key + "1.gamma", {1024})) {}
};

struct Snake {
    BF *alpha, *inverse_beta;
    Snake(BF* alpha, BF* inverse_beta) : alpha(alpha), inverse_beta(inverse_beta) {}
    Snake(CodecLoader& l, const std::string& key, int n)
        : alpha(l.load(key + ".alpha", {n}, Layout::alpha)),
          inverse_beta(l.load(key + ".beta", {n}, Layout::inverse_beta)) {}
};

struct Residual {
    Snake in, out;
    Conv dilated, point;
    Residual(CodecLoader& l, const std::string& key, int n)
        : in(l, key + "act1", n), out(l, key + "act2", n), dilated(l, key + "conv1", n, n, 7),
          point(l, key + "conv2", n, n, 1) {}
};

struct VocoderBlock {
    Snake input;
    Conv up;
    std::vector<Residual> layers;
    VocoderBlock(CodecLoader& l, const std::string& key, int n, int step)
        : input(l, key + "0", n), up(l, key + "1", n, n / 2, step * 2, true) {
        for (int i = 2; i <= 4; ++i)
            layers.emplace_back(l, key + std::to_string(i) + ".", n / 2);
    }
};
} // namespace flash::qwen3_tts::native
