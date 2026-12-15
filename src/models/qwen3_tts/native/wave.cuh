#pragma once
#include "codec_weights.cuh"
#include "attention.cuh"

namespace flash::qwen3_tts::native {
struct CodecWeights {
    BF *table, *semantic, *residual;
    Conv pre;
    Affine input, output;
    std::vector<AttentionLayer> attention;
    BF* norm;
    std::vector<Upsample> upsample;
    Conv expand;
    std::vector<VocoderBlock> blocks;
    Snake last;
    Conv waveform;
    explicit CodecWeights(CodecLoader& l)
        : table(l.tables()), semantic(l.load("quantizer.rvq_first.output_proj.weight", {512, 256, 1})),
          residual(l.load("quantizer.rvq_rest.output_proj.weight", {512, 256, 1})),
          pre(l, "pre_conv", 512, 1024, 3), input(l, "pre_transformer.input_proj", 512, 1024),
          output(l, "pre_transformer.output_proj", 1024, 512),
          norm(l.load("pre_transformer.norm.weight", {512})), expand(l, "decoder.0", 1024, 1536, 7),
          last(l, "decoder.5", 96), waveform(l, "decoder.6", 96, 1, 7) {
        for (int i = 0; i < 8; ++i)
            attention.emplace_back(l, "pre_transformer.layers." + std::to_string(i) + ".");
        for (int i = 0; i < 2; ++i)
            upsample.emplace_back(l, "upsample." + std::to_string(i) + ".");
        constexpr int strides[] = {8, 5, 4, 3};
        for (int i = 0; i < 4; ++i)
            blocks.emplace_back(l, "decoder." + std::to_string(i + 1) + ".block.", 1536 >> i,
                                strides[i]);
        l.finish();
    }
};

__global__ void quantized(const BF* table, const int* codes, const speech::Route* routes, int limit,
                          BF* semantic, BF* residual) {
    int t = blockIdx.x, i = threadIdx.x;
    auto route = routes[blockIdx.y];
    codes += route.slot * limit * 16;
    semantic += blockIdx.y * gridDim.x * 256;
    residual += blockIdx.y * gridDim.x * 256;
    int pos = min(int(route.begin) + t, int(route.end) - 1);
    auto ids = codes + pos * 16;
    semantic[t * 256 + i] = table[ids[0] * 256 + i];
    BF sum = bf(0.f);
#pragma unroll
    for (int b = 1; b < 16; ++b)
        sum = bf(f32(sum) + f32(table[(b * 2048 + ids[b]) * 256 + i]));
    residual[t * 256 + i] = sum;
}

__global__ void bias(BF* x, const BF* b, int n, int cols) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = bf(f32(x[i]) + f32(b[i % cols]));
}

__global__ void skip(BF* x, const BF* y, const BF* gain, const BF* b, int n, int cols) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float val = f32(y[i]);
    if (b) val = f32(bf(val + f32(b[i % cols])));
    if (gain) val = f32(bf(val * f32(gain[i % cols])));
    x[i] = bf(f32(x[i]) + val);
}
} // namespace flash::qwen3_tts::native
