#pragma once
#include "model.cuh"

namespace flash::qwen35 {
template <int width> __global__ void decode_inputs(Meta x, int batch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch) return;
    int j = i * width;
    if (i >= x.selection->count) {
        x.segments[i] = {-1, j, width, -1, -1};
        for (int k = 0; k < width; ++k)
            x.rows[j + k] = {-1, -1, 0};
        return;
    }
    int slot = x.selection->indices[i];
    Cursor c = x.state[slot];
    x.segments[i] = {slot, j, width, c.position, i};
    x.rows[j] = {slot, c.position, c.token};
    if constexpr (width == 2) x.rows[j + 1] = {slot, c.position + 1, c.draft};
}

__global__ void embedding(const B* table, const Row* rows, B* out) {
    int row = blockIdx.x, k = 8 * threadIdx.x;
    store(out + row * hidden + k, load(table + rows[row].token * hidden + k));
}

template <bool add>
__global__ void normalize(B* residual, const B* update, const B* weight, B* output) {
    int k = threadIdx.x * 8;
    int i = blockIdx.x * hidden + k;
    Eight x = load(residual + i), w = load(weight + k);
    if constexpr (add) {
        Eight y = load(update + i);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            x.x[j] = B(float(x.x[j]) + float(y.x[j]));
        store(residual + i, x);
    }
    float norm = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        norm += float(x.x[j]) * float(x.x[j]);
    float scale = rsqrtf(block_sum<hidden / 8>(norm) / hidden + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j)
        x.x[j] = B(float(x.x[j]) * scale * (1.f + float(w.x[j])));
    store(output + i, x);
}

__global__ void swiglu(const B* both, B* result, int length) {
    int i = (blockDim.x * blockIdx.x + threadIdx.x) * 8;
    if (i >= length) return;
    int j = i + (i / inner) * inner;
    Eight gate = load(both + j), up = load(both + j + inner);
#pragma unroll
    for (int k = 0; k < 8; ++k)
        gate.x[k] = B(silu(gate.x[k]) * float(up.x[k]));
    store(result + i, gate);
}

__global__ void gather(const B* all, const int* select, B* dst) {
    int i = blockIdx.x, t = threadIdx.x * 8;
    store(dst + i * hidden + t, load(all + select[i] * hidden + t));
}

template <bool final>
__global__ void argmax(const B* logits, Best* partial, int* ids, int n, int parts) {
    constexpr int threads = 128;
    int t = threadIdx.x, row = blockIdx.y;
    Best b{-CUDART_INF_F, 0};
    if constexpr (final) {
        for (int i = t; i < parts; i += threads)
            b = best(b, partial[row * parts + i]);
    } else {
        int i = (blockIdx.x * threads + t) * 8;
        if (i < n) {
            Eight v = load(logits + row * n + i);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                b = best(b, {float(v.x[j]), i + j});
        }
    }
    b = reduce(b);
    __shared__ Best per[threads / 32];
    if (t % 32 == 0) per[t / 32] = b;
    __syncthreads();
    if (t < 32) {
        b = reduce(t < threads / 32 ? per[t] : Best{-CUDART_INF_F, 0});
        if (!t) {
            if constexpr (final)
                ids[row] = b.id;
            else
                partial[row * parts + blockIdx.x] = b;
        }
    }
}

// The target decides every committed token. Invalid tail predictions are
// available to GPU kernels but never part of the accepted span on the host.
template <int width>
__global__ void verify_tokens(Meta meta, const int* ids, int batch, int* draft_select) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch) return;
    int first = width == 0 ? meta.selection->indices[i] : i * width;
    if (i >= meta.selection->count) {
        // The draft projection gathers a full bucket, including padding.
        draft_select[i] = first;
        return;
    }
    int* output = meta.selection->output;
    Row r = meta.rows[first];
    int id = width == 2 ? 2 * i : i;
    int n = 1;
    DeltaLog updates{};
    if constexpr (width == 2) {
        auto old = meta.state[r.slot];
        n += ids[id] == old.draft;
        updates = old.updates.after(n);
        output[id + 1] = ids[id + 1];
    }
    output[id] = ids[id];
    output[meta.selection->count * (width == 2 ? 2 : 1) + i] = n;
    meta.state[r.slot] = {r.position + n, ids[id + n - 1], -1, updates};
    draft_select[i] = first + n - 1;
}

__global__ void publish_draft(Meta meta, const int* ids, const int* select) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < meta.selection->count) meta.state[meta.rows[select[i]].slot].draft = ids[i];
}

// Pair hidden[t] with the embedding of token[t+1]. Each additional row
// at the end of a partial prefill closes the preceding chunk's final pair.
template <bool prompt>
__global__ void draft_features(Meta x, Row* draft_rows, const B* all, const B* carry, const int* ids,
                               const B* embedding, const B* embed_weight, const B* hidden_weight,
                               B* fused, int n) {
    int i = blockIdx.x;
    bool extra = i >= n;
    Row r;
    const B* src;
    int next;
    if constexpr (prompt) {
        if (extra) {
            Segment seg = x.segments[i - n];
            r = {seg.slot, seg.position - 1, 0};
            next = x.rows[seg.first].token;
            src = carry + seg.slot * hidden;
        } else {
            r = x.rows[i];
            bool last = (i + 1 == n || x.rows[i + 1].slot != r.slot);
            if (r.position < 0)
                next = 0; // A padding row has no slot or next token.
            else if (!last)
                next = x.rows[i + 1].token;
            else {
                Cursor c = x.state[r.slot];
                // The final pair of a partial chunk is filled by the next chunk.
                if (c.position != r.position + 1) {
                    r.position = -1;
                    next = 0;
                } else
                    next = c.token;
            }
            src = all + i * hidden;
        }
    } else {
        r = x.rows[i];
        next = ids[i];
        src = all + i * hidden;
    }
    if (!threadIdx.x) draft_rows[i] = r;
    int k = threadIdx.x * 8;
    Eight input = load(embedding + next * hidden + k);
    Eight prev = load(src + k);
    Eight ew = load(embed_weight + k), hw = load(hidden_weight + k);
    float n1 = 0, n2 = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        n1 += float(input.x[j]) * float(input.x[j]);
        n2 += float(prev.x[j]) * float(prev.x[j]);
    }
    n1 = rsqrtf(block_sum<hidden / 8>(n1) / hidden + eps);
    n2 = rsqrtf(block_sum<hidden / 8>(n2) / hidden + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        input.x[j] = B(float(input.x[j]) * n1 * (1.f + float(ew.x[j])));
        prev.x[j] = B(float(prev.x[j]) * n2 * (1.f + float(hw.x[j])));
    }
    store(fused + 2 * i * hidden + k, input);
    store(fused + (2 * i + 1) * hidden + k, prev);
}
__global__ void retain_last(const Segment* segments, const B* src, B* dst) {
    Segment seg = segments[blockIdx.x];
    if (seg.selected >= 0) return;
    int t = threadIdx.x * 8;
    store(dst + seg.slot * hidden + t, load(src + (seg.first + seg.count - 1) * hidden + t));
}
} // namespace flash::qwen35
