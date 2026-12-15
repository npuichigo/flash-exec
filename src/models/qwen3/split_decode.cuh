// Small decode grids leave most SMs idle with a whole page per block.
// Split the page between two blocks, each responsible for both query
// heads of one KV head. Each block rotates its own queries. Only the
// block containing the new token can read or write its cache position.
constexpr int split_span = 128;

__device__ __forceinline__ void split_decode(const B* qkv, B* keys, B* values, Partial* output,
                                             const Row* rows, KVMap map, int heads, int pieces,
                                             PageNorm norm, B* out) {
    static_assert(Pages::size == 2 * split_span && head == 128);
    constexpr int chunks = split_span / 16;
    int task = blockIdx.x / map.heads, kv = blockIdx.x % map.heads;
    int i = task / pieces, piece = task % pieces;
    auto row = rows[i];
    int len = min(split_span, row.position + 1 - piece * split_span);
    if (row.slot < 0 || len <= 0) {
        // There is no merge for a padded row. Zero it exactly once.
        if (!piece) out[(i * heads + kv * 2) * head + threadIdx.x] = B(0);
        return;
    }
    int t = threadIdx.x, lane = t % 16, group = t / 16, warp = t / 32;
    size_t base = map.base(row.slot, piece / 2, kv) + (piece % 2) * split_span * head;
    const B* src = qkv + i * (heads + 2 * map.heads) * head;
    bool append = piece == row.position / split_span;

    // Fetch both operands for the old tokens before computing RoPE.
    // Never load the cache slot that this block is about to append.
    Pack k[chunks]{}, v[chunks]{};
#pragma unroll
    for (int p = 0; p < chunks; ++p) {
        int pos = group + 16 * p;
        if (pos < len - int(append)) {
            k[p] = load8(keys + base + pos * head + lane * 8);
            v[p] = load8(values + base + pos * head + lane * 8);
        }
    }
    __shared__ __align__(16) B rotated[2 * head], key[head];
    const B* basis = norm.rotary + row.position * head;
    auto offset = base + (len - 1) * head;
    if (warp < 2) rotate_head(src + (2 * kv + warp) * head, norm.query, rotated + warp * head, basis);
    if (append && warp == 2) rotate_head(src + (heads + kv) * head, norm.key, key, basis);
    auto value = src + (heads + map.heads + kv) * head;
    if (append && warp == 3) copy_value(value, values + offset);
    __syncthreads();
#pragma unroll
    for (int p = 0; p < chunks; ++p) {
        if (append && group + p * 16 == len - 1) {
            k[p] = load8(key + lane * 8);
            *reinterpret_cast<Pack*>(keys + offset + lane * 8) = k[p];
            v[p] = load8(value + lane * 8);
        }
    }

    // The two queries reuse the same KV loads. A half warp holds all
    // 128 columns of a token. Keep both dot products in FP32.
    float dot[2][chunks]{};
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        auto query = load8(rotated + head * g + lane * 8);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            auto qj = __bfloat1622float2(query.v[j]);
#pragma unroll
            for (int p = 0; p < chunks; ++p) {
                auto x = __bfloat1622float2(k[p].v[j]);
                dot[g][p] += qj.x * x.x + qj.y * x.y;
            }
        }
    }
    __shared__ float scores[2][split_span];
    __shared__ float warp_sum[2][8][head];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
#pragma unroll
        for (int p = 0; p < chunks; ++p) {
            int pos = group + p * 16;
            float x = dot[g][p];
#pragma unroll
            for (int d = 8; d; d >>= 1)
                x += __shfl_xor_sync(0xffffffff, x, d, 16);
            if (!lane) scores[g][pos] = pos < len ? x * 0.088388347648f : -INFINITY;
        }
    }
    auto* result = output + task * heads + 2 * kv;
    __syncthreads();
    // One warp per query produces unnormalized weights and the two
    // scalars needed for the final softmax across slices.
    if (warp < 2) {
        int l = t % 32;
        float peak = -INFINITY, vals[chunks / 2];
#pragma unroll
        for (int j = 0; j < chunks / 2; ++j) {
            vals[j] = scores[warp][l + j * 32];
            peak = fmaxf(peak, vals[j]);
        }
#pragma unroll
        for (int d = 16; d; d >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
        float sum = 0;
#pragma unroll
        for (int j = 0; j < chunks / 2; ++j) {
            float s = __expf(vals[j] - peak);
            sum += s;
            scores[warp][l + j * 32] = s;
        }
        sum = sum_warp(sum);
        if (!l) {
            result[warp].sum = sum;
            result[warp].peak = peak;
        }
    }
    __syncthreads();
    // Both halves of a warp contribute to the same eight columns.
    float acc[2][8]{};
#pragma unroll
    for (int p = 0; p < chunks; p++) {
        float a = scores[0][group + p * 16], b = scores[1][group + p * 16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto x = __bfloat1622float2(v[p].v[j]);
            acc[0][2 * j] += a * x.x;
            acc[0][2 * j + 1] += a * x.y;
            acc[1][2 * j] += b * x.x;
            acc[1][2 * j + 1] += b * x.y;
        }
    }
#pragma unroll
    for (int g = 0; g < 2; ++g) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float x = acc[g][j] + __shfl_xor_sync(0xffffffff, acc[g][j], 16);
            if (!(group & 1)) warp_sum[g][warp][j * 16 + lane] = x;
        }
    }
    __syncthreads();
    // Reduce across warps in the transposed layout, then put columns
    // back in head order for merge_pages.
    float y = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        y += warp_sum[t / head][j][t % head];
    result[t / head].numerator[lane * 8 + (t % head) / 16] = y;
}
