// Eight query heads over consecutive positions, sharing one KV page.
// Prepare all K and V first. Each query uses its own causal length.
template <int Sharing> struct VerifyPage {
    const B *query, *key, *value;
    int length, stride, output_stride;
    Partial* partial;
    B* result;
    static_assert(Sharing == 2 || Sharing == 4);
    static constexpr int positions = 8 / Sharing;
    __device__ const B* data(int g) const {
        return query + (g / Sharing) * stride + (g % Sharing) * head;
    }
    __device__ int visible(int g) const { return length - (positions - 1 - g / Sharing); }
    __device__ void store(int g, int d, float y, float z, float peak) const {
        if (visible(g) <= 0) return;
        int h = g / Sharing * output_stride + g % Sharing;
        if (result)
            result[h * head + d] = B(y / z);
        else {
            auto& out = partial[h];
            out.numerator[d] = y;
            if (!d) {
                out.peak = peak;
                out.sum = z;
            }
        }
    }
};

template <int Sharing, bool Refine>
__device__ __forceinline__ void verify_mma(const B* qkv, const B* keys, const B* values,
                                           Partial* output, const Row* rows, KVMap map, int heads,
                                           int splits, B* out) {
    constexpr int p = VerifyPage<Sharing>::positions;
    int shard = blockIdx.x / map.heads, group = blockIdx.x % map.heads;
    int first = shard / splits * p, tile = shard % splits;
    auto row = rows[first];
    int length = row.position + p - tile * Pages::size;
    if (row.slot < 0 || length <= 0) return;
    int stride = (heads + 2 * map.heads) * head;
    auto base = map.base(row.slot, tile, group);
    const B* query = qkv + first * stride + group * Sharing * head;
    auto* state = output + (first * splits + tile) * heads + group * Sharing;
    auto* result = splits == 1 ? out + (first * heads + group * Sharing) * head : nullptr;
    VerifyPage<Sharing> view{query,  keys + base,    values + base, length,
                             stride, splits * heads, state,         result};
    mma_attention<8, true, Refine>(view);
}
