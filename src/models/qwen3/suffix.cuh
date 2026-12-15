// A draft is private to one slot. Position zero of a verification block
// consumes the previous sample. The remaining inputs are hypotheses.
namespace suffix {
constexpr int width = 4;
constexpr int max_batch = 32;
constexpr int max_match = 10;

struct Inputs {
    int output_offset;
    Row requests[max_batch];
};

// One warp per request. Pack match length and end position into one key
// so a maximum picks the longest match, breaking ties by recency.
__device__ __forceinline__ void propose(const Inputs* input, Row* rows, int* select,
                                        const int* feedback, const int* history, int context) {
    int i = blockIdx.x, lane = threadIdx.x, first = i * width;
    int slot = input->requests[i].slot, pos = input->requests[i].position;
    if (lane < width) select[first + lane] = first + lane;
    if (!i && !lane) select[-1] = input->output_offset;
    if (slot < 0) {
        if (lane < width) rows[first + lane] = {-1, 0, 0};
        return;
    }
    int prev = feedback[slot];
    const int* text = history + slot * context;
    unsigned best = 0;
    for (int j = pos - 1 - lane; j >= 0; j -= 32) {
        if (text[j] != prev) continue;
        int k = 1;
        while (k < max_match && k <= j && text[pos - k] == text[j - k])
            ++k;
        best = max(best, (unsigned(k) << 24) | unsigned(j + 1));
    }
#pragma unroll
    for (int offset = 16; offset; offset /= 2)
        best = max(best, __shfl_xor_sync(0xffffffff, best, offset));
    if (lane < width) {
        int candidate = int(best & 0xffffff) - 1 + lane;
        // Repeat the previous token when there is no continuation.
        int next = lane && best && candidate < pos ? text[candidate] : prev;
        rows[first + lane] = {slot, pos + lane, next};
    }
}

// The target has already written all four predictions. The first is
// always valid. Keep one more for every matching proposal and feed just
// the last accepted token to the next step. The CPU clips stops and caps.
__device__ __forceinline__ void accept(const Inputs* input, const Row* rows, int* samples,
                                       int* feedback, int count) {
    int i = threadIdx.x;
    if (i >= count) return;
    int first = i * width, slot = rows[first].slot;
    int* ids = samples + input->output_offset;
    int accepted = 1;
    if (slot >= 0) {
        while (accepted < width && rows[first + accepted].token == ids[first + accepted - 1])
            ++accepted;
        feedback[slot] = ids[first + accepted - 1];
    }
    ids[count * width + i] = accepted;
}
} // namespace suffix
