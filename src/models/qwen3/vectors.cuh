__device__ float sum_warp(float x) {
    for (int d = 16; d; d >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

// Head dimensions and weights are naturally aligned to eight BF16 words.
struct alignas(16) Pack {
    __nv_bfloat162 v[4];
};
__device__ __forceinline__ Pack load8(const B* p) {
    return *reinterpret_cast<const Pack*>(p);
}
