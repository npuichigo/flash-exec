// Exercise the real sampler, including ties across tiles, nucleus truncation,
// graph replay, RNG keys, inactive slots and the readback frame offset.
#include "cuda/sample.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <numeric>
#include <vector>

using namespace flash;

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

template <class T> struct Array {
    T* ptr;
    size_t n;
    explicit Array(size_t count) : n(count) { check(cudaMallocManaged(&ptr, n * sizeof(T))); }
    ~Array() { cudaFree(ptr); }
    T& operator[](int i) { return ptr[i]; }
    void fill(T value) { std::fill_n(ptr, n, value); }
};

static void run(int n, int vocab) {
    using B = __nv_bfloat16;
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Array<B> logits(size_t(n) * vocab);
    Array<sampling::Candidate> scratch(n * sampling::candidates(vocab));
    Array<Row> rows(n);
    Array<int> metadata(2 * n + 1), result(2 * n), feedback(n);
    int* select = metadata.ptr + 1;
    select[-1] = n;
    result.fill(-99);
    feedback.fill(-99);
    logits.fill(B(-25.f));
    std::vector<int> columns;
    for (int k = 0; k < 24; ++k)
        columns.push_back((vocab - 1) * k / 23);
    for (int i = 0; i < n; ++i) {
        select[i] = n - i - 1;
        select[n + i] = 97 + i;
        rows[select[i]] = {i == n - 1 ? -1 : i, 177, Row::previous};
        for (int j : columns)
            logits.ptr[size_t(i) * vocab + j] = B(10.f);
    }
    auto launch = [&](float p) {
        check(sampling::launch(logits.ptr, n, vocab, {.6f, p, 53}, scratch.ptr, rows.ptr, select,
                               result.ptr, feedback.ptr, stream));
    };
    launch(1.f);
    check(cudaStreamSynchronize(stream));
    std::vector<int> counts(20), first(result.ptr + n, result.ptr + 2 * n);
    for (int i = 0; i < n; ++i) {
        assert(result[i] == -99);
        assert(feedback[i] == (i == n - 1 ? -99 : first[i]));
        auto it = std::find(columns.begin(), columns.end(), first[i]);
        assert(it - columns.begin() < 20);
        counts[it - columns.begin()]++;
    }
    if (n >= 2048) {
        for (int count : counts)
            assert(std::abs(count - n / 20.) < 5 * std::sqrt(n / 20.));
    }
    // Moving a request changes neither its key nor its generated position.
    std::reverse(select + n, select + 2 * n);
    launch(1.f);
    check(cudaStreamSynchronize(stream));
    assert(std::equal(first.rbegin(), first.rend(), result.ptr + n));
    if (n >= 2048) {
        // Nonuniform mass. With the same seed and a new position, samples
        // from logits separated by 0.625 at temperature 0.6 should follow
        // the two-class softmax, regardless of which tile holds each logit.
        logits.fill(B(-25.f));
        for (int i = 0; i < n; ++i) {
            logits.ptr[size_t(i) * vocab] = B(5.f);
            logits.ptr[size_t(i + 1) * vocab - 1] = B(5.625f);
            rows[i].position++;
        }
        launch(.95f);
        check(cudaStreamSynchronize(stream));
        int high = 0;
        for (int i = 0; i < n; ++i) {
            assert(result[n + i] == 0 || result[n + i] == vocab - 1);
            high += result[n + i] == vocab - 1;
            for (int j : columns)
                logits.ptr[size_t(i) * vocab + j] = B(10.f);
        }
        const double p = 1. / (1. + std::exp(-.625 / .6));
        assert(std::abs(high - n * p) < 5 * std::sqrt(n * p * (1 - p)));
    }
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch(.21f); // retain five out of twenty equally likely tokens
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphLaunch(exec, stream));
    check(cudaStreamSynchronize(stream));
    for (int i = 0; i < n; ++i)
        assert(std::find(columns.begin(), columns.begin() + 5, result[n + i]) != columns.begin() + 5);
    // A unique maximum on the very last column must now survive and win.
    for (int i = 0; i < n; ++i)
        logits.ptr[size_t(i + 1) * vocab - 1] = B(21.f);
    check(cudaGraphLaunch(exec, stream));
    check(cudaStreamSynchronize(stream));
    for (int i = 0; i < n; ++i)
        assert(result[n + i] == vocab - 1);
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    std::cout << "top-20 sampling passed, rows=" << n << " vocab=" << vocab << '\n';
}

int main() {
    run(4096, 2051);
    run(37, 151936);
}
