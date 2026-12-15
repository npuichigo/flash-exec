#include "cuda/capture.cuh"
#include <algorithm>
#include <array>
#include <iostream>

int main() try {
    using namespace flash::capture;
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    unsigned char* bytes{};
    check(cudaMalloc(reinterpret_cast<void**>(&bytes), 5));

    auto copy = [&](int dst) {
        check(cudaMemcpyAsync(bytes + dst, bytes, 1, cudaMemcpyDeviceToDevice, stream));
    };
    auto read = [&](int expected) {
        std::array<unsigned char, 2> result{};
        check(cudaStreamSynchronize(stream));
        check(cudaMemcpy(result.data(), bytes + 3, 2, cudaMemcpyDeviceToHost));
        if (result[0] != expected || result[1] != expected)
            throw std::runtime_error("missing branch output");
    };
    check(cudaMemsetAsync(bytes, 17, 1, stream));
    independent(stream, [&] { copy(1); }, [&] { copy(2); });
    check(cudaMemcpyAsync(bytes + 3, bytes + 1, 2, cudaMemcpyDeviceToDevice, stream));
    read(17);

    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    check(cudaMemsetAsync(bytes, 23, 1, stream));
    auto last = [&] {
        auto nodes = dependencies(stream);
        if (nodes.size() != 1) throw std::runtime_error("expected a single predecessor");
        return nodes[0];
    };
    auto input = last();
    cudaGraphNode_t left{}, right{};
    independent(
        stream,
        [&] {
            copy(1);
            left = last();
        },
        [&] {
            if (last() != input) throw std::runtime_error("branches were serialized");
            copy(2);
            right = last();
        });
    auto join = dependencies(stream);
    if (join.size() != 2 || std::ranges::find(join, left) == join.end() ||
        std::ranges::find(join, right) == join.end())
        throw std::runtime_error("next copy must depend on both branches");
    check(cudaMemcpyAsync(bytes + 3, bytes + 1, 2, cudaMemcpyDeviceToDevice, stream));
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphLaunch(exec, stream));
    read(23);
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    check(cudaFree(bytes));
    std::cout << "capture fork and join passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
