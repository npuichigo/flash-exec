#pragma once
#include "model.cuh"
#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <vector>
#include <tuple>
#include <fstream>

namespace flash::qwen35 {
struct Frame {
    Row* rows{};
    Segment* segments{};
    Selection* selection{};
    int* device{};
    int* host{};
    int count = 0;
    int width = 1;
    cudaEvent_t verified{}, ready{}, updated{};
    void initialize(int slots, int n) {
        check(cudaMallocHost(&rows, n * sizeof(Row)));
        check(cudaMallocHost(&segments, slots * sizeof(Segment)));
        check(cudaMallocHost(&selection, sizeof(Selection)));
        check(cudaMallocHost(&host, slots * 3 * sizeof(int)));
        check(cudaMalloc(&device, slots * 3 * sizeof(int)));
        check(cudaEventCreateWithFlags(&verified, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&updated, cudaEventDisableTiming));
    }
    ~Frame() {
        if (rows) cudaFreeHost(rows);
        if (segments) cudaFreeHost(segments);
        if (selection) cudaFreeHost(selection);
        if (host) cudaFreeHost(host);
        if (device) cudaFree(device);
        if (verified) cudaEventDestroy(verified);
        if (ready) cudaEventDestroy(ready);
        if (updated) cudaEventDestroy(updated);
    }
};

enum class Pass { prompt, decode, draft_prompt, draft_chunk, draft_decode };

struct Execution {
    cudaStream_t stream{}, copy{};
    cublasHandle_t blas{};
    std::vector<void*> owned;
    Frame frame[max_frames + 1]{};
    using Shape = std::tuple<Pass, int, int, int>;
    std::map<Shape, cudaGraphExec_t> graphs;
    int prompt_keys = 0;
    bool use_graphs;
    int device = 0;
    Execution(const Execution&) = delete;
    Execution& operator=(const Execution&) = delete;
    // The worker is a different host thread from the one loading weights.
    void activate() const {
        int current;
        check(cudaGetDevice(&current));
        if (current != device) check(cudaSetDevice(device));
    }
    explicit Execution(bool graphs) : use_graphs(graphs) {}
    void setup(int slots, int rows) {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
        check(cublasCreate(&blas));
        check(cublasSetStream(blas, stream));
        check(cublasSetWorkspace(blas, allocate<char>(32 << 20), 32 << 20));
        for (auto& f : frame)
            f.initialize(slots, rows);
    }
    template <class T> T* allocate(size_t count) {
        owned.push_back(nullptr);
        check(cudaMalloc(&owned.back(), sizeof(T) * count));
        return static_cast<T*>(owned.back());
    }
    void drain() noexcept {
        if (stream || copy) cudaSetDevice(device);
        if (stream) cudaStreamSynchronize(stream);
        if (copy) cudaStreamSynchronize(copy);
    }
    ~Execution() {
        drain();
        for (auto& [key, exec] : graphs)
            if (exec) cudaGraphExecDestroy(exec);
        if (blas) cublasDestroy(blas);
        for (auto p : owned)
            if (p) cudaFree(p);
        if (stream) cudaStreamDestroy(stream);
        if (copy) cudaStreamDestroy(copy);
    }
    const B* load(const std::string& path) {
        std::ifstream file(path, std::ios::binary);
        uint32_t header[4]{};
        file.read(reinterpret_cast<char*>(header), sizeof(header));
        if (!file || header[0] != 0x35335846 || header[1] != 1 || header[2] != layers ||
            header[3] != vocab)
            throw std::runtime_error("invalid FX35 checkpoint");
        file.seekg(0, std::ios::end);
        if (file.tellg() != std::streamoff(Model::bytes + sizeof(header)))
            throw std::runtime_error("wrong FX35 checkpoint length");
        file.seekg(sizeof(header));
        check(cudaGetDevice(&device));
        auto bytes = allocate<char>(Model::bytes);
        constexpr size_t chunk = 32 << 20;
        auto staging = std::make_unique_for_overwrite<char[]>(chunk);
        for (size_t offset = 0; offset < Model::bytes; offset += chunk) {
            auto n = std::min(chunk, Model::bytes - offset);
            if (!file.read(staging.get(), n)) throw std::runtime_error("FX35 checkpoint read failed");
            check(cudaMemcpy(bytes + offset, staging.get(), n, cudaMemcpyHostToDevice));
        }
        // The compute stream is nonblocking with respect to the default
        // stream used by the pageable weight upload.
        check(cudaStreamSynchronize(nullptr));
        return reinterpret_cast<const B*>(bytes);
    }
    template <class F> void run(Shape key, F&& body) {
        if (!use_graphs) {
            body();
            return;
        }
        auto it = graphs.find(key);
        if (it == graphs.end()) {
            // Decode has at most 27 widths per pass. Keep its entries
            // independent of the order in which prompt shapes arrive.
            auto pass = std::get<0>(key);
            bool decode = pass == Pass::decode || pass == Pass::draft_decode;
            if (decode || prompt_keys < 64) {
                graphs.emplace(key, nullptr);
                if (!decode) ++prompt_keys;
            }
            body(); // Warm cuBLAS and the GPU kernels with a real request.
            return;
        }
        cudaGraphExec_t& exec = it->second;
        if (!exec) {
            cudaGraph_t graph{};
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            try {
                body();
            } catch (...) {
                cudaStreamEndCapture(stream, &graph);
                if (graph) cudaGraphDestroy(graph);
                throw;
            }
            check(cudaStreamEndCapture(stream, &graph));
            cudaError_t status = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            cudaGraphDestroy(graph);
            check(status);
        }
        check(cudaGraphLaunch(exec, stream));
    }
    void gemm(int n, int m, int k, const B* input, const B* weight, B* out) {
        float alpha = 1, beta = 0;
        check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, weight, CUDA_R_16BF, k,
                           input, CUDA_R_16BF, k, &beta, out, CUDA_R_16BF, m, CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    template <class T> void upload(T* dst, const T* src, size_t n) {
        check(cudaMemcpyAsync(dst, src, n * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
    void select(Selection* dst, Frame& f) {
        f.selection->output = f.device;
        f.selection->count = f.count;
        size_t bytes = offsetof(Selection, indices) + f.count * sizeof(int);
        check(cudaMemcpyAsync(dst, f.selection, bytes, cudaMemcpyHostToDevice, stream));
    }
    void readback(Frame& f) {
        check(cudaEventRecord(f.verified, stream));
        check(cudaStreamWaitEvent(copy, f.verified));
        if (f.count)
            check(cudaMemcpyAsync(f.host, f.device, f.count * (f.width + 1) * sizeof(int),
                                  cudaMemcpyDeviceToHost, copy));
        check(cudaEventRecord(f.ready, copy));
    }
};
} // namespace flash::qwen35
