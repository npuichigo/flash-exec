// Optional cold-path search for GEMM algorithms. Calibrate each stable
// projection shape using disjoint weight ranges so the benchmark cannot
// accidentally turn an HBM read into a repeated L2 read. The last call
// always uses the actual model weights. Only that call enters the graph.
struct GemmPlans {
    struct Plan {
        cublasLtMatmulDescOpaque_t op{};
        cublasLtMatrixLayoutOpaque_t a{}, b{}, c{};
        cublasLtMatmulAlgo_t algorithm{};
        int selected = -1; // leave the ordinary cuBLAS choice in place
    };
    std::map<std::tuple<int, int, int>, Plan> plans;
    Resources& res;
    cublasLtHandle_t handle{};
    cudaEvent_t begin{}, end{};

    explicit GemmPlans(Resources& r) : res(r) {}
    ~GemmPlans() {
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
        if (handle) cublasLtDestroy(handle);
    }
    void setup() {
        check(cublasLtCreate(&handle));
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
    }
    cublasStatus_t run(Plan& p, const B* weights, const B* in, B* out,
                       const cublasLtMatmulAlgo_t* algo) {
        float alpha = 1, beta = 0;
        return cublasLtMatmul(handle, &p.op, &alpha, weights, &p.a, in, &p.b, &beta, out, &p.c, out,
                              &p.c, algo, res.workspace, res.workspace_bytes, res.stream);
    }
    void search(Plan& p, int n, int k, int m, const B* model, size_t available, const B* in, B* out) {
        check(cublasLtMatmulDescInit(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t transpose = CUBLAS_OP_T;
        check(cublasLtMatmulDescSetAttribute(&p.op, CUBLASLT_MATMUL_DESC_TRANSA, &transpose,
                                             sizeof(transpose)));
        check(cublasLtMatrixLayoutInit(&p.a, CUDA_R_16BF, k, m, k));
        check(cublasLtMatrixLayoutInit(&p.b, CUDA_R_16BF, k, n, k));
        check(cublasLtMatrixLayoutInit(&p.c, CUDA_R_16BF, m, n, m));
        cublasLtMatmulPreferenceOpaque_t preference{};
        check(cublasLtMatmulPreferenceInit(&preference));
        uint64_t bytes = Resources::workspace_bytes;
        uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        check(cublasLtMatmulPreferenceSetAttribute(
            &preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes)));
        check(cublasLtMatmulPreferenceSetAttribute(
            &preference, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &reduction, sizeof(reduction)));
        constexpr int limit = 12;
        cublasLtMatmulHeuristicResult_t candidates[limit]{};
        int count = 0;
        check(cublasLtMatmulAlgoGetHeuristic(handle, &p.op, &p.a, &p.b, &p.c, &p.c, &preference, limit,
                                             candidates, &count));
        size_t stride = size_t(k) * m;
        int reps = int(std::min<size_t>(n > 512 ? 2 : 6, available / stride));
        if (!count || reps == 0) return;
        auto trial = [&](int id, const B* weight) {
            if (id >= 0) return run(p, weight, in, out, &candidates[id].algo);
            float alpha = 1, beta = 0;
            return cublasGemmEx(res.blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, weight,
                                CUDA_R_16BF, k, in, CUDA_R_16BF, k, &beta, out, CUDA_R_16BF, m,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        };
        float times[limit + 1][3]{};
        bool valid[limit + 1]{};
        for (int id = -1; id < count; ++id)
            valid[id + 1] = (id < 0 || candidates[id].state == CUBLAS_STATUS_SUCCESS) &&
                            trial(id, model) == CUBLAS_STATUS_SUCCESS;
        for (int turn = 0; turn < 3; ++turn) {
            for (int j = 0; j <= count; ++j) {
                int index = (j + turn * 5) % (count + 1);
                if (!valid[index]) continue;
                check(cudaEventRecord(begin, res.stream));
                for (int r = 0; r < reps; ++r)
                    check(trial(index - 1, model + r * stride));
                check(cudaEventRecord(end, res.stream));
                check(cudaEventSynchronize(end));
                check(cudaEventElapsedTime(&times[index][turn], begin, end));
            }
        }
        for (int j = 0; j <= count; ++j)
            std::sort(times[j], times[j] + 3);
        float best = times[0][1];
        for (int j = 1; j <= count; ++j) {
            if (valid[j] && times[j][1] < best) {
                best = times[j][1];
                p.selected = j - 1;
                p.algorithm = candidates[p.selected].algo;
            }
        }
        if (std::getenv("FLASH_TRACE"))
            std::fprintf(
                stderr, "gemm rows=%d k=%d m=%d chosen=%d candidates=%d default_us=%.3f best_us=%.3f\n",
                n, k, m, p.selected, count, 1000 * times[0][1] / reps, 1000 * best / reps);
    }
    bool invoke(int n, int k, int m, const B* model, size_t available, const B* matrix, const B* in,
                B* out) {
        if (n % 16 || m % 128 || k % 128 || (n > 256 && n % 2048) ||
            ((uintptr_t(matrix) | uintptr_t(in) | uintptr_t(out)) & 255))
            return false;
        auto key = std::make_tuple(n, k, m);
        auto it = plans.find(key);
        if (it == plans.end()) {
            cudaStreamCaptureStatus status{};
            check(cudaStreamIsCapturing(res.stream, &status));
            if (status != cudaStreamCaptureStatusNone) return false;
            it = plans.try_emplace(key).first;
            search(it->second, n, k, m, model, available, in, out);
        }
        auto& p = it->second;
        if (p.selected < 0) return false;
        check(run(p, matrix, in, out, &p.algorithm));
        return true;
    }
};
