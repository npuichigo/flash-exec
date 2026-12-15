// Reuse the ordinary mixed-batch path, model storage, graph cache and
// readback events. Only pure decode steps can expand into a draft block.
struct SuffixRunner final : Gpu, Verification {
    suffix::Inputs *host, *device;
    int count[max_frames]{};

    SuffixRunner(const Weights& model, Limits limits, const Options& options)
        : Gpu(model, limits, options), host(res.allocate<suffix::Inputs>(max_frames, true)),
          device(res.allocate<suffix::Inputs>(1)) {}

    Verification* verification() noexcept override { return this; }
    int width() const noexcept override { return suffix::width; }
    Mode mode(int id) const noexcept override {
        return count[id] ? Mode::wait_for_count : Mode::ordinary;
    }
    Samples accepted(int id) const noexcept override {
        auto& f = res.frames[id];
        return {f.output + count[id] * width(), size_t(f.count / width())};
    }
    // The feedback update precedes the copy on this path.
    bool state_ready(int) override { return true; }

    bool eligible(Batch b) const noexcept {
        if (b.rows.empty() || b.rows.size() > suffix::max_batch || b.rows.size() != b.select.size())
            return false;
        for (size_t i = 0; i < b.rows.size(); ++i) {
            auto row = b.rows[i];
            // The verifier emits groups in row order. A direct Runner
            // caller can request a different order on the ordinary path.
            if (b.select[i] != int(i) || row.token != Row::previous || row.slot < 0 ||
                row.slot >= l.slots)
                return false;
            // Use only pages already leased to this request. A short
            // tail at a page boundary takes an ordinary step instead.
            int end = row.position + suffix::width;
            if (end > l.context || Pages::count(end) > paged->pages.lengths[row.slot]) return false;
        }
        return true;
    }

    void launch(int id, Batch b) override {
        auto& p = *paged;
        p.verifying = eligible(b);
        if (!p.verifying) {
            count[id] = 0;
            return Gpu::launch(id, b);
        }
        // Pad request groups, never individual positions within a group.
        int live = int(b.rows.size());
        int batch = std::min(l.slots, (live + 7) / 8 * 8);
        int n = batch * suffix::width;
        count[id] = batch;
        auto& f = res.frames[id];
        f.count = live * suffix::width;
        p.begin(f);
        auto& input = host[id];
        input.output_offset = id * result_stride;
        std::copy(b.rows.begin(), b.rows.end(), input.requests);
        std::fill(input.requests + live, input.requests + batch, Row{-1, 0, 0});
        check(cudaMemcpyAsync(device, &input, offsetof(suffix::Inputs, requests) + batch * sizeof(Row),
                              cudaMemcpyHostToDevice, res.stream));
        p.plan_splits(b.rows, suffix::width);
        auto verify = [&] {
            res.launch<suffix::propose>(batch, 32, device, rows, select, feedback, history, l.context);
            run(path, static_cast<Gpu&>(*this), s, n, n);
            res.launch<suffix::accept>(1, suffix::max_batch, device, rows, result, feedback, batch);
        };
        // Verification and ordinary decode can share a shape but have
        // different dependencies and must use distinct graph entries.
        if (capture)
            replay(-2, {n, p.splits}, verify);
        else
            verify();
        check(cudaGetLastError());
        if (res.copy) check(cudaEventRecord(f.produced, res.stream));
        readback(id, n + batch);
    }
};
