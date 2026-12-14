# One sender for a continuous workload

Start a fixed number of clients on the engine thread. When a request finishes, that client starts the next one. Other requests keep running. The application waits once for the entire workload.

```cpp
#include <flash/continuous.hpp>

void replay(flash::Engine& engine, std::vector<flash::Request> requests,
            std::vector<flash::Tokens>& answers) {
    answers.resize(requests.size());
    auto work = flash::generate_n<8>(
        engine.get_scheduler(), requests.size(),
        [&](size_t i) { return std::move(requests[i]); },
        [&](size_t i, flash::Tokens ids) { answers[i] = std::move(ids); });
    if (!stdexec::sync_wait(std::move(work)))
        throw std::runtime_error("workload stopped");
}
```

`generate_n` is lazy. `starts_on` moves the initial admission to the engine thread. `when_all` joins the clients, and each client uses `exec::repeat_until` to request more work on completion. The number of connected clients stays bounded even for thousands of prompts. The planner chooses which requests fit into a physical batch and when their KV slots can be reused.

Both callables run on the worker. Keep them short and move expensive work to a separate scheduler. On a successful run, each index is issued once. If one request fails or stops, the join asks its siblings to cancel. The engine can outlive the sender or shut down first. References captured by the callables must remain valid through completion.

## Run the benchmark

Set `FLASH_EXEC_BUILD_BENCHMARKS=ON`. Use a CUDA build with Qwen3.5 enabled for the last three commands.

```sh
cmake --build build --target bench-replay
build/bench-replay qwen3.fxq prompts.ids 128 > qwen3.jsonl
build/bench-replay --qwen35 qwen35.fxq benchmarks/qwen35.ids 128 > mtp.jsonl
build/bench-replay --qwen35 qwen35.fxq benchmarks/qwen35.ids 128 0 > ar.jsonl
build/bench-replay --qwen35 qwen35.fxq benchmarks/qwen35.ids 128 32768 > shortlist.jsonl
```

The input contains one tokenized prompt per line, with decimal IDs separated by spaces. Use the matching model tokenizer. The output limit defaults to 512. The optional final argument for Qwen3.5 is the draft vocabulary. Zero disables MTP. If omitted, the draft head scores the whole vocabulary.

The harness uses eight clients, 1,020 positions per slot and a 1,024-row budget. Greedy answers include the matching stop ID. The first eight prompts run for up to 64 tokens as a warmup. The measured run starts with the first prompt again and ends at sender completion. It excludes I/O, tokenization, model loading, warmup and final engine shutdown.

The first JSON line gives elapsed seconds, total tokens, request count, slot count and the size of the lazy sender object. That size excludes the connected operation and all referenced buffers. Each subsequent line is a reply in input order. The request start, individual token deliveries and completion use microseconds since the beginning of the measured run. The first request may start after time zero.
