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

## Choose concurrency at runtime

When the client count comes from configuration, call the five-argument overload. The first number is the number of input requests. The second number bounds the number of active clients.

```cpp
auto work = flash::generate_n(
    engine.get_scheduler(), requests.size(), max_in_flight,
    [&](size_t i) { return std::move(requests[i]); },
    [&](size_t i, flash::Tokens ids) { answers[i] = std::move(ids); });
```

The template overload connects a fixed `when_all`. The runtime overload starts a `stdexec::counting_scope` on the worker and spawns one repeating sender per client. One coroutine owns the group and awaits its join. Neither path creates a thread per client. Both paths deliver results by input index and propagate failure or cancellation after their children finish.

Set a positive limit no greater than the number of pending requests the engine can accept at once. Fewer requests than clients are fine. For independent arrivals, submit each request when it arrives as shown below.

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

By default the harness uses eight clients, eight slots, 1,020 positions per slot and a 1,024-row budget. Greedy answers include the matching stop ID. The first eight prompts run for up to 64 tokens as a warmup. The measured run starts with the first prompt again and ends at sender completion. It excludes I/O, tokenization, model loading, warmup and final engine shutdown.

The first JSON line gives elapsed seconds, total tokens, request count, slot count and the size of the lazy sender object. That size excludes the connected operation and all referenced buffers. Each subsequent line is a reply in input order. The request start, individual token deliveries and completion use microseconds since the beginning of the measured run. The first request may start after time zero.

### Match a 64-client streaming workload

Set the engine limits independently of the number of concurrent requests.
The command below uses the runtime overload with 64 clients on 128
physical slots, a context limit of 2,048 and 8,192 input rows per step.
Supply prompts exported with [the serving harness](serving.md).

```sh
build/bench-replay --limits 128 2048 8192 --clients 64 --repeat 3 \
  qwen3.fxq questions.ids 512 > native.jsonl
```

Put the limits, client count and repeat options before the mode and model
arguments. Without `--clients`, the fixed eight-client sender remains
the default. Use `--clients 8` to measure the runtime implementation on
the same workload. The client count must fit in the slot count.

Use `--depth 1` to retire the current frame before launching another.
The default `--depth 2` lets the GPU start the next decode while the
host handles the previous result. Both use the same GPU token feedback.
The JSONL header and the graded report record `depth`. The comparison
leaves this column empty for older native reports without the field.

For continuous generation, `--repeat N` matches the Qwen3 streaming
warmup by running the first slot-count prompts twice with the full
output cap. It then runs N measured passes in the same process. The
report records which sender ran. Its size excludes coroutine frames and
scoped operations. Use a separate report for the refill comparison.
`--compare-refill` also honors `--clients`, including the wave width.
Independent arrivals have no client cap.

## Group prompts that arrive on different steps

Set `--prefill-delay-steps N` before the model arguments to allow up to
N decode launches while new prompts accumulate. The default is zero.
This is most useful when a new prompt requires a separate forward pass.
The worker launches immediately if there is no decode work. Compare the
time to the first token and to the last token as well as throughput.

```sh
for delay in 0 2 4; do
  build/bench-replay --limits 64 1020 8192 --clients 64 --repeat 3 \
    --prefill-delay-steps "$delay" --qwen35 qwen35.fxq questions.ids 512 \
    > "group-$delay.jsonl"
done
```

To apply a delay only under load, combine `--prefill-delay-steps 4`
with `--prefill-delay-min-decode 32`. At each step the worker counts
requests ready to decode. If the count falls below 32, fresh prompts
can start even before the four steps are up. A minimum of zero keeps
the delay active on any nonempty decode batch.

The streaming harnesses `tools/math_sweep.py` and `tools/stream_sweep.py`
accept the same options for Flash Exec with `--fixed-budgets`. The reports record
`prefill_delay_steps` and `prefill_delay_min_decode`.
To measure the effect on continuing requests,
use variable output lengths and replace completed requests immediately
or replay timed arrivals.

## Trade CPU time for a longer interval between device polls

The default worker yields between polls while frames are in flight.
When there is no work, it blocks until a submission or shutdown.
To let the worker sleep between unsuccessful polls too, set
`Limits::poll_us` in C++ or `FLASH_POLL_US` on the model CLI.
For example, these limits request a 50 µs wait.

```cpp
flash::Limits limits{.slots = 128, .context = 2048, .rows = 8192, .poll_us = 50};
```

New submissions, scheduler operations, queued stops and shutdown can
interrupt the wait. Device completions are observed on the next poll.
The worker checks again immediately if a verified token unlocked the next
launch, even while the state update is pending. No timer thread or
CUDA host callback is involved. The OS can wake a thread late. Measure
latency as well as CPU consumption before selecting a nonzero interval.

In the native replay, use `--poll-us` before the model path or mode flags.

```sh
build/bench-replay --poll-us 0 --clients 8 --repeat 3 model.fxq prompts.ids 512 > poll.jsonl
build/bench-replay --poll-us 50 --clients 8 --repeat 3 model.fxq prompts.ids 512 > wait.jsonl
```

For closed workloads each pass header includes `cpu_seconds` from the
process CPU clock around the same sender as the wall timer. It includes
worker, caller and runtime helper threads. Divide total CPU seconds by
total wall seconds for the mean number of CPU cores used by the process.
A value above one is possible. The [native grader](../tools/grade_replay.py)
keeps these readings in pass order. Use
[compare_serving.py](../tools/compare_serving.py) on the graded reports
for time-weighted `cpu_cores` by policy. The field stays blank for older
reports without CPU measurements.

The Linux adapter accepts the same per-engine option with
`FlashStream(library, weights, slots=8, poll_us=50)`. This only controls
the native progress thread. Python continues to wait for eventfd
notifications. Use `--fixed-budgets --poll-us 50` on the Flash Exec side of
`tools/stream_sweep.py` or `tools/math_sweep.py` to record the interval in a
streaming report. Process CPU measurements are available in native replay.

## Independent arrivals

When the next request comes from another asynchronous operation, `let_value` links the two. The timer here simulates a network arrival. A real transport can provide the incoming sender. Each request has its own operation state and error handler.

```cpp
auto incoming = exec::schedule_at(clock, deadline);
auto submit = [worker, request = std::move(request)]() mutable {
    return worker.generate(std::move(request));
};
auto work = std::move(incoming)
          | stdexec::let_value(std::move(submit))
          | stdexec::then(on_reply)
          | stdexec::upon_error(on_failure);
stdexec::spawn(std::move(work), requests.get_token());
```

If a handler already has a request, it can start with `worker.generate(std::move(request))`. Here `worker` is `engine.get_scheduler()`, the handlers complete without throwing, and `requests` is a `stdexec::simple_counting_scope`. The owner joins the scope after accepting the last arrival. Production handlers should handle stopped requests and respect their transport's backpressure. Hand blocking I/O off the engine thread.

The [timed C++ client](arrivals.hpp) also implements a callback control. It starts separate operations for the timer and reply. The control closes the incoming scope before joining the replies. Composition lets a single scope cover both lifetimes. The two paths use the same stdexec timer and the same inference engine.

```sh
build/bench-replay --arrivals benchmarks/arrivals.us --qwen35 \
  qwen35.fxq benchmarks/qwen35.ids 128 > staggered.jsonl

build/bench-replay --compare-arrivals benchmarks/arrivals.us 32 --qwen35 \
  qwen35.fxq benchmarks/qwen35.ids 128 > paired.jsonl
```

Provide one nondecreasing integer offset in microseconds per prompt. Zero marks the trace origin. The example has 16 distinct arrival times. The client starts every request independently of earlier completions. Eight is the number of physical slots. A lone request can start immediately, and excess requests wait in the engine queue. The benchmark reports failures if the queue limit is exceeded. It does not silently retry the load.

* `--arrivals FILE` runs the composed path once. `--callback-arrivals FILE` runs the callback control once. New shapes can incur CUDA graph capture.
* `--compare-arrivals FILE PAIRS` first runs two unmeasured pairs of the actual trace, then reverses order each round. Both paths share the model and CUDA graph cache. Each run has its own summary line followed by one line per prompt. Elapsed time runs from trace origin through the final reply.
* `due_us` is the offered arrival. `start_us` records actual dispatch. `admit_us` records a successful reservation of `slot` on the engine thread. Subtract dispatch from admission for queue time and subtract arrival from the first token timestamp for user-visible time to first token in this in-process benchmark.

On POSIX systems, build and run `bench-allocations` to count host C++ allocations for both paths. This executable replaces global allocation functions locally and uses a deterministic CPU runner, four output tokens and 80 µs between arrivals. Reported bytes sum requests to the allocator. They do not measure peak memory. One application that starts one operation per arrival has different allocation behavior from one that preallocates or pools all of its operations.

## Give an arrival a deadline

[generate_until](../examples/deadline.hpp) races the reply against a timer with `exec::when_any`. A service can share one `exec::timed_thread_context` across requests. Keep that context alive until the request scope joins.

```cpp
auto reply = example::generate_until(worker, std::move(request), timers.get_scheduler(), deadline);
```

The sender delivers an optional token vector. An empty optional means the timer won. Errors and caller cancellation still have separate completion channels. The race waits for both children to settle. Queued requests can free their queue entry even when every GPU frame is busy. Once a request is executing, cancellation is cooperative and can wait for outstanding frames. A deadline cannot interrupt a running kernel or a blocking callback.

## How much does slot refill matter?

Use the same corpus and engine to compare two policies with a permanent backlog.

```sh
build/bench-replay --compare-refill 4 --qwen35 model.fxq prompts.ids 512 > pairs.jsonl
```

Each round times both policies, reversing the order each round. The harness warms up eight requests for up to 64 tokens, then exercises both policies on up to 32 prompts at the requested cap. It loads the model once. Use zero as a final argument to disable MTP, or omit `--qwen35` to test Qwen3.

* **Continuous** exposes all the work to eight bounded clients. A completed client starts the next prompt immediately.
* **Waves** supplies eight at a time. The last response in each group makes the next group eligible.

Both use [the same coroutine](refill.hpp) and `generate_n<8>`. The main thread waits once per policy. An inline scheduler resumes the coroutine on the thread that finished the group. Request admission still runs on the engine scheduler. A wave barrier waits for replies. Both policies honor outstanding device work before reusing each slot.

Each run records the number of launches and real input rows before graph padding.

* Divide `decode_rows` by `decode_steps` for the mean number of decode
  participants per launch. One MTP participant can produce more than one token.
* Divide `prefill_rows` by `prefill_steps` for the mean number of prompt
  tokens per prefill launch. A split prompt contributes to several launches.
  The grader checks the row total against the tokenized inputs.

A mixed launch counts toward both totals. A separate prompt runner counts
only toward prefill. The reported sender size excludes the coroutine frame,
so it cannot measure total storage.

Each answer adds `admit_us`, `release_us` and `slot`. Use the maximum release time for the end of device leases. The reported wall time ends at reply completion. The benchmark waits for all leases before starting another run. Batch shapes can affect BF16 choices. Compare task scores and generated token counts alongside timing.

This is a closed-loop ablation of continuous batching. vLLM also [reuses request slots](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/states.py#L91-L135). Use the independent arrival mode above for queueing studies.
