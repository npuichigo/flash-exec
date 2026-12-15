<picture>
  <source media="(max-width: 640px)" srcset="docs/decode-small.svg">
  <img src="docs/decode.svg" alt="Flash Exec. The GPU keeps the sampled token for the next decode. A second stream copies it to the CPU.">
</picture>

**Flash Exec queues the next GPU step before the CPU sees the current token.**
It’s a C++20 inference engine for Qwen3 and Qwen3.5, built with CUDA and
[NVIDIA/stdexec](https://github.com/NVIDIA/stdexec).

[Run on CPU](#build) · [Run on GPU](docs/guide.md#generate-tokens-on-an-h100) · [H100 results](#h100-results) · [Engine design](docs/design.md) · [Apache 2.0](LICENSE)

On Qwen3-0.6B, Flash Exec delivered **38% more correct GSM8K answers/s
than vLLM** and **41% more than SGLang**. It used **87% less host CPU
time per output token** than either. All three engines had scheduling
overlap enabled. Flash Exec used a 50 µs wait after a missed readback check.

<picture>
  <source media="(max-width: 640px)" srcset="docs/host-small.svg">
  <img src="docs/host.svg" alt="CPU µs per output token and correct answers/s. Flash Exec with a 50 µs wait 7.7 and 129.4, active polling 36.9 and 129.9, vLLM 61.1 and 93.5, SGLang 60.5 and 91.8.">
</picture>

Each pass served all 1,319 questions on one H100 with greedy BF16
and local token streaming, without HTTP. [CPU time](https://github.com/npuichigo/flash-exec/tree/main/results/host-20261215) includes
the 64 Python clients and all engine workers.

Compared with active polling, a 50 µs wait cut Flash Exec’s CPU work
per token by **79%**. Throughput fell **0.35%** and the average p95 time
to first token rose from **8.91 to 9.43 ms**.
[How much came from scheduling?](#how-much-came-from-scheduling)

## Async scheduling and async readback

**Start the next step before checking the current result.** Each
[frame](include/flash/frames.hpp#L57-L115) holds one batch and its readback.
The engine uses `stdexec` (aliased as `ex`) to describe what happens
when the sampled IDs reach the CPU.

```cpp
auto ready = frames.step(id, batch)
           | ex::then(retire);
return ex::connect(std::move(ready),
                   Finish{window});
```

`then(retire)` attaches a callback to the readback. `connect` builds
the operation in reusable storage. [Submitting a frame](include/flash/frames.hpp#L101-L109)
calls `ex::start`. The overlap comes from **starting two operations
before polling the oldest one**. Here is that ordering in the
[two-token example](examples/async_decode.cpp#L24-L32).

```cpp
Frames::Window frames(runner, 2, retire);
frames.submit(current);
frames.submit(next);
while (!frames.empty()) {
    if (!frames.poll())
        std::this_thread::yield();
}
```

1. **GPU compute.** The next step reads the previous token directly
   from GPU memory. It can begin as soon as that token is ready.
2. **Async readback.** A [second CUDA stream](src/cuda.cu#L862-L876)
   copies the same token to pinned host memory. When the CUDA event
   is ready, `poll()` completes the sender and runs `retire`.

The [live worker](src/engine.cpp#L343-L372) keeps refilling the two
slots. [Retiring a frame](src/engine.cpp#L172-L210) appends each token
to its reply, calls `on_token` for streaming and checks stop conditions.
If the first token ends a request, the worker can finish the reply
immediately. It discards the extra result and holds the slot and KV
pages until the GPU is done.

<details>
<summary>How would the same overlap look with <code>co_await</code>?</summary>

The [coroutine version](examples/await_readback.hpp) knows it needs two
tokens. Each `spawn_future` starts a step immediately and returns a
sender for its result. The coroutine can deliver the first result
while the second step is running.

```cpp
auto first = ex::spawn_future(
    frames.step(0, current),
    scope.get_token());
auto second = ex::spawn_future(
    frames.step(1, next),
    scope.get_token());

deliver(co_await std::move(first));
deliver(co_await std::move(second));
```

`deliver` is the [caller's callback](examples/async_decode.cpp#L47-L55).
It prints the sampled ID. Moving the first await above the second
launch would put a CPU round trip back between the two steps.

</details>

### How much time does that buy?

On Qwen3-0.6B, the worker had queued the next readback before it saw
the current result in **16,248 of 16,248** two-frame transitions.
With a 50 µs wait, the GPU actually started the next step before
the worker saw the current result **93.3%** of the time.
[Replay the H100 traces](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/timeline)
to compare submission, GPU execution and readback.

| Median gap between GPU steps | Active polling | 50 µs wait | 500 µs wait |
| --- | ---: | ---: | ---: |
| One frame | 86.2 µs | 139.0 µs | 545.0 µs |
| Two frames | 10.6 µs | 10.5 µs | 10.8 µs |

The wait starts after a missed check. With two frames, the CPU can
sleep through part of the next step. In [separate runs without tracing](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/lookahead),
64 native clients got **127.64 correct answers/s at 0.071 CPU cores**
with a 500 µs wait. One frame delivered **106.15** at the same wait.
With active polling both delivered about 128 correct/s and used one core.

## Why stdexec?

The C++ [`std::execution` sender model](https://eel.is/c++draft/exec.snd)
lets the application use the same operations as the engine. A request,
a token read and a GPU completion can each produce a value or report a
failure. Request senders also support cooperative cancellation.

[Stream a reply](examples/stream_tokens.cpp) as soon as a request arrives.

```cpp
auto tokens = engine.stream(
    std::move(request));
while (auto id = co_await tokens.next())
    std::cout << client << ' '
              << *id << '\n';
```

Or [ask two questions and use both answers in a third](examples/composed.cpp).
This builds one lazy sender. The application waits once at the boundary.

```cpp
auto cities = ex::when_all(
    engine.generate(capital(9564)),
    engine.generate(capital(9338)));

return ex::starts_on(
    engine.get_scheduler(),
    std::move(cities))
  | ex::let_value([&engine](
        Tokens& a, Tokens& b) {
        return engine.generate(
            question(a, b));
    });
```

`starts_on` chooses where the work begins. The engine independently
decides which requests fit in the next batch. For [staggered arrivals](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/online),
composing each timer and generation saved **one allocation per request**
compared with starting a separate operation in a callback.

**What does the sender window cost?** We replaced it with a
[hand-written FIFO](https://github.com/npuichigo/flash-exec/tree/main/results/host-20261215#how-much-does-the-sender-window-cost).
Both builds kept the same GPU code, operator senders, two frames and
50 µs wait. Over 32 passes per build, the sender changed wall time
per output token by **+0.13% [−0.20%, +0.42%]**. The paired 95% interval spans zero.
At one frame we measured a small cost of **+0.40%**. The reason
to use senders here is that readback, streaming and cancellation
share one completion protocol.

### Publish now, reuse later

With Qwen3.5 multi-token prediction, the CPU can deliver verified tokens
while the GPU prepares the next draft. [One `when_all`](src/verification.hpp)
joins delivery and the state update before releasing the slot. A stop
check can skip the next target pass. On [eight short replies](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/verification)
it cut target launches from three to two and freed all slots in **6.66 ms**
instead of 8.36 ms.

### Starting an image on the first token

<picture>
  <source media="(max-width: 640px)" srcset="docs/first-token-small.svg">
  <img src="docs/first-token.svg" alt="Once eight Qwen3 requests have each produced a token, DiT denoising runs alongside the remaining text. One join waits for both.">
</picture>

[One sender](src/paired.cpp) joins eight text replies and a DiT-XL/2
image. Waiting for all eight first tokens before starting denoising
reduced time to that milestone from **2.98 to 1.91 ms** on shared streams.
Both jobs still finished in about 227 ms.
[Replay the graph](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/graph) or [compare CUDA Graphs and green contexts](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/diffusion).

## Build

Try the real scheduler with a deterministic CPU backend. Use Linux,
CMake 3.24+ and a recent GCC or Clang. CMake fetches
[a pinned stdexec revision](cmake/Stdexec.cmake).

```sh
cmake -S . -B build/cpu \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu -j4
ctest --test-dir build/cpu \
  --output-on-failure
build/cpu/async-decode --await
build/cpu/first-token
```

[Use real weights](docs/guide.md) · [Install the library or build offline](cmake/README.md) · [Stream from Python](docs/guide.md#python-streaming) · [Try native nvexec](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/native)

## H100 results

### How much came from scheduling?

We changed one scheduling setting at a time in the opening comparison.
Flash Exec kept asynchronous readback and changed from one frame to two.
vLLM and SGLang switched their own overlap schedulers off and on.
Each cell pools 32 passes on Qwen3-0.6B, with 16 physical CPU cores
available. The same 64 clients requested every output token.

| Correct answers/s | One frame or off | Two frames or on | Change |
| --- | ---: | ---: | ---: |
| Flash Exec · active | 127.28 | 129.90 | +2.1% |
| Flash Exec · 50 µs | 123.71 | 129.44 | +4.6% |
| Flash Exec · 500 µs | 108.48 | 129.00 | +18.9% |
| vLLM | 54.22 | 93.50 | +72.4% |
| SGLang | 59.59 | 91.83 | +54.1% |

Both baselines gained more from enabling their schedulers. With
one frame, Flash Exec already delivered 123.71 correct/s at 50 µs.

**The wait saves CPU time. The second frame protects throughput.**
Raising [`Limits::poll_us`](docs/guide.md#choose-runtime-limits)
from 0 (active polling, the default) to 500 reduced correct answers/s by
**14.8% with one frame** and **0.7% with two**. Queuing the next step
gives the GPU useful work while the worker waits for a result.

The engines also differ in kernels and batching. With
overlap enabled, [GPU counters](https://github.com/npuichigo/flash-exec/tree/main/results/host-20261215#where-did-the-elapsed-time-go)
put **75% of the time gap to vLLM and 89% of the gap to SGLang**
in periods with GPU activity. The CPU and GPU can work simultaneously.
[See score ranges, latency and paired comparisons](https://github.com/npuichigo/flash-exec/tree/main/results/host-20261215).

In an [earlier eight-pass comparison](https://github.com/npuichigo/flash-exec/tree/main/results/overhead-20261214#which-flash-exec-changes-helped),
reusing CUDA Graphs across mixed prompt lengths raised Flash Exec
from **112.82 to 125.68 correct/s** on Qwen3-0.6B. Running prompt and
decode attention on parallel branches raised it to **128.54**.

### What changes as the model grows?

A separate study measured **correct answers per second** on all 1,319
GSM8K questions with Flash Exec’s default active polling.
We tuned graph settings for each engine and rotated the process order.
Each cell pools 12 passes on each of two H100 80 GB cards in one host.
Each run used one GPU. The same local Python client kept 64 requests
active and received incremental token IDs. Greedy BF16 decoding stopped
at EOS or 512 tokens. Thinking and prefix caching were off. Timing
excludes HTTP, loading, tokenization and grading.

| Model | Flash Exec | vLLM 0.34.0 | SGLang 1.0.0 |
| --- | ---: | ---: | ---: |
| Qwen3-0.6B | **129.65** | 90.84 | 81.50 |
| Qwen3-1.7B | **96.37** | 81.24 | 78.75 |
| Qwen3-4B | **69.31** | 63.70 | 61.14 |

On 0.6B the scores were 666–675, 659–676 and 658–675 correct per pass.
Mean p95 time to first token was 8.99, 15.85 and 14.44 ms respectively.
The results varied by run. On the [card where both baselines did best](https://github.com/npuichigo/flash-exec/tree/main/results/overhead-20261214#after-tuning-all-three-engines),
the rates were 129.50, 97.67 and 91.20 correct/s.

**Why is the gap largest on 0.6B?** When a step is short, a delay before
the next launch can cost a large fraction of the run. In a separate
[graph coverage test](https://github.com/npuichigo/flash-exec/tree/main/results/overhead-20261214#changing-graph-coverage),
wider CUDA Graph coverage raised vLLM from 60.93 to 94.71 correct/s.
Per 64 output tokens, time with GPU activity barely changed, from
2.65 to 2.64 ms. Time outside measured activity fell from **1.77 to
0.22 ms**. On 4B the same change improved throughput by only 1.4%.

After tuning, [most of the remaining 0.6B gap](https://github.com/npuichigo/flash-exec/tree/main/results/overhead-20261214#when-all-three-engines-keep-the-gpu-busy)
on the stronger baseline run was time with GPU activity. The counter
cannot distinguish the costs of prefill, padding and kernel execution.
On 4B both baselines had lower first-token p95 and higher peak scores.
With 256 mixed-length offline requests on 4B, Flash Exec and vLLM
[effectively tied](https://github.com/npuichigo/flash-exec/tree/main/results/offline-20261214).

[Explore the measurements](https://github.com/npuichigo/flash-exec/tree/main/results) · [Reproduce the comparison](https://github.com/npuichigo/flash-exec/blob/main/results/overhead-20261214/reproduce.md) · [Fixed lengths](https://github.com/npuichigo/flash-exec/tree/main/results/fixed-20261214) · [MTP draft lengths](https://github.com/npuichigo/flash-exec/tree/main/results/serving-20261214#choosing-the-draft-length-at-each-load)

## Scope

Flash Exec serves local token IDs on one device. The [Qwen3 forward pass](include/flash/qwen.hpp)
also drives tracing and scratch planning, drawing on [WeaveLayer](https://arxiv.org/abs/2612.03253).
The Hopper backend supports paged KV, FlashInfer, FlashAttention 3 and
XQA. Qwen3.5-0.8B supports greedy text generation with one draft token.

**Open diagnostic.** Compute Sanitizer reports an `initcheck` warning
after BF16 cuBLAS calls on H100. A [standalone reproducer](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/diagnostics)
triggers it with every output correct. The cause remains unresolved.
