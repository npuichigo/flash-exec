<picture>
  <source media="(max-width: 640px)" srcset="docs/decode-small.svg">
  <img src="docs/decode.svg" alt="Flash Exec. The GPU keeps the sampled token for the next decode. A second stream copies it to the CPU.">
</picture>

**Flash Exec queues the next GPU step before the CPU sees the current token.**
It’s a C++20 inference engine for Qwen3 and Qwen3.5, built with CUDA and
[NVIDIA/stdexec](https://github.com/NVIDIA/stdexec).

[Run on CPU](#build) · [Run on GPU](docs/guide.md#generate-tokens-on-an-h100) · [H100 results](#h100-results) · [Engine design](docs/design.md) · [Apache 2.0](LICENSE)

Qwen3-0.6B solved **129.65 GSM8K problems/s** with Flash Exec,
**90.84** with vLLM and **81.50** with SGLang. Each engine ran 24 passes
with 64 local clients and one H100 per run.
[See where the gap closes.](#h100-results)

## Async scheduling and async readback

**Start both steps before the first `co_await`.** Here’s the body of
the [two-token coroutine](examples/await_readback.hpp). `ex` stands for `stdexec`.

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

1. **Schedule both steps.** A sender describes work that can start later.
   `spawn_future` starts it now and returns a sender for the result. The
   next step reads the previous token directly from GPU memory.
2. **Await each readback.** A [second CUDA stream](src/cuda.cu#L862-L876)
   copies the sampled IDs to pinned host memory. The progress loop checks
   a CUDA event and resumes the coroutine when the IDs are ready.

Moving the first await above the second launch adds a CPU round trip
between steps. The [example](examples/async_decode.cpp) knows it needs
two tokens. A live engine also has to handle early stops.

### What if the first token ends the request?

The [engine worker](src/engine.cpp#L343-L372) fills a two-frame window
before checking the oldest result. Each frame holds a connected operation
in reusable storage. The [actual readback path](include/flash/frames.hpp)
attaches a handler with `then`.

```cpp
auto ready = frames.step(id, batch)
           | ex::then(retire);
return ex::connect(std::move(ready),
                   Finish{window});
```

When the worker sees EOS, it can finish the reply immediately. It
discards the extra result and keeps the request slot and its KV pages
reserved until the GPU finishes with them. One worker handles admission,
readback and cancellation. It needs no waiting thread or future per token.

### How much time does that buy?

On Qwen3-0.6B, the worker had queued the next readback before it saw
the current result in **16,248 of 16,248** two-frame transitions.
[Replay the H100 traces](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/timeline)
to see when the GPU actually started the next step.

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

**What does the abstraction cost?** We replaced just the connected frame
window with a [hand-written FIFO](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/window).
With the same kernels and overlap, the sender window delivered 29,433
tokens/s and the FIFO delivered 29,440. The 32 paired GSM8K passes
couldn’t resolve a speed difference. The benefit is that the same
completion protocol works for GPU readback, streaming and cancellation.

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

**Correct answers per second** on all 1,319 GSM8K test questions.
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
