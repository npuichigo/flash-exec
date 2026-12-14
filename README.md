<picture>
  <source media="(max-width: 640px)" srcset="docs/decode-small.svg">
  <img src="docs/decode.svg" alt="Flash Exec. The GPU keeps the sampled token for the next decode. A second stream copies it to the CPU.">
</picture>

**Flash Exec starts decoding the next token before the CPU sees this one.**
It’s a C++20 inference engine for Qwen3 and Qwen3.5, built with CUDA and
[NVIDIA/stdexec](https://github.com/NVIDIA/stdexec).

[Run on CPU](#build) · [Run on GPU](docs/guide.md#generate-tokens-on-an-h100) · [H100 results](#h100-results) · [Engine design](docs/design.md) · [Apache 2.0](LICENSE)

On one H100 with 64 clients, Qwen3-0.6B solved **115.44 GSM8K problems/s**
with Flash Exec, **65.00** with vLLM and **54.93** with SGLang.
[See scores, latency and where the gap closes.](#h100-results)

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
2. **Await each readback.** A [second CUDA stream](src/cuda.cu#L859-L873)
   copies the sampled IDs to pinned host memory. The progress loop checks
   a CUDA event and resumes the coroutine when the IDs are ready.

Move the first await above the second launch and the GPU has to wait for
a CPU round trip. The [example](examples/async_decode.cpp) knows it needs
two tokens. A live engine has to handle early stops too.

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
Each cell pools six passes in two process orders. The same Python client
keeps 64 requests active and receives incremental token IDs from one H100
80 GB. Greedy BF16 decoding stops at EOS or 512 tokens. Thinking and prefix
caching are off. Timing excludes HTTP, loading, tokenization and grading.

| Model | Flash Exec | vLLM 0.34.0 | SGLang 1.0.0 |
| --- | ---: | ---: | ---: |
| Qwen3-0.6B | **115.44** | 65.00 | 54.93 |
| Qwen3-1.7B | **91.84** | 67.82 | 62.47 |
| Qwen3-4B | **67.83** | 62.13 | 51.73 |

On 0.6B the scores were 659–674, 658–674 and 668 correct per pass.
Mean p95 time to first token was 11.74, 36.53 and 21.54 ms respectively.
On 4B both baselines answered more questions correctly and SGLang
delivered the first token sooner. With 256 mixed-length offline requests
on 4B, Flash Exec and vLLM [effectively tied](https://github.com/npuichigo/flash-exec/tree/main/results/offline-20261214).

**How much comes from stdexec?** The table measures whole engines.
With identical kernels and overlap, the [sender window and a hand-written FIFO](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/pipeline)
both took about 158.6 ms for eight 128-token replies. The paired trials
couldn’t resolve a speed difference. Lookahead saved about 1.7 ms.
With natural stops, [two frames improved throughput by 2.8%](https://github.com/npuichigo/flash-exec/tree/main/results/serving-20261214#what-changes-inside-flash-exec)
on 0.6B, with a higher first-token p95.

**How much CPU does it use?** A [50 µs wait after a missed poll](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/progress)
reduced native process CPU use from 1.00 to 0.29 cores on 0.6B at
64 clients. Throughput fell 1.7%. New requests can wake the worker early.

[Explore the measurements](https://github.com/npuichigo/flash-exec/tree/main/results) · [Reproduce the comparison](https://github.com/npuichigo/flash-exec/blob/main/results/serving-20261214/reproduce.md) · [Fixed lengths](https://github.com/npuichigo/flash-exec/tree/main/results/fixed-20261214) · [MTP draft lengths](https://github.com/npuichigo/flash-exec/tree/main/results/serving-20261214#choosing-the-draft-length-at-each-load)

## Scope

Flash Exec serves local token IDs on one device. The [Qwen3 forward pass](include/flash/qwen.hpp)
also drives tracing and scratch planning, drawing on [WeaveLayer](https://arxiv.org/abs/2612.03253).
The Hopper backend supports paged KV, FlashInfer, FlashAttention 3 and
XQA. Qwen3.5-0.8B supports greedy text generation with one draft token.

**Open diagnostic.** Compute Sanitizer reports an `initcheck` warning
after BF16 cuBLAS calls on H100. A [standalone reproducer](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/diagnostics)
triggers it with every output correct. The cause remains unresolved.
