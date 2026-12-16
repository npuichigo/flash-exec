<picture>
  <source media="(max-width: 640px)" srcset="docs/senders-small.svg">
  <img src="docs/senders.svg" alt="Flash Exec. After draft verification the host publishes tokens while the GPU prepares the next draft. The frame can be reused when both finish.">
</picture>

**Flash Exec explores structured concurrency for GPU inference with
C++26 [`std::execution`](https://eel.is/c++draft/exec).** A single
spoken reply can involve a text decoder, a speech model and a diffusion
loop. We compose them into one operation. If one stage fails, the others
get a stop request. The engine keeps their buffers alive until they all
finish.

The engine runs on one GPU and builds as C++20 with
[NVIDIA/stdexec](https://github.com/NVIDIA/stdexec). We measured the
cost of the `when_all` in the diagram against two completion flags.
At 64 clients the [difference in wall time per token](#h100-results)
was **+0.05%** (95% interval −0.09% to +0.20%).

**[Building a GPU inference engine with C++ std::execution](https://npuichigo.github.io/flash-exec/)** · [中文版](https://npuichigo.github.io/flash-exec/zh.html) · [Seven runnable examples (ZIP)](https://npuichigo.github.io/flash-exec/examples.zip)

[Run Qwen3 on an H100](docs/guide.md#generate-tokens-on-an-h100) · [CPU quick start](#try-it-on-cpu) · [Models](#run-with-real-models) · [H100 results](#h100-results) · [Design](docs/design.md) · [Apache 2.0](LICENSE)

## Can a CPU stop request reach a running CUDA Graph?

In [Qwen2.5-Omni](src/models/qwen25_omni/pipeline.hpp), `think()`
generates text and features. `talk()` consumes those features to predict
speech codes. As soon as there are enough codes, `render()` starts
turning them into audio. All three can be in flight at once.

Each coroutine returns a **sender**, a description of an asynchronous
operation. `when_all` combines the three into one sender for the reply.

```cpp
namespace ex = stdexec;

return ex::when_all(
    until_finished(features_, think()),
    until_finished(codes_, talk()),
    render());
```

`until_finished` tells the next stage when its input ends, so it can
process a final partial chunk. The tensors stay on the GPU. The host
tracks how much input is ready.

Now suppose `talk()` reaches its speech limit while `render()` is
suspended, waiting for a graph that runs nine diffusion steps.
`when_all` requests stop on the other branches. How does the GPU find out?

The [renderer](src/models/qwen25_omni/pipeline.hpp) registers a callback
on its stop token **before** it submits the graph. The callback writes
a flag in pinned memory. With the optional
[conditional graph](docs/omni.md#put-an-entire-window-in-one-graph),
the GPU reads that flag after each step and can skip the rest.
The host waits for completion before releasing the buffers.

In a [single-request H100 test](https://github.com/npuichigo/flash-exec/blob/main/results/omni-graphs-20261215/README.md)
we triggered the limit during the first step. The ordinary full graph
ran all nine steps. The conditional graph ran **one** in all 12 trials.
Median time to return the error fell from **545.5 to 310.4 ms**.
The default implementation submits one step at a time and took 311.0 ms.

With [continuous batching](docs/omni.md#continuous-batching), a stopped
request drops out of delivery. A shared graph keeps running while
another request still needs it. The [planner](src/speech/plan.hpp) groups
ready work across requests, and the [backend](docs/omni.md#choose-where-work-runs)
can place the same three branches on one, two or three CUDA streams.

## A slow client, a busy GPU

In a [Qwen3-0.6B test](https://npuichigo.github.io/flash-exec/#blocked-write),
we blocked the first write to a client, then submitted another question.
**The model finished the second answer while the first write was still
blocked.** The first client received every token in order.

In the text engine, the same sender interface connects a stream of GPU
results to a CPU worker. Each `co_await` starts a sender. `io` schedules
the write on the worker.

```cpp
namespace ex = stdexec;

ex::task<void> reply(
    flash::TokenStream ids,
    auto io, auto write) {
    for (;;) {
        auto id = co_await ids.next();
        if (!id) co_return;

        auto send = [&] { write(*id); };
        co_await (ex::schedule(io)
                | ex::then(send));
    }
}
```

`ids.next()` delivers a token or signals the end of the stream.
While `write` runs, this client's coroutine suspends. The engine
keeps scheduling GPU work and the [token stream](src/engine/token_stream.cpp)
buffers unread IDs up to the request's output limit.

### Independent requests, one batch

**The coroutine's `task` is itself a sender.** Given two requests,
`sky` and `sunset`, we can stream the first answer and collect the
second as a single value. Both senders are lazy. `sync_wait` starts
the combined operation and waits on the calling thread.

```cpp
auto a = reply(
    engine.stream(sky), io, write);
auto b = engine.generate(sunset);

auto both = ex::when_all(
    std::move(a), std::move(b));
auto result = ex::sync_wait(
    std::move(both));
```

`when_all` joins the replies. **The engine batches the work.** Starting
`generate` or the first `ids.next()` [queues a request](include/flash/engine.hpp).
The [planner](src/engine/engine.cpp) assigns slots and chooses which
requests share a forward pass. In a server, start each request as it
arrives. [Watch a new prompt join a running batch](https://npuichigo.github.io/flash-exec/#batching).

The same thread that plans batches also runs short continuations.
Use [`engine.get_scheduler()`](https://npuichigo.github.io/flash-exec/#scheduler)
with `ex::continues_on` to return to it after an I/O operation.

## Run the examples

After the [H100 build and weight export](docs/guide.md#generate-tokens-on-an-h100),
[stream two Qwen3 replies](examples/stream_tokens.cpp) to stdout or
trace two successive token readbacks.

```sh
model=build/qwen.fxq
build/gpu/stream-tokens "$model"
build/gpu/async-decode --await "$model"
```

### Try it on CPU

To try the scheduler without a GPU or weights, use Linux, CMake 3.24+
and GCC 12+ or Clang 16+. The default build fetches a
[pinned stdexec revision](cmake/Stdexec.cmake).

```sh
cmake -S . -B build/cpu \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu -j4
build/cpu/first-token
build/cpu/async-decode
build/cpu/async-decode --await
ctest --test-dir build/cpu \
  --output-on-failure
```

[First token](examples/first_token.cpp) starts a follow-up with ID 11
while the first request keeps streaming. Add `--fail` to see an invalid
prompt skip the follow-up. Both [decode modes](examples/async_decode.cpp)
use a [counter](examples/count_up.hpp) and return **11, then 12**.

## Inside the engine

### Async scheduling and readback

Qwen3 saves each sampled ID on the GPU for the next decode step.
A copy stream sends the same ID to the host for delivery and stop
checks. The GPU can use its copy while the CPU is still waiting.

In this [two-step example](examples/await_readback.hpp), `spawn_future`
starts each step immediately. The coroutine then awaits the results in
order. Awaiting the first step directly before starting the second would
serialize submission.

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

The example joins the scope even on error. The [serving loop](src/engine/engine.cpp)
can keep two decode batches in flight. Each uses a **frame**, a
[reusable set of buffers and operation state](include/flash/frames.hpp).
If the first step produces a stop token, the engine discards later IDs
and holds the slot until its outstanding work finishes.

The text worker checks CUDA events as it plans batches. If it has
nothing else to do while the GPU is busy, it starts a 50 µs interruptible
wait. Speech stages can take longer, so a CUDA host function
[wakes their worker](docs/design.md#how-the-worker-wakes-up).

### Publish now, reuse later

With [Qwen3.5 multi-token prediction](docs/design.md#publish-verified-tokens-while-the-next-draft-runs)
(MTP), verified token IDs can reach the host while the GPU prepares the
next draft. The client needs the IDs. Reusing the buffers requires both
the CPU and the GPU to finish.

Here is the [verification join](src/engine/verification.hpp) from the
opening diagram, with error handling omitted.

```cpp
auto step = ex::when_all(
    readback | ex::then(publish),
    updated.wait());
```

`publish` can run as soon as the host sees the IDs. The engine reuses
the frame only after `when_all` completes. Move `then(publish)` after
`when_all` and the client waits for the GPU update too.
[Try both schedules](https://npuichigo.github.io/flash-exec/#try-it)
with either completion order. The CUDA kernels stay the same.

### Scheduling speech around playback

For [Qwen3-TTS](docs/tts.md#continuous-batching), a listener can have
plenty of audio buffered while another is about to run out. A coroutine
can ask for the next chunk early. The planner can then give that
listener priority without changing the CUDA kernels.

<details>
<summary>Qwen3-TTS · How a playback deadline changes the next batch</summary>

In [Qwen3-TTS](src/models/qwen3_tts/pipeline.hpp), `speak()` generates
speech codes and `play()` waits for enough codes to render the next
audio chunk. A [single thread](src/speech/serve.hpp) advances all the
requests. Here is one pass through that loop with four listeners.

<picture>
  <source media="(max-width: 640px)" srcset="docs/tick-small.svg">
  <img src="docs/tick.svg" alt="FIFO sends C's 16-frame codec batch. With a 20 ms playback reserve, A and B can share a one-frame batch. Both policies advance A and B on the Talker while a CPU worker delivers D.">
</picture>

**FIFO** picks the oldest ready codec request, C. With a **20 ms playback
reserve**, A can request a smaller refill before all 16 frames are
ready. A takes priority and B can share its graph. Only the coroutine's
wake condition and the ranking rule change.
[Try both policies](docs/tts.md#schedule-around-playback) or
[follow the full tick](docs/tick.md).

Meanwhile, a [delivery sender](src/speech/delivery.hpp) runs D's
callback on a CPU worker and returns to the thread that owns the slot.

```cpp
auto deliver = ex::schedule(cpu)
             | ex::then(call)
             | ex::continues_on(owner);
```

<picture>
  <source media="(max-width: 640px)" srcset="docs/handoff-small.svg">
  <img src="docs/handoff.svg" alt="D suspends while the codec runs. A CUDA host function wakes the owner, which schedules audio delivery on a CPU worker. The owner drains its inbox and resumes play. D releases the slot once both tasks finish.">
</picture>

Starting `schedule(owner)` posts the operation into the owner’s inbox.
The next tick drains it. D keeps its slot until the callback returns
and both branches finish, even if the listener disconnects.

</details>

## Run with real models

These initial integrations all support continuous batching.
The [model runner](include/flash/batch.hpp) handles the KV cache, so
models with contiguous storage [skip page-table preparation](https://npuichigo.github.io/flash-exec/#kv-cache).

| Model | Streaming interface |
| --- | --- |
| [Qwen3](docs/guide.md#generate-tokens-on-an-h100) | Token IDs in and out, with contiguous KV storage or [pages allocated on demand](https://github.com/npuichigo/flash-exec/blob/main/results/kv-growth-20261216/README.md) |
| [Qwen3.5](docs/guide.md#qwen35-with-multi-token-prediction) | Token IDs in and out, with optional MTP |
| [Qwen3-TTS](docs/tts.md) | Text to 24 kHz audio with a choice of voices |
| [Qwen2.5-Omni](docs/omni.md) | Text, audio or an image to streaming text and speech |

[Qwen3-TTS](docs/tts.md#continuous-batching) can run native CUDA kernels
or replay graphs captured with PyTorch. If speech reaches the default
[256-frame limit](benchmarks/speech/README.md#what-happens-at-the-frame-limit)
before EOS, it delivers the last audio chunk and reports `truncated=true`.
The recording can end mid-sentence.

[Add a model](src/README.md) · [Embed in C++](docs/guide.md#c-embedding) · [Python streaming](docs/guide.md#python-streaming) · [Install or build offline](cmake/README.md) · [Text and diffusion together](benchmarks/pipeline.md)

## H100 results

**What does the abstraction cost?** We replaced the MTP `when_all`
with two flags in the same binary. At 64 clients, wall time per token
was **32.989 µs with senders and 32.972 µs with flags**. The paired
difference was +0.05% (95% interval −0.09% to +0.20%).
All [48 paired passes](https://github.com/npuichigo/flash-exec/blob/main/results/joins-20261216/README.md) matched
token for token. A separate [readback study](https://github.com/npuichigo/flash-exec/blob/main/results/frames-20261215/threads/README.md)
found a CPU cost on the worker. With a 50 µs wait and 12 allowed
cores, it used 2.71 CPU µs/token with senders and 2.59 with a manual
FIFO.

**How much does the schedule matter?**

* [Qwen3.5-0.8B MTP](https://github.com/npuichigo/flash-exec/blob/main/results/joins-20261216/README.md#the-effect-of-moving-publication), 64 clients.
  Moving `publish` inside `when_all` reduced wall time per token by
  0.54%. For requests after the initial batch, p95 time to first token
  rose from 8.78 to 8.99 ms.
* [Qwen3-0.6B](https://github.com/npuichigo/flash-exec/blob/main/results/frames-20261215/README.md), 64 clients.
  A second in-flight frame raised correct answers/s by 2.3% with
  active polling and 20.1% with a 500 µs wait. A manual FIFO also
  benefited from overlap.
* [Qwen3-TTS](https://github.com/npuichigo/flash-exec/blob/main/results/playback-20261216/README.md), 64 clients.
  With 16-frame refills, a 20 ms reserve cut p95 wait for gap-free
  playback from 59.44 to 21.59 ms at 2.8% lower throughput.
  A fixed second small chunk worked too. The default four-frame
  refill already avoided gaps here.
* [Qwen2.5-Omni](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/streams.md), 16 clients.
  With the same overlapping stages, moving from one CUDA stream to
  three cut median time to first audio from 1.67 to 1.44 s. Audio
  throughput rose from 9.60 to 11.81 seconds per wall second.

### How fast is the whole engine?

**The ranking changes with model size.** These rates include differences
in kernels, scheduling, caching and answer quality. Only the controlled
join comparison above isolates the cost of `when_all`.

At 64 clients on [Qwen3-8B BF16](https://github.com/npuichigo/flash-exec/blob/main/results/qwen3-8b-20261216/README.md),
**vLLM led on throughput**. Flash Exec had a shorter p95 gap between
tokens and used less CPU time. The first timed passes gave the following
results on one H100.

| Engine | Correct/s | Token gap p95 | CPU s/pass |
| --- | ---: | ---: | ---: |
| Flash Exec | 37.30 | 10.23 ms | 7.82 |
| vLLM | 38.57 | 13.00 ms | 30.62 |
| SGLang | 33.06 | 21.71 ms | 47.70 |

Each client sends a new GSM8K question as soon as its reply ends.
We count correct answers per second across all 1,319 questions, from
pretokenized inputs through streamed text and IDs. Each process warms
up twice on 128 questions. CPU seconds include the local client and
engine workers.

The earlier **0.6B and 4B** runs below used active polling. Bars show
the first timed pass and white marks show repeats. The current
[50 µs interruptible wait](https://github.com/npuichigo/flash-exec/blob/main/results/progress-20261216/README.md)
cut CPU time on 4B from 20.31 to 4.43 s/pass in a separate test.
The p95 token gap rose from 6.706 to 7.035 ms.

<picture>
  <source media="(max-width: 640px)" srcset="docs/qwen-small.svg">
  <img src="docs/qwen.svg" alt="GSM8K with 64 clients. First-pass Qwen3-0.6B correct answers per second were 132.59 for Flash Exec, 66.72 for vLLM and 58.45 for SGLang. On Qwen3-4B those rates were 65.33, 62.53 and 51.83. On the repeated 4B prompts vLLM led at 66.17.">
</picture>

vLLM 0.34.0 and SGLang 1.0.0 keep their engine defaults, including
prefix caching. Flash Exec uses a 2,048-token context and no prefix
cache. In the separate one-token MTP runs on Qwen3.5-0.8B, Flash Exec
scored 675/1,319 against vLLM's 686 and 693. The
[paired replay](https://github.com/npuichigo/flash-exec/blob/main/results/targets-20261216/peers.md)
shows where the outputs diverge. The accuracy gap remains open.

[8–64 clients and scores](https://github.com/npuichigo/flash-exec/blob/main/results/defaults-20261216/README.md) · [Reproduce](https://github.com/npuichigo/flash-exec/blob/main/results/defaults-20261216/reproduce.md) · [Why MTP answers change](https://github.com/npuichigo/flash-exec/blob/main/results/targets-20261216/README.md) · [Explore offline](https://github.com/npuichigo/flash-exec/blob/main/results/README.md#explore-the-data-offline)

The HTTP adapters are for benchmarks. See
[scope and open checks](docs/guide.md#scope-and-open-checks),
including an unresolved cuBLAS `initcheck` warning that also occurs
in a [standalone test](https://github.com/npuichigo/flash-exec/blob/main/results/async-20261214/diagnostics/README.md)
with correct output.
