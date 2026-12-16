<picture>
  <source media="(max-width: 640px)" srcset="docs/senders-small.svg">
  <img src="docs/senders.svg" alt="Flash Exec. After draft verification the host publishes tokens while the GPU prepares the next draft. The frame can be reused when both finish.">
</picture>

**Flash Exec is a C++20 inference engine for streaming text and speech.**
We built it to explore how [`std::execution`](https://eel.is/c++draft/exec)
can express real serving schedules across CPU threads and CUDA streams.
The implementation uses [NVIDIA/stdexec](https://github.com/NVIDIA/stdexec).

A token can be ready for the client while the GPU is still using the
request’s memory. Which operation should wake the client? Which one
should let the scheduler reuse the memory?

[Run on CPU](#run-the-example) · [Follow one tick](docs/tick.md) · [Models](#run-with-real-models) · [H100 results](#h100-results) · [Design](docs/design.md) · [Apache 2.0](LICENSE)

## Publish now, reuse later

In Qwen3.5 multi-token prediction (MTP), the GPU checks a proposed
token. We can read back the verified IDs while it prepares the next
draft. Here is the [verification window](src/engine/verification.hpp)
with error handling omitted. `ex` is our alias for `stdexec`.

```cpp
auto publish =
    readbacks.step(id, batch)
    | ex::then([&](auto ids) {
        frame.publish(ids);
    });

return ex::when_all(
    std::move(publish),
    updated.wait());
```

A **sender** describes an operation. Composing senders gives you
another sender. Here `then` runs when the worker sees the IDs are ready.
It can stream the tokens and check for a stop. The worker can retire the
frame when `when_all` completes, after both publication and the
device update.

Move publication after the join and the client waits for both.
**Changing the sender expression changes the schedule.** The same
planner, CUDA kernels and buffers work either way.

### Run the example

Try asynchronous scheduling and readback on Linux with CMake 3.24+
and a recent GCC or Clang. The default CPU build fetches a
[pinned stdexec revision](cmake/Stdexec.cmake). It uses a deterministic
[runner](examples/count_up.hpp) that increments token IDs.

```sh
cmake -S . -B build/cpu \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu -j4
build/cpu/async-decode
build/cpu/async-decode --await
build/cpu/first-token
ctest --test-dir build/cpu \
  --output-on-failure
```

Both [decode examples](examples/async_decode.cpp) submit two steps
and print **11, then 12**. [First token](examples/first_token.cpp)
starts a second request with ID 11 while the first keeps streaming.
Run `build/cpu/first-token --fail` to see an error skip the follow-up.

## Inside the engine

### Async scheduling and readback

The next decode step needs the last token **on the GPU**. The host
can still be waiting for that same ID. For a two-token reply we
can start both steps and then await the copies in order.

```cpp
auto a = ex::spawn_future(
    frames.step(0, current),
    scope.get_token());
auto b = ex::spawn_future(
    frames.step(1, next),
    scope.get_token());

deliver(co_await std::move(a));
deliver(co_await std::move(b));
```

The [coroutine](examples/await_readback.hpp) joins the scope even
on error. The [serving loop](src/engine/engine.cpp#L356-L397) keeps
connected operations in a [reusable window](include/flash/frames.hpp).
When the runner allows it, the worker can plan the next batch before
the first readback completes. If a request stops, the worker discards
any extra output and holds the slot until outstanding work drains.

Submit each request as it arrives. Starting `engine.generate(request)`
queues the [connected operation itself](include/flash/engine.hpp).
The batch planner admits requests into free slots and groups their
next steps. A [runner](include/flash/batch.hpp) decides how to address
the KV cache. Only a paged runner needs a page table.

### One tick, two scheduling policies

A speech request [joins two coroutines](src/models/qwen3_tts/pipeline.hpp).
`speak()` generates speech codes. `play()` waits for enough codes,
runs the codec and sends audio. Each `stdexec::task` **is a sender**.

```cpp
auto stream() {
    return ex::when_all(
        until_finished(
            ready_, speak()),
        play());
}
```

One [progress thread](src/speech/serve.hpp) owns all the live slots.
Each completion can resume a suspended coroutine. Its next `co_await`
can offer a row to the [batch planner](src/speech/plan.hpp).
Here four requests share one tick.

<picture>
  <source media="(max-width: 640px)" srcset="docs/tick-small.svg">
  <img src="docs/tick.svg" alt="FIFO sends C's 16-frame codec batch. With a 20 ms playback reserve, A and B can share a one-frame batch. Both policies advance A and B on the Talker while a CPU worker delivers D.">
</picture>

**FIFO** picks the oldest ready codec offer, C. **With a playback
reserve**, A can offer a smaller refill before the full 16 frames
are ready. It takes priority and B can share its graph. Only the
coroutine’s wake condition and the ranking rule change.
[Try both](docs/tts.md#schedule-around-playback) with a one-frame
first chunk and 16-frame refills. Set `playback_reserve_ms=20`
on `model.batcher` for the reserve. Omit it for FIFO.

[Follow D back to the owner thread](docs/tick.md#how-does-a-callback-get-back-to-the-tick).
The [delivery sender](src/speech/delivery.hpp) moves a callback to a CPU
worker and schedules the continuation back on the tick thread.

```cpp
auto deliver =
    ex::schedule(cpu)
    | ex::then(call)
    | ex::continues_on(owner);
```

<details>
<summary>Trace the last callback from the GPU to the worker and back</summary>

<picture>
  <source media="(max-width: 640px)" srcset="docs/handoff-small.svg">
  <img src="docs/handoff.svg" alt="D suspends while the codec runs. A CUDA host function wakes the owner, which schedules audio delivery on a CPU worker. The owner drains its inbox and resumes play. D releases the slot once both tasks finish.">
</picture>

Starting `schedule(owner)` posts the operation into the owner’s inbox.
The next tick drains it. D keeps its slot until the callback returns
and both branches finish, even if the listener disconnects.

</details>

The **stdexec scheduler** determines where that continuation runs.
The **batch planner** determines which rows run together. The
**backend** assigns CUDA streams. Even on one stream, starting a
stage as soon as its inputs arrive can change latency.

## Run with real models

These initial integrations all support continuous batching.

| Model | Input and streamed output |
| --- | --- |
| [Qwen3](docs/guide.md#generate-tokens-on-an-h100) | Token IDs to text, with contiguous or paged KV storage |
| [Qwen3.5](docs/guide.md#qwen35-with-multi-token-prediction) | Token IDs to text, with optional MTP |
| [Qwen3-TTS](docs/tts.md#continuous-batching) | Text to audio with native CUDA or PyTorch |
| [Qwen2.5-Omni](docs/omni.md#continuous-batching) | Text, audio or an image to streaming text and speech |

You can [record a model in PyTorch](docs/tts.md) and let C++ senders
drive the captured graphs. In Omni, a speech budget error requests
stop for sibling tasks. Even a [single diffusion graph](docs/omni.md#put-an-entire-window-in-one-graph)
can check for cancellation between steps.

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

**What does the schedule buy?**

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
  Overlapping stages on one stream cut median first audio from
  5.61 to 1.67 s. Giving them three streams brought it to 1.44 s.

**How fast is the whole engine?** Each client sends a new GSM8K
question as soon as its reply ends. The timer covers pretokenized
input through streamed text and IDs. We count correct answers
per second across all 1,319 questions.

<picture>
  <source media="(max-width: 640px)" srcset="docs/qwen-small.svg">
  <img src="docs/qwen.svg" alt="GSM8K with 64 clients. First-pass Qwen3-0.6B correct answers per second were 132.59 for Flash Exec, 66.72 for vLLM and 58.45 for SGLang. On Qwen3-4B those rates were 65.33, 62.53 and 51.83. On the repeated 4B prompts vLLM led at 66.17.">
</picture>

We use vLLM 0.34.0 and SGLang 1.0.0 as reference points. Both keep
their engine defaults except for enabling one draft token in the MTP
rows. Flash Exec uses a 2,048-token context and no prefix cache.
Each process warms up twice on 128 questions. Bars show the first
timed pass. White marks show repeats, where vLLM led on Qwen3-4B.

This comparison includes differences in kernels, caching, scheduling
and answer quality. It cannot isolate the effect of stdexec.

[8–64 clients and scores](https://github.com/npuichigo/flash-exec/blob/main/results/defaults-20261216/README.md) · [Reproduce](https://github.com/npuichigo/flash-exec/blob/main/results/defaults-20261216/reproduce.md) · [Why MTP answers change](https://github.com/npuichigo/flash-exec/blob/main/results/targets-20261216/README.md) · [Explore offline](https://github.com/npuichigo/flash-exec/blob/main/results/README.md#explore-the-data-offline)

Flash Exec targets one device. The HTTP adapters are for benchmarks.
See [scope and open checks](docs/guide.md#scope-and-open-checks),
including an unresolved cuBLAS `initcheck` warning that also occurs
in a [standalone test](https://github.com/npuichigo/flash-exec/blob/main/results/async-20261214/diagnostics/README.md)
with correct output.
