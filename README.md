<picture>
  <source media="(max-width: 640px)" srcset="docs/senders-small.svg">
  <img src="docs/senders.svg" alt="Flash Exec. When request A produces its first token, keep reading A and start request B. Join both replies with when_all.">
</picture>

**Flash Exec is a C++20 engine for streaming text and speech, built on [NVIDIA/stdexec](https://github.com/NVIDIA/stdexec).**
Generate tokens, read a sentence aloud or answer a spoken question
about a picture with both text and audio. We built Flash Exec to show
how [`std::execution`](https://eel.is/c++draft/exec.snd) can express the
dependencies in real LLM and multimodal serving.

**stdexec makes flexible scheduling easier to write.** A *sender*
describes work you can start later. Compose senders and you get another
sender. That means you can start a follow-up request on the first token,
after a full reply, or once several replies arrive. Change the sender
expression and the same batch planner handles all three schedules.

**You can keep the model in PyTorch.** In our [speech example](#reuse-a-pytorch-model),
PyTorch records the GPU work for each stage. C++ senders decide when to
replay it. For [Qwen3-TTS](#from-text-to-streaming-speech), the same
senders can also drive a native CUDA backend without PyTorch.

[Try it on CPU](#run-the-example) · [Run with real models](#run-with-real-models) · [Inside the engine](#inside-the-engine) · [H100 results](#h100-results) · [Design notes](docs/design.md) · [Apache 2.0](LICENSE)

## Start on the first token

Suppose request B needs just the first token of A. As soon as that ID
arrives, start B and keep reading A. **The caller expresses the
dependency. The batch planner sees two ordinary requests.**

```cpp
namespace ex = stdexec;

auto stream = engine.stream({{10}, 4});
auto on_first = [&](auto first) {
    int id = first.value();
    return ex::when_all(
        collect(stream, id),
        engine.generate({{id}, 2}));
};

auto replies = ex::starts_on(
    engine.get_scheduler(),
    stream.next())
  | ex::let_value(on_first);

auto result = ex::sync_wait(
    std::move(replies));
```

In [this example](examples/first_token.cpp), the prompt for A is token
10. A can generate four tokens. B takes A’s first output as its prompt
and can generate two. `collect` saves the first ID and reads the rest
of A.

The whole computation is one sender, `replies`. You can compose it
further or start it here with `sync_wait`. Keep the engine and stream
alive until it completes.

1. `starts_on` puts the first read on the engine worker. That read starts A.
2. `let_value` calls `on_first` with the result and starts the sender it returns.
3. `when_all` runs both branches and delivers both replies together.

Given two generation senders `a` and `c` from `engine.generate(...)`,
you can choose a different trigger for B.

| When should B start? | Sender before `let_value` |
| --- | --- |
| On A’s first token | `stream.next()` on a fresh stream |
| When A finishes | `a` |
| When A and C both finish | `ex::when_all(a, c)` |

The callback builds B from the values it receives. Inside the engine,
the same operators let the worker [publish tokens as soon as they’re ready](#publish-now-reuse-later)
while it waits for a separate GPU update before reusing memory.

**Why `let_value` here?** With `then(on_first)`, the result of
`sync_wait` would contain another sender. You would still have
to start it to get B’s reply.

<details>
<summary>Where does <code>co_await</code> fit?</summary>

Each call to `next()` returns a sender for one optional token. A
coroutine makes a variable-length read loop easy to write. The task
it returns plugs straight into `when_all` above.

```cpp
ex::task<Tokens> collect(
    TokenStream& stream, int first) {
    Tokens ids{first};
    while (auto id =
               co_await stream.next())
        ids.push_back(*id);
    co_return ids;
}
```

An empty optional marks the end of the stream. Errors and cancellation
have separate completion signals. The [Qwen3 streaming example](examples/stream_tokens.cpp)
uses the same loop with real model weights.

</details>

### Run the example

On Linux, use CMake 3.24+ and a recent GCC or Clang. The default build
fetches a [pinned stdexec revision](cmake/Stdexec.cmake). This example
uses the real engine and a [CPU backend](examples/count_up.hpp) that
increments each ID, so you can see exactly which token started B.

```sh
cmake -S . -B build/cpu \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu -j4
build/cpu/first-token
build/cpu/first-token --fail
```

```text
First request   10 -> 11 12 13 14
Follow-up       11 -> 12 13
```

The second run ends with `Follow-up skipped.` An invalid prompt
completes the first read with an error. `on_first` never runs, so B
never enters the queue.

With real weights, [choose-city](examples/composed.cpp) uses the same
operators in the other order. It asks Qwen3.5 for two capitals with
`when_all`, then uses `let_value` to ask which city is in France.
[Build and run it](docs/guide.md#qwen35-with-multi-token-prediction).

## Inside the engine

### The operation is the queued job

A receiver handles the outcome of an operation. When stdexec connects
`engine.generate(request)` to a receiver, it creates [one object](include/flash/engine.hpp#L67-L108)
that holds the request, the output and the receiver.

```cpp
void start() noexcept {
    submit(owner, this);
}

void value() noexcept override {
    ex::set_value(std::move(receiver),
                  std::move(output));
}
```

`start()` puts a pointer to that object in the [request queue](src/engine/engine.cpp#L443-L465).
When generation finishes, the worker delivers the tokens directly
to the receiver. Failures use `set_error` and cooperative cancellation
uses `set_stopped`. No separate promise or waiting thread is needed
for each request.

### Who schedules what?

* **Where code runs.** Starting `ex::schedule(engine.get_scheduler())`
  posts a continuation to the engine’s progress thread. Keep it short.
  Use `continues_on` to move expensive work to another scheduler.
* **Which requests run together.** The [batch planner](src/engine/engine.cpp#L222-L307)
  admits requests as slots and KV pages become free, then packs
  decode rows and prompt chunks into a batch.

The [online example](benchmarks/arrivals.hpp#L23-L33) uses a timer to
simulate each incoming request. `submit` returns a generation sender.
`complete` consumes the finished reply.

```cpp
auto request = std::move(incoming)
             | ex::let_value(submit)
             | ex::then(complete);
```

Each arrival starts independently. Only the batch planner needs to
know which requests happen to share a GPU step.

### Async scheduling and readback

A frame holds one batch and its readback. The [submission sender](include/flash/submit.hpp)
completes when it has enqueued the GPU work. The [frame sender](include/flash/frames.hpp#L57-L118)
completes when the worker can **read the sampled IDs**. The worker
can submit another step in between.

```cpp
auto ready = frames.step(id, batch)
           | ex::then(retire);
return ex::connect(std::move(ready),
                   Finish{window});
```

This time we use `then`. Its callback, `retire`, consumes ready IDs
synchronously.

**The overlap comes from starting two operations before checking the
first.** The [worker](src/engine/engine.cpp#L343-L372) keeps two reusable frame
slots. Each submission constructs an operation in its slot and calls
`ex::start`.

1. **Compute.** The GPU keeps token *n* in device memory, so the next
   step can use it immediately.
2. **Readback.** A [copy stream](src/models/qwen3/cuda.cu#L844-L858) transfers the
   same ID to pinned host memory. The worker polls a CUDA event. When
   it is ready, the sender completes and `then` runs `retire`.
3. **Delivery.** The [engine](src/engine/engine.cpp#L172-L220) appends the ID,
   calls the streaming callback and checks for a stop. If *n* ends the
   reply, the worker discards the extra result. It holds the request
   slot and KV pages until the GPU has finished using them.

[Run both submission styles](examples/async_decode.cpp) with
`build/cpu/async-decode` and `build/cpu/async-decode --await`.
[Inspect the GPU timeline](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/timeline)
to see the difference between queued work and a running kernel.

### Publish now, reuse later

In Qwen3.5 multi-token prediction, verified tokens can reach the
client while the GPU prepares the next draft. The engine must wait
for **both** branches before reusing the frame.

```cpp
auto join(auto publish) {
    return ex::when_all(
        std::move(publish),
        updated.wait());
}
```

In the [verification window](src/engine/verification.hpp#L7-L64), `publish`
is a readback sender with a `then` that sends verified tokens to the
client. `updated.wait()` completes when the GPU state is ready.
Moving delivery after `when_all` would make the client wait for the
state update too.

### One sender for text and an image

<picture>
  <source media="(max-width: 640px)" srcset="docs/first-token-small.svg">
  <img src="docs/first-token.svg" alt="The first token from each of eight Qwen3 requests lets DiT start denoising. Text keeps streaming. One join waits for both branches.">
</picture>

The opening example starts B on one token. In [the paired workload](src/workloads/paired.cpp#L165-L200),
the trigger is the first token from **each of eight Qwen3 requests**.
The [image branch](src/workloads/paired.cpp#L120-L135) uses `let_value` to start
denoising when that condition holds. Text keeps streaming. One outer
`when_all` joins the eight replies and the image. This example runs
one fixed DiT image job alongside the text batch.
[Replay that sender graph](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/graph).

### Reuse a PyTorch model

The useful boundary for a sender is the smallest piece of work
you want to schedule independently. For Qwen2.5-Omni, that can be
one decoder step or one diffusion step.

1. **Capture.** [Python](src/models/qwen25_omni/runtime.py) loads the
   model components and records CUDA Graphs on separate streams.
   The session owns the graphs, tensors and pinned output buffers.
2. **Launch.** A [C++ driver](src/models/qwen25_omni/cuda.cpp) borrows
   those resources and calls `cuGraphLaunch` when a step starts.
3. **Resume.** A CUDA host function wakes the submitting thread. That
   thread completes the sender and can launch dependent work.

```cpp
int id = co_await thinker_.step(0, i);
```

While this coroutine waits for a token, the same thread can advance
speech synthesis. Python still prepares inputs and handles the client
callbacks. The forward passes replay directly from C++.

Wrapping a whole `generate()` call would expose just one completion.
Exposing the intermediate results gives us the scheduling choices below.

### One spoken question, two output streams

Ask [Qwen2.5-Omni-3B](docs/omni.md) about an image. The Thinker streams
text, the Talker turns hidden states into speech codes, and Token2Wav
turns those codes into playable audio. Each stage can start before the
preceding one finishes.

```cpp
return ex::when_all(
    until_finished(features_, think()),
    until_finished(codes_, talk()),
    render());
```

The [three coroutines](src/models/qwen25_omni/pipeline.hpp) wait for
different amounts of input. The Talker needs the first reply hidden
state. The waveform decoder needs a window of speech codes. A final
short window still produces audio. To prioritize text, use
`let_value` after the Thinker and keep `when_all` around the two
speech stages. [Try all three schedules](docs/omni.md#choose-where-to-wait)
on the same CUDA Graphs.

**Does `when_all` pick the CUDA streams?** It starts the branches and
joins their completions. Each `co_await` marks a dependency. The
[backend binds a stream to each graph](docs/omni.md#choose-where-work-runs)
before the [driver](src/models/qwen25_omni/cuda.cpp) calls
`cuGraphLaunch(graph, stream)`. Try `replay_streams=1` to interleave
the same branches on one stream, or keep the default of three to
allow GPU overlap.
The [single-request placement experiment](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/placement.md)
measures both choices independently on TTS and Omni.

For [continuous batching](docs/omni.md#continuous-batching), each
arrival starts its own sender graph. A single worker reads
[one slot table](src/speech/plan.hpp) and batches Thinker steps,
Talker steps and diffusion windows independently on three CUDA streams.
Two requests can share a GPU launch at different token positions.
New prompts [encode their media on a separate stream](src/models/qwen25_omni/batch.py)
while live requests keep decoding.
If one listener disconnects, the other keeps their audio stream.

**Where does the client callback run?** On an available CPU worker.
The [delivery sender](src/speech/delivery.hpp) returns control to the
slot owner after the callback, including when the callback throws.

```cpp
auto deliver = ex::schedule(cpu) | ex::then(call) | ex::continues_on(owner);
```

The [text writer](src/models/qwen25_omni/batch.cpp) runs alongside
the Thinker. Waiting on a listener leaves the GPU free to decode
another token. The request retains its slot until delivery drains.

**Do those stages actually batch?** With 16 clients asking about a
city or the color of an image, the largest Thinker, Talker and
waveform batches had **11, 16 and 11 real rows**. Of the Talker steps
for completed requests, 97.9% ran alongside another request.

An early chunk can still leave a listener waiting for the next one.
At eight clients, the median first audio arrived in **2.70 s** but
uninterrupted playback could start at **8.47 s**. The tested vLLM-Omni
configuration returned a single audio event at **8.52 s**. At four
clients Flash Exec could start gap-free playback sooner. At sixteen
vLLM-Omni could.
[See the concurrent measurements](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/load.md#multimodal-replies)
or [replay one request](https://github.com/npuichigo/flash-exec/tree/main/results/omni-20261215).

### From text to streaming speech

[Qwen3-TTS](docs/tts.md) takes the Thinker out of the pipeline.
Each 80 ms frame needs 16 speech codes. The Talker publishes a frame
only when all 16 are ready. To play the first frame while generating
the rest, the [sender graph](src/models/qwen3_tts/pipeline.hpp) joins
two coroutines.

```cpp
return ex::when_all(until_finished(ready_, speak()), play());
```

The audio coroutine can ask for one frame up front and four at a
time after that. It flushes the short final chunk on EOS. Switching
to `let_value` at the same boundary makes playback wait for the
entire utterance, with the same model and CUDA Graphs.

The two coroutines also work with a [native CUDA backend](docs/tts.md#native-cuda)
that loads safetensors directly. It keeps the codec's attention and
convolution history on the GPU between chunks. The client can switch
with `Model(backend="cuda")` and run without PyTorch.

For online arrivals, [`model.batcher(max_batch=8)`](docs/tts.md#continuous-batching)
starts one sender graph per request. The Talker and codec batch ready
rows independently. A new request can take a free slot while a longer
one is still producing audio. The Talker [publishes a frame count](docs/tts.md#when-work-starts-and-where-it-runs)
and goes ahead. Only the codec waits for enough frames to play.

**Two requests can choose different schedules and still share a
batch.** A listener can get the first frame right away. A file writer
can wait until the Talker succeeds. The [choice](src/models/qwen3_tts/pipeline.hpp)
happens once per request with `exec::variant_sender`, a stdexec extension.

```cpp
auto select(bool overlap) {
    using Reply = exec::variant_sender<decltype(stream()), decltype(serial())>;
    return overlap ? Reply{stream()} : Reply{serial()};
}
```

On one 32-slot CUDA service we switched only that dependency. At
**eight clients**, median first PCM went from **362 ms to 13 ms**.
At **32 clients** it went from **507 ms to 19 ms**. Both paths use
stdexec. The [four passes per schedule](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/load.md#change-the-dependency)
used the same prompts and seeds. Batch composition and sampled output
can change when the codec starts earlier.

**Serving under load.** Each HTTP client submits one request at a
time and refills as soon as its reply finishes. The chart compares
complete serving stacks on the same H100. We selected each stack’s
highest-throughput configuration at 32 clients and kept it for all
six loads. Flash Exec used 32 slots.

**Gap-free start** is the earliest playback time that avoids a later
stall, calculated from the recorded arrivals. Latency uses completed
HTTP replies. At the 256-frame limit Flash Exec reported two errors.
Four vLLM-Omni replies and one SGLang-Omni reply reached that duration
and completed normally over HTTP. Every attempt counts toward elapsed
time in the throughput calculation.

<picture>
  <source media="(max-width: 640px)" srcset="docs/speech-load-small.svg">
  <img src="docs/speech-load.svg" alt="Qwen3-TTS with 4 to 32 concurrent clients. At 32 clients Flash Exec CUDA, vLLM-Omni with first-audio priority and SGLang-Omni CuTeDSL produced 232.7, 324.2 and 162.9 audio seconds per wall second. Their p95 gap-free playback starts were 24.5, 149.9 and 212.0 ms.">
</picture>

vLLM-Omni produced the most audio per second. Flash Exec had the
earliest gap-free start at p95. Leading silence changes what a
listener hears. At eight clients, SGLang-Omni with CuTeDSL reached
the first nonquiet block at an estimated **391 ms**, Flash Exec at
**452 ms** and vLLM-Omni at **482 ms**, assuming gap-free playback.

[Batch sizes, transcripts and settings](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/load.md) · [Single-request scheduling control](https://github.com/npuichigo/flash-exec/tree/main/results/speech-20261215) · [Replay a pair](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/reproduce.md#replay-a-pair)

### What happens when the speech budget runs out?

Suppose the Talker hits its step limit just as Token2Wav starts a
nine-step diffusion window. **stdexec carries cancellation across
stages.** When the Talker reports an error, `when_all` requests stop
for its siblings. By default the renderer checks its stop token
[between steps](src/models/qwen25_omni/pipeline.hpp).

Can we launch the entire window as **one CUDA Graph** and still stop
early? Register a callback on that same token. It can set a flag
while the coroutine is suspended.

```cpp
auto stop = co_await ex::read_env(ex::get_stop_token);
auto cancel = [this]() noexcept {
    waveform_.cancel();
};
ex::stop_callback_for_t<
    decltype(stop), decltype(cancel)
> forward(stop, cancel);
```

The [GPU loop](src/models/qwen25_omni/conditional.cu) reads the flag
after each step. On stop it skips the remaining steps and the vocoder.
The coroutine waits for completion and returns the original error
without sending a partial window.

| Graph | First audio | Budget error | Steps |
| --- | ---: | ---: | ---: |
| Await each step | 596 ms | 311 ms | 1 of 9 |
| Unrolled | 596 ms | 546 ms | 9 of 9 |
| Conditional | 596 ms | **310 ms** | **1 of 9** |

In this single-request test on an H100, each row covers 12 full replies and 12 requests with a
50-step speech budget. The last column counts diffusion steps completed
before stop. First audio barely changed. The conditional graph also reduced
median CPU time on the submitting thread from 22.1 to 17.4 ms per full
reply. [Try the three modes](docs/omni.md#put-an-entire-window-in-one-graph)
or [inspect the measurements](https://github.com/npuichigo/flash-exec/tree/main/results/omni-graphs-20261215).

## Run with real models

**All four serving paths support continuous batching.** Send each
request as it arrives. When a slot becomes free, another request can
join while earlier replies are still streaming.

| Start here | What streams back | How to submit a request |
| --- | --- | --- |
| [Qwen3](docs/guide.md#generate-tokens-on-an-h100) | Text tokens | Start `engine.generate(request)` or read from `engine.stream(request)` |
| [Qwen3.5](docs/guide.md#qwen35-with-multi-token-prediction) | Text tokens with optional multi-token prediction | Same text API |
| [Qwen3-TTS](docs/tts.md#continuous-batching) | Speech from text | `service.submit(text, on_audio)` |
| [Qwen2.5-Omni](docs/omni.md#continuous-batching) | Text and speech from a prompt with optional image or audio | `service.submit(prompt, on_text, on_audio)` |

The two text families take token IDs and share a [batch planner](src/engine/engine.cpp).
For speech, create `service` with `model.batcher(max_batch=8)`. One
[slot table](src/speech/plan.hpp) lets each stage batch its ready rows
independently. Use `session.run(...)` for a single captured request.
The [model guide](src/README.md) explains how to reuse either approach.

[GPU setup](docs/guide.md#generate-tokens-on-an-h100) · [Embed in C++](docs/guide.md#c-embedding) · [Python streaming](docs/guide.md#python-streaming) · [Install or build offline](cmake/README.md) · [Measurements](https://github.com/npuichigo/flash-exec/tree/main/results)

## H100 results

We use vLLM and SGLang as reference points for how a serving engine
behaves under load. Beating either engine isn’t a project goal.

**What does it cost to express the overlap with senders?** In a
[controlled Qwen3-0.6B test](https://github.com/npuichigo/flash-exec/tree/main/results/host-20261215#how-much-does-the-sender-window-cost)
we changed only how Flash Exec tracked two frames in flight. Both
versions used the same kernels, CUDA Graphs and 50 µs wait after a
missed readback check. Over 32 passes each, the sender implementation
delivered **129.03 correct answers/s** and a hand-written queue
delivered **129.18**. The measured difference in wall time per token
was +0.13% (95% interval −0.20% to +0.42%).

The figure compares complete engines with 64 local clients. It
includes differences in kernels, batching and scheduling. On Qwen3-4B,
Flash Exec delivered more tokens per second while vLLM and SGLang
delivered the first token sooner at p95.

<picture>
  <source media="(max-width: 640px)" srcset="docs/qwen-small.svg">
  <img src="docs/qwen.svg" alt="Output tokens/s for Flash Exec, vLLM and SGLang, respectively. Qwen3-0.6B 30,715, 21,494, 19,346. Qwen3-1.7B 20,923, 18,230, 17,029. Qwen3-4B 11,513, 10,615, 10,194. Qwen3.5-0.8B 18,791, 12,988, 11,505.">
</picture>

Each pass served all 1,319 GSM8K questions on one H100 with greedy
BF16 decoding. Timing includes prefill and token delivery. It excludes
HTTP, tokenization and grading. **Correct/s** counts strictly correct
answers per second.

* [Qwen3](https://github.com/npuichigo/flash-exec/tree/main/results/overhead-20261214#after-tuning-all-three-engines)
  pools 24 passes per model and engine with tuned graph settings.
* [Qwen3.5](https://github.com/npuichigo/flash-exec/tree/main/results/serving-20261214#choosing-the-draft-length-at-each-load)
  uses a separate sweep of multi-token prediction (MTP), with three
  passes per setting. The highest correct/s for each engine came from
  one draft token for Flash Exec, four for vLLM 0.34.0 and five for
  SGLang 1.0.0. Both baselines had higher peak scores per pass.

[Check the figure](https://github.com/npuichigo/flash-exec/tree/main/results#recheck-a-claim) · [Compare scheduling policies](https://github.com/npuichigo/flash-exec/tree/main/results/host-20261215#what-did-scheduling-change)

**Open diagnostic.** Compute Sanitizer reports an `initcheck` warning
after BF16 cuBLAS calls on H100. A [standalone reproducer](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/diagnostics)
triggers it with correct outputs. The cause remains unresolved.
