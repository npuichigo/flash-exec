# Stream text and speech with Qwen2.5-Omni

Ask a spoken question about a picture. Show the words as the model
writes them, start playing the reply while it is still generating, and
keep the GPU buffers alive until the last consumer finishes.

We chose [Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B)
from [vLLM-Omni’s supported models](https://docs.vllm.ai/projects/vllm-omni/en/latest/models/supported_models/)
because it has three stages with different input requirements. This
example runs them in one process on one GPU. PyTorch supplies the
weights and records the CUDA Graphs. Flash Exec schedules their replays
with stdexec. Use [continuous batching](#continuous-batching) for
online arrivals or a [dedicated session](#keep-a-session-warm) to
compare the three execution policies. The figure below measures one
warm request. [Concurrent clients](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/load.md#multimodal-replies)
can see different first audio and playback times.

<picture>
  <source media="(max-width: 640px)" srcset="omni-small.svg">
  <img src="omni.svg" alt="Median first audio on an H100 for a blue image and a spoken question. Serial took 1,660 ms, text-first 726 ms and overlap 664 ms.">
</picture>

The largest saving came from starting Token2Wav on a partial sequence
of codes. Text-first kept text completion within 1 ms of serial and
saved 934 ms to first audio. These are warm replays after preparation
and capture. [Compare the three schedules and replay the recorded timings](https://github.com/npuichigo/flash-exec/tree/main/results/omni-20261215).

## Run a spoken reply

Use Linux, CMake 3.24+, a C++20 compiler, the CUDA toolkit and a
BF16-capable GPU. We tested Python 3.12 and CUDA 12.8 on an H100.
The optional target links to the CUDA driver. It works with the core
engine alone, so the build below skips the Qwen3 and Qwen3.5 backends.

```sh
python3.12 -m venv .venv-omni
. .venv-omni/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.57.3 accelerate numpy==2.2.6 scipy soundfile pillow

cmake -S . -B build/voice -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BUILD_QWEN=OFF -DFLASH_EXEC_BUILD_OMNI=ON
cmake --build build/voice --target flash_omni -j4
export PYTHONPATH="$PWD/build/voice"
python -m qwen25_omni --text 'What is the capital of France?' --output build/paris.wav
```

The first run downloads the [pinned snapshot](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/tree/f75b40e3da2003cdd6e1829b1f420ca70797c34e)
(about 12 GB). To use a local copy, pass `--model /path/to/snapshot`.
The weights have their [own license](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/main/LICENSE).
The CLI prints text as it arrives, writes a mono 24 kHz WAV and
reports load, preparation and replay times separately. Use a fresh
output path for each run. The default limits allow 128 text steps
and 1,024 speech steps including stop tokens. Increase `--text-limit`
or `--code-limit` for longer replies. Hitting a limit before a stop
token raises an error.

You can also run `cmake --install build/voice --prefix "$PWD/install"`.
For the default `lib` install directory, set
`PYTHONPATH="$PWD/install/lib/flash-exec"` to import the installed package.

For a multimodal request, supply a picture and a recording of the
question. For example, try asking “What color is the car?”

```sh
python -m qwen25_omni --image car.jpg --audio question.wav --output build/reply.wav
```

## What starts each stage?

| Stage | Starts when | Produces |
| --- | --- | --- |
| Thinker | The encoded prompt is ready | Text IDs for the client and hidden states for the Talker |
| Talker | The first reply hidden state is ready | A sequence of speech codes |
| Token2Wav | The first code window has enough context, or the Talker ends | Chunks of playable audio |

The [pipeline](../src/models/qwen25_omni/pipeline.hpp) composes three
coroutines into one sender. Each can suspend on its own frame queue.
`until_finished` closes the corresponding sequence even on failure.

```cpp
auto stream() {
    return ex::when_all(until_finished(features_, think()),
                        until_finished(codes_, talk()),
                        render());
}
```

**The first text ID is too early.** Prefill predicts that ID. The next
Thinker pass produces the hidden state for it, even if that pass also
predicts the stop token. Before speech step `i`, the Talker can
`co_await features_.after_or_end(i + 1)`. A short count tells it the
text ended. It can finish speaking using the model’s end and padding
embeddings. Only the count crosses this boundary on the host. The
features and speech codes stay on the GPU.

**The first speech code is too early, too.** The diffusion model uses
surrounding codes to synthesize a waveform. We start with 48 codes
and use 96 on subsequent windows. One extra code distinguishes a
full final window from a nonterminal window. We reserve a quarter of
the window on each interior side for context and blend 40 ms at
each seam. Every code contributes exactly 480 output samples. Try
`--first-window 96 --window 96` to use one size throughout.

**One window needs 36 velocity evaluations.** Each of the nine
Runge–Kutta steps evaluates the network four times. The
[conditioning code](../src/models/qwen25_omni/conditioning.py) prepares
the speaker representation, attention masks and time-dependent layer
parameters once for each captured width. The input projection splits
into two terms. Only the noisy mel channels change during integration,
so the renderer projects speech codes and speaker features once per
window. Both terms use FP32. The change in summation order can cause
small differences in the waveform.

**Optional Tensor Core projections.** The CUDA 12.8 build shown below
also supports `Model(dit_projection="split-bf16")` or the CLI option
`--dit-projection split-bf16`. This works with both a single session
and a continuous batcher. It requires compute capability 8.0 or newer
and the PyTorch version in the setup above.

The [projection code](../src/models/qwen25_omni/projection.py) checks
that the six linear maps in each diffusion block have weights that
round-trip through BF16 exactly. At load time it packs three copies of
each matrix side by side. The [CUDA kernel](../src/models/qwen25_omni/projection.cu)
rounds each FP32 activation to BF16, subtracts that value and repeats
twice on the remaining error. One wide matrix multiply consumes all
three parts and returns FP32. Bias, diffusion state and integration
stay in FP32. The packed weights occupy 50% more space than those
FP32 matrices. The change in arithmetic can affect the waveform.
Use the default `fp32` for the original PyTorch blocks.

The optimized path shares one projection across Q, K and V. Each
[attention block](../src/models/qwen25_omni/attention.cu) sees 24 mel
frames from one utterance. Three layers also see one neighboring region.
The kernel applies rotary embeddings only to the first head, excludes
missing neighbors and partial tails from softmax, then writes the three
BF16 terms for the output projection. No dense attention mask is needed.
The same graph combines residual updates, normalization and modulation
with preparation of the next projection's input. The
[CUDA test](../tests/omni_diffusion.cu) checks the operations against
dense CPU attention. The [checkpoint test](../tests/omni_gpu.py)
compares the complete flow on two utterances before and after packing.

**Optional CUDA vocoder activation.** Pass `vocoder_activation="cuda"`
to `Model` or use `--vocoder-activation cuda` with the same CUDA build.
This works independently of `dit_projection`. BigVGAN upsamples each
channel by two, applies SnakeBeta, then filters and downsamples it.
The [CUDA kernel](../src/models/qwen25_omni/vocoder.cu) does all three
in shared memory for 256 output samples at a time. It uses the model’s
two 12-tap filters and FP32 arithmetic. Accumulation order can change
the samples. The default `torch` keeps the original PyTorch activations.

To combine both optimizations while serving up to 16 requests, use
the same [batcher](#continuous-batching) as the default model. The
[concurrent waveform study](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/waveform.md)
measures their effects on first audio, uninterrupted playback and
throughput at three loads.

```python
from qwen25_omni import Model

model = Model(dit_projection="split-bf16", vocoder_activation="cuda")
with model.batcher(16, waveform_batch_budget=384, wider_windows=(144, 192, 240, 288, 336)) as service:
    prompt = model.prompt("What is the capital of France?")
    text, audio = [], []
    reply = service.submit(prompt, text.append, audio.append)
    stats = reply.result()
```

**By default a window is interruptible.** Token2Wav runs nine diffusion
steps per window. Repeatedly launching the same busy graph can hold
the submitting thread inside the CUDA driver. The renderer awaits
one step at a time. The Talker can keep producing codes, and an error
in a sibling task can stop the renderer before it starts another
step. Only the last step hands audio to the client.

```cpp
for (int i = 0; i < steps; ++i) {
    Denoise step{window, i == 0, i + 1 == steps};
    auto samples = co_await renderer_.step(0, step);
    if (stop.stop_requested()) co_return;
    if (step.end) co_await sink_.audio(window, samples);
}
```

### Put an entire window in one graph

Keep the same sender pipeline and choose the size of the work that
`renderer_.step()` submits. Pass `--diffusion` on the command line
or set `model.capture(inputs, diffusion="conditional")` in Python.

| Mode | CUDA work per window | Where stop takes effect |
| --- | --- | --- |
| `step` (default) | Setup, nine step replays, then the vocoder | The coroutine checks between submissions |
| `window` | One graph with nine copies of the step and the vocoder | After the whole graph finishes |
| `conditional` | One graph with a loop and a guarded vocoder | The GPU checks after each step |

The default driver build supports `step` and `window`. For
`conditional`, build with NVCC and CUDA 12.8 or newer. Adjust the
architecture for your GPU. Here is the H100 build.

```sh
cmake -S . -B build/voice-loop -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BUILD_QWEN=OFF -DFLASH_EXEC_BUILD_OMNI=ON \
  -DFLASH_EXEC_BACKEND=cuda -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build/voice-loop --target flash_omni -j4
export PYTHONPATH="$PWD/build/voice-loop"
python -m qwen25_omni --text 'What is the capital of France?' \
  --diffusion conditional --output build/loop.wav
```

When a sibling fails, `when_all` requests stop. A callback registered
on the renderer's stop token writes a flag in pinned memory even while
the coroutine is suspended. In the [conditional graph](../src/models/qwen25_omni/conditional.cu),
the last kernel of each iteration reads the flag with a system-scope
atomic load. It decides whether to run another RK4 step and whether
to enable the vocoder and PCM write. A late stop can still arrive
after the final check. The host awaits completion and checks the token
again before calling the client. Audio already delivered stays delivered.

Use `session.run(on_text, on_audio, speech_budget=50)` to limit just one
request to 50 Talker steps including EOS. Exhausting the budget raises
`RuntimeError` after the streams drain. The next call starts with fresh
loop conditions and the captured limit unless you pass another budget.
[Compare all three modes on the same question](https://github.com/npuichigo/flash-exec/tree/main/results/omni-graphs-20261215).

### Choose where to wait

Use `--schedule overlap` (the default) to start each consumer as
soon as its inputs are ready. For a client that displays the entire
text answer before playing speech, try `--schedule text-first`.
The Thinker gets the GPU to itself until its last token. The two
speech stages can still overlap.

```cpp
return until_finished(features_, think())
     | ex::let_value([this] {
           return ex::when_all(until_finished(codes_, talk()), render());
       });
```

To see what waiting for *all* the speech codes costs, pass
`--schedule serial`. The same three coroutines replay the same graphs.

```cpp
return until_finished(features_, think())
     | ex::let_value([this] { return until_finished(codes_, talk()); })
     | ex::let_value([this] { return render(); });
```

### Choose where work runs

`when_all` starts independent branches and joins their completions.
The [backend](../src/speech/batching.py) binds CUDA streams to the
graph launches. You can vary these choices independently.

```python
from qwen25_omni import Model

model = Model()
session = model.capture(model.prompt("What is the capital of France?"))
for streams in (1, 2, 3):
    ids, audio = [], []
    times = session.run(ids.append, audio.append, schedule="overlap", replay_streams=streams)
    print(streams, times["first_audio"], times["done"])
```

| `replay_streams` | Which launches share a stream |
| --- | --- |
| 1 | Thinker, Talker and Token2Wav interleave on one stream. |
| 2 | Thinker and Talker share one. Token2Wav has its own. |
| 3 (default) | Each stage has its own. |

The [dedicated driver](../src/models/qwen25_omni/cuda.cpp) and
[batch driver](../src/speech/device.hpp) submit each ready operation
with `cuGraphLaunch(graph, stream)`. For three streams the launch
descriptors carry `S0, S1, S2`. For one stream all three carry `S0`.
Each operation keeps its own output buffer and completion signal.

The same option on `model.batcher` fixes placement for the service.
It only controls replay. Capture workspaces stay separate, input
preparation has its own stream, and CPU callback placement is unchanged.
One long graph can delay other work on a shared stream. Multiple
streams permit overlap when the dependencies and GPU resources allow it.

The [concurrent scheduling study](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/streams.md)
varies both settings on one H100. Even with one replay stream, letting
the renderer consume a partial reply reduced median time to first
audio at 16 clients. It also increased the number of windows rendered.

## Continuous batching

The [speech tick loop](tick.md) also drives Qwen3-TTS. Omni uses
three stages and keeps separate text and audio deliveries per slot.

Submit one prompt at a time. The first request can already be speaking
when the next one arrives. A client never has to assemble a batch.

```python
from threading import Event

from PIL import Image
from qwen25_omni import Model

model = Model()
red = model.prompt("What color is this?", image=Image.new("RGB", (224, 224), "red"))
city = model.prompt("What is the capital of France?")
ready = Event()
ids, audio = [[], []], [[], []]

def receive(chunk):
    audio[0].append(chunk)
    ready.set()

with model.batcher(max_batch=4, capacity=256) as service:
    a = service.submit(red, ids[0].append, receive)
    if not ready.wait(30):
        a.result(timeout=1)
    b = service.submit(city, ids[1].append, audio[1].append)
    for i, job in enumerate((a, b)):
        stats = job.result()
        print(model.decode(ids[i]), stats["batches"])
```

Each request owns a [sender pipeline](../src/models/qwen25_omni/pipeline.hpp).
One [C++ worker](../src/speech/serve.hpp) drives all of them. A
[single slot table](../src/speech/plan.hpp) records the next operation
for each request. A bit mask per stage identifies which slots
can run. The three stages can have different batch sizes at the same
instant. The [TTS example](tts.md#continuous-batching) shows how a
single slot can participate in two different batches at once.

The [preparation worker](../src/models/qwen25_omni/batch.py) reserves
free slots for new inputs. It packs images, pads variable-length audio
and encodes the media on a separate CUDA stream. It waits for those
writes on its own thread, then publishes the ready slots together.
The scheduling loop can keep submitting live decoder steps throughout.
Only the new prompts depend on their preparation.

| Stage | What can run together |
| --- | --- |
| Thinker | Ready prompts share media encoding and prefill. Later decode steps can have different token positions. |
| Talker | Each request can join once its own text features are ready. It keeps its own sampling history. |
| Token2Wav | Ready windows of the same width share all nine diffusion steps and the vocoder. The next batch forms at the window boundary. |

The [KV cache](../src/models/qwen25_omni/cache.py), code history and
crossfade belong to a slot. The slot can move between lanes of different
replays. The scheduler returns it to the free pool after all three
branches finish, even when a neighboring request is still speaking.
The first ready row selects the graph. The worker launches immediately
with compatible rows and rounds the width up to a captured bucket.
Padding uses private scratch rows.

**Decode directly from a slot.** The default `decode_attention="sdpa"`
uses the checkpoint's attention implementation for both prompt and
decode. To keep the prompt path and use the [CUDA decoder](../src/models/qwen25_omni/decode.py)
for subsequent steps, use the [CUDA 12.8 build](#check-the-integration)
and pass the option to the batcher.

```python
tokens = [[] for _ in prompts]
audio = [[] for _ in prompts]
with model.batcher(max_batch=16, decode_attention="cuda") as service:
    jobs = [
        service.submit(prompt, ids.append, chunks.append)
        for prompt, ids, chunks in zip(prompts, tokens, audio)
    ]
    timings = [job.result() for job in jobs]
```

The [kernel](../src/models/qwen25_omni/decode.cu) reads the
selected slot from its first real prompt position through the current
token. It skips left padding and unused capacity, avoids gathering full
KV histories into a temporary batch and rotates the new query and key
using the prompt's media positions. One query head per group appends
to the cache. The others read the new key and value directly from the
projections. A second kernel combines each residual addition with the
next RMS normalization.

The two decoders keep their original BF16 weights and PyTorch projections
and MLPs. Attention and RMS reductions use FP32. A change in reduction
order can change sampled codes and the length of a spoken reply. The
option works independently of the diffusion and vocoder optimizations.
It applies only to continuous batching on the supported 3B checkpoint.

The [decoder study](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/decode.md)
keeps this kernel fixed and tries every combination of schedule and
stream count. It reports both time to the first chunk and how long
a listener would need to buffer to avoid later gaps.
The [server comparison](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/servers.md)
measures the effect of switching the decoder, shortening the first
window and grouping all nine diffusion steps into a single graph.

**Keep more requests live than fit in one waveform replay.** With
`model.batcher(max_batch=16, waveform_batch_budget=384)`, up to 16
requests can decode tokens while Token2Wav renders up to eight 48-code
windows or four 96-code windows. The budget counts padded lanes too.
The oldest compatible requests run first. Remaining offers keep their
place in the slot table until the next replay. This bounds the size of
the captured waveform graphs independently of the decoder batches.

The budget must fit the largest window. A smaller budget can save
memory and reduce padding, but may require more launches. It does
not change the number of codes allowed in an utterance.

To cap requests per replay at every width, use
`model.batcher(max_batch=16, waveform_max_batch=1)`. The Thinker and
Talker can still batch up to 16 requests while Token2Wav renders one
window at a time. With both limits set, a replay fits the smaller of
the request limit and the number of windows that fit the code budget.
Omit both to capture each width up to the full slot count. The
[waveform batching control](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/servers.md#how-much-comes-from-waveform-batching)
changes this limit independently of the sender schedule.

**Combine pending speech codes.** A busy renderer can fall
behind the Talker. Ask the batcher to capture additional widths to
reduce repeated diffusion over the same context.

```python
tokens, pcm = [], []
with model.batcher(
    max_batch=16,
    wider_windows=(192, 288),
    waveform_batch_budget=384,
) as service:
    reply = service.submit(city, tokens.append, pcm.append)
    print(reply.result()["batches"])
```

The [renderer](../src/models/qwen25_omni/pipeline.hpp) still starts
with 48 codes. For each subsequent delivery, it awaits the usual
96-code window and one code of lookahead, or EOS. The sender returns
the **current** count. If enough codes are already available, the
renderer can use a larger graph immediately. It keeps 24 codes of
context on each interior side. Near EOS it can slide the final window
left. A wider graph never requires extra padding on the right.

Pass increasing widths above `window` and size the budget to fit the
largest. With the settings above, 192-code replays fit two requests
and 288-code replays fit one. Larger windows can reduce total work
but may delay another request's first chunk. They also cost capture
time and memory and can change the generated waveform. The default
`wider_windows=()` uses the two original sizes.

The [waveform study](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/waveform.md)
measures each of these choices separately at 4, 8 and 16 clients.
It includes real and padded batch sizes for each replay.

* `max_batch` sets the number of live slots, from 1 to 64. Start small.
  Slot storage, the captured widths and prompt capacity all cost memory.
  Use one speaker, seed and diffusion mode per batcher.
* Choose [when speech starts](#choose-where-to-wait) separately for each
  request. `service.submit(prompt, on_text, on_audio, schedule="text-first")`
  lets the Thinker finish before the Talker starts. Another request on
  the same service can use the default `"overlap"` or `"serial"`. The
  [sender choice](../src/models/qwen25_omni/pipeline.hpp) happens once
  at admission. Ready rows from different schedules can share a replay.
* `submit` is thread-safe. At most `max_batch + max_pending` requests
  can be outstanding. The default pending allowance is 128. A full
  queue raises `BufferError`. Keep submitted input tensors unchanged
  until the request finishes.
* `result(timeout=None)` returns timings from admission and the slot
  number. For each stage, `batches` reports `steps`, how many were
  `shared`, and the `peak` number of real rows. Measure queueing time
  and input preparation at the client.
* [Delivery](../src/speech/delivery.hpp) runs on up to four CPU workers.
  The scheduler runs one callback at a time per request. A separate
  text writer consumes published IDs, so the Thinker can run ahead
  up to the text limit. Each audio callback owns its chunk.
  Hand off data promptly. If all workers block, delivery backs up.
  A callback cannot wait for a pending request or close the service.
* `cancel()` requests stop. After outstanding work drains, `result()`
  raises `concurrent.futures.CancelledError`. A callback exception
  or a per-request `speech_budget` error reaches that request alone.
  Normal context exit drains accepted work. Exceptional exit requests
  cancellation. CUDA execution failures affect the whole service.
* Cancelling one row suppresses its output. If another row needs the
  window, diffusion continues. If every row stops, `step` checks at
  the next host boundary and `conditional` checks on the device.
  With `window`, a launched graph runs to completion.

## Keep a session warm

The CLI captures graphs for a single invocation. For repeated use,
reserve a prompt capacity and reuse the captured graphs. Here the
second request asks the model to listen to its own spoken reply.

```python
import numpy as np
from scipy.signal import resample_poly
from qwen25_omni import Model

model = Model()
question = model.prompt("What is the capital of France? Answer in one sentence.")
session = model.capture(question, capacity=512)
ids, chunks = [], []
timing = session.run(ids.append, chunks.append)
print(model.decode(ids), timing["first_audio"])

spoken = resample_poly(np.concatenate(chunks), 2, 3)
session.prepare(model.prompt("Which city did you hear?", audio=spoken))
ids, chunks = [], []
session.run(ids.append, chunks.append)
print(model.decode(ids))
```

`Model.prompt` accepts optional text, one RGB image and a mono 16 kHz
audio array. `Session.prepare` encodes new media and applies left padding
to the reserved token capacity. `Session.run` drives the sender graph
until all stages finish. Change the policy per call with
`session.run(ids.append, chunks.append, schedule="text-first")`.
It calls the two callbacks on the submitting
thread, one with each token ID and the other with each owned float32
audio chunk. Keep callbacks brief. Raising from either callback stops
submission, drains outstanding GPU work and re-raises the exception
in Python.

The [CUDA adapter](../src/models/qwen25_omni/cuda.cpp) borrows graph
executables, streams and pinned buffers for the duration of the call.
Each stage captures on its own stream to keep library workspaces
independent. A CUDA host function signals readiness. The progress
thread resumes the corresponding sender, so the host function never
calls a CUDA API or Python. A timed check handles CUDA errors that
can prevent a notification.

## Check the integration

```sh
cmake -S . -B build/voice -DPython3_EXECUTABLE="$(command -v python)" \
  -DFLASH_EXEC_TEST_OMNI=/path/to/snapshot
cmake --build build/voice -j4
ctest --test-dir build/voice -R '^omni' --output-on-failure
```

The [CPU test](../tests/omni.cpp) exercises stage order, partial and
exact tails, disconnects and failures without CUDA. The optional
[checkpoint test](../tests/omni_gpu.py) changes image color, feeds
the spoken answer back through the audio encoder and reuses the
session after a consumer disconnects. It staggers arrivals, cancels a
row in a shared window, checks the neighboring audio and exercises
slot reuse for every compiled diffusion mode.
For the CUDA options use the `build/voice-loop` directory above
in all three test commands.

For just the CUDA kernels, configure that build with
`-DFLASH_EXEC_TEST_OMNI_KERNELS=ON` and omit the checkpoint path.
The [decode test](../tests/omni_decode.cu) checks both head sizes
against a CPU reference with mixed positions, left padding, nonadjacent
slots and partial history. It verifies every cache write and the
residual and normalized outputs. The [diffusion test](../tests/omni_diffusion.cu)
checks the waveform kernels independently of the checkpoint.

Both APIs use greedy BF16 text decoding, seeded speech sampling and
FP32 Token2Wav by default. The CUDA test checks activation reconstruction,
weight eligibility and a full spoken reply with the optional projections.
Changing the batch shape can change the sampled codes.
Windowing trades extra context work for earlier playback and can
change the sound relative to whole-utterance synthesis. The replay
timings start after prompt preparation and capture. They include
client callbacks and exclude playback on the audio device.
