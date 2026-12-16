# Stream speech from text

Run [Qwen3-TTS-12Hz-0.6B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/tree/85e237c12c027371202489a0ec509ded67b5e4b5)
on a CUDA GPU. Use a [continuous batcher](#continuous-batching)
for online requests or a dedicated session for a single stream.
The model accepts a complete text prompt and a built-in voice.
It produces mono 24 kHz audio.
For an image or a spoken question, see [Qwen2.5-Omni](omni.md).

## Build and run

Both backends run the [same sender graph](../src/models/qwen3_tts/pipeline.hpp).
Choose the CUDA backend to load safetensors directly and keep the codec
state between deliveries. Choose PyTorch to record graphs from the
model package. Each backend has its own build and runtime dependencies.

### Native CUDA

Use a CUDA 12.8 toolkit with NVCC, cuBLAS and a GPU with compute
capability 8.0 or newer. This example targets an H100. Set
`CMAKE_CUDA_ARCHITECTURES` for your GPU.

```sh
python3.12 -m venv .venv-tts-cuda
. .venv-tts-cuda/bin/activate
python -m pip install numpy==2.2.6 tokenizers==0.22.2 soundfile==0.14.0
cmake -S . -B build/tts-cuda -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BUILD_QWEN=OFF -DFLASH_EXEC_BUILD_TTS=ON \
  -DFLASH_EXEC_BACKEND=cuda -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build/tts-cuda --target flash_tts -j4
export PYTHONPATH="$PWD/build/tts-cuda"
python -m qwen3_tts 'The capital of France is Paris.' --backend cuda --output paris.wav
```

Python tokenizes the text, supplies uniform random draws and receives
PCM. [Native code](../src/models/qwen3_tts/native/backend.cu) owns
the weights and captures BF16 computation. The loader checks tensor
shapes and converts the FP32 codec weights during upload. No Torch
runtime, model package, SoX executable or weight conversion step is
required. With a local snapshot you can omit the download.

Set `-DFLASH_EXEC_TEST_TTS_CUDA=/path/to/snapshot` at configure time
to enable `ctest --test-dir build/tts-cuda -R 'tts-|codec-phases' --output-on-failure`.
The test streams multiple requests, interrupts the client and
compares chunk sizes across a long utterance in a process without PyTorch.

### Hopper projections

On an H100 with CUDA 12.8 or later, point `TTS` at the local CustomVoice
snapshot and choose the Hopper backend. A speech-only build needs no
FlashInfer headers. The Python backend name remains `cuda`.

```sh
cmake -S . -B build/tts-hopper -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BUILD_QWEN=OFF -DFLASH_EXEC_BUILD_TTS=ON \
  -DFLASH_EXEC_BACKEND=hopper -DFLASH_EXEC_TEST_TTS_CUDA="$TTS"
cmake --build build/tts-hopper -j4
ctest --test-dir build/tts-hopper -R 'tts-|codec-phases' --output-on-failure
export PYTHONPATH="$PWD/build/tts-hopper"
```

For 3–64 rows in a projection, the
[Talker](../src/models/qwen3_tts/native/talker.cuh)
and its residual code predictor can use the same [BF16 matrix
kernels](../src/cuda/projections.cu). A row is one token. The first
predictor step uses two rows per live request.

One kernel computes both halves of SwiGLU and multiplies them before
writing the result. The attention output and down projections split
their dot products across eight blocks. A second kernel sums the FP32
partials, updates the residual and computes the next RMSNorm. This
uses 2 MiB of reusable scratch per session. Larger prompts keep the
cuBLAS path. Changing the reduction order can change sampled audio.

See the [32- and 64-client measurements](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/projections.md)
for audio throughput, playback timing, frame-limit errors and transcripts.

[Qwen3-0.6B](guide.md#command-line) uses the same kernels for text.
Both models accumulate in FP32. The Talker keeps the normalized input
in FP32 until after applying the learned scale. The text model rounds
it to BF16 before scaling, matching its separate RMSNorm operation.

### PyTorch

The following commands use Linux, CMake 3.24+, a C++20 compiler,
CUDA 12.8 and a BF16-capable GPU. Install the SoX executable on your
system for the Qwen package. We tested with Python 3.12 on an H100.

```sh
python3.12 -m venv .venv-tts
. .venv-tts/bin/activate
python -m pip install torch==2.9.1 torchaudio==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install qwen-tts==0.1.1 numpy==2.2.6 soundfile

cmake -S . -B build/tts -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BUILD_QWEN=OFF -DFLASH_EXEC_BUILD_TTS=ON
cmake --build build/tts --target flash_tts -j4
export PYTHONPATH="$PWD/build/tts"
python -m qwen3_tts 'The capital of France is Paris.' --output paris.wav
```

The first run downloads the pinned checkpoint. For offline operation,
pass `--model /path/to/snapshot` with the tokenizer files, weights and
`speech_tokenizer` directory. To check a local checkpoint, set
`-DFLASH_EXEC_TEST_TTS=/path/to/snapshot` at configure time and run
`ctest --test-dir build/tts -R tts-checkpoint --output-on-failure`.
The [host test](../tests/tts.cpp) also runs in a CPU-only build.

## Continuous batching

Follow [one tick of the scheduler](tick.md) to see how two requests
can share a GPU replay while another finishes on a CPU worker.

Submit requests as they arrive. Here the second request arrives after
the first stream has already delivered a chunk. One worker drives the
two stages for all clients. Both the CUDA and PyTorch backends support
this API.

```python
from threading import Event

import numpy as np
import soundfile as sf
from qwen3_tts import Model

model = Model(backend="cuda")
started = Event()
alice, bob = [], []

def receive(chunk):
    alice.append(chunk)
    started.set()

with model.batcher(max_batch=8, max_pending=64) as service:
    first = service.submit("On Saturday we took the train to the coast.", receive)
    if not started.wait(30):
        first.result(timeout=1)
    second = service.submit("Good morning!", bob.append, voice="Vivian", seed=7)
    print(second.result()["batches"])
    print(first.result()["batches"])

sf.write("alice.wav", np.concatenate(alice), 24000)
sf.write("bob.wav", np.concatenate(bob), 24000)
```

A [preparation worker](../src/speech/batching.py) reserves free slots
and loads their inputs outside the scheduling loop. Native CUDA orders
the small input copies on the Talker stream. PyTorch projects ready
prompts together on a separate stream. Once inputs are ready, the
[scheduler](../src/speech/serve.hpp) starts a
[sender graph](../src/models/qwen3_tts/pipeline.hpp) per request.
The [Talker and codec](../src/models/qwen3_tts/batch.cpp) choose
ready rows independently from [one slot table](../src/speech/plan.hpp).
By default the oldest offer selects the shape for each stage. All
matching rows join up to the graph capacity. Two requests can share a Talker step at
different frame numbers. Their audio windows can run at different times.
The scheduler reuses a slot as soon as the last branch retires, even
if other requests are still speaking.

For example, take three native CUDA slots with one frame in the
first chunk, then four per chunk. Count frames from one.

| Slot | Talker | Codec |
| --- | --- | --- |
| A | Generate frame 3 | Waiting for more codes |
| B | Generate frame 14 | Render frames 10–13 |
| C | Finished | Render frames 38–41 |

The Talker can run A and B while the codec runs B and C. B appears
in both launches because the codec reads earlier frames. Both use
the same slot. [The sender graph](../src/models/qwen3_tts/pipeline.hpp)
determines when each operation becomes ready. [The planner](../src/speech/plan.hpp)
groups those operations into launches. Neither waits for A or C to
reach B's position.

Try [staggered clients](../benchmarks/speech/README.md#continuous-arrivals)
or [read the H100 results](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/load.md#how-many-slots)
to see how latency changes as the number of clients exceeds the slot count.
The [64-client study](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/batches.md)
reports both active batch sizes and when listeners could play each reply
without running out of audio.

Choose when to start the codec for each request. For example, a file
writer can wait until the Talker reaches EOS while a listener receives
the first frame immediately. Both requests can share Talker batches.

```python
with model.batcher(max_batch=8) as service:
    archive = service.submit("Keep this recording.", save_chunk, overlap=False)
    live = service.submit("Welcome back.", play_chunk)
    live.result()
    archive.result()
```

The [pipeline](../src/models/qwen3_tts/pipeline.hpp) selects a sender
once per request with `exec::variant_sender`, an extension in NVIDIA
stdexec. The same scheduler drives both. Each policy renders all complete
frames, including a final chunk smaller than the usual refill.

* `replay_streams` chooses [where the branches run](#when-work-starts-and-where-it-runs)
  for the lifetime of this batcher.
* `max_batch` sets the number of live slots, from 1 to 64. Start small.
  KV caches and codec history grow with the slot count. Native CUDA
  captures each width and requires `max_batch * capacity <= 65535`.
  PyTorch rounds up to captured widths with separate padding slots.
* `submit` is thread-safe. It returns a handle without waiting for a
  full batch. At most `max_batch + max_pending` requests can be
  outstanding. A full queue raises `BufferError`.
* `result(timeout=None)` waits for one request. The returned `slot` is
  reusable. For each stage, `batches` reports the number of `steps`,
  the number `shared` with another request and the `peak` live row count.
  Times start at admission, after input preparation. Measure queueing
  and preparation time at the submitting client.
* `cancel()` requests stop. An in-flight row drains before `result()`
  raises `concurrent.futures.CancelledError`. Passing `speech_budget`
  to `submit` sets a per-request frame limit up to the captured `limit`.
  At that limit the service drains the codec and returns the audio.
  Check `result()["truncated"]` before treating it as a complete utterance.
  A callback exception affects only its own request.
* [Audio delivery](../src/speech/delivery.hpp) runs on an available CPU
  worker, in order per request. The batcher uses up to four workers.
  Hand off owned arrays promptly. If all workers block, delivery backs up.
  A callback cannot wait for a pending request or close the service.
  Normal context exit drains accepted work. Exceptional exit requests
  cancellation. A CUDA execution failure fails the service.

### Schedule around playback

A listener has 80 ms of audio after one frame. If the next delivery
requires 16 frames and they take 6 ms each to generate, waiting for
the full chunk would leave a gap. To let playback request a smaller
refill, change the batcher in the example above.

```python
with model.batcher(max_batch=64, first=1, chunk=16, playback_reserve_ms=20) as service:
    request = service.submit("The meeting starts at nine.", receive)
    print(request.result()["chunks"])
```

With `playback_reserve_ms=None` (the default), chunk sizes are fixed
except at end of speech. A nonnegative integer enables two changes.

1. **When the codec can run.** The [playback coroutine](../src/models/qwen3_tts/pipeline.hpp)
   checks progress as frames arrive. If less than a full chunk is
   ready and the buffer has at most 20 ms left, it can refill with
   another `first` frames. This requires `first < chunk`. It reuses the
   captured small graph so codec history advances by exactly that
   many frames. End of speech still flushes the remaining tail.
2. **Who goes first.** The [policy](../src/models/qwen3_tts/playback.hpp)
   favors a ready codec refill inside the reserve, earliest deadline
   first. Next come first audio, generation for new listeners, generation
   for listeners inside the reserve and buffered work in arrival order.
   Only a ready refill can put audio in the buffer now. The best row
   picks a shape and [compatible rows](../src/speech/plan.hpp) can fill
   the batch. Each free stage can launch. The same priorities order
   waiting CPU deliveries while preserving order within a request.

The [delivery sender](../src/speech/delivery.hpp) runs the callback on
a CPU worker. On success it returns the acceptance time to the thread
that owns the slot. That thread advances the estimated end of playback
by 80 ms per delivered frame, starting at the later of the previous
end and the callback's return time. A new request starts with a fresh
clock even if it reuses a slot.

Choose a reserve that leaves time for another scheduling turn, codec
work and delivery. The policy checks deadlines on progress. It cannot
interrupt a running graph or guarantee a deadline. The estimate assumes
immediate playback and cannot observe client buffering or network delay.
Use [client timings](../benchmarks/speech/README.md#understand-the-clocks)
to check for gaps. Larger reserves can increase callback frequency.

In a [64-client H100 test](https://github.com/npuichigo/flash-exec/blob/main/results/playback-20261216/README.md),
the 20 ms reserve cut p95 wait for uninterrupted playback from 59.44
to 21.59 ms with 16-frame refills. The default four-frame refill
already avoided gaps in that workload. [Follow one tick](tick.md)
to see why an earlier refill can help more than a priority change.

This policy takes inspiration from [Nari's Qwen3-TTS scheduler](https://narilabs.com/blog/qwen3-tts-speed-cost-frontier/).
Here the Talker and Code Predictor share a scheduling step. The codec
runs independently. Both graph providers support this option.

### Mix prompts with live frames

By default a new prompt runs in a separate Talker batch. With the
native CUDA backend you can let it join the next main forward. In
the [continuous batching example](#continuous-batching) above, change
the batcher to `model.batcher(max_batch=8, mix_prompts=True)` and
keep both `submit` calls as written.

Suppose A and B need one frame each when a 24-token prompt arrives
for C. The [planner](../src/models/qwen3_tts/mixed.hpp) assigns two
rows to the residual code predictor and one prompt to the text
projection. The main transformer sees **26 real tokens** in a
32-token graph. Each token carries its slot and position. The final
projection picks one result per request, in slot order. Padding
cannot update any request's cache.

These graphs run in order on the Talker stream and complete together.
The codec can still process older frames. No request waits for a
prompt to arrive and the [sender graph](../src/models/qwen3_tts/pipeline.hpp)
is unchanged. The tradeoff is higher throughput under sustained
arrivals versus extra time to first audio for some new requests.
The matrix shapes change, so a fixed seed can produce different
speech. Measure both modes with your arrival pattern.

The [longer TTS runs](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/sustained.md)
compare both policies at 32 and 64 clients. They also show what happens
to the reported rates when you exclude audio that reaches the frame limit.

In the optional `trace` callback, Talker keys `0`, `1` and `2` mean
prefill, frame generation and a mixed step. For key `2` each route
contains the slot, the frame number (zero for a new prompt) and the
exclusive end of its tokens in the packed input. The lane count
describes the output slots, including padding.

## Choose the delivery policy

```python
from qwen3_tts import Model
import soundfile as sf

model = Model(backend="cuda")  # or Model(backend="torch")
speech = model.capture(capacity=96, limit=256, first=1, chunk=4)
for i, text in enumerate(["The meeting starts at nine.", "Please bring a pencil."]):
    with sf.SoundFile(f"line-{i}.wav", "w", 24000, 1, subtype="PCM_16") as out:
        times = speech.run(text, out.write, voice="Ryan", language="English", seed=42)
    print(times["first_audio"], times["done"], times["frames"], times["truncated"])
```

* `capacity` reserves prompt positions, including control tokens.
  A long prompt reports the required size. Capture a larger session to fit it.
* `limit` caps 80 ms frames. With the default 256 frames you can receive
  up to 20.48 seconds. If the Talker still has more to say, the final
  audio chunk drains normally and `truncated` is true. EOS on the last
  permitted frame leaves it false. The CLI saves the audio in both cases
  and includes the flag in its JSON output.
* `first` and `chunk` set the frame counts for initial and later deliveries.
  The default starts with 80 ms, then sends up to 320 ms each time.
  A smaller chunk gives the client more frequent updates and costs more
  codec work. Use `overlap=False` or `--serial` to generate all codes first.
* `sample=False` or `--greedy` selects the highest scoring code. The
  default samples the top 50 at temperature 0.9 with a main-code repetition
  penalty of 1.05. Each request resets its random draws from the seed.
  Sampling can alter timing and pronunciation.

The callback runs on the submitting thread and receives an owned
one-dimensional NumPy float32 array. Keep it short. A slow consumer
delays the next completion. Raising an exception requests cancellation
of the sibling sender. Already submitted work drains before the exception
reaches the caller. One session serves one request at a time.

## When work starts and where it runs

The [sender graph](../src/models/qwen3_tts/pipeline.hpp) joins the
Talker and the codec at the end of the utterance. During generation
the dependency runs one way. After completing a frame the Talker
publishes a count and can immediately request the next frame.

```cpp
// In speak(), after the first complete frame
ready_.publish(i);

// In play(), waiting for the next chunk or a short final chunk
const int count = co_await ready_.after_or_end(target);
```

The codec can suspend on its own CUDA completion and then on audio
delivery. Neither wait is in the Talker loop. The request reserves
space for the entire code budget. A smaller circular buffer would
also need to stop the writer before it overwrote unread codes.
The [host test](../tests/tts.cpp) holds the first delivery until
the Talker finishes, then checks that the codec drains the tail.

```python
from qwen3_tts import Model

text = "The meeting starts at nine. Please bring two notebooks and a pencil."
model = Model(backend="cuda")
speech = model.capture()
for overlap in (False, True):
    for streams in (1, 2):
        pieces = []
        times = speech.run(text, pieces.append, overlap=overlap, replay_streams=streams)
        print(overlap, streams, times["first_audio"], times["done"])
```

With `overlap=False`, a `let_value` continuation starts the codec
after the Talker finishes. With `overlap=True` (default), `when_all`
starts both branches. On one stream, the GPU executes their launches
in order, interleaving codec work with later Talker steps. On two
streams (default), eligible launches can also execute concurrently.
Both settings use the same captured graphs and model weights.
The [stream binding](../src/speech/batching.py) changes only the launch
descriptors. The callback still runs on the submitting thread for
`run` and on a CPU worker for `batcher`.

## What runs where

Each backend records CUDA Graphs on two streams.
The [C++ driver](../src/models/qwen3_tts/cuda.cpp)
replays the graphs and reads pinned completion mailboxes. A CUDA callback
only wakes the submitting thread. That thread resumes both coroutines.
There is no Python token loop.

1. Prefill predicts the first code. Each subsequent replay predicts
   the 15 residual codes of a frame and the main code of the next frame.
   The stop decision crosses to the host once per frame.
2. The [producer](../src/models/qwen3_tts/pipeline.hpp) publishes complete
   frames. The renderer waits for its target count or the end of the stream.
3. The PyTorch codec replays up to 72 preceding frames for context.
   The [native codec](../src/models/qwen3_tts/native/codec.cuh) reuses a
   ring of attention keys and values, causal convolution inputs and the
   overlapping tails of transposed convolutions. The first frame starts
   fresh. Both backends fill unused graph positions from the last available
   code. Only the new PCM samples reach the callback.

The [native vocoder](../src/models/qwen3_tts/native/vocoder.cuh) groups
samples by their position modulo the dilation. Within each group a
seven-tap filter reads seven adjacent rows. Windows starting at offsets
0, 7, 14 and so on are disjoint. One batched cuBLAS call handles all
seven starting offsets using the same input buffer and weights.
Each slot keeps the six previous rows per group, even when a one-frame
chunk is shorter than the filter history. The final mono projection
reads the current signal and its own six-sample history directly.

On H100, Compute Sanitizer `initcheck` reported reads in the consumer of
the batched BF16 projection when the workspace was freshly allocated.
The [codec test](../tests/codec_phases.cu) checks every output and
history value against a CPU reference. It passed with a fresh allocation
and with the workspace filled with NaNs before each replay. The latter
check catches stale values but changes what the sanitizer tracks.
The [cuBLAS diagnostic](https://github.com/npuichigo/flash-exec/blob/main/results/async-20261214/diagnostics/README.md)
remains open.

The [native Talker](../src/models/qwen3_tts/native/talker.cuh) uses cuBLAS
for the prompt and specialized matrix-vector kernels for generation.
For a single row it combines normalization with QKV or gated projections
and folds residual additions into the output. Four warps cooperate on
each output of a long residual projection. For three or more rows,
one warp per row adds the residual and normalizes the next projection's
input in the same kernel. It preserves the FP32 reduction order of the
separate RMS kernel.

The residual predictor starts each frame with a pair of positions,
then adds one position at a time up to 16. One CUDA block owns a KV
head and its two query heads. It normalizes and rotates the heads,
appends K and V, and computes both attention outputs. The new entries
stay in shared memory during the update. The first query of a pair
can only see the first entry. The [predictor test](../tests/tts_predictor.cu)
checks the cache against the main Talker transform and all outputs
against a CPU softmax.

When the predictor adds one position, every row feeds the output head.
Batches of three or more rows fold that last RMS normalization into
the residual update. For the initial pair, only the second row is
needed. A single lane folds normalization into the output projection.
The sampling kernel also feeds the chosen embedding into the next
step. Different reduction orders can change sampled codes and duration.

These kernels, the stateful codec
and the capture strategy all affect performance. Comparing the two
backends measures their combined effect.

The returned times are milliseconds from native submission. They exclude
loading, capture, tokenization and work done before graph submission.
Native prefill includes the text projection. The PyTorch backend prepares
text embeddings before replay. `first_audio` ends
just before the first callback. `done` includes all callback work.
For playback measurements, time the receiving client as well.

This package covers the 0.6B CustomVoice checkpoint, one GPU and a fixed
prompt capacity. It omits cloning, voice design and network admission.
Kernel selection can vary with batch size and change sampled codes.
The codec uses a bounded left context, so the waveform
can differ from decoding the whole utterance in one pass.

## Measure streaming speech

The [loopback benchmark](../benchmarks/speech/README.md) runs the
same prompt and seed twice on one session. Use `--paired` to change
only the dependency between Talker and codec, then compare the times
and audio hashes. The [H100 report](https://github.com/npuichigo/flash-exec/tree/main/results/speech-20261215)
also covers both Flash Exec backends, vLLM-Omni and SGLang-Omni,
including the first nonquiet samples and a transcript check.
