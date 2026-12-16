# Running Flash Exec

Flash Exec is a C++20 library for local inference. This guide covers
text generation. The text engine accepts token IDs, runs in your process
and owns one progress thread. Use the tokenizer and chat template that
belong to your checkpoint. The Python text adapter is optional.

For continuous speech generation, see [text to speech](tts.md#continuous-batching)
or [multimodal questions with text and audio replies](omni.md#continuous-batching).

[Build and install](../cmake/README.md) · [How the engine works](design.md) · [Examples](../examples/) · [Measurements](https://github.com/npuichigo/flash-exec/tree/main/results)

## Try the scheduler on CPU

From the repository root on Linux, use CMake 3.24+ and a recent C++
compiler. The default build fetches a pinned, digest-checked copy of
[NVIDIA/stdexec](https://github.com/NVIDIA/stdexec/tree/3251827c2d6366e638820bbdf811eb71d02755db).
There are also [package, checkout and offline options](../cmake/README.md#getting-stdexec).

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu -j4
ctest --test-dir build/cpu --output-on-failure
build/cpu/first-token
build/cpu/first-token --fail
build/cpu/async-decode --await
```

The examples above run the real scheduler with a deterministic
[counter](../examples/count_up.hpp) in place of a model. The first reply
is `11 12 13 14`. The follow-up uses 11 and produces `12 13`. With
`--fail`, an invalid prompt prevents the follow-up from starting.
The last command submits two steps before it awaits the first readback.

## Generate tokens on an H100

Start with a local BF16 Qwen3-0.6B snapshot. Export needs PyTorch, NumPy
and safetensors. The Hopper build also needs the FlashInfer headers,
a CUDA toolkit with cuBLAS and a compatible host compiler. We tested
CUDA 12.8 and FlashInfer 0.7.7. Rebuild existing Hopper binaries with
headers containing [FlashInfer #6160](https://github.com/flashinfer-ai/flashinfer/pull/6160).
Earlier headers can silently produce incorrect attention results.
Use a fresh directory when changing backends or provider versions.

```sh
export QWEN3=/path/to/Qwen3-0.6B
mkdir -p build
python3 tools/export.py "$QWEN3" build/qwen.fxq
python3 -m pip install flashinfer-python==0.7.7
FI=$(python3 -c 'import importlib.util as u, pathlib as p; print(p.Path(u.find_spec("flashinfer").origin).parent / "data")')
cmake -S . -B build/gpu -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BACKEND=hopper -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DFLASH_EXEC_FLASHINFER_ROOT="$FI" \
  -DFLASH_EXEC_TEST_WEIGHTS="$PWD/build/qwen.fxq"
cmake --build build/gpu -j4
ctest --test-dir build/gpu --output-on-failure
build/gpu/stream-tokens build/qwen.fxq
build/gpu/async-decode --await build/qwen.fxq
```

The runtime reads the packed weights directly. The same exporter handles
Qwen3-1.7B, 4B and 8B. The smaller models reuse the input embedding for
the output projection (`FXQ1`). The [8B model](../results/qwen3-8b-20261216/README.md)
has a separate `lm_head`, which the exporter stores after the final norm
(`FXQ2`). Existing `FXQ1`
images still load. For a CUDA build with contiguous
KV and no optional kernel providers, see the [CUDA instructions](../cmake/README.md#cuda-and-real-model-checks).
The default CPU build also provides a Qwen3 reference backend.

### Command line

```sh
printf '2 785 6722 315 9625 374\n2 785 6722 315 9856 374\n\n' |
  build/gpu/flash-exec build/qwen.fxq 8 2048 512
```

The three limits are concurrent slots, context per slot and input rows
per step. Each line starts with the requested output length followed by
prompt IDs. A blank line or EOF submits the group. The process emits
one JSON object per request in input order. `ids` holds the generated
tokens and `ms` gives cumulative times since group submission. Keep stdin
open to send more groups. This interface generates fixed lengths. Use
the streaming APIs for online arrivals and stop tokens.

### Try suffix verification on Qwen3

For greedy requests that repeat text, the Hopper backend can propose up
to three tokens from each request's own prompt and output. The target
model verifies the proposals in one pass. No draft weights are needed.

```sh
printf '12 16 11 17 11 18 11 19 11 16 11 17 11 18 11 19 11 16 11\n\n' |
  FLASH_SUFFIX=1 FLASH_TRACE=1 build/gpu/flash-exec build/qwen.fxq 8 2048 512
```

In C++ pass `flash::qwen::Options{.suffix = true}`. This requires paged
KV and one custom compute stream. The copy stream can still run
independently. The same engine admits new requests during generation.
Only decode batches of up to 32 requests with space for four positions
in every slot can use verification. Other steps use ordinary decoding.
Look for `graph=suffix` in the trace when graphs are enabled.

The default is off. A [verification step](design.md#verify-a-continuation-from-the-request-itself)
can return one to four tokens together. If no proposal matches, the
extra work can cost more than it saves. Batch shape and the order of
BF16 reductions can change greedy choices. Measure task quality, token
gaps and throughput on your own traffic.

### C++ embedding

Link [FlashExec::engine](../cmake/README.md#build-just-the-engine) for
an application that supplies its own runner. Link
[FlashExec::qwen](../cmake/README.md#use-the-installed-library) to use
the bundled models.
Start a separate sender on each arrival. For example, this coroutine
collects the tokens of one request and can run alongside other work.

```cpp
#include <flash/engine.hpp>

stdexec::task<flash::Tokens> reply(flash::Engine& engine, flash::Request request) {
    auto stream = engine.stream(std::move(request));
    flash::Tokens result;
    while (auto id = co_await stream.next())
        result.push_back(*id);
    co_return result;
}
```

For a complete reply in one value, use `engine.generate(request)`.
[stream-tokens](../examples/stream_tokens.cpp) starts two independent
coroutines and waits once at the application boundary.
[choose-city](../examples/composed.cpp) uses the results of two requests
to construct a third. For a finite dataset,
[generate_n](../include/flash/continuous.hpp) refills up to a chosen
number of concurrent clients as their replies finish.

* Keep the engine alive for the duration of the work. Keep at most one
  `next()` outstanding per stream. The first read starts generation.
  A successful read holds an ID or an empty optional at end of stream.
  Destruction requests cancellation of an unfinished stream.
* A nonempty prompt needs `prompt.size() + max_new - 1 <= context` and
  a positive output budget. EOS and additional stop IDs are inclusive.
  Invalid requests and queue overflow report errors. Cancellation has
  its own stopped channel.
* `Request::on_token` runs on the worker. Keep it short. Move expensive
  work with `stdexec::continues_on`. Blocking on the same worker or
  destroying the engine from one of its callbacks can deadlock.

### Python streaming

Run this from the repository root on Linux using an asyncio loop with
file descriptor support. The native adapter groups requests ready in
one event loop turn. It wakes the loop through an eventfd.

```python
import asyncio
from tools.flash_stream import FlashStream

async def main():
    with FlashStream("build/gpu/stream.so", "build/qwen.fxq", slots=8,
                     rows=512, poll_us=50) as engine:
        async for ids in engine.generate([785, 6722, 315, 9625, 374], 8,
                                         stop_ids=[151645, 151643]):
            print(ids)

asyncio.run(main())
```

Each yield is a list. With `stream_interval=8`, the first token arrives
alone, followed by groups of eight and any final partial group.
Close an unfinished generator with `aclose()` to cancel it promptly.
The native side reserves a cancelled ID until it has delivered the
terminal event. See the [adapter](../tools/flash_stream.py) and its
[cancellation tests](../tests/asyncio_adapter.py).

### Qwen3.5 with multi-token prediction

The supported 0.8B text decoder uses greedy BF16 decoding. The default
verifies one proposed token against the full target vocabulary. The
example below checks that the final reply is Paris.

```sh
export QWEN35=/path/to/Qwen3.5-0.8B
python3 tools/export_qwen35.py "$QWEN35" build/qwen35.fxq
cmake -S . -B build/gpu -DFLASH_EXEC_TEST_QWEN35="$PWD/build/qwen35.fxq"
cmake --build build/gpu -j4
ctest --test-dir build/gpu --output-on-failure
build/gpu/choose-city build/qwen35.fxq
```

Use `flash::qwen35::load` or pass `qwen35=Qwen35()` to `FlashStream`.
For the CLI, put `--qwen35` before the checkpoint. Follow the flag with
`--no-mtp` to disable drafts, or `--draft-vocab 32768` to restrict the
draft projection to the first 32,768 entries. This changes acceptance
and can reduce throughput on some inputs. The target still checks all
248,320 entries. Each slot reserves the full context, up to 8,188 tokens.
With MTP enabled, each slot also reserves 18 × 16 × 6 × 1,040 bytes
(about 1.71 MiB) for [recurrent updates](design.md#deferring-the-recurrent-matrix-write).

To check [graph reuse across frames](design.md) with Compute Sanitizer,
run the full memory check and isolate the synchronization checks by case.
This keeps the extra device memory used by instrumentation bounded.

```sh
compute-sanitizer --tool memcheck --error-exitcode 1 build/gpu/test-qwen35 build/qwen35.fxq
for case_name in mixed prompts frames-ar frames-mtp ar; do
    compute-sanitizer --tool synccheck --force-blocking-launches --error-exitcode 1 \
        build/gpu/test-qwen35 build/qwen35.fxq "$case_name" || exit 1
done
```

The Hopper build also has a checkpoint-free test for paired decode
attention. Configure with `-DFLASH_EXEC_TEST_ATTENTION=ON` or the
Qwen3.5 checkpoint above. Run the test directly under Compute Sanitizer
to isolate the [attention kernels](design.md#reading-the-kv-cache-once-for-two-positions).

```sh
for tool in memcheck initcheck synccheck racecheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 1 build/gpu/test-paired-attention || exit 1
done
```

## Choose runtime limits

| Setting | Effect |
| --- | --- |
| `Limits::slots` | Maximum resident requests. Additional requests queue up to `max_pending`, 1,024 by default. |
| `Limits::rows` | Total input tokens per step, at least the slot count. Long prompts are chunked. |
| `Limits::depth` | Two frames allow one step of lookahead. One waits for readback before the next step. The CLI reads `FLASH_DEPTH`. |
| `Limits::poll_us` | After a device miss the worker waits up to 50 µs by default. Zero yields and retries. The CLI reads `FLASH_POLL_US`. See [how the worker wakes up](design.md#how-the-worker-wakes-up). |
| `Limits::prefill_delay_steps` | How many decode batches may launch while new prompts accumulate. Zero starts prefill at the first opportunity. The CLI reads `FLASH_PREFILL_DELAY_STEPS`. |
| `Limits::prefill_delay_min_decode` | Minimum number of requests decoding on the current step for a delay to apply. Zero allows any nonempty decode batch. The CLI reads `FLASH_PREFILL_DELAY_MIN_DECODE`. |
| `Limits::sampling` | Zero temperature selects greedy decoding. On Hopper, Qwen3 also supports temperature, top-20 and top-p with a seed. Set `Request::random_stream` for independent streams. |

For a backend with a separate prompt pass, grouping staggered arrivals
can reduce the number of passes. Start with the default of zero when
first-token latency matters. To allow up to four decode launches on
Qwen3.5 only while at least 32 requests are decoding, use

```cpp
flash::Limits limits{.slots = 64, .context = 1020, .rows = 8192,
                     .prefill_delay_steps = 4, .prefill_delay_min_decode = 32};
auto engine = flash::qwen35::load("qwen35.fxq", limits);
```

The [worker](../src/engine/engine.cpp) counts decode launches. A single
MTP launch may return two tokens. Later arrivals share the remaining
budget. If the next batch drops to 31 decodes, the worker starts the
waiting prompts on that step. It counts only requests with a decode
row, excluding prompts and finished requests awaiting slot release.
An idle engine starts immediately, and a split prompt resumes
at the next opportunity. A request can still wait for a free slot, the
prompt runner or space in the row budget. The setting gives no bound
in milliseconds. The Python adapter accepts `prefill_delay_steps` and
`prefill_delay_min_decode` as keyword arguments.

Tune depth and the wait together. With two frames, device feedback lets
the GPU keep working while the CPU waits for IDs. With one frame every
late check can delay the next launch. The [H100 measurements](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/lookahead)
compare CPU use, token gaps and throughput at 8 and 64 clients.

For Qwen3 pass explicit [options](../include/flash/models/qwen3/options.hpp)
to `flash::qwen::load(checkpoint, limits, {})` for library defaults.
Omitting the last argument reads [environment settings](../src/models/qwen3/options.cpp).
Qwen3.5 has its own [options](../include/flash/models/qwen35/model.hpp).

* The Hopper backend uses FlashInfer prefill and paged decode. The KV
  pool uses 256-token pages. A positive `FLASH_KV_TOKENS` must cover one
  complete context after rounding down. Unset uses an automatic budget
  and zero requests the full slot table. The pool is allocated at startup.
  Each admitted request leases one page and [grows on demand](design.md#how-a-kv-cache-grows)
  as it consumes prompt or decode positions. A large output limit alone
  no longer ties up all the pages it could use.
  For Qwen3-0.6B and 1.7B the default decode path can process each
  page in [two 128-token slices](../src/models/qwen3/split_decode.cuh).
  This gives small batches more parallel work. It applies to two query
  heads per KV head with FP32 probabilities, two to eight page tiles per
  row and at most 32 row and tile pairs per launch. The cache layout
  stays the same. A single page uses a direct update without a merge.
* On Hopper with CUDA 12.8 or later, Qwen3-0.6B shares
  [BF16 projection kernels](../src/cuda/projections.cu) with
  [Qwen3-TTS](tts.md#hopper-projections). They handle 3–64 rows in a
  transformer pass. Count token rows, including prompt tokens, verifier
  positions and graph padding, rather than active clients. The kernels
  combine the gate and up projections with SwiGLU and fold the next
  RMSNorm into the residual update. The final layer leaves normalization
  to the sampling graph so it can select just the rows that need logits.
  Other widths and batch sizes keep the existing paths. Setting
  `FLASH_FAST=0` or `FLASH_TUNE_GEMM=1` also bypasses these kernels.
  Either setting changes other operations too. As with different batch
  sizes, a change in BF16 reduction order can change a greedy answer.
* Set `FLASH_GRAPHS=0` for eager execution or `FLASH_TRACE=1` for the CLI
  region and scratch layout. `FLASH_COPY_STREAM=0` queues asynchronous
  readback on the compute stream. For FA3 and XQA, see the
  [provider builds](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/attention).
* With two frames, Qwen3 on CUDA normally chooses the next batch as soon as a
  frame is free. Set `FLASH_LOOKAHEAD_LAYERS=6` or pass
  `Options{.lookahead_layers = 6}` to choose it when attention starts
  in the sixth layer from the end. Requests that arrive during earlier
  layers can join that batch. The worker keeps polling readback and
  processing cancellations. A completed step always allows fresh work.
  Smaller values leave less time for host work before the GPU needs
  the next batch, especially when the worker sleeps between polls.
  Zero restores immediate planning. Depth one has no overlap.
* Set `FLASH_PREPARE_MIXED=1` or pass `Options{.prepare_mixed = true}`
  to move graph construction for common mixed batches to engine startup.
  This trades startup time and device memory for reuse from the first
  matching batch. The Hopper runner builds up to 16 backbone graphs for
  65–1024 rows without running a dummy request. By default it builds up
  to 10 widths through 512 rows on demand. Both modes require at least
  eight leading decode rows followed by prompt work and a context limit
  of at most 2048 tokens. See the [configuration limits](../cmake/README.md)
  and the [first-use benchmark](../benchmarks/mixed.md).
* The [progress study](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/progress)
  compares CPU time and token latency at 0 and 50 microseconds. GPU
  completion is observed on the next poll. New submissions, pending
  cancellation and shutdown can interrupt a wait.

## Scope and open checks

Flash Exec is a single-GPU inference library. For a serving deployment,
plan around these boundaries.

* **Model execution.** The text backends use BF16 on one GPU. There is
  no tensor parallelism or FP8, INT8 or NVFP4 weight path. Qwen3.5
  uses greedy decoding. On Hopper, Qwen3 also supports temperature
  sampling from the top 20 tokens with a top-p cutoff. The sampling
  settings belong to the engine. Each request can select a random stream.
* **Memory.** The Hopper Qwen3 backend [grows a request's KV allocation](design.md#how-a-kv-cache-grows)
  inside a fixed device pool. It can defer a grant so existing requests
  can finish. It doesn't preempt running requests or share cached
  prefixes across requests.
* **Integration.** The text API takes token IDs. The caller provides a
  tokenizer and chat template. The HTTP adapters exercise local
  benchmarks. The library ships without a production HTTP, gRPC or
  OpenAI-compatible server.
* **Failures.** A rejected prompt or a throwing token callback fails
  that request. A CUDA execution error can affect the entire batch.
  The [text worker](../src/engine/engine.cpp) shuts down its queues
  on a backend failure. It cannot recover the affected GPU work
  independently for each request.

Greedy BF16 output can vary with batching and kernel choice. Compare task
scores along with speed. On H100 the default BF16 path still produces a
Compute Sanitizer `initcheck` warning after cuBLAS. The
[standalone reproducer](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/diagnostics)
also triggers it with all output values correct. The cause remains open.

For H100 prefill, run the [numerical tests](https://github.com/npuichigo/flash-exec/blob/main/results/async-20261214/diagnostics/attention.md)
even if Compute Sanitizer reports zero hazards. Older FlashInfer headers
returned incorrect values with a clean sanitizer summary.

Record the Compute Sanitizer version for Hopper synchronization checks.
With the same CUDA 12.8 binaries, `synccheck` 2025.1 reported a missing
wait in FlashInfer prefill, including in the standalone attention test.
Version 2026.4 reported zero errors for that test and for Qwen3 streaming
with both immediate planning and a six-layer lookahead.
