# Adding a model

Start with what the model can batch. The text engine schedules
**batches of token IDs** through [`flash::Runner`](../include/flash/batch.hpp).
For a model with independent stages such as a speech decoder and a
codec, [compose a pipeline per request](#batch-a-multistage-model).
Both approaches accept new requests while earlier requests run.

| Directory | Responsibility |
| --- | --- |
| [engine/](engine/) | Admission, batching, token streams, cancellation and frame lifetimes |
| [speech/](speech/) | Continuous batching for cooperating sender pipelines, slot ownership and CUDA graph replay |
| [models/](models/) | Checkpoint layout, model forward, cache state and backend implementations for each family |
| [cuda/](cuda/) | CUDA status checks, stream and graph helpers, sampling and [attention providers](cuda/attention/providers.cuh) |
| [adapters/](adapters/) | Token-ID CLI, Linux streaming adapter and borrowed CUDA graphs |
| [workloads/](workloads/) | Applications that run text generation alongside image denoising |

## Implement a batch first

For a small text implementation, read [CountUp](../examples/count_up.hpp)
and the [first-token example](../examples/first_token.cpp) together.

An application can link [`FlashExec::engine`](../cmake/README.md#build-just-the-engine)
and supply its own runner. For a model in this repository, create a
directory under `src/models/` for weight loading, shape checks and
device state. Start with the three required methods on `Runner`.

1. **`launch(frame, batch)`** consumes the rows in order. Each row
   names a request slot, a position and an input ID. For
   `Row::previous`, use the last ID sampled for that slot. The next
   launch can arrive before the host has polled the first one.
2. **`poll(frame)`** returns `std::nullopt` while work is pending.
   Once ready, return one ID per index in `batch.select`, in selection
   order. A prompt chunk can have zero selections. An empty span
   completes that frame. Keep the output valid until the frame index
   is reused.
3. **`drain()`** waits for outstanding work during shutdown or failure.
   This method is `noexcept`. The engine can release borrowed input
   storage once the work finishes.

The [CPU reference](models/qwen3/cpu.cpp) and [CUDA implementation](models/qwen3/cuda.cu)
show the same interface with different execution strategies. The engine
turns each launch and poll into a [frame sender](../include/flash/frames.hpp).
Clients keep using `generate()` and `stream()` when the model changes.

## Connect the runner to the engine

Pass a `std::unique_ptr<flash::Runner>`, the same limits used to size
its buffers, and the vocabulary size to [`Engine`](../include/flash/engine.hpp).
The engine takes ownership and drains the runner during shutdown.
The reference overload borrows a runner that outlives the engine.

Keep the public loader in `include/flash/models/<name>.hpp`. The
[Qwen3 loader](../include/flash/models/qwen3.hpp) reads the vocabulary
size from its checkpoint. The [Qwen3.5 loader](../include/flash/models/qwen35.hpp)
uses a fixed size. Both return the same `flash::Engine`.

For a new family, give its library a CMake target that links publicly
to `FlashExec::engine`. List its public headers in a `HEADERS` file set
and append the target to `flash_install_targets` for installation.
See [the Qwen build](../cmake/Qwen.cmake) and the
[package rules](../cmake/Install.cmake). The engine itself has no list
of model names.

## Batch a multistage model

The [Qwen2.5-Omni pipeline](models/qwen25_omni/pipeline.hpp)
uses the engine’s frame queues and milestone senders directly. Its
[CUDA adapter](models/qwen25_omni/cuda.cpp) borrows graphs from PyTorch.
This keeps speech codes and audio buffers out of the token-ID interface.
See [streaming text and speech](../docs/omni.md) for the lifetime rules.

[Qwen3-TTS](models/qwen3_tts/pipeline.hpp) uses two coroutines and one
milestone counter. It shares the [CUDA completion adapter](cuda/completion.hpp)
with Qwen2.5-Omni. A codec frame is ready once the Talker has written
all 16 codebooks. The [speech guide](../docs/tts.md) shows how to choose
the first chunk size independently of the steady-state size.

For continuous batching, start a pipeline for each arrival and give it
a slot in the [shared table](speech/plan.hpp). A step publishes the
slot's readiness for one stage. The [worker](speech/serve.hpp) can then
submit compatible rows together. The [TTS adapter](models/qwen3_tts/batch.cpp)
shows how to connect the stage launches to the worker. Send slow client
callbacks to the [delivery pool](speech/delivery.hpp) and keep their
slots alive until outstanding work drains.

## Add capabilities as needed

* A model with compatible BF16 head and page sizes can reuse
  [the Hopper attention providers](../cmake/README.md#reuse-hopper-attention-in-another-model).
  The [two-row test](../tests/attention.cpp) uses them without any
  model weights.
* For fixed capacity implement `reserve` and `release`. For incremental
  storage override `reserve_prefix`. Return how many positions are covered,
  or zero to defer the step without changing the lease. The engine asks
  again only when the covered prefix runs out and releases a slot after
  its last frame retires. See [Qwen3 page growth](../docs/design.md#how-a-kv-cache-grows).
* A separate prompt lane can implement `prompt_runner()`. The parent
  owns admission and the two lanes share slot state.
* `ready_for_lookahead()` controls when the worker chooses the next
  batch while a frame is running. The default allows immediate planning.
  For instance, [Qwen3](models/qwen3/cuda.cu) can wait until a layer
  inside a CUDA Graph. Only `poll()` completes the frame sender.
* A speculative model can provide [`Verification`](../include/flash/batch.hpp)
  to publish accepted prefixes before its device state update completes.
  See [Qwen3.5](models/qwen35/cuda.cu) and the [verification join](engine/verification.hpp).

Check a known prompt end to end. Then exercise overlapping frames, a
split prompt, early stopping and slot reuse. The [engine tests](../tests/engine.cpp)
and [streaming consumer](../tests/consumer/main.cpp) show these cases.
