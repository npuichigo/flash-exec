# What a sender means in Flash Exec

A sender describes work. Connecting a receiver gives it storage for one
operation. Starting that operation submits it. The receiver eventually
gets a value, an error or a stopped signal, according to the sender's
completion signatures. This lets a request, a token read and a pair of
GPU completion events participate in the same C++ expression.

| Sender | What successful completion means |
| --- | --- |
| `stdexec::schedule(engine.get_scheduler())` | A continuation has reached the engine's worker. |
| `engine.generate(request)` | The complete answer is available to the caller. |
| `stream.next()` | One token is ready, or the stream ended. |
| `frames.step(id, batch)` | The selected token IDs are readable on the host. |
| The [verification join](../src/engine/verification.hpp) | IDs were published and the GPU finished updating speculative state. |

Those distinctions matter. A finished reply can still have GPU work
outstanding. A submitted kernel can still be running.

For a [walk through one speech tick](tick.md), follow a coroutine from
a CUDA event to a CPU callback and back to its owning thread.

## New requests can arrive at any time

Use `engine.generate` as soon as an individual request arrives. Starting
it validates the request and places it in a bounded queue. A busy engine
continues to fill free slots. It prioritizes existing decode rows, then
uses remaining row capacity for prompts. A slot is the per-request state,
including its position and outstanding frame count. A KV page holds a
block of attention history. One resident request can own many pages.

[Engine::Scheduler](../include/flash/engine.hpp) also accepts
`stdexec::schedule`. The same worker handles one posted continuation per
turn, interleaved with frame progress. A successful schedule gives
access to this thread. Admission still depends on the queue, free slots,
the row budget and KV capacity. A worker handle can submit follow-ups
without retaining an engine after shutdown.

When inputs are already available, [Engine::Group](../src/adapters/cli.cpp)
can keep admission closed while their operations start. Leave the group
before waiting. For independent arrivals, the
[online benchmark](../benchmarks/arrivals.hpp) composes a timer, a
generation and a reply into one operation per arrival. Each one has
its own lifetime. No client needs to wait for seven other arrivals.

## Send the next step before checking the previous answer

In Qwen3, sampling writes the ID into two places. A per-slot device
value feeds the next embedding through `Row::previous`. A separate
frame buffer feeds the host. A CUDA event lets the copy stream begin
readback as soon as the producer finishes.

```text
compute        [sample n] [decode n+1 using device ID n] [sample n+1]
                       |                                       |
copy                   +--[read back n]                         +--[read back n+1]
                                    |                                        |
worker     submit n, submit n+1     +--deliver n, check stop                 +--retire
```

The [coroutine example](../examples/await_readback.hpp) makes the order
explicit. Each `spawn_future` starts a lazy step and returns a sender for
its result. Awaiting the two steps directly in succession would serialize
submission. The scope joins on failure too, keeping borrowed input spans
valid until the last completion.

```cpp
auto first = ex::spawn_future(frames.step(0, current), scope.get_token());
auto second = ex::spawn_future(frames.step(1, next), scope.get_token());

deliver(co_await std::move(first));
deliver(co_await std::move(second));
```

The serving path uses [Frames::Window](../include/flash/frames.hpp).
The worker constructs each connected operation in its ring position
and starts it immediately. Its continuation runs when the oldest event
is ready. The ring has room for at most two frames. The worker can keep
planning while an event is pending.

Submission and execution have different clocks. In the
[H100 traces](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/timeline)
with two frames, the worker submitted the next readback before it saw
the previous result in all 16,248 transitions. With active polling the
GPU had already started the next graph or kernel in 45.8% of cases.
With a 500 µs wait that rose to 99.0%. The median time between GPU
steps stayed near 11 µs in both cases.

If token n is EOS, [the worker](../src/engine/engine.cpp) delivers it and
finishes the request. It discards any later IDs for that slot. A lease
count keeps the slot and its KV pages unavailable to the next request
until **all** frames that used them have retired. This also handles
cancellation after submission. An error draining one window cannot
leave a producer writing into freed request storage.

## How a KV cache grows

Suppose two requests can each reach three 256-token pages, and the
pool has four pages. Reserving six pages up front would serialize them.
The [Hopper Qwen3 runner](../src/models/qwen3/cuda.cu) gives each one
page to start. A short reply can finish there. Before a prompt chunk
or a decode step crosses the boundary, the worker asks the runner to
extend the covered prefix. The worker knows only the position limit.
Dense runners reserve once and skip page-table preparation.

Giving both requests a second page would leave no room for either to
reach its third. The [allocator](../include/flash/paged.hpp) grants the
first extension and defers the second. That leaves a way to finish one
request, retire its frames and give its pages to the other. If a step
is deferred, its position and token budget stay unchanged.

The check runs only when the sum of the possible final sizes exceeds
the pool. It tries the requests in order of increasing remaining need,
adding back each request's currently held pages when it can finish.
This is a safety check on allocations. It imposes no execution order
on the batch. There is no eviction, recomputation or prefix sharing.
The pool itself stays fixed in device memory.
See the [64-client comparison](../results/kv-growth-20261216/README.md)
with 96 and 256 physical pages.

## How the worker wakes up

The text worker checks CUDA events as it admits requests, plans batches
and retires earlier launches. If it can launch another batch, it does so.
With work in flight and nothing else ready, a missed poll starts an
interruptible 50 µs wait. A new submission, queued stop, scheduler
operation or shutdown can wake it early. GPU completion is observed at
the next poll, which can run late if the OS delays the worker. With no
work in flight the worker can block indefinitely. `poll_us = 0` keeps
the active yield-and-retry path for latency comparisons.

Speech and Omni can have longer gaps between runnable stages. In their
[CUDA completion adapter](../src/cuda/completion.hpp) a stream host
function marks work ready and wakes the owner. The owner resumes the
pipeline. A timeout lets it check for a CUDA error if the callback never
runs. Text avoids putting a host callback on every decode step. Both
mechanisms deliver completion to the sender. A Python client's eventfd
is a separate notification for output that the engine has published.
See [CPU time and token latency with both polling settings](../results/progress-20261216/README.md).

## Verify a continuation from the request itself

With `FLASH_SUFFIX=1`, a [Qwen3 runner](../src/models/qwen3/suffix_runner.cuh)
can switch between an ordinary step and a four-position verification
step at each launch. Consider a request ending in `A B C D A B`. The
earlier `A B` suggests `C D`. If the target instead predicts `C E`, only
`C E` reaches the client. No later prediction can rely on the rejected `D`.

1. A [warp per request](../src/models/qwen3/suffix.cuh) searches the
   committed history for the longest matching suffix of up to ten tokens.
   Ties prefer the latest match. The previous token fills missing guesses.
2. The target consumes the last sampled ID and three guesses. The
   [attention kernel](../src/models/qwen3/verify_mma.cuh) shares KV reads
   across neighboring positions and masks each query at its own position.
   The verification graph has a separate cache entry from ordinary decode.
3. Each slot keeps matching predictions plus the first correction, or
   all four predictions when all guesses match. The device updates feedback
   once. The next step overwrites any rejected tail in both history and KV.
   The worker checks stops, cancellation and budgets inside each block.

The [same window](../src/engine/verification.hpp) handles two dependencies.
Ordinary frames have a known advance of one, so the next frame can start
before readback. After verification the host planner needs the accepted
length for each slot. `Verification::Mode::wait_for_count` holds the next
launch until those counts arrive. The worker can still handle cancellations.
Prompts, mixed batches, larger groups and short page tails take the ordinary
path. No speculative page allocation or second model is required.

For custom verifiers, `mode(frame)` replaces `check_before_launch()`.
The default `check_stop` still gates launches on possible completion.
Use `ahead` to let the device advance unconditionally, or `ordinary`
when a frame returns a single ID per selected row.

## Publish verified tokens while the next draft runs

[Qwen3.5-0.8B](../src/models/qwen35/cuda.cu) can verify one proposed token
per step. The target produces an accepted prefix and its length. The
worker can send those IDs to clients while the GPU prepares subsequent
state. In [VerificationWindow](../src/engine/verification.hpp) the readback
branch calls `publish` immediately. Its join with `updated.wait()`
controls when the frame can release its leases.

* If a block might hit an enabled stop token or exhaust a budget, the
  next verification waits for the IDs. This check can skip a full target
  pass on short replies.
* If the output length is fixed and enough tokens remain, both frames
  can be in flight. The GPU tracks the position, including accepted
  draft tokens.
* If a launch or readback fails, the window propagates the error and
  drains the runner even if the other completion never arrives.

The [verification experiment](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/verification)
separates earlier delivery, skipped work, and the cost of expressing the
join with `when_all`. These affect different clocks. The
[six schedules](https://github.com/npuichigo/flash-exec/blob/main/results/qwen35-20261215/README.md#which-operation-needs-to-finish-first)
show how the latency and throughput tradeoff changes with client count.

### Prompt chunks and recurrent state

Qwen3.5 mixes full attention with [Gated DeltaNet](../src/models/qwen35/delta.cuh).
When one new prompt joins a busy batch, a single long convolution can
delay every active decoder. The CUDA backend splits that convolution
along time. Each tile reads up to three preceding raw rows from the
prompt or the slot's ring buffer. It writes the filtered rows into the
unused feed-forward workspace.

The recurrent kernel then commits the last four raw rows to the ring.
It advances the FP32 state in token order, sharing each value row across
eight lanes. The stream orders the two kernels without a host wait
or an extra allocation.

### Deferring the recurrent matrix write

Each of the 18 recurrent layers has 16 heads. One head holds a 128 × 128
FP32 matrix per slot. One token decays that matrix and adds an outer
product. Writing a fresh matrix costs 64 KiB per head. Saving the
decay and the two vectors for that update costs just over 1 KiB.

With one draft token, the [decode kernel](../src/models/qwen35/delta_decode.cuh)
reads the matrix and replays up to six accepted updates in order in
registers. When two entries fit, it saves both new updates. Otherwise,
it writes the matrix through the first position, which is always
accepted, and saves just the proposal. [Verification](../src/models/qwen35/operators.cuh)
sets the accepted count once per slot on the GPU. The next step
overwrites a rejected entry. A new prompt starts with an empty list.
This avoids copying or rolling back the full matrix on rejection.

For ordinary decode and small verification batches, one block runs
the convolution, recurrence and output gate for a head. At a verification
batch width of 32 or more, a separate convolution writes to the idle
logits buffer. Four blocks each advance 32 value rows per head.
The output gate replaces the shared keys and decay only after every
block has read the old values. The compute stream orders all three
kernels. Both paths share a state layout, so a request can move
between graph sizes after any step.

The [CPU reference test](../tests/gated_delta.cu) checks gated outputs
and reconstructs the accepted state after every step. It covers slot
reordering, padding, switching kernels, and repeated acceptance,
rejection and alternating decisions. The [serving study](../results/recurrent-20261215/README.md)
compares the two updates at fixed prompt delays and with timed arrivals.

### Reading the KV cache once for two positions

For one draft token, the target checks two positions together. Each KV
head has four query heads. The [Hopper kernel](../src/models/qwen35/paired.cuh)
forms eight queries from those two positions and four heads. One block
reads a 128-token tile of keys and values once for the whole group. The
first position masks the proposed token. The second can attend to it.
The draft layer has the same pairs during decode. Prefill and ordinary
one-token decoding still use the [single-query path](../src/models/qwen35/attention.cuh).

The [matrix operations](../src/cuda/attention/mma.cuh) take BF16 operands
and accumulate in FP32. Each softmax weight contributes a BF16 term
and a second term for its rounding residual. A reduction combines tile
maxima, sums and numerators and applies the output gate. This reuses the
logits buffer before the output projection. At the maximum context the
buffer grows by 70 KiB per slot. The [reference test](../tests/paired_attention.cu)
checks the causal boundary, reordered slots and padding against a CPU
softmax, including a pair split across tiles.

### Reusing CUDA Graphs

**Sharing a graph across readback frames.** The worker can launch two
target passes before retiring the first one. Each frame owns a different
output buffer. The [selection](../src/models/qwen35/model.cuh) copied
on the compute stream carries the live count, indices and destination
pointer. The verifier writes the live IDs followed immediately by their
acceptance counts. A copy can still be reading the first buffer while
the second replay writes the other one. The [frame test](../tests/qwen35.cpp)
submits different widths, waits for both and checks the buffers in reverse.

Decode graphs use widths 1, 2, 4 and 8, then multiples of eight up to
64 and four widths per doubling up to 1,024. The last width clips to
the slot capacity. A batch of 11 and a batch of 15 can replay the same
graph at width 16. The extra rows have no slot. They skip recurrent
updates and KV writes and produce no output for a client. The
[cache](../src/models/qwen35/device.cuh) holds at most 27 target and
27 draft decode graphs. At 64 slots those bounds are 11 each.

Prompt passes have a separate allowance of 64 keys. Many different
prompt lengths can no longer prevent capture of a decode width.
With graphs enabled, complete Qwen3.5 prompt batches of up to 1,024
rows round up in steps of one eighth of the next power of two, capped
by the workspace.
For example, 93 and 96 rows both use a width of 96. Only the dense
projections see extra rows. Attention skips them, the recurrence uses
the original segments and sampling keeps the original indices. Chunked
prompts keep their exact shape. Different matrix sizes can change BF16
rounding and greedy token choices. See the
[matched CUDA comparisons](https://github.com/npuichigo/flash-exec/blob/main/results/qwen35-20261215/README.md#isolating-cuda-changes)
for the effects on answer rate, correctness and latency.

## What goes into a graph?

**Model definition.** The default [Qwen3 forward](../include/flash/models/qwen3/model.hpp)
uses the same typed operations for execution and symbolic tracing.
The [trace](../include/flash/trace.hpp) tracks dependencies and packs
temporary storage across regions. The backbone runs over input rows.
The sampling head runs only over selected rows. KV and feedback survive
step boundaries. This adapts the flat model and trace-based planning
ideas in [WeaveLayer, sections 3.4–3.5](https://arxiv.org/html/2612.03253v1).
The engine tracks cross-step lifetimes separately.

**CUDA submission.** [DeviceOp](../include/flash/device_op.hpp) composes
ordered enqueue calls on a stream. Eager execution and graph capture
inline those calls. Replay reuses the captured CUDA work. The default
backend [owns its streams and events](../src/models/qwen3/cuda.cu). For contiguous
Qwen3, [native nvexec](../src/cuda/nv_stream.cuh) can instead provide a stream
and launch device functions with `nvexec::launch`. It uses internal APIs
from the pinned dependency. Both paths use stdexec for the request and
readback boundaries. The host still polls CUDA events to observe
completion.

**Mixed batches.** A new prompt can join requests already decoding.
With FlashInfer on Hopper, the [batch planner](../src/models/qwen3/paged_backend.cuh)
can give the dense layers a few extra rows to reuse a CUDA Graph. For
example, 150 and 155 input rows both run at width 160. Attention uses
the real spans. Padding has no KV address, and the sampling head still
processes only the selected rows. The worker delivers the same number
of results the client requested.

When at least eight decode rows precede the prompts and the KV table
has at most eight pages per slot, the planner rounds 65–256 rows up to
multiples of 32 and 257–512 up to multiples of 64. The row limit caps
each width. These ten possible shapes are independent of the 16 entries
for exact prefill sizes. Setting `Options::buckets` to false disables
both mixed and decode padding.

**Independent attention branches.** Once the layer has written its keys
and values, the two sets of rows can read them concurrently. During
[stream capture](../src/cuda/capture.cuh) the FlashInfer path records both
branches from that common producer. The output projection depends on
both completions. CUDA can run them together. This uses the existing
stream and adds no events, workers or host waits. With graphs disabled,
the same calls execute in stream order.
[H100 node traces](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/attention/graphs) show how much time the branches shared.

**Single-page decode.** A batch of short requests can avoid the branch
and its separate KV preparation launch. When every sequence fits in 256
tokens, one [CUDA block](../src/models/qwen3/paged.cuh) can own a KV head
and every query that reads it. The first warps normalize and rotate the
queries in shared memory while two more append the key and value. After
a block barrier, the queries share the cache reads and write their final
outputs directly. Padded rows clear their output without touching the cache.

This path runs for groups of two queries, and for groups of four with
[`Options::mma = 2`](../include/flash/models/qwen3/options.hpp).
Once a sequence crosses a page boundary, several blocks may need the
same update. A separate launch publishes it before the page reductions
and FP32 merge. The request sender and readback policy stay the same.
The [page-boundary study](https://github.com/npuichigo/flash-exec/tree/main/results/pages-20261215)
compares short replies, longer prompts and natural stops on GSM8K.

**Application composition.** In [first-token](../examples/first_token.cpp),
`let_value` starts a dependent generation at the first token and
`when_all` joins it with collection of the remaining tokens. In
[the paired workload](../src/workloads/paired.cpp), one connected sender combines
eight requests with a repeated DiT image loop. Milestones can gate the
image work on text progress. A separate experiment puts both fixed
branches into one CUDA Graph. That path trades away mid-run admission
and early stopping. Green contexts control SM placement independently
of how the host branches join.

[Explore the sender graph](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/graph) · [Compare graph placement](https://github.com/npuichigo/flash-exec/tree/main/results/async-20261214/diffusion) · [Run the examples](guide.md)
