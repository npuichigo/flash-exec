# When does verification need the full matrix?

At 64 continuously refilled clients, changing the Qwen3.5-0.8B recurrent
update raised throughput from **70.94 to 76.24 correct answers/s**.
Allowing four decode steps for new prompts to accumulate brought it to
**87.96**. The second change also raised first-token p95 from 16 to
32 ms. With arrivals near saturation, the same delay *reduced*
first-token p95.

[All configurations](tables.md) · [Reproduce](reproduce.md) · [Question outcomes](outcomes.tsv) · [CSV](summary.csv) · [Offline viewer](../README.md#explore-the-data-offline)

## One kernel change, two schedules

Each cell gives strict GSM8K matches per second over six passes of
1,319 questions. The two builds use BF16 weights, the same paired
attention, one draft token, a full-vocabulary target and draft, and
the same sender window. A client refills immediately after completion.

| Recurrent update | Prompt delay | 8 clients | 32 clients | 64 clients |
| --- | --- | ---: | ---: | ---: |
| Matrix write | None | 21.71 | 51.28 | 70.94 |
| Compact | None | 22.16 | 53.86 | 76.24 |
| Matrix write | Up to 4 steps | 21.54 | 55.21 | 80.38 |
| Compact | Up to 4 steps | 21.96 | 58.31 | 87.96 |

Changing the update alone improved answer rate by 1.9–9.4% across
these six matched comparisons. All **47,484** paired correctness
decisions agreed. When arrivals were timed, the two builds could group
different requests into a batch and a small fraction of grades changed.
The [comparison table](tables.md#changing-only-the-recurrent-update)
counts gains and losses separately.

A recurrent head carries a 64 KiB FP32 matrix. Each position multiplies
it by a scalar and adds an outer product. The [compact kernel](../../src/models/qwen35/delta_decode.cuh)
saves the scalar and the two vectors, just over 1 KiB per update. It
applies up to six accepted updates in order on the next read. The GPU
can reject a draft by changing how many entries to use. Eventually the
kernel writes back the matrix and reuses the list. See the
[layout and reference tests](../../docs/design.md#deferring-the-recurrent-matrix-write).

A separate [Nsight Systems trace](reproduce.md#profile-the-recurrent-layers)
of 384 questions with prompt delay 4 recorded 11,214 full-width updates
per build. The earlier kernel averaged 67.15 µs. The three compact
kernels averaged 6.76, 43.47 and 4.18 µs, or 54.41 µs together
(19.0% less GPU time for this part). Profiling perturbs submission.
Both traced runs took about 2.99 seconds. The serving tables use
separate unprofiled processes.

## Why waiting can reduce first-token latency

The worker can postpone starting fresh prompts for up to four decode
launches. Existing requests advance during that time. The two effects
are visible separately at 150 arrivals/s. The p95 time **after dispatch**
increased from 8.66 to 18.97 ms. The p95 wait **to dispatch** fell
from 248.83 to 17.00 ms as client permits became available sooner.
Percentiles of these intervals do not add.

| Arrivals/s | First p95, immediate | First p95, delay 4 | Completion p95, immediate | Completion p95, delay 4 |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 6.05 | 11.94 | 413.52 | 417.73 |
| 55 | 6.95 | 13.49 | 488.83 | 477.00 |
| 130 | 32.44 | 17.81 | 805.87 | 656.68 |
| 150 | 255.75 | 31.57 | 1,001.78 | 716.14 |

Times are milliseconds from scheduled arrival, reported as medians of
per-pass p95s. These traces use 64 client permits. An idle worker
starts prompt work immediately. The delay hurts first-token latency
at both lower rates. The crossing point depends on the workload.

## What the sender changes

The [verification window](../../src/engine/verification.hpp) joins two
events. The first publishes the accepted tokens and lets the host check
for a stop. The second protects the slot until GPU state is ready.
The [runner](../../src/models/qwen35/cuda.cu) can copy the tokens
while the GPU prepares another draft. We changed when it starts that
copy and whether the window waits for the stop decision.

| Policy with four-step delay | 8 clients | 32 clients | 64 clients |
| --- | ---: | ---: | ---: |
| Copy after preparing the draft | 21.80 | 57.17 | 87.19 |
| Copy early, check before launch | 21.96 | 58.31 | 87.96 |
| Copy early, launch before checking | 21.63 | 58.80 | 87.42 |

Launching ahead can waste work after a stop. Its small advantage at
32 clients disappeared at 8 and 64. These three rows all use senders.
The [manual FIFO comparison](../frames-20261215/README.md) measures
the cost of the abstraction independently on Qwen3-0.6B.

## Peers and answer quality

| Engine and draft length | 8 clients | 32 clients | 64 clients | Correct per 1,319 at 64 |
| --- | ---: | ---: | ---: | ---: |
| Flash Exec, 1 | 22.16 | 53.86 | 76.24 | 675 |
| vLLM, 4 | 14.78 | 17.73 | 29.07 | 684–698 |
| SGLang, 4 at 8 and 32, 5 at 64 | 12.83 | 17.90 | 30.24 | 687–693 |

Flash Exec here uses immediate planning. At 64 clients the peers scored
more answers correctly per pass. The engines have different draft
lengths, kernels, numerical paths, scheduling policies and client code.
Their end-to-end differences cannot isolate a benefit from stdexec.
At 25 arrivals/s all three delivered roughly 5,050 output tokens/s.

On a [second H100](tables.md#64-clients-on-a-second-gpu), Flash Exec
delivered 75.19 correct/s with immediate planning and 87.82 with delay
4. vLLM delivered 34.21 with the first toolkit and 34.61 with a newer
JIT compiler available. Full graphs measured 28.32. SGLang delivered
31.16 by default and 24.93 with mixed chunks. Its additional full
prefill graph trial failed during capture in both orders.

We regraded **427,356 answers** from saved tokens across 108 completed
processes. Results cover a single local H100 per run, tokenized inputs,
greedy decoding, natural stops and a 512-token cap. See the
[exact versions, controls and failure](reproduce.md).
