# When should a new prompt join the batch?

At 64 live clients, waiting up to four decode launches before starting
the next group of prompts raised throughput from **63.74 to 71.59 correct
answers/s** on one H100. At eight clients, waiting cost time and delivered
no gain. Both cases ran the same Qwen3.5-0.8B binary with the same kernels.

[All measurements](tables.md) · [CSV](summary.csv) · [Reports](reports) · [Question grades](outcomes.tsv) · [Reproduce](reproduce.md)

## One policy in the batch planner

Each request starts independently. The [worker](../../src/engine/engine.cpp)
sees a set of new prompts while other requests have more tokens to generate.
It can start prefill now or let the existing requests decode for a few more
steps. Later arrivals share the remaining budget. An idle engine starts
immediately. A split prompt resumes without another delay.

```cpp
flash::Limits limits{.slots = 64, .context = 1020, .rows = 8192,
                     .prefill_delay_steps = 4};
auto engine = flash::qwen35::load("qwen35.fxq", limits);
```

The counter advances only when a decode batch can launch. A launch can
commit two tokens with multi-token prediction (MTP). There is no timer or
extra thread. The [verification sender](../../src/engine/verification.hpp)
still handles the dependency between the GPU decision, host readback and
the next step. These comparisons measure the batching policy. The
[manual control](../async-20261214/verification/README.md#how-much-does-the-sender-join-cost) measures the cost of
expressing verification with senders.

## Keeping the clients busy

Each client starts its next question when its current one finishes.
The figures below give median per-pass p95 times in milliseconds.
The arrows compare immediate prefill with a four-launch delay.

| Clients | Correct/s | Strict hits per 1,319 | First token | Token gap | Completion |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 18.17 → 18.03 | 670 → 670 | 7.17 → 13.73 | 2.01 → 1.99 | 544 → 539 |
| 32 | 44.96 → 48.34 | 670 → 670 | 9.46 → 19.95 | 5.42 → 5.41 | 852 → 781 |
| 64 | 63.74 → 71.59 | 678 → 677 | 12.94 → 28.23 | 6.42 → 6.94 | 1,097 → 931 |

For a smaller first-token cost, two launches delivered 69.92 correct/s
at 64 clients with p95 first token at 19.36 ms. The default is zero.
An independent control allowed a 50 µs interruptible wait for device
completion. With four launches that took measured process CPU time from
39.65 to 9.04 µs per output token at similar throughput. The measurement
includes the local Python client.

### Why throughput changed

We repeated the comparison in C++ and [counted](../../benchmarks/admissions.hpp)
the model calls. Every pass processed 138,788 input tokens. At 64 clients
the same work took **952 → 353 prompt launches**. More input rows shared
the cost of each pass. The average number of live rows per decode launch
fell slightly.

| Delay | Prefill launches | Input rows per prefill | Live decode rows | Correct/s |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 952 | 145.79 | 57.78 | 62.37 |
| 2 | 506 | 274.28 | 57.09 | 67.38 |
| 4 | 353 | 393.17 | 56.49 | 69.66 |

A control admitted requests in waves of 64 and waited for the slowest
reply in each wave. There were already only 40 prefill launches per pass.
Changing the delay left that count unchanged and throughput stayed near
44 correct/s. Waves also left many decode slots idle.

## Requests arriving on a clock

We replayed the same arrival times at each policy setting, with up to
64 requests in service. The first-token clock starts at the scheduled
arrival, including any time spent waiting for a client. With enough load,
reducing that wait can more than offset a later start to prefill.

| Offered/s | p95 dispatch | p95 first after dispatch | p95 first from arrival | p95 completion from arrival |
| ---: | ---: | ---: | ---: | ---: |
| 110 | 45.93 → 1.07 | 9.04 → 21.85 | 52.67 → 23.10 | 1,031 → 892 |
| 130 | 396.43 → 80.11 | 9.56 → 23.51 | 404.01 → 96.41 | 1,233 → 969 |
| 150 | 1,236.49 → 383.20 | 9.80 → 24.32 | 1,244.06 → 399.91 | 1,812 → 1,074 |

Each column uses its own request-level samples. Percentiles do not add.
At 150 arrivals/s the queue still grew substantially. These are finite
traces of 1,319 requests, so they cannot establish a sustainable rate.

## Separating policy and CUDA Graph reuse

In a second study we ran both policies with exact decode widths and with
[graphs shared across nearby widths and both output buffers](../../docs/design.md).
At 64 clients the effect of changing the graph implementation was smaller
than the effect of changing admission.

| Graphs | Delay | Correct/s | Output tokens/s | p95 first (ms) | p95 completion (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact | 0 | 63.65 | 24,974 | 12.99 | 1,098 |
| Grouped | 0 | 64.52 | 25,321 | 17.67 | 1,097 |
| Exact | 4 | 72.12 | 28,315 | 28.11 | 931 |
| Grouped | 4 | 73.30 | 28,833 | 33.27 | 945 |

At 110 arrivals/s the grouped build had little queueing with immediate
prefill. Delaying four launches raised p95 first token from 15.34 to
20.01 ms. At 130 arrivals/s the same change lowered it from 354.84 to
70.94 ms. Even the exact-width control at 130 arrivals/s varied across
studies (404 and 642 ms with immediate prefill). Compare policies within
a study and check the queue on the intended workload.

## What the scores mean

Each pass used greedy BF16 decoding, one full-vocabulary draft token and
a limit of 512 output tokens. A strict hit requires the requested numeric
answer after `####`. All questions count, including unparseable and capped
replies. Changing batch membership can change BF16 rounding and the
subsequent tokens. In the first 64-client comparison, two previously
incorrect replies became correct and three went the other way per pass.
Timed arrivals varied more. All score ranges are in the [tables](tables.md).

The streaming comparisons use six passes per setting in two process
orders. The native control uses four per policy and delay. Rates divide
total hits or tokens by total measured seconds. Each series uses one H100.
The same questions recur across passes, so the repeats measure timing
and output variation on this workload.
