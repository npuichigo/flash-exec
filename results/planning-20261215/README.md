# When should the engine plan the next batch?

Two requests finish. Their slots can go to waiting prompts. If the
worker has already sent the next batch to the GPU, those prompts wait
an extra step. If the worker always waits for every token ID before
planning, the GPU can sit idle between steps.

On Qwen3-0.6B with 64 clients, **two frames delivered 20% more correct
answers per second than one** when a missed readback check let the worker wait
up to 500 µs. With active polling, the same change gained 2%. Moving
the planning point closer to the end of the current batch cut the
typical wait for a new prompt, with a catch near the 95th percentile.

[All 54 configurations](tables.md) · [Run order and commands](reproduce.md) ·
[427,356 first-token times](outcomes.tsv) · [Summary CSV](summary.csv)

## Three schedules, one worker

A [frame](../../src/engine/engine.cpp) holds the input rows, selected
requests and output IDs for one step. Each active frame keeps its slot
leases until the step retires. The GPU can consume a sampled ID before
the host has seen it. A stop token ends delivery even if
another step is already running.

| Schedule | Frames | When can the worker plan again? |
| --- | ---: | --- |
| One frame | 1 | After readback |
| Immediate | 2 | As soon as the next frame is free |
| Six layers | 2 | When attention starts in the sixth layer from the end, or after readback if it finishes first |

For the last policy, set `FLASH_LOOKAHEAD_LAYERS=6` or pass
`qwen::Options{.lookahead_layers = 6}`. The [CUDA runner](../../src/models/qwen3/cuda.cu)
records one marker per step on the compute stream. The worker checks
it while the current frame is live. A prompt that arrives before the marker can still join
the next batch. Readback keeps its own completion event. All three policies
use the same sender operations, model kernels and dedicated copy stream.

The marker is advisory. A worker that misses a check can wake up late.
`Limits::poll_us` sets the wait after a miss. Zero yields between checks.
Requests and cancellation can wake the worker. A positive value gives
other CPU work a chance to run.

## What does overlap buy?

On Qwen3-0.6B, each row below pools six passes over all 1,319 GSM8K
questions with continuous refill. CPU work includes the local Python
client and its workers. Each p95 is the median of six per-pass p95s.

| Worker wait | Plan | Correct/s | CPU µs/token | First p95, ms | Refill p95, ms | Finish p95, ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Active | One frame | 127.99 | 36.15 | 7.25 | 4.62 | 406 |
| Active | Immediate | 130.83 | 36.75 | 7.04 | 6.64 | 398 |
| Active | Six layers | 129.51 | 36.97 | 12.51 | 4.66 | 404 |
| 500 µs | One frame | 107.72 | 7.98 | 14.38 | 5.51 | 483 |
| 500 µs | Immediate | 129.34 | 6.97 | 10.51 | 6.83 | 402 |
| 500 µs | Six layers | 128.10 | 6.62 | 13.94 | 4.76 | 407 |

Two frames let GPU execution cover some of the time the CPU spends
away. At 500 µs, immediate planning kept 98.9% of its active-polling
answer rate with 81% less CPU time per output token. The gain measures
a change in overlap. For the cost of expressing the overlap with
`stdexec`, see the separate [sender and FIFO control](../host-20261215/README.md#how-much-does-the-sender-window-cost).

## Why can the median improve and p95 get worse?

With a 50 µs wait on 0.6B, late planning lowered first-token p50 from
6.10 to 4.20 ms. Refill p95 fell from 6.67 to 4.63 ms. But first-token
p95 across all requests rose from 7.16 to 12.96 ms.

The first 64 requests arrive together. They make up **4.85%** of the
pass. A few slow refills can put the 95th percentile inside that initial
burst. Which percentile changes depends on the actual arrival pattern.
At 140 scheduled requests/s, first-token p95 fell from 5.79 to 5.06 ms
on the same model with the same change in planning.

To inspect this directly, [generate the offline viewer](../README.md#explore-the-data-offline)
and open `flash-exec-h100.html#planning`. Choose **50 µs** and drag the
percentile from 90 to 99. Change the request group to the initial 64 or
the 1,255 refills. Under timed arrivals, switch between time before and
after dispatch. Each point uses the timestamps of individual requests.

## Does this carry over to other models?

The following runs keep the 50 µs wait for Flash Exec. Each comparison
uses the same card and CPU affinity for all the rows within a workload.
Continuous and timed series ran separately on H100 80 GB GPUs. The
timed clock starts at scheduled arrival and includes waiting for one
of 64 client permits.

| 64 clients | Correct/s | First p50, ms | First p95, ms | Refill p95, ms | Finish p95, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.6B · Immediate | 129.44 | 6.10 | 7.16 | 6.67 | 398 |
| 0.6B · Six layers | 128.58 | 4.20 | 12.96 | 4.63 | 407 |
| 0.6B · vLLM | 98.04 | 8.04 | 12.07 | 10.68 | 518 |
| 0.6B · SGLang | 91.65 | 8.44 | 11.12 | 10.01 | 572 |
| 1.7B · Immediate | 96.31 | 9.01 | 24.10 | 9.98 | 837 |
| 1.7B · Six layers | 96.54 | 6.18 | 12.71 | 7.05 | 839 |
| 1.7B · vLLM | 81.17 | 10.18 | 14.75 | 12.91 | 966 |
| 1.7B · SGLang | 78.81 | 10.74 | 13.70 | 12.41 | 1,039 |
| 4B · Immediate | 69.92 | 16.23 | 31.42 | 19.56 | 1,411 |
| 4B · Six layers | 70.28 | 11.09 | 18.67 | 14.24 | 1,414 |
| 4B · vLLM | 63.99 | 17.73 | 25.31 | 21.11 | 1,573 |
| 4B · SGLang | 61.98 | 17.62 | 23.53 | 20.67 | 1,621 |

The throughput advantage of overlap over one frame narrows as the GPU
step grows. With a 500 µs wait, immediate planning improved the 1.7B
answer rate from 87.18 to 96.35 (+10.5%) and 4B from 65.92 to 69.82
(+5.9%). With active polling, one frame reached 70.40 on 4B and
immediate planning reached 70.01.

**Timed arrivals.** Each cell gives first-token p95 in ms. The clients
replay the same seeded schedule within each row. These are three
different offered loads.

| Qwen3 | Requests/s | Immediate | Six layers | vLLM | SGLang |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.6B | 140 | 5.79 | 5.06 | 10.66 | 9.30 |
| 1.7B | 90 | 9.09 | 6.96 | 13.16 | 12.23 |
| 4B | 55 | 17.07 | 13.33 | 20.98 | 20.90 |

At 55 requests/s, 4B completed about 47.5 correct answers/s across
all four rows. The two Flash Exec schedules finished at similar times,
with p95 of 1.31 and 1.32 seconds. At 90 requests/s
on 1.7B, delayed planning reduced first-token p95 and the answer rate
fell from 60.89 to 59.84.

All three engines use the same BF16 checkpoint per model, greedy
decoding without thinking, incremental output, no prefix cache and a
512-token cap. Scores vary with batch shape, rounding and engine
configuration. For example, at 64 continuous clients on 1.7B with
a 50 µs wait, the two Flash Exec policies scored 938 and 941. vLLM
scored 900–902 and SGLang 934–936. See the [per-question grades](outcomes.tsv)
and [complete tables](tables.md) for the score ranges, output rates
and tail latency. The engine comparisons include differences in CUDA
kernels, graph coverage and host work.

The [reproduction notes](reproduce.md) give the graph settings, process
orders, versions and measurement boundaries. The benchmark times
tokenized requests through delivery to a local client. HTTP, model
setup, warmup, tokenization and grading fall outside the measurements.
