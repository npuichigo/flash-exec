# When should the engine plan the next batch?

Two requests finish. Their slots can go to waiting prompts. If the
worker has already sent the next batch to the GPU, those prompts wait
an extra step. If the worker always waits for every token ID before
planning, the GPU can sit idle between steps.

On Qwen3-0.6B with 64 clients, **two frames delivered 21% more correct
answers per second than one** when a missed readback check let the worker wait
up to 500 µs. With active polling, the same change gained 2%. Moving
the planning point closer to the end of the current batch cut the
typical wait for a new prompt, with a catch near the 95th percentile.

[All 54 configurations](tables.md) · [Run order and commands](reproduce.md) ·
[427,356 first-token times](outcomes.tsv) · [Summary CSV](summary.csv)

These runs use [FlashInfer 0.7.7](reproduce.md). They replace the
[original measurements](https://github.com/npuichigo/flash-exec/tree/12da772/results/planning-20261215)
after a [prefill correctness fix](../async-20261214/diagnostics/attention.md).
We decoded and graded the saved output tokens again for all 324 passes.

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
| Active | One frame | 126.81 | 36.19 | 10.30 | 4.62 | 407 |
| Active | Immediate | 129.74 | 37.23 | 9.57 | 6.68 | 400 |
| Active | Six layers | 129.61 | 35.93 | 11.98 | 4.62 | 404 |
| 500 µs | One frame | 108.03 | 8.51 | 14.50 | 5.50 | 480 |
| 500 µs | Immediate | 130.57 | 7.19 | 7.28 | 6.80 | 398 |
| 500 µs | Six layers | 128.27 | 7.50 | 14.65 | 4.78 | 406 |

Two frames let GPU execution cover some of the time the CPU spends
away. With immediate planning the worker could wait up to 500 µs
and spend 81% less CPU time per token than with active polling.
The two answer rates were within 1% of each other. The gain from
adding a second frame measures a change in overlap. For the cost of
expressing it with `stdexec`, see the separate [sender and FIFO control](../host-20261215/README.md#how-much-does-the-sender-window-cost).

## Why can the median improve and p95 get worse?

With a 50 µs wait on 0.6B, late planning lowered first-token p50 from
6.14 to 4.22 ms. Refill p95 fell from 6.68 to 4.69 ms. But first-token
p95 across all requests rose from 7.09 to 13.34 ms.

The first 64 requests arrive together. They make up **4.85%** of the
pass. A few slow refills can put the 95th percentile inside that initial
burst. Which percentile changes depends on the actual arrival pattern.
At 140 scheduled requests/s, first-token p95 fell from 5.75 to 5.06 ms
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
| 0.6B · Immediate | 130.57 | 6.14 | 7.09 | 6.68 | 398 |
| 0.6B · Six layers | 128.65 | 4.22 | 13.34 | 4.69 | 404 |
| 0.6B · vLLM | 97.66 | 7.92 | 12.80 | 10.74 | 516 |
| 0.6B · SGLang | 93.73 | 8.38 | 10.96 | 9.88 | 564 |
| 1.7B · Immediate | 96.46 | 9.03 | 25.83 | 10.00 | 838 |
| 1.7B · Six layers | 96.54 | 6.20 | 13.32 | 7.04 | 839 |
| 1.7B · vLLM | 81.77 | 10.17 | 14.86 | 13.41 | 961 |
| 1.7B · SGLang | 78.90 | 10.73 | 13.75 | 12.36 | 1,038 |
| 4B · Immediate | 69.91 | 16.23 | 22.64 | 19.56 | 1,403 |
| 4B · Six layers | 70.32 | 11.09 | 21.92 | 14.23 | 1,414 |
| 4B · vLLM | 64.50 | 17.48 | 24.21 | 20.41 | 1,551 |
| 4B · SGLang | 62.02 | 17.94 | 22.48 | 20.33 | 1,610 |

The throughput advantage of overlap over one frame narrows as the GPU
step grows. With a 500 µs wait, immediate planning improved the 1.7B
answer rate from 87.48 to 96.45 (+10.3%) and 4B from 65.82 to 69.81 (+6.1%).
With active polling, one frame reached 70.41 on 4B and immediate planning
reached 70.00.

**Timed arrivals.** Each cell gives first-token p95 in ms. The clients
replay the same seeded schedule within each row. These are three
different offered loads.

| Qwen3 | Requests/s | Immediate | Six layers | vLLM | SGLang |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.6B | 140 | 5.75 | 5.06 | 44.94 | 9.27 |
| 1.7B | 90 | 9.15 | 7.03 | 11.98 | 11.91 |
| 4B | 55 | 17.16 | 13.08 | 20.37 | 20.30 |

The 44.94 ms vLLM result varies widely. Per-pass p95 ranged from 8.39
to 125.01 ms. In three passes, the p95 wait before dispatch exceeded
67 ms. Measured from dispatch to the first token, the median of
the six p95s was 12.00 ms. The end-to-end ratio at this load depends
heavily on when the client can submit a request.

At 90 requests/s on 1.7B, the six-layer policy reduced first-token
p95 from 9.15 to 7.03 ms at similar answer rates (60.29 and 60.15).
At 55 requests/s on 4B, both Flash Exec policies delivered
47.52 correct answers/s.

All three engines use the same BF16 checkpoint per model, greedy
decoding without thinking, incremental output, no prefix cache and a
512-token cap. Scores vary with batch shape, rounding and engine
configuration. For example, at 64 continuous clients on 1.7B with
a 50 µs wait, the two Flash Exec policies scored 938 and 941. vLLM
scored 900–903 and SGLang 934–936. See the [per-question grades](outcomes.tsv)
and [complete tables](tables.md) for the score ranges, output rates
and tail latency. The engine comparisons include differences in CUDA
kernels, graph coverage and host work.

The [reproduction notes](reproduce.md) give the graph settings, process
orders, versions and measurement boundaries. The benchmark times
tokenized requests through delivery to a local client. HTTP, model
setup, warmup, tokenization and grading fall outside the measurements.
