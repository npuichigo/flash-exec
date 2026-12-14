# One lifetime per arrival

The C++ [online benchmark](../../../benchmarks/arrivals.hpp) compares two ways to submit a request on arrival. The composed path uses `schedule_at | let_value(generate) | then(reply)`. The callback control starts a separate reply operation from the same timer. That control joins its timers before joining the replies. Both use stdexec, the same worker and identical CUDA kernels.

## A measurable host benefit

Each request needs **one fewer C++ allocation** in the composed path for this workload. The saving was the same at 64, 1,024 and 4,096 requests over six measured rounds per size. The reduction in requested bytes depends on the toolchain and capture sizes.

| Linux release build, 4,096 requests | Callback | Composed | Saved per request |
| --- | ---: | ---: | ---: |
| Calls to C++ allocation functions, both builds | 16,450 | 12,354 | 1 |
| Cumulative bytes requested, Clang 23 | 2,609,152 | 1,822,720 | 192 |
| Cumulative bytes requested, GCC 12 | 2,674,688 | 1,855,488 | 200 |

[bench-allocations](../../../benchmarks/allocations.cpp) uses a deterministic CPU model to isolate host behavior. Both paths allocate the prompt, reply and queue entries. The executable counts calls to the ordinary and aligned global C++ allocation functions on all threads, including timers and result handling. It excludes GPU allocations. These builds include space for the queued cancellation callbacks. Each path now requests 72 more bytes per arrival than the earlier polling implementation with these two compilers. These totals cannot establish a peak memory reduction or a throughput improvement. Pooling operations or using another scope implementation can change the result.

## What happens on an H100

One H100, Qwen3.5-0.8B BF16, one full-vocabulary MTP draft, greedy decoding, natural stop IDs and eight slots. The 16-request [trace](../../../benchmarks/arrivals.us) uses the [same prompts](../../../benchmarks/qwen35.ids) each round. Eight long prompts arrive over 86.5 ms, followed by eight capital questions. The cap is 128 tokens. The client starts each operation independently of earlier completions.

In the final 32 pairs the first prompt reached its first token in a median 3.61 ms, before the second arrived at 16 ms. The ninth arrived with all slots busy and waited 36.83 ms for admission. The last arrived alone at 523 ms and got its first token in 2.59 ms. All 512 paired replies matched by hash.

| Time to first token in ms | Composed p50 | Callback p50 | Composed p95 | Callback p95 |
| --- | ---: | ---: | ---: | ---: |
| 16 staggered requests | 3.94 | 3.96 | 42.17 | 42.14 |
| 12 requests/s | 6.50 | 6.45 | 8.51 | 8.52 |
| 24 requests/s | 7.39 | 7.29 | 71.35 | 71.67 |
| 36 requests/s | 381.65 | 387.38 | 581.74 | 590.54 |

The rate sweep uses the first 96 GSM8K test questions with a 512-token cap. We rescaled a single sequence of exponential gaps to each rate and alternated path order for six pairs per rate. Every run scored 44 of 96 strictly correct. Zero, twelve and four of 576 paired outputs differed in token IDs at 12, 24 and 36 requests/s respectively. Arrival timing can change batch membership. This is a finite load test. At 36 requests/s, median dispatch-to-admission time was 376 ms on the composed path. The results do not establish a latency winner.

## Reproduce and inspect

Follow the [replay guide](../../../benchmarks/replay.md). The paired replay warms up with two pairs before recording. Fresh shapes can still incur graph capture. Use the `due_us` values from the first composed round of each CSV to reuse the exact schedule. The rate sweep predates one additional check for missing replies in the client. The 16-request trace and both allocation tests were repeated with the check enabled.

```sh
python3 results/async-20261214/online/summary.py
python3 results/async-20261214/online/summary.py --extract paired.jsonl my-run.csv
```

The CSVs retain timestamps in microseconds, slot IDs, lengths and digests of the generated ID lists. The summary checks pairing and timestamp order. It computes percentiles across all arrivals, including queueing, with inclusive linear interpolation. The prefill column measures time from admission through first delivery and includes any device-side waiting. The digests support consistency checks. Grading requires the original output IDs.
