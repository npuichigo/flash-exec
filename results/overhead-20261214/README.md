# When the model is fast, what keeps the GPU waiting?

A change to graph coverage raised vLLM's Qwen3-0.6B rate from **60.93
to 94.71 correct answers/s** on the same H100. For every 64 delivered
tokens, measured GPU activity occupied almost the same time, 2.65 and
2.64 ms. The rest of the elapsed time fell from **1.77 to 0.22 ms**.
On 4B the same change improved useful throughput by only **1.4%**.

This explains a large part of the [earlier comparison](../serving-20261214/README.md).
A second question is why Flash Exec still finished sooner once the other
engines were keeping the GPU busy.

[Reproduce](reproduce.md) · [All configurations](summary.csv) · [Individual processes](processes.csv) · [Raw reports](reports/)

## After tuning all three engines

The table gives **correct answers per second**. Each engine ran the
1,319 GSM8K questions 12 times on each of two H100s on one host. Every
run used just one GPU and 16 local CPU cores. We rotated which engine
ran first, second and third. The pooled rate divides total correct
answers by total time across all 24 passes. It includes all orders.

| Qwen3 | Engine | Card A | Card B | Pooled | Output tokens/s | First p95 (ms) | Correct / 1,319 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6B | Flash Exec | 129.80 | 129.50 | **129.65** | 30,715 | 8.99 | 666–675 |
|  | vLLM 0.34.0 | 84.92 | 97.67 | **90.84** | 21,494 | 15.85 | 659–676 |
|  | SGLang 1.0.0 | 73.67 | 91.20 | **81.50** | 19,346 | 14.44 | 658–675 |
| 1.7B | Flash Exec | 96.30 | 96.44 | **96.37** | 20,923 | 12.94 | 938 |
|  | vLLM 0.34.0 | 81.13 | 81.36 | **81.24** | 18,230 | 16.06 | 900–903 |
|  | SGLang 1.0.0 | 78.56 | 78.94 | **78.75** | 17,029 | 14.04 | 933–936 |
| 4B | Flash Exec | 69.13 | 69.49 | **69.31** | 11,513 | 28.59 | 1194 |
|  | vLLM 0.34.0 | 63.94 | 63.45 | **63.70** | 10,615 | 26.08 | 1194–1205 |
|  | SGLang 1.0.0 | 60.40 | 61.90 | **61.14** | 10,194 | 26.43 | 1191–1203 |

The same local Python client kept 64 requests in flight until the input
ran out. It received incremental token IDs from the engine. All engines
used greedy BF16, stopped at EOS or 512 tokens and had thinking and
prefix caching disabled. Timing includes refill, sampling, transfer and
client delivery. It excludes HTTP, model loading, tokenization and grading.
Each latency is the mean of the per-pass p95s.

For 0.6B and 1.7B, SGLang used mixed chunks and full prefill graphs with
64 request slots. For 4B, mixed chunks alone were faster in the settings
sweep. vLLM used the wider grid on all three sizes. Flash Exec used two
frames, mixed prompt buckets and parallel attention. These are the best
throughput settings we found in the sweep. Other shapes and hardware
may favor other settings.

The 0.6B score ranges overlap. On 1.7B, Flash Exec's higher score also
contributes to its lead in correct answers/s. On 4B, both baselines
reached higher peak scores and had lower mean first-token p95. The
[offline comparison](../offline-20261214/README.md) includes a 4B batch
where Flash Exec and vLLM effectively tied.

## How much time is outside GPU activity?

For a pass lasting `T` seconds and returning `N` tokens, the time per
64 tokens is `64000 × T / N` ms. Multiply by the fraction of the pass
with [NVML graphics or compute activity](https://docs.nvidia.com/deploy/pdf/NVML_API_Reference_Guide.pdf#page=347)
to estimate the active part. We sum durations and token counts across
passes before dividing. This is a way to compare an entire serving run
at different throughputs. The resulting time includes prefill and drain.
It does not measure a single forward pass.

### Changing graph coverage

These are separate eight-pass comparisons. The vLLM default used full
and piecewise graphs. Full prefill with 35 capture sizes through 256
tokens brought 0.6B to 79.56 correct/s. Adding 16 more sizes through
1,024 tokens brought it to 94.71. The table compares the two ends.

| Qwen3 | vLLM graph policy | Correct/s | Active % | Total ms | Active ms | Other ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.6B | Default | 60.93 | 60.0 | 4.425 | 2.653 | 1.772 |
|  | Full, 51 sizes | 94.71 | 92.2 | 2.862 | 2.640 | 0.222 |
| 1.7B | Default | 69.71 | 84.0 | 4.093 | 3.438 | 0.655 |
|  | Full, 51 sizes | 81.17 | 98.3 | 3.515 | 3.456 | 0.060 |
| 4B | Default | 63.75 | 97.8 | 6.026 | 5.895 | 0.131 |
|  | Full, 51 sizes | 64.64 | 99.4 | 5.957 | 5.924 | 0.033 |

On 0.6B, SGLang went from **57.07** correct/s by default to **65.39**
with mixed chunks, **76.78** with full prefill graphs and **88.84** with
both and 64 graph slots. Changing the work that shares a batch can also
change the GPU time per output token. On 4B, mixed chunks reached 62.01
correct/s and adding full prefill graphs brought it down to 58.68.

### When all three engines keep the GPU busy

Card B had the strongest 0.6B baseline rates in the two rotations.
Here is the same breakdown on that card, in ms per 64 delivered tokens.

| Engine | Active % | Total ms | Active ms | Other ms |
| --- | ---: | ---: | ---: | ---: |
| Flash Exec | 98.0 | 2.085 | 2.043 | 0.042 |
| vLLM 0.34.0 | 94.9 | 2.763 | 2.623 | 0.141 |
| SGLang 1.0.0 | 95.6 | 2.951 | 2.821 | 0.130 |

About **0.58 ms of the 0.68 ms** difference between vLLM and Flash Exec
was time with GPU activity. The corresponding numbers for SGLang were
**0.78 ms of 0.87 ms**. Once the gaps are small, the remaining difference
is largely in the active part. That can reflect how many rows are padded,
how the engine batches requests, kernels and their overlap. The counter
cannot distinguish those causes. It also cannot tell how many SMs are
busy. Time outside activity can include transfers, dependencies and host
delays.

### How much did run conditions matter?

The variation was largest on 0.6B. On Card A the three vLLM processes
delivered 70.10, 93.83 and 96.29 correct/s. A rough busy-core frequency
estimate was 1.86, 2.57 and 2.43 GHz. Flash Exec ranged from 129.38 to
130.18 correct/s on that card. Other work shared the host and CPU
frequency was uncontrolled. These observations do not prove causation.

Across both cards, even the slowest four-pass Flash Exec process on
0.6B delivered **129.07 correct/s**. The fastest vLLM and SGLang
processes delivered **101.74** and **91.88**. This is a check on how
much the aggregate depends on slower runs, using the six observed
processes per engine. It gives no bound on other machines.

The separate Flash Exec development comparison also reran both tuned
baselines. vLLM delivered 68.49 and SGLang 64.41 correct/s on 0.6B in
that series. Their active times per 64 tokens stayed near 2.64 and
2.84 ms, while the remaining time grew to 1.30 and 1.36 ms. The main
comparison uses fresh, balanced rotations of all three engines.

## Which Flash Exec changes helped?

Each cell gives correct answers/s over eight passes. The first three
columns build on each other. The last uses the parallel kernels with
only one outstanding frame.

| Qwen3 | Earlier build | Reuse mixed graphs | Parallel attention | One frame |
| --- | ---: | ---: | ---: | ---: |
| 0.6B | 112.82 | 125.68 | 128.54 | 126.87 |
| 1.7B | 91.62 | 94.78 | 96.39 | 96.01 |
| 4B | 67.99 | 68.78 | 69.57 | 69.00 |

The two changes together improved throughput by **13.9%** on 0.6B,
**5.2%** on 1.7B and **2.3%** on 4B.

1. [Group mixed prompt lengths](../../include/flash/paged.hpp) into a
   small number of graph shapes. Dense work can pad to the next width.
   Attention sees the actual tokens. Page allocation and output
   selection still use the real rows.
2. [Record two branches](../../src/cuda/capture.cuh) after a layer writes KV.
   Prompt attention and the decode page reduction write disjoint rows.
   The projection waits for both. In a [node trace](../async-20261214/attention/graphs/README.md)
   this saved 5.63 µs per mixed layer.

### Overlap and stdexec

A separate 0.6B test changed each engine's overlap setting. Within
Flash Exec, depth two starts the next GPU step before retiring the
current host result. vLLM and SGLang expose their own scheduler controls.
Each cell reports correct answers/s and first-token p95 in ms.

| Engine | Overlap off | Overlap on |
| --- | ---: | ---: |
| Flash Exec | 125.61 · 10.22 | 128.50 · 11.88 |
| vLLM 0.34.0 | 50.62 · 20.06 | 68.75 · 22.71 |
| SGLang 1.0.0 | 51.38 · 15.73 | 73.35 · 16.61 |

Throughput improved in all three cases. The first-token p95 also rose.
The switches control different work and host conditions can change
between processes. These differences cannot be attributed to a library.

The [sender control](../async-20261214/window/README.md) holds the
kernels and two-frame policy fixed and replaces just the connected
frame window with a direct FIFO. In 32 paired full passes, the sender
window took **0.024% more time per token** with a 95% resampling interval
of **−0.58% to +0.68%**. The comparison could not resolve a difference.
The benefit here is that the same completion protocol expresses token
delivery, asynchronous readback and the point where a slot is safe to
reuse.

## When arrivals outpace the client pool

Now clients receive a fixed trace of requests for 0.6B. Each case
includes six timed passes with the tuned graph settings and a limit of
64 clients. At low load, the offered rate limits useful throughput.

| Requests/s | Engine | Correct/s | Before dispatch p95 | After dispatch p95 | First token p95 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 100 | Flash Exec | 49.73 | 1.02 | 5.02 | 5.41 |
|  | vLLM 0.34.0 | 48.45 | 1.02 | 9.57 | 10.16 |
|  | SGLang 1.0.0 | 48.48 | 1.03 | 10.00 | 10.59 |
| 160 | Flash Exec | 77.84 | 1.00 | 5.44 | 5.88 |
|  | vLLM 0.34.0 | 75.11 | 30.90 | 10.90 | 40.48 |
|  | SGLang 1.0.0 | 75.79 | 9.72 | 10.38 | 21.52 |
| 220 | Flash Exec | 104.06 | 1.00 | 5.95 | 6.48 |
|  | vLLM 0.34.0 | 90.74 | 637.39 | 11.05 | 646.75 |
|  | SGLang 1.0.0 | 81.38 | 1,494.79 | 12.01 | 1,504.08 |

All times are in milliseconds. The first-token clock starts at the
scheduled arrival. Before dispatch includes timer jitter and waiting
for a free client. After dispatch includes any engine queueing and
delivery to the client. The three percentiles use per-request clocks.
Their tails can involve different requests, so the two parts need
not sum to the total.

At 220 requests/s, the hundreds of milliseconds in the baseline tails
were mostly spent **before dispatch**. Treating those times as an
engine latency multiplier would be misleading.

### Give the client pool more room

We ran the same 220 requests/s trace again with two different client
limits. The engines could all admit up to 128 requests. Each entry is
correct answers/s and mean first-token p95 in ms, including queueing.

| Engine | 64 clients | 128 clients |
| --- | ---: | ---: |
| Flash Exec | 104.30 · 6.45 | 104.38 · 6.43 |
| vLLM 0.34.0 | 92.87 · 482.71 | 99.17 · 31.75 |
| SGLang 1.0.0 | 89.07 · 852.14 | 47.89 · 6,695.38 |

SGLang still had 64 request slots in its full prefill graphs during
this comparison. Increasing the client count could push mixed batches
outside those captured shapes. In a separate test with 128 clients
we changed only that graph limit, in reversed process order.

| SGLang graph slots | Correct/s | Active % | Before dispatch p95 (ms) | First token p95 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 50.18 | 40.59 | 6,059.89 | 6,100.10 |
| 128 | 99.20 | 97.38 | 1.04 | 15.23 |

The 128-slot result is the appropriate SGLang reference for 128
clients here. Both vLLM and SGLang reached about 99 correct/s, close
to Flash Exec's 104.38. At that load, using 64 graph slots would
greatly overstate the gap.

These experiments use finite schedules, including startup and the
final drain. They do not establish a maximum sustainable request rate.
