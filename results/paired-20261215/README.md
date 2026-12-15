# Can two verification positions share KV reads?

On Qwen3.5-0.8B, one speculative step checks the current token and a
draft. Their attention queries need almost the same prefix. Reading it
once for both positions raised goodput from **64.35 to 70.66 correct
answers/s** with 64 continuous clients on one H100. Giving arriving
prompts a short window to join a batch raised it to **81.03**.

A different question matters when the server can keep up. At 55 scheduled
requests/s, three engines delivered about 28 correct answers/s. Their
p95 times to complete a reply ranged from **0.51 to 2.09 seconds**.
This comparison also has a score difference. At 64 clients the peer
engines answered more questions correctly in every measured pass.

[All 37 configurations](tables.md) · [Commands and process order](reproduce.md) ·
[Per-question outcomes](outcomes.tsv) · [CSV](summary.csv)

## Separate the kernel from the schedule

Each cell gives correct answers/s over all 1,319 GSM8K questions, three
passes per process and two opposite process orders. Columns are
independent runs with continuous refill. All four rows use the same
full-vocabulary draft, two frames and early readback.

| Attention | New prompt policy | 8 clients | 32 clients | 64 clients |
| --- | --- | ---: | ---: | ---: |
| Separate | Immediate | 18.31 | 45.41 | 64.35 |
| Paired | Immediate | 21.74 | 52.29 | 70.66 |
| Separate | Up to four decode steps | 18.10 | 48.93 | 73.43 |
| Paired | Up to four decode steps | 21.60 | 56.21 | 81.03 |

The [Hopper kernel](../../src/models/qwen35/paired.cuh) combines two
positions and four sibling query heads for each KV head. A block loads
a 128-token prefix tile and reuses it for eight queries, with a separate
causal cutoff for each position. Partial sums borrow the idle logits
buffer. The [standalone check](../../tests/paired_attention.cu) compares
against a double-precision reference through 8,192 positions.

The [worker](../../src/engine/engine.cpp) can collect prompts while
existing decodes continue. At eight clients the extra wait raised first
token p95 from 6.89 to 11.78 ms with little change to throughput.
At 32 clients it raised p95 from 8.39 to 17.71 ms and throughput from
52.29 to 56.21 correct/s. See the [launch counters](../refill-20261215/README.md)
for the effect on prompt batches.

The [sender join](../../src/engine/verification.hpp) publishes accepted
IDs as soon as readback finishes and keeps the frame until the device
update also finishes. This policy is common to all four rows. The kernel
comparison changes CUDA work. The scheduling comparison changes which
requests share it. For the cost of composing a frame with `stdexec`,
see the [same-kernel control](../host-20261215/README.md#how-much-does-the-sender-window-cost).

## Compare whole engines

**64 continuous clients.** Hits are the strict answer count per pass.
The table reports pooled rates and the median of six per-pass p95s.
CPU time includes the client and worker processes. The first three
rows use one draft token. The remaining rows use four and five.

| Configuration | Hits / 1,319 | Correct/s | Output tokens/s | First p95, ms | Finish p95, ms | CPU µs/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flash Exec · immediate | 675 | 70.66 | 28,125 | 25.08 | 1,048 | 40.09 |
| Flash Exec · delay 4 | 674 | 81.03 | 32,308 | 26.34 | 900 | 34.94 |
| Flash Exec · delay 4, short draft projection | 674 | 84.81 | 33,811 | 25.14 | 863 | 33.06 |
| vLLM 0.34.0 | 683–698 | 36.14 | 14,102 | 85.63 | 2,036 | 83.07 |
| SGLang 1.0.0 | 687–691 | 31.55 | 12,277 | 52.63 | 2,224 | 95.74 |

With immediate admission, changing attention at 64 clients gained 36
correct answers and lost 39 per pass. First-token p95 rose from 12.69
to 25.08 ms, even as replies finished faster. Different BF16 reductions,
batch shapes and draft choices can change later greedy decisions. The
short projection scores just the first 32,768 draft entries. The target
still checks all 248,320 entries. It gave the same strict hit set as
the full draft with delay four at 64 clients on this workload.

All engines streamed token IDs to a local Python client with prefix
caching disabled. A request could receive multiple tokens together.
At 64 clients, distinct delivery timestamps per output token were 100%
for Flash Exec, 28.6% for vLLM and 29.8% for SGLang. Same-time tokens
contribute zero gaps. Compare [token gap p95](tables.md#64-clients)
alongside completion time. These measurements include sampling, transfer
and client delivery. They exclude HTTP, loading, tokenization and grading.

## When requests arrive over time

The same seeded trace drives each row at a given rate, with up to 64
client requests in flight. Clocks start at scheduled arrival. This
includes any wait for a client permit. Each trace runs through its final
reply. Peers use four draft tokens here.

| At 55 requests/s | Correct/s | First p95, ms | Finish p95, ms |
| --- | ---: | ---: | ---: |
| Flash Exec · immediate | 27.97 | 7.06 | 513 |
| Flash Exec · delay 4 | 27.96 | 13.88 | 497 |
| vLLM | 27.90 | 69.72 | 1,262 |
| SGLang | 27.94 | 367.05 | 2,089 |

**Why can waiting improve first-token time?** At 130 requests/s, a
client can spend more time waiting to submit than the engine spends
generating the first token. Grouping more prompts can free client permits
sooner. At 150 requests/s there is still a substantial queue. These
higher rates compare Flash Exec policies only.

| Arrivals/s | Paired attention | Dispatch p95, ms | After dispatch p95, ms | First p95, ms | Finish p95, ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 130 | Immediate | 93.71 | 8.53 | 100.64 | 920 |
| 130 | Delay 4 | 1.10 | 18.55 | 19.81 | 723 |
| 150 | Immediate | 480.66 | 8.78 | 487.25 | 1,155 |
| 150 | Delay 4 | 79.81 | 20.46 | 94.83 | 831 |

Percentiles come from the paired timestamps of each request. Different
requests can set the p95 in each column. The [complete tables](tables.md)
include the lighter 25 requests/s trace and the separate-attention controls.
