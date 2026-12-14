# How much of the serving gain comes from overlap?

This earlier study uses the engines’ original graph settings. See the
[follow-up](../overhead-20261214/README.md) for tuned baselines, the
updated Flash Exec attention path and a breakdown of GPU activity.

On one H100 with Qwen3-0.6B and 64 continuous clients, Flash Exec
delivered **115.44 correct answers/s**, vLLM 65.00 and SGLang 54.93.
That is **1.78× vLLM** and **2.10× SGLang** for this workload. The advantage
over vLLM shrank to **1.09×** on 4B. With fewer arrivals all three
engines could largely keep up.

Holding the rest of Flash Exec fixed gives a smaller effect. Allowing
the next GPU step to start before delivery of the current token improved
0.6B throughput by **2.8%** in the readback experiment. Replacing the
sender window with a hand-written FIFO [barely moved the clock](../async-20261214/pipeline/README.md).
The larger cross-engine comparison includes kernels, batching, graph
replay, scheduling and the cost of moving tokens to the client. It
cannot isolate a speedup from stdexec.

[Reproduce](reproduce.md) · [Per-pass reports](reports/) · [All comparisons](summary.csv) · [Per-question outcomes](outcomes.tsv) · [First differing tokens](prefixes.json)

## Six passes at 64 clients

Each pass sends all 1,319 GSM8K test questions to one resident engine.
The same Python client submits token IDs and times incremental responses.
Greedy BF16 generation stops at EOS or 512 tokens. Thinking and prefix
caching are off. Timing includes the client and engine process boundaries.
It excludes HTTP, text tokenization, loading, warmup and grading.

Each engine has 128 slots, a 2,048-token context and 8,192 input rows
per step. Each client takes a new question immediately after its reply.
For each model, we ran the three engines in one order (A), then in
reverse (B). Each process warmed up and ran three full passes. A and B
give correct answers/s. The pooled rate divides all six passes' strict
hits by total wall time. Latencies are means of the six per-pass p95s
in milliseconds.

| Qwen3 | Engine | A | B | Pooled | Output tokens/s | First p95 | Full p95 | Correct / 1,319 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6B | Flash Exec | 115.16 | 115.72 | **115.44** | 27,423 | 11.74 | 457 | 659–674 |
|  | vLLM | 65.14 | 64.86 | **65.00** | 15,349 | 36.53 | 822 | 658–674 |
|  | SGLang | 53.10 | 56.88 | **54.93** | 13,121 | 21.54 | 1,014 | 668 |
| 1.7B | Flash Exec | 91.73 | 91.94 | **91.84** | 19,938 | 14.06 | 884 | 938 |
|  | vLLM | 71.10 | 64.83 | **67.82** | 15,216 | 34.53 | 1,191 | 900–902 |
|  | SGLang | 62.25 | 62.68 | **62.47** | 13,588 | 18.88 | 1,320 | 929–931 |
| 4B | Flash Exec | 67.73 | 67.93 | **67.83** | 11,266 | 25.00 | 1,452 | 1,192–1,194 |
|  | vLLM | 62.68 | 61.60 | **62.13** | 10,346 | 36.38 | 1,621 | 1,198–1,206 |
|  | SGLang | 52.00 | 51.47 | **51.73** | 8,607 | 19.56 | 1,995 | 1,200–1,202 |

The throughput lead held in both orders on all three models. On 4B
both baselines answered more questions correctly per pass, and SGLang
delivered the first token sooner. The 0.6B score ranges overlap. See
[0.6B](reports/qwen3-0.6b/release/), [1.7B](reports/qwen3-1.7b/release/)
and [4B](reports/qwen3-4b/release/) for every pass. These are the
`release` rows in the summary.

## Same questions, different loads

The earlier `scale` series ran three passes per point. The table shows
correct answers/s at four client counts with the same capacity and
scoring rules as above.

| Qwen3 | Clients | Flash Exec | vLLM | SGLang |
| --- | ---: | ---: | ---: | ---: |
| 0.6B | 8 | 22.51 | 18.54 | 17.23 |
| 0.6B | 32 | 71.90 | 49.25 | 41.44 |
| 0.6B | 64 | 113.61 | 66.23 | 56.84 |
| 0.6B | 128 | 149.02 | 79.44 | 77.57 |
| 1.7B | 8 | 16.26 | 14.54 | 13.96 |
| 1.7B | 32 | 55.53 | 42.80 | 38.94 |
| 1.7B | 64 | 91.03 | 68.51 | 58.36 |
| 1.7B | 128 | 126.06 | 84.22 | 80.76 |
| 4B | 8 | 11.82 | 11.04 | 10.35 |
| 4B | 32 | 40.18 | 37.47 | 31.98 |
| 4B | 64 | 67.65 | 62.82 | 51.83 |
| 4B | 128 | 99.03 | 89.67 | 74.27 |

### Token throughput and scores at 64 clients

First-token times are the mean of each pass's p95, measured from client
submission. The counts give the range across the three passes.

| Model | Engine | Output tokens/s | First token p95 (ms) | Correct / 1,319 |
| --- | --- | ---: | ---: | ---: |
| 0.6B | Flash Exec | 26,960 | 12.62 | 672 |
| | vLLM | 15,726 | 32.36 | 663–668 |
| | SGLang | 13,579 | 19.21 | 668 |
| 1.7B | Flash Exec | 19,764 | 18.24 | 938 |
| | vLLM | 15,361 | 35.91 | 901–903 |
| | SGLang | 12,672 | 23.22 | 931 |
| 4B | Flash Exec | 11,239 | 24.52 | 1,192 |
| | vLLM | 10,461 | 45.39 | 1,198–1,204 |
| | SGLang | 8,625 | 24.37 | 1,200 |

In a separate 64-client series with two process orders and six passes,
the 0.6B rates were 111.65, 56.13 and 55.94. The same engine columns on 4B gave
67.37, 60.05 and 50.90. In particular, vLLM varied from 56.13 to 66.23
on 0.6B across these earlier series. The first table here uses the
six-pass check for all three engines.
With a requested stream interval of eight tokens, the 0.6B rates were
112.71, 55.68 and 54.66. See the [offline batches](../offline-20261214/README.md)
for a workload where vLLM and Flash Exec are much closer.

## When requests arrive independently

We replayed exponential gaps rescaled to the stated mean arrival rate.
A fixed client pool can run out of free clients. Time to first token
starts at the **scheduled arrival** and includes that wait. Each entry
shows **correct answers/s · p95 first token in ms** on Qwen3-0.6B.

| Requests/s | Clients | Flash Exec | vLLM | SGLang |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 64 | 24.96 · 6 | 24.99 · 22 | 24.83 · 16 |
| 100 | 64 | 49.22 · 7 | 48.67 · 33 | 48.71 · 182 |
| 160 | 64 | 77.13 · 8 | 65.19 · 1,273 | 59.77 · 2,147 |
| 220 | 64 | 103.07 · 22 | 59.86 · 4,083 | 61.26 · 4,010 |
| 100 | 128 | 49.30 · 7 | 48.41 · 21 | 48.22 · 15 |
| 160 | 128 | 78.43 · 8 | 72.09 · 331 | 73.23 · 138 |
| 220 | 128 | 103.62 · 9 | 68.49 · 2,784 | 76.49 · 1,840 |

At 160 requests/s and 64 clients the p95 delay **before dispatch** was
1 ms, 1,255 ms and 2,136 ms respectively. Increasing the pool to 128
lowered those delays to 1, 303 and 125 ms. Most of the large first-token
numbers come from waiting for a free client. These finite traces include
the time to drain the last requests. They do not establish a sustainable
rate or a service-level guarantee.

## What changes inside Flash Exec?

The [readback controls](reports/qwen3-0.6b/readback/) keep GPU token
feedback, CUDA Graphs and the same kernels in all four cases. A depth of
two lets the engine launch one dependent step while the host waits for
the previous token. Both copy policies use pinned host memory and
asynchronous transfers. Each row combines two process orders and six
passes at 64 clients.

| Model | Copy stream | Depth | Correct/s | First token p95 (ms) | Complete answer p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.6B | Compute | 1 | 110.29 | 10.0 | 480 |
| | Compute | 2 | 113.32 | 12.5 | 464 |
| | Dedicated | 1 | 109.50 | 10.2 | 484 |
| | Dedicated | 2 | 112.56 | 12.7 | 470 |
| 4B | Compute | 1 | 66.85 | 20.0 | 1,481 |
| | Compute | 2 | 67.48 | 24.9 | 1,455 |
| | Dedicated | 1 | 66.96 | 20.1 | 1,481 |
| | Dedicated | 2 | 67.66 | 25.1 | 1,452 |

Two frames reduced time to a complete answer while increasing first-token
latency. There was no consistent throughput win for a dedicated copy
stream here. On a fixed 8 × 128 batch, it [saved about 1 ms](../async-20261214/pipeline/README.md).
The two workloads have different admission and stopping behavior.

Three more controls help interpret the result.

* **Graph replay.** With two frames, graph replay raised correct answers/s
  from 101.27 to 112.71 on 0.6B and 62.28 to 67.31 on 4B. The one-frame
  controls in this series reached 107.97 and 66.41.
* **Operator path.** Directly enqueueing forward operators gave 113.37
  and 67.46. This still uses the same request and frame senders. The
  [paired FIFO comparison](../async-20261214/pipeline/README.md) isolates
  the outer frame window.
* **Client.** Replacing the Python adapter with a C++ replay moved
  112.77 to 113.47 on 0.6B and 67.42 to 68.13 on 4B. Python delivery
  adds little to the measured Flash Exec run time. The native
  client saw the first token sooner, 8.2 versus 13.5 ms at p95 on 0.6B.

## Qwen3.5-0.8B and multi-token prediction

### What happens as the number of clients grows?

Each engine has room for **64 requests and 8,192 input rows**. Each
cell gives correct answers/s over three passes. AR is ordinary decoding.
K is the number of draft tokens per verification. We chose K=6 for vLLM
and K=5 for SGLang from the separate eight-slot experiment below. The
short projection limits the draft to 32,768 entries. Both Flash Exec
variants verify with all 248,320 entries.

| Engine | Draft | 8 clients | 32 clients | 64 clients |
| --- | --- | ---: | ---: | ---: |
| Flash Exec | AR | 11.27 | 27.96 | 38.21 |
| | K=1 | **15.88** | **35.18** | **47.71** |
| | K=1, short | 17.04 | 37.32 | 49.13 |
| vLLM | AR | 9.28 | 16.69 | 19.50 |
| | K=1 | 11.16 | 20.29 | 25.83 |
| | K=6 | 14.44 | 31.17 | 29.85 |
| SGLang | AR | 9.14 | 20.30 | 24.55 |
| | K=1 | 9.87 | 20.43 | 25.54 |
| | K=5 | 12.73 | 23.77 | 30.31 |

At [eight clients](reports/qwen3.5-0.8b/load-8/), one full-vocabulary
draft gave Flash Exec 10% more correct answers/s than vLLM with six.
vLLM had a lower p95 for complete answers (603 vs 619 ms) and a higher
score (680–697 vs 674–675). Flash Exec delivered the first token sooner
(13 vs 44 ms at p95). With the smaller budget below, vLLM achieved
11.23 correct/s at K=6. The warmup, process order and trial schedule
also changed, so the difference cannot be attributed to capacity alone.

At [64 clients](reports/qwen3.5-0.8b/load-64/), the same Flash Exec
configuration scored 680 each pass. vLLM with six drafts scored 684–693
and SGLang with five scored 687–693. The corresponding p95s for a whole
answer were 1.49, 2.37 and 2.34 seconds. The short projection improved
throughput further, with 676–678 correct. It can reduce draft acceptance
on other inputs.

### Choosing the draft length at each load

The best draft length depends on the workload. In a separate series
we kept the larger budget, tested more full-vocabulary lengths at
each load and repeated the Flash Exec case. Each entry is correct
answers/s across three passes in one process. K counts draft tokens.

| Engine | K | 8 clients | 32 clients | 64 clients |
| --- | ---: | ---: | ---: | ---: |
| Flash Exec | 1 | 15.85 | 35.07 | 47.99 |
| vLLM | 2 | 11.87 | 23.07 | 28.68 |
|  | 4 | 13.80 | 26.80 | 32.96 |
|  | 6 | 13.43 | 26.26 | 28.93 |
|  | 8 | 13.08 | 25.62 | 23.81 |
|  | 10 | 11.64 | 24.40 | 22.71 |
| SGLang | 2 | 10.67 | 20.54 | 28.31 |
|  | 4 | 12.18 | 22.43 | 29.36 |
|  | 5 | 11.67 | 22.27 | 29.59 |
|  | 6 | 11.65 | 21.62 | 28.24 |
|  | 8 | 10.72 | 21.40 | 27.17 |

At [64 clients](reports/qwen3.5-0.8b/tune-64/) the faster vLLM
configuration used **four** drafts. This narrowed the lead to
**1.46×** (47.99 versus 32.96). Flash Exec scored 680 each time,
vLLM scored 680–683, and SGLang with five drafts scored 686–691.
The fastest answer rate and highest score occurred at different
settings.

There is substantial variation between series. At 32 clients, vLLM
with six drafts reached 31.17 correct/s in the load sweep and 26.26
here. At eight clients it reached 14.44 and 13.43. Comparisons that
use only the slower run overstate the lead. This grid covers a subset
of lengths. It cannot establish an optimum.

### Eight slots and 1,024 input rows

With eight clients and eight slots, one verified draft token took Flash
Exec from 11.22 to 15.80 correct answers/s in a matched process series.
Delaying readback until after the next draft gave 15.76. Always launching
ahead gave 15.62. Most of the change here comes from fewer target passes.
On [short replies](../async-20261214/verification/README.md), the earlier
copy and stop check can also prevent a wasted launch.

| Eight continuous clients | Flash Exec | vLLM | SGLang |
| --- | ---: | ---: | ---: |
| No draft, correct/s | 11.27 | 6.96 | 9.21 |
| One draft, correct/s | 15.73 | 7.84 | 8.49 |
| Best tested full-vocabulary draft length | 1 | 6 | 5 |
| At that length, correct/s | 15.92 | 11.23 | 11.43 |
| At that length, output tokens/s | 6,337 | 4,344 | 4,430 |
| At that length, correct / 1,319 | 674–677 | 691–692 | 693 |

The baselines answered more questions correctly at their best tested
draft lengths. Each rate pools two continuous passes. We also measured
three-token drafts on each baseline with and without scheduling overlap.
Overlap improved vLLM from 8.73 to 9.99 and SGLang from 9.77 to 10.81.
An optional Flash Exec draft projection limited to 32,768 rows raised
15.93 to 16.92 in another paired series. Target verification still uses
all 248,320 entries. Shortlisting could hurt acceptance on other inputs.

At **16 independent arrivals/s**, Flash Exec with one draft, vLLM with
six and SGLang with five all delivered 8.20–8.32 correct answers/s.
At **26 arrivals/s** Flash Exec reached 13.27, vLLM reached 11.09 with
four drafts and 10.96 with six, and SGLang reached 11.66 with five. In the same
trace Flash Exec without drafting delivered 11.35. Its p95 time to
first token fell from 7,935 to 470 ms with drafting, almost entirely
because it could dispatch new requests sooner.

### Reuse and occupancy

The native replay compares immediate refill against waiting for an
entire group of eight to finish. With one draft, refill raised the
fraction of slot time leased from 53.4% to 99.8% and the mean active
rows per decode from 4.07 to 7.83. Correct answers/s rose from 10.48
to 16.01. The p95 time per answer also rose, from 487 to 613 ms.
The analogous Qwen3-0.6B run delivered 14.13 and 22.67 correct answers/s.
These controls measure the cost of a client-side barrier. Both baselines
also refill continuously in our main comparisons. Leased time measures
request occupancy only.

## Why 672 out of 1,319?

On the [first 64-client pass](reports/qwen3-0.6b/scale-64/flash.json),
672 replies ended with the right number, 565 with a different number
and 82 without a parseable final answer. Six reached the length cap.
That last count overlaps the other categories. Taking the last number
anywhere raised 672 to 676. The main loss was incorrect answers.
These scores apply to this prompt, checkpoint, decoding policy and
token limit.

The first two passes of the newer [six-pass check](reports/qwen3-0.6b/release/flash.a.json)
scored 659 and 672. Their first tokens matched on all 1,319 prompts.
Later IDs differed on 290 responses. Ten questions were correct only
on the first pass and 23 only on the second. At the first divergence,
an independent BF16 reference put both choices in the top five on
all 290 prompts. In 87 cases both tied at the maximum. This is consistent
with sensitivity to small logit changes. It does not identify the cause.
For [reproduction](reproduce.md), the second pass has the same complete
token matrix and SHA-256 as pass zero of the older 64-client sweep.

The [grader](../../tools/math_sweep.py) looks for a single integer-valued
number after the last `####`. It strips commas and an optional final
period and accepts the single pair of angle brackets shown in the prompt.
[Outcomes](outcomes.tsv) use `+` for correct, `-` for a different number
and `.` for a missing or malformed answer. In the summary, `changed`
counts questions whose correct/incorrect status varied across passes.

Equal totals can hide different answers. On the first pass of the
[overlap comparison](reports/qwen3.5-0.8b/overlap/), one-token MTP and
plain decoding both scored 675. Their token IDs differed on 13 questions.
Each got one question right that the other missed. At the first disagreement, ten
of those 13 pairs tied for the highest reference score.

Across engines, Qwen3.5 with one draft differed from vLLM with six on
722 responses. On 322 of those, both first differing tokens tied at
the maximum. Flash Exec solved 49 questions that vLLM missed. vLLM
solved 64 that Flash Exec missed. The [reference check](../../tools/compare_prefixes.py) scores each pair
on the same prefix using an independent BF16 eager forward pass. It
does not establish numerical equivalence or assign blame for the
final answer.
