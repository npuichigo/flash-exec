# How much host CPU does streaming cost?

With 64 local clients streaming Qwen3-0.6B, Flash Exec used **7.68 CPU µs per
output token** and delivered **129.44 correct GSM8K answers/s**. That is
**87% less host CPU time per token** than either vLLM or SGLang and
**38.4% and 41.0% more correct answers/s**, respectively. All
three engines had scheduling overlap enabled. Flash Exec used a
50 µs wait after an unsuccessful readback check.

The result compares the full path from prompt IDs to delivered token IDs.
We measured each engine's own overlap control separately. Even with
only one frame in flight, Flash Exec delivered 123.7 correct/s at that
wait. Queuing a second frame therefore explains only part of the lead.

[Reproduce the study](reproduce.md) · [Results by card](summary.csv) · [Launch order and results](processes.csv) · [Paired changes](contrasts.csv) · [Grades](outcomes.tsv)

## Same workload, overlap enabled

Each row pools **32 passes** on the same 1,319 questions. One H100 SXM
80 GB served each launch, with 16 local CPU cores available. Each of
two cards ran four rounds in different orders. Each round used a fresh
process per configuration, two warmups and four timed passes. Timing
includes prefill, greedy BF16 generation, streaming and request refill.
It excludes model loading, tokenization, grading and HTTP. All engines
stopped at EOS or 512 tokens with thinking and prefix caching disabled.

| Engine and wait | CPU µs/token | Mean cores | Correct/s | Tokens/s | Correct per pass | First p95 (ms) | Full p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flash Exec · 50 µs | 7.68 | 0.236 | 129.44 | 30,705 | 660–686 | 9.43 | 402.23 |
| Flash Exec · active | 36.86 | 1.135 | 129.90 | 30,779 | 667–676 | 8.91 | 401.00 |
| vLLM 0.34.0 | 61.07 | 1.351 | 93.50 | 22,126 | 660–676 | 17.51 | 562.48 |
| SGLang 1.0.0 | 60.47 | 1.317 | 91.83 | 21,773 | 661–685 | 11.90 | 572.00 |

The four rows averaged 119.7–120.7 output IDs per reply.
Strict accuracy ranged from 50.6% to 51.0% across the four pooled
results. The same prompt IDs can produce different answers in BF16.
We grade every response, including answers truncated at 512 tokens.

The first two rows use the same Flash Exec build and two frames.
Active polling is the default. The timed wait reduced CPU work per
token by **79.2%** and changed throughput by **−0.35%**.
Mean first-token p95 rose from 8.91 to 9.43 ms, a change of
+5.8% with a paired 95% interval of −2.5% to +15.2%.
Measured per correct answer, the 50 µs configuration used 1.82 ms of
CPU time, versus 14.45 ms for vLLM and 14.34 ms for SGLang.

The [client](../../tools/math_sweep.py) requested every output ID. The
[CPU counter](../../tools/host_cpu.py) includes that Python client, the
engine and local child processes. It captures work in runtime threads
and communication between processes. The implementations use different
kernels, batch shapes and host architectures. Lower CPU work per ID
alone cannot identify which of these differences matters most.

### How consistent was the result?

Across eight launches per configuration, the slowest Flash Exec run
with the 50 µs wait delivered **128.36 correct/s**. The fastest vLLM and
SGLang runs delivered 101.02 and 93.53. The highest CPU cost for
that Flash Exec configuration was 9.24 µs/token. The lowest for
either baseline was 54.88 µs/token. These ranges cover the observed
launches with overlap enabled and 16 cores available.

Each pair compares launches from the same card and round. Brackets
show a 95% [paired resampling interval](reproduce.md#interpret-the-counters).
The last column counts pairs with **both** lower CPU cost per output
token and more correct answers/s. The host was shared and CPU clocks
were uncontrolled. The intervals describe these runs on these two cards.

| Flash Exec | Compared with | CPU work/token | Correct/s | Both improved |
| --- | --- | ---: | ---: | ---: |
| Flash Exec · 50 µs | vLLM | −87.4% [−88.3%, −86.5%] | +38.4% [+34.5%, +42.6%] | 8/8 |
| Flash Exec · active | vLLM | −39.6% [−42.0%, −37.2%] | +38.9% [+34.9%, +43.2%] | 8/8 |
| Flash Exec · 50 µs | SGLang | −87.3% [−88.3%, −86.1%] | +41.0% [+40.0%, +42.0%] | 8/8 |
| Flash Exec · active | SGLang | −39.0% [−40.1%, −37.9%] | +41.4% [+40.8%, +42.1%] | 8/8 |

One vLLM launch lost part of its GPU process log. We used a complete
retry. [Substituting the original four passes](reproduce.md#repeat-the-study)
changes vLLM from 93.50 to 94.50 correct/s and from 61.07
to 60.39 CPU µs/token.

## What did scheduling change?

[vLLM queues batches](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/core.py)
and [copies output asynchronously](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/async_utils.py).
[SGLang's overlap loop](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py)
can start another batch before processing the last result. We recorded
the resolved scheduler setting of both engines in every launch report.
Their controls switch different parts of the pipeline.

In the Flash Exec rows we change the [frame window](../../include/flash/frames.hpp)
from one to two. Both depths use asynchronous GPU readback. The worker
can check the oldest result after submitting the next step at depth two.
For the two baselines, the columns compare scheduling overlap disabled
and enabled. Each change keeps the engine's graph configuration fixed.

| Engine and wait | One frame or off (correct/s) | Two frames or on (correct/s) | Change | GPU active (%) | CPU µs/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flash Exec · active | 127.28 | 129.90 | +2.1% [+1.6%, +2.5%] | 96.3 → 97.8 | 37.2 → 36.9 |
| Flash Exec · 50 µs | 123.71 | 129.44 | +4.6% [+4.1%, +5.1%] | 93.4 → 97.8 | 8.5 → 7.7 |
| Flash Exec · 500 µs | 108.48 | 129.00 | +18.9% [+18.0%, +19.8%] | 82.1 → 97.5 | 9.8 → 9.1 |
| vLLM | 54.22 | 93.50 | +72.4% [+62.8%, +85.7%] | 52.6 → 91.3 | 72.9 → 61.1 |
| SGLang | 59.59 | 91.83 | +54.1% [+51.8%, +56.4%] | 59.5 → 95.2 | 91.1 → 60.5 |

Both baselines gained more from enabling their scheduler than Flash
Exec did from adding a second frame at 50 µs. Within Flash Exec the
gain grew as checks became less frequent. The wait reduces CPU work.
The second frame keeps useful work queued during that wait. At 50 µs
one frame used 8.5 CPU µs/token and two used 7.7.

### Where did the elapsed time go?

We divided total elapsed time by the number of output tokens and
scaled it to 64 tokens. The GPU activity counter estimates how much
of this time included any compute or graphics work. Host CPU work
can run alongside GPU work, so the two times cannot be added. We
rounded each column independently.

| Engine and wait | Total (ms) | With GPU activity (ms) | Other time (ms) |
| --- | ---: | ---: | ---: |
| Flash Exec · 50 µs | 2.084 | 2.039 | 0.046 |
| Flash Exec · active | 2.079 | 2.033 | 0.047 |
| vLLM 0.34.0 | 2.893 | 2.642 | 0.250 |
| SGLang 1.0.0 | 2.939 | 2.798 | 0.142 |

With scheduling overlap enabled, **75% of the wall-time gap to vLLM**
and **89% of the gap to SGLang** fell in the time with GPU activity,
using Flash Exec at 50 µs as the reference. The counter cannot
distinguish useful model work from padding or separate the effects
of batch shape and kernel choice. Other time can include copies,
dependencies and host delays.

### Can the worker check less often?

Keep the number of frames fixed and replace active polling with a
timed wait after a missed check. A new request can wake the worker.
Each change below is relative to active polling at the same depth.
Brackets show the paired 95% intervals.

| Wait | Correct/s, one frame | Correct/s, two frames | CPU µs/token, two frames |
| --- | ---: | ---: | ---: |
| 50 µs | −2.81% [−3.48%, −2.17%] | −0.35% [−0.72%, +0.04%] | −79.2% [−80.9%, −77.1%] |
| 500 µs | −14.77% [−15.23%, −14.32%] | −0.69% [−1.26%, −0.16%] | −75.2% [−76.3%, −74.0%] |

At 500 µs, the [separate Nsight traces](../async-20261214/timeline/README.md)
show a median gap of **545.0 µs** between GPU steps with one frame and
**10.8 µs** with two. The second frame lets the GPU start the next
step before the CPU observes the current token. The longer wait tests
how much a delayed check matters. It used more CPU per output token
than 50 µs in this client workload.

## Fewer cores or fewer deliveries

All engines have overlap enabled in these checks. Each cell gives
**CPU µs per output token · correct answers/s**. The first row repeats
the main configuration for comparison.

| Workload | Flash Exec · 50 µs | Flash Exec · active | vLLM | SGLang |
| --- | ---: | ---: | ---: | ---: |
| 16 cores, every ID | 7.7 · 129.4 | 36.9 · 129.9 | 61.1 · 93.5 | 60.5 · 91.8 |
| 2 cores, every ID | 6.3 · 129.2 | 36.6 · 129.6 | 47.9 · 99.5 | 57.5 · 90.8 |
| 16 cores, interval 8 | 6.6 · 129.2 | 35.7 · 129.2 | 54.1 · 94.5 | 54.7 · 91.9 |

Changing CPU affinity can change clock speeds and thread placement.
With two cores, vLLM reached 99.45 correct/s at
47.85 CPU µs/token, improving both measures. At interval eight
the client received the first ID, then groups of eight and any remainder.
All four configurations averaged about 7.36 IDs per distinct delivery
timestamp. This reduces the number of client updates.

### Where was the CPU time charged?

Each column reports CPU µs per output token with 16 cores allowed.
Flash Exec runs in the client process. vLLM and SGLang use additional
processes. The parent can do both client and engine work, so its
counter cannot isolate Python overhead. The sum is the comparable cost.

| Engine | Parent, every ID | Children, every ID | Parent, interval 8 | Children, interval 8 |
| --- | ---: | ---: | ---: | ---: |
| Flash Exec · 50 µs | 7.68 | 0.00 | 6.55 | 0.00 |
| vLLM 0.34.0 | 16.81 | 44.26 | 11.09 | 43.03 |
| SGLang 1.0.0 | 13.65 | 46.82 | 7.95 | 46.74 |

Across all launches the CPU counter spanned at most 10.0 ms more
than the timed pass. Raw reports retain the tick rate and counter
deltas. The [measurement notes](reproduce.md#interpret-the-counters)
explain what those counters include.

## How much does the sender window cost?

The [second phase](reproduce.md#isolate-the-frame-window) holds the
50 µs wait, operator senders, kernels and graph policy fixed. Only
the code used for the frame window and the number of in-flight frames
vary. Each value pools 32 passes, with a fresh process per configuration
in each block. Each pair lists **sender · hand-written FIFO**.

| Frames | Correct/s | CPU µs/token | Sender change in wall time/token | Sender change in CPU time/token |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 123.17 · 123.81 | 9.74 · 8.80 | +0.40% [+0.12%, +0.72%] | +10.64% [+4.74%, +15.65%] |
| 2 | 129.03 · 129.18 | 9.23 · 8.92 | +0.13% [−0.20%, +0.42%] | +3.42% [−2.74%, +8.77%] |

Negative changes favor the sender window. With one frame we measured
an increase in both costs. With two, the interval for wall time per
token spans zero, and the CPU estimate is less precise. The results
allow for a small cost at that depth.

Going from one to two frames increased correct answers/s by **4.8%**
with the sender window and **4.3%** with the FIFO. Both can express
the same overlap. Both still use senders for requests and operators.
The [active-polling control](../async-20261214/window/README.md)
also varies the operator implementation.
