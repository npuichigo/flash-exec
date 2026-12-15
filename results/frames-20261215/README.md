# What does the sender window cost?

With 64 clients on Qwen3-0.6B, the **second in-flight frame** let the
GPU keep working while the worker slept. With up to 500 µs between checks, two
frames delivered 20% more correct answers/s than one with either
implementation.

Replacing the sender window with a hand-written FIFO changed pooled
wall time per token by less than 0.6% in all 12 configurations.
**CPU cost varied more.** With a 50 µs wait, two frames and a copy
stream, the sender window used 7.79 CPU µs/token versus 6.92 for the FIFO.

[Per-thread repeat](threads/README.md) · [All measurements](summary.csv) · [Paired changes](contrasts.csv) · [Process order and reproduction](reproduce.md) · [Question grades](outcomes.tsv) · [Interactive viewer](../README.md#explore-the-data-offline)

## Two independent uses of senders

[FrameQueue](../../include/flash/frames.hpp) starts a step and delivers
its output when the driver reports that the IDs have arrived. The
window holds the connected operation in the frame until it retires.

```cpp
auto retire = [&window, batch](Output ids) { window.consume_(batch, ids); };
auto ready = frames.step(id, batch) | ex::then(retire);
return ex::connect(std::move(ready), Finish{window});
```

The worker can start another frame while this one is waiting. The
[manual control](fifo.patch) keeps pending inputs in a ring, calls
`driver.launch` and `driver.poll` itself, then invokes the same consumer.
Both windows retire in order. Both use the same GPU kernels, batch
planner, worker, client, KV pages and slot leases.

Inside a frame, [model operations](../../include/flash/models/qwen3/model.hpp)
can also use senders or direct calls. We change that choice separately.
CUDA Graph replay skips most per-operation host work. Running eagerly
lets us measure it again when the host submits every operation.

## What the second frame buys

Each cell gives correct answers/s over 24 GSM8K passes. The GPU activity
column shows the device-wide active fraction for the sender runs.
Each pair uses immediate planning and a dedicated copy stream.

| Wait after miss | Sender, 1 | Sender, 2 | Gain | FIFO, 1 | FIFO, 2 | Gain | GPU active, 1 → 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Active polling | 127.44 | 130.41 | +2.3% | 128.04 | 130.32 | +1.8% | 96.1% → 98.2% |
| 50 µs | 124.08 | 129.93 | +4.7% | 123.43 | 130.03 | +5.3% | 93.5% → 97.8% |
| 500 µs | 107.43 | 129.04 | +20.1% | 107.72 | 129.56 | +20.3% | 81.5% → 97.9% |

At 500 µs, the sender window improved answer rate in all eight matched
launch blocks. The paired 95% interval was +19.48% to +20.80%.
The corresponding FIFO interval was +19.84% to +20.76%. The gain
comes from scheduling work across the wait. Senders express the
lifetime and completion dependencies of that schedule.

## What changes wall time?

The table reports the relative change in elapsed time per output token.
Negative numbers mean less time. Unless the row changes a setting,
both sides use the sender window, sender operations, two frames,
immediate planning, a 50 µs wait, graph replay and a copy stream.

| Change | Wall time/token | Paired 95% interval |
| --- | ---: | ---: |
| Sender window vs manual FIFO | −0.07% | −0.56% to +0.52% |
| Sender operations vs direct calls | −0.43% | −1.09% to +0.22% |
| Sender operations vs direct calls, both eager | +0.09% | −0.38% to +0.68% |
| Copy stream vs readback on compute stream | −0.48% | −0.91% to +0.12% |
| Plan with six layers left vs immediately | −0.25% | −0.79% to +0.24% |
| CUDA Graph replay vs eager submission | −21.52% | −22.09% to −20.89% |

The copy stream allows readback to proceed independently of compute.
Its effect on throughput was small here. Planning later moved refill
first-token p95 from 6.69 to 4.66 ms. Whole-pass p95 moved from
10.15 to 13.54 ms. The [arrival study](../planning-20261215/README.md)
separates the initial 64 requests from subsequent refills.

## CPU time needs a separate measurement

With two frames and immediate planning, the 50 µs wait reduced sender
CPU work from 36.49 to 7.79 µs/token, a 79% reduction. The corresponding
manual window used 36.29 and 6.92 µs/token. The 50 µs difference
between implementations was +12.57% (+5.10% to +20.89%), with the
sender higher in eight of eight matched blocks. With active polling
it was +0.55% (−1.36% to +2.28%). With the six-layer policy and a
50 µs wait it was −8.76% (−15.75% to −1.55%).

These readings include every thread in the local client process.
They cannot attribute the CPU difference to the frame operations
alone. The measured cost also includes waking, polling, receiving
tokens and scheduling the next client requests.

A [second experiment](threads/README.md) repeated the comparison with
separate worker and client clocks. At 12 cores and 50 µs the sender
worker used 2.71 CPU µs/token versus 2.59 for FIFO, while the client
used 4.30 versus 4.57. The total process increase did not repeat.
With affinity restricted to two cores the worker used 2.57 versus
2.58. Treat the first experiment’s CPU difference as a finding about
that run.

## Scope

One H100 80 GB per process. Two cards, four matched blocks per card,
three passes per process. Every pass served 1,319 questions with
continuous refill, BF16, greedy decoding, natural stops and a 512-token
cap. We regraded all 759,744 answers from saved token IDs. The same
request can follow different greedy paths when the batch changes.
The [reproduction notes](reproduce.md) give the run order, checks
and limitations of the paired intervals.
