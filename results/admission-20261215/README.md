# How long should a new prompt wait?

On Qwen3.5-0.8B, one policy kept first-token p95 close to **7 ms**
under light traffic and **20–26 ms** in bursts. Start new prompts
immediately below 32 active decodes. At 32 or more, let prompts
accumulate for up to four decode launches.

[Full results](tables.md) · [Reproduce](reproduce.md) ·
[Per-question clocks](clocks.tsv) · [Strict grades](outcomes.tsv)

## Let traffic rise and fall

Each run alternated 40 and 160 requests/s twice, with up to 64
concurrent requests. Each policy saw exactly the same arrival times
and questions within a trace. The first trace informed the threshold.
The second used a new draw of arrival times on another H100.

| First-token p95 | A · light | A · busy | B · light | B · busy |
| --- | ---: | ---: | ---: | ---: |
| Immediate | 6.63 ms | 129.32 ms | 6.42 ms | 130.14 ms |
| Delay up to four steps | 12.54 ms | 24.29 ms | 12.56 ms | 19.77 ms |
| Delay only at 32+ decodes | 7.09 ms | 26.18 ms | 6.50 ms | 19.89 ms |

These are medians of six per-pass p95s. We split each pass by the
request's scheduled arrival. A busy phase can leave work for the
next light phase. The client keeps the original clock when all
64 permits are taken.

**Where did the time go?** In B's busy phase with immediate admission,
p95 time to dispatch was 123.66 ms. With the threshold it was 1.25 ms.
This clock includes the wait for a free client and the client's wakeup
latency. Once dispatched, requests actually waited longer for a first
token with the threshold, 18.71 ms versus 8.63 ms. Completion p95 fell from 916.55 to 684.64 ms. The
[phase breakdown](tables.md#inside-each-burst-trace) measures each
request's time after dispatch directly. Subtracting two p95s would
mix different requests.

## What changed in the engine?

Qwen3.5 runs prompts separately from recurrent decode. Every prefill
pass has a cost. With enough active requests, grouping several new
prompts lets the engine spend more time advancing existing requests.
When traffic is light, the same wait can postpone the first token
without finding another prompt to batch with it.

```cpp
flash::Limits limits{.slots = 64, .context = 1020, .rows = 8192,
                     .prefill_delay_steps = 4, .prefill_delay_min_decode = 32};
auto engine = flash::qwen35::load("qwen35.fxq", limits);
```

The [worker](../../src/engine/engine.cpp) counts requests ready to
decode on this turn. Dropping below the minimum ends a pending delay.
Already started prompts, idle work and cancellations can proceed.
The policy changes when the worker launches a batch. The same sender
operations handle GPU completion and token delivery in all three cases.

## When a fixed policy wins

* At a steady 150 requests/s, a fixed four-step delay gave 726.86 ms
  completion p95. The threshold gave 741.39 ms. First-token p95 was
  about 31 ms in both cases. Immediate admission gave 248.74 ms.
* At 64 continuously refilled clients, the threshold raised strict
  answers/s from 76.10 to 88.25. The fixed delay reached 88.46 with
  lower first-token p95. Both delayed policies scored 674/1,319,
  versus 675 with immediate admission. Inter-token p95 increased
  from 5.67 to about 6 ms.
* A fixed count is specific to this workload, model and hardware.
  Flash Exec still defaults to immediate admission. The delay counts
  launches, so its duration in milliseconds varies with the work in
  each step.

All three variants used the same library and full-vocabulary one-token
MTP. This isolates a scheduling choice. For the separate comparison
against vLLM and SGLang, see [recurrent verification](../recurrent-20261215/README.md).
Finite traces measure queueing and drain time. They do not establish
the maximum sustainable request rate.
