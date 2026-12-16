# When can a verified token reach the client?

In Qwen3.5 multi-token prediction (MTP), the target checks a draft token.
It knows which IDs to emit before the GPU finishes preparing the next
draft. We can **publish the IDs early** while keeping the frame and
request slot alive until the device update finishes.

With 64 continuously refilled clients on one H100, the stdexec join
took **0.05% more wall time per token** than a manual join. The paired
95% interval includes zero. Moving publication inside the join made
a small, measurable difference to the schedule. It reduced time per
token by **0.54%**, with a tradeoff for newly admitted requests.

[Results](summary.csv) · [Reproduce](reproduce.md) · [Per-process measurements](reports) · [Per-question grades](outcomes.tsv)

## The cost of expressing the join

This is the [production join](../../src/engine/verification.hpp).

```cpp
auto join(auto publish) {
    return ex::when_all(std::move(publish), updated.wait());
}
```

The worker polls the readback and state-update events. Once the IDs
arrive, the first branch publishes them, checks stop tokens and can
unblock the next launch. The joined operation finishes only after both
branches complete. At that point the worker may retire the frame's slot
leases. The [verification tests](../../tests/verification.cpp) exercise
both completion orders, a stop inside an accepted block, cancellation,
invalid lengths and driver failures.

The [manual control](../../benchmarks/manual_join.hpp) replaces just
this join with two flags. It keeps the launch sender, publication
callback, admission policy, CUDA kernels, graphs and streams. Both
policies run in the same binary. A flag pair is small here. A sender
lets the joined result participate in further composition with the same
value, error and stopped channels as its inputs.

| Clients | Sender correct/s | Manual correct/s | Sender µs/token | Manual µs/token | Time change | Paired 95% interval |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 22.09 | 22.08 | 114.883 | 114.916 | −0.03% | −0.07% to +0.01% |
| 64 | 76.16 | 76.19 | 32.989 | 32.972 | +0.05% | −0.09% to +0.20% |

The GPU-facing worker used 32.926 CPU µs/token with the sender and
32.918 with the flags at 64 clients. With active polling, that worker
occupied nearly a full CPU core. Total process CPU changed by +1.25%
(−2.32% to +5.18%). The [frame window experiment](../frames-20261215/threads/README.md)
separately measures the effect of letting the worker sleep.

All **48 paired passes** had matching token-array fingerprints. Both
joins scored 679/1,319 at 8 clients and 675/1,319 at 64. This controls
one use of stdexec in a larger engine that uses senders throughout.

## The effect of moving publication

In a second experiment, both policies use stdexec. We move one
continuation across the join. The expressions below omit error handling.
Each starts a fresh readback and waits on its own update notification.

```cpp
// The client can receive the result before the device update completes.
auto early = ex::when_all(readback | ex::then(publish), updated.wait());

// The client must wait for both completions.
auto late = ex::when_all(readback, updated.wait()) | ex::then(publish);
```

The [measurement patch](placement.patch) keeps the device copy at the
same point in both runs. Only the host dependency changes. With a stop
ID configured, checking an early reply also lets the worker decide
whether it can submit another step.

| Clients | Earlier correct/s | Later correct/s | Elapsed time/token change | Paired 95% interval |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 22.08 | 22.00 | −0.38% | −0.42% to −0.34% |
| 64 | 76.00 | 75.59 | −0.54% | −0.82% to −0.32% |

At 64 clients, earlier publication improved throughput in all eight
process pairs. Mean per-pass p95 completion fell from **988.94 to
982.86 ms**. Mean p95 time to first token for requests after the
initial 64 rose from **8.78 to 8.99 ms**. Choosing which dependency to
relax matters even when the kernels stay the same.

Earlier and later publication produced **the same correctness grades**
for all 63,312 paired questions. The token arrays matched in 47 of
48 pass pairs. In the remaining pair, one reply differed. It lacked a
parseable final answer under both schedules.

## Reading these results

Each experiment has two cards, four matched process pairs per card
and three full GSM8K passes per process at each client count. We
regraded 253,248 replies from saved IDs. The estimates compare paired
policies within an experiment. The two experiments ran on different
cards and used independently built libraries. Compare each test
against its own control.

The [engine comparison](../defaults-20261216/README.md) measures the
whole stack, including different model kernels, caches and clients.
It cannot tell us the cost of `when_all`.
