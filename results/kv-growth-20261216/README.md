# When does allocating KV pages on demand help?

On one H100 we gave 64 clients a pool of 96 pages. With Qwen3-0.6B,
allocating pages on demand raised throughput from **86.92 to 135.48
correct answers/s**. First-token p95 fell from **215 to 13 ms**.
There was a cost during generation. The p95 gap between tokens went
from 1.87 to 2.26 ms, and the strict score was lower.

## Why this pool size matters

Each page holds 256 positions. The 1,319 prompts in this run used
66–231 tokens each. Every prompt fits on one page, but allowing 512
output tokens raises the maximum to three pages per request.

* The old runner reserved all three pages on admission. Only 32 of
  the 64 clients could have a resident request at a time.
* The new runner leases the first page and grows only when the next
  model step needs more space. All 64 requests can start together.
  A [safety check](../../docs/design.md#how-a-kv-cache-grows) can
  defer a request so others can finish and free their pages.

The pool itself is fixed. Neither path evicts requests or shares prefixes.
With 256 pages, even the old runner can admit every client immediately.

| Pages | Allocation | Strict hits / 1,319 | Correct/s | First token p95 ms | Gap p95 ms | Reply p95 ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 96 | Up front | 668 | 86.92 | 215.45 | 1.869 | 499.88 |
| 96 | On demand | 653–666 | 135.48 | 13.28 | 2.258 | 385.38 |
| 256 | Up front | 659–664 | 134.88 | 13.22 | 2.260 | 391.46 |
| 256 | On demand | 653–664 | 136.20 | 14.65 | 2.259 | 386.68 |

The larger pool narrowed the rate difference to **under 1%**.
Each row covers six timed passes. Rates divide total strict hits by
total wall time. Latencies are means of the six per-pass p95s. The hit
range covers every pass. Admission changes which prompts share a
forward pass, and greedy BF16 output can vary with batch shape.
The 653-hit output also occurred with the larger pool, with identical
token IDs across all 1,319 questions. We regraded every pass.

## Reproduce

Use the [Hopper build](../../docs/guide.md#generate-tokens-on-an-h100)
with FlashInfer 0.7.7 and the [pinned model and test data](../defaults-20261216/reproduce.md).
Build `stream.so` once at [f90d54d](https://github.com/npuichigo/flash-exec/tree/f90d54d)
and once with the change here. Set `UPFRONT` and `DEMAND` to those
libraries. This is a Flash Exec allocation experiment with pretokenized
input and streamed token IDs. It uses the fixed-budget profile. The
[engine comparison](../defaults-20261216/README.md) includes text decoding.

We used 12 physical cores and one H100. Each process did two warmups
of 64 questions, followed by three full passes. A zero budget asks for
the full 64 × 1,024 positions.

```bash
mkdir -p build/pools
for cap in 24576 0; do
  for run in upfront-a demand-a demand-b upfront-b; do
    lib=$UPFRONT
    if [[ $run == demand-* ]]; then lib=$DEMAND; fi
    FLASH_KV_TOKENS=$cap python tools/math_sweep.py flash --fixed-budgets \
      --lib "$lib" --weights "$WEIGHTS" --model "$MODEL" --data "$data" \
      --clients 64 --slots 64 --context 1024 --rows 8192 --poll-us 50 \
      --max-tokens 512 --seed 1493 --repeat 3 --warmup 2 --host-cpu \
      --out "build/pools/$cap-$run.json"
  done
done
python tools/compare_serving.py results/kv-growth-20261216/reports/*.json
```

The [reports](reports) include per-pass hits, timing, CPU counters and
hashes for the prompts, native library and generated IDs.
