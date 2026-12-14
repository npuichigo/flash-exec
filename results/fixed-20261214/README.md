# Do shorter answers explain the streaming advantage?

On Qwen3-0.6B with 64 clients and a fixed 64-token prompt and 128-token
reply, Flash Exec delivered **39,252 tokens/s**. The same client measured
25,188 on vLLM and 27,102 on SGLang. Increasing just the input to 1,024
tokens narrowed the lead to 12,186 versus 11,179 and 11,207 tokens/s.
Every engine generated exactly 16,384 output tokens per pass in both
cases. The difference survives equalizing the amount of output work.

The engines spent more of the longer-input run on prefill. Mean p95
first-token time on the 1,024-token case was about 158 ms for Flash Exec
and 156 ms for SGLang. A throughput lead does not guarantee an earlier
first token.

[Per-pass reports](reports/) · [Throughput and latency](summary.csv) · [Natural stops and scores](../serving-20261214/README.md) · [Offline batches](../offline-20261214/README.md)

## Change the length or client count

Each cell gives **generated tokens per second** for Flash Exec, vLLM
and SGLang in that order. It combines six passes by dividing total output
tokens by total seconds. Each client finishes two requests in sequence.
The prompt and answer sizes are per request. Trials with one client
contain only two requests each, so their tail estimates are especially
sensitive to individual runs.

| Qwen3 | In × out | 1 client | 8 clients | 64 clients |
| --- | ---: | ---: | ---: | ---: |
| 0.6B | 64 × 32 | 856 / 591 / 646 | 6,524 / 3,862 / 4,251 | 34,587 / 20,500 / 22,879 |
| 0.6B | 64 × 128 | 814 / 641 / 701 | 6,309 / 4,712 / 4,909 | 39,252 / 25,188 / 27,102 |
| 0.6B | 1024 × 128 | 701 / 583 / 671 | 4,506 / 3,712 / 3,851 | 12,186 / 11,179 / 11,207 |
| 0.6B | 64 × 512 | 745 / 631 / 702 | 5,720 / 4,539 / 4,831 | 29,839 / 21,919 / 23,799 |
| 0.6B | 1024 × 512 | 704 / 625 / 634 | 4,773 / 3,978 / 4,029 | 13,331 / 12,150 / 12,409 |
| 1.7B | 64 × 32 | 526 / 413 / 428 | 4,024 / 2,831 / 2,967 | 22,183 / 14,973 / 16,270 |
| 1.7B | 64 × 128 | 511 / 437 / 459 | 3,968 / 3,268 / 3,348 | 25,301 / 19,047 / 19,521 |
| 1.7B | 1024 × 128 | 461 / 418 / 443 | 2,971 / 2,640 / 2,659 | 8,410 / 8,078 / 7,908 |
| 1.7B | 64 × 512 | 482 / 453 / 459 | 3,731 / 3,393 / 3,321 | 21,508 / 18,465 / 18,121 |
| 1.7B | 1024 × 512 | 465 / 444 / 449 | 3,245 / 2,956 / 2,878 | 10,693 / 10,154 / 10,023 |
| 4B | 64 × 32 | 273 / 233 / 243 | 2,061 / 1,655 / 1,728 | 10,768 / 9,072 / 9,079 |
| 4B | 64 × 128 | 267 / 240 / 248 | 2,061 / 1,875 / 1,850 | 12,644 / 11,476 / 11,288 |
| 4B | 1024 × 128 | 260 / 238 / 239 | 1,609 / 1,496 / 1,455 | 4,432 / 4,377 / 4,292 |
| 4B | 64 × 512 | 266 / 247 / 248 | 2,044 / 1,889 / 1,841 | 11,952 / 11,128 / 10,924 |
| 4B | 1024 × 512 | 264 / 243 / 243 | 1,791 / 1,672 / 1,625 | 6,346 / 6,289 / 6,211 |

Flash Exec had the highest measured output rate in both process orders
at each of these 45 points. The two closest were on 4B with long prompts
and 64 clients. At 1,024 × 512 the difference from vLLM was 0.9%.
Treat that as a tie. The measurements cover a small, regular set of
shapes. In the [256-request offline test](../offline-20261214/README.md)
with mixed lengths, vLLM was faster than our base 4B configuration.

## What is timed?

The [streaming adapter](../../tools/stream_sweep.py) measures from just
before launching client tasks until every response has reached the same
Python token-ID interface. The test excludes loading, warmup, tokenization,
detokenization and HTTP. Each pass starts its clients together. The
[scheduled arrivals](../serving-20261214/README.md#when-requests-arrive-independently)
study measures a different traffic pattern.

We used one H100 per model with the same device for all three engines.
The [hardware, models and engine versions](../serving-20261214/reproduce.md#models-and-environment)
match the serving study. Flash Exec used the [Hopper build](https://github.com/npuichigo/flash-exec/commit/3f8d865)
with two frames and a dedicated copy stream. Each process ran one warmup
and three timed passes per point. The second series reversed the engine,
shape and client order. The first orders were vLLM, Flash Exec, SGLang on
0.6B, SGLang, vLLM, Flash Exec on 1.7B and Flash Exec, SGLang, vLLM on 4B.
Sampling every 500 ms found one compute process on each measured card
per run. The host also ran work on other cards.

All engines used BF16, greedy decoding, disabled prefix caching and
fixed output lengths. EOS may occur early and is ignored. The prompts
ask for the same eight capitals with distinct question numbers and
padding. The reports include the number of replies beginning with the
requested city, hashes of all generated IDs and the number of chunks
received. This tests delivery and provides a smoke check only.

## Reproduce

The Python 3.10+ summary validates the workload digest across models and
engines, settings, shape order, token counts, per-pass rates and percentile
order. The CSV includes rates for each process order. All reported
percentiles are means of the six per-pass percentiles. A token chunk
receives a single timestamp, so some inter-token gaps are zero.

```sh
r=results/fixed-20261214
python3 "$r/summary.py" | diff -u "$r/summary.csv" -
```

Use the [Hopper setup](../../cmake/README.md#cuda-and-real-model-checks).
Run this Bash snippet for each engine in its own environment, with
`MODEL` pointing to the snapshot and `WEIGHTS` to its export. Use
`FLASH_MMA=2` for 4B and zero for the other sizes. The snippet runs
one order. Reverse both lists for order B.

```bash
engine=flash
out=build/fixed/reports/qwen3-0.6b
mkdir -p "$out"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
if [[ "$engine" == vllm ]]; then export OMP_NUM_THREADS=2; fi
export FLASH_ATTENTION=flashinfer FLASH_BACKEND=custom FLASH_OPS=sender
export FLASH_FAST=1 FLASH_MMA=0 FLASH_GRAPHS=1 FLASH_KV_TOKENS=131072
python tools/stream_sweep.py "$engine" --model "$MODEL" --weights "$WEIGHTS" \
  --lib build/gpu/stream.so --slots 128 --context 2048 --rows 8192 \
  --clients 1,8,64 --shapes 64x32,64x128,1024x128,64x512,1024x512 \
  --rounds 2 --warmup 1 --repeat 3 --out "$out/$engine.a.json"
```

Each run writes a companion NPZ with delivery timestamps. These files
stay outside Git. To verify every percentile in the published JSON,
point `--timings` at a copy of the original `reports` tree containing
the NPZ files. This check also needs NumPy.
