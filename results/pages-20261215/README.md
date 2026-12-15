# Where does single-page decode help?

At 64 clients, Qwen3-4B generated **12.7% more tokens/s** with 128
input and 128 output tokens on one H100. With 384 input tokens the
difference was **0.3%**. On GSM8K the same change moved the 4B answer
rate from **69.50 to 69.82 correct/s**.

[All 72 fixed-length points](tables.md#fixed-output-lengths) · [GSM8K](tables.md#gsm8k-at-64-clients) · [Reference checks](tables.md#bf16-reference-on-each-generated-prefix)

## Why the boundary matters

A KV page holds 256 tokens. During a decode step with one page per
request, a [single block](../../src/models/qwen3/paged.cuh) owns the
append and every reader of a KV head. It normalizes and rotates the
queries, updates the cache and computes both attention products in
one launch. The result goes directly into the output projection's
input. As soon as the longest live sequence needs another page, the
[layer](../../src/models/qwen3/paged_backend.cuh) uses a separate
cache update and merges partial attention states. Mixed batches with
new prompt tokens also take the separate path.

Both builds use the same stdexec submission, two frames, asynchronous
readback and graph policy. The measurements isolate a **CUDA kernel
change**. For a scheduling comparison see the
[readback controls](../serving-20261214/README.md).

## Keeping the attention settings fixed

The table shows **output tokens/s** at 64 clients. Each cell compares
the previous version with the fused version. Both use FP32 attention
weights for 0.6B and 1.7B. For 4B we keep the existing register MMA
setting enabled in both. That setting previously applied only to
mixed and multi-page reductions. It now also rounds unnormalized
attention weights to BF16 on a single page. Sums and accumulators
stay FP32. All model weights are BF16.

| Input → output | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B |
| --- | ---: | ---: | ---: |
| 64 → 128 | 40,149 → 41,541 | 25,235 → 26,279 | 12,765 → 14,108 |
| 128 → 128 | 34,727 → 35,853 | 22,536 → 23,119 | 11,091 → 12,499 |
| 384 → 128 | 22,133 → 22,218 | 15,007 → 15,076 | 8,134 → 8,156 |

The **Fused + MMA** rows in the [full tables](tables.md) opt into
register MMA for two queries per KV head. This also changes multi-page
attention. On 0.6B with eight clients and 128 input tokens it gained
18.3% over the previous decoder. With 64 clients and 64 input tokens
it lost 5.8%. The default on these models keeps FP32 attention weights.

## Checking answers

A fixed output length includes tokens after EOS. A correct city prefix
only checks the beginning of a reply. For the second test we asked all
1,319 GSM8K questions with natural stops and a 512-token limit. The
answer rate changed by less than 0.5% on each model at the settings
above. The workload has mixed prompt arrivals and variable sequence
lengths. It cannot be represented by a single short shape.

The optional MMA configuration changed the 1.7B score from 938 to
944 in each pass. Output token throughput changed by less than 0.1%
relative to the fused FP32 configuration. Different reduction orders
and rounding can change greedy choices. Repeated runs on the same
questions measure run variation. They reuse the same quality sample.

[The reference test](../../tests/paged.py) also scored every generated
choice against a BF16 Transformers forward on the actual prefix. The
largest difference between the top logit and the chosen logit was
0.125 over 25,185 choices in 15 runs. Those runs cover padded rows,
page crossings, recycling, graph replay and eager execution.
[The checkpoint-free test](../../tests/page_decode.cu) compares attention
with a CPU softmax and checks all cache locations after a write.

## Reproduce

Use the [models and environment](../serving-20261214/reproduce.md#models-and-environment)
with the Hopper backend. The [previous build](https://github.com/npuichigo/flash-exec/tree/6a931ba)
and [fused build](https://github.com/npuichigo/flash-exec/tree/17f5df2)
used the same Qwen3 settings. Each report contains a hash of the loaded
library. Use one H100 per model and the same card for both orders.
Other runs used other cards on the host. Check that a card is idle
before starting a process.

For each of 0.6B, 1.7B and 4B set `MODEL` and `WEIGHTS` to the
matching snapshot and FXQ export. Set `LIB` to the corresponding
`stream.so` and `BIN` to the CLI. Run from this checkout in a fresh
process per measurement. Use separate output paths in the layout
below. Keep the previous build for comparison and run the reference
test only on the new build.

```bash
size=0.6b
variant=previous
order=a
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export FLASH_ATTENTION=flashinfer FLASH_BACKEND=custom FLASH_OPS=sender
export FLASH_FAST=1 FLASH_GRAPHS=1 FLASH_KV_TOKENS=131072 FLASH_MMA=0
if [[ "$size" == 4b || "$variant" == mma ]]; then export FLASH_MMA=2; fi
root=build/pages
family=qwen3-$size
mkdir -p "$root/fixed/$family" "$root/reports/$family/scale-64" "$root/reference"
common=(flash --model "$MODEL" --weights "$WEIGHTS" --lib "$LIB"
        --context 2048 --slots 128 --rows 8192 --warmup 2)
python tools/stream_sweep.py "${common[@]}" --clients 8,32,64 --rounds 2 \
  --shapes 64x128,128x128,384x128 --repeat 4 \
  --out "$root/fixed/$family/$variant.$order.json"
python tools/math_sweep.py "${common[@]}" --clients 64 --seed 1493 \
  --data "$DATA" --max-tokens 512 --repeat 3 \
  --out "$root/reports/$family/scale-64/$variant.$order.json"
if [[ "$variant" != previous ]]; then
  python tests/paged.py "$BIN" --weights "$WEIGHTS" --model "$MODEL" \
    --out "$root/reference/$family-mma$FLASH_MMA.json"
fi
```

For each model, finish the fixed trials before the GSM8K trials.
In both studies order A was previous, fused, MMA on 0.6B and the reverse
on 1.7B. On 4B it was previous then fused. Reverse each order for B.
The fixed client makes two requests per client on average per pass,
refilling as replies finish. Report medians across all eight passes.
For GSM8K, `DATA` is [the test split](../serving-20261214/reproduce.md).
Each process warms twice on the first 128 questions and runs three full
passes. Pool the six passes per variant. Include prefill, sampling and
streamed token delivery, excluding model setup, tokenization, grading
and HTTP.

To check the published tables, use `python results/pages-20261215/pages.py --check`.
[Individual grades](outcomes.tsv) record one of `+` (correct), `-`
(wrong number) and `.` (no parsed answer) for each question in order.
The raw token and timing archives stay outside this repository.
With the matching archives, add `--timings "$root/fixed"` to recompute
all streamed percentiles. Verify the corresponding GSM8K outputs with
`python results/serving-20261214/rescore.py "$root/reports" "$DATA" "$family" "$MODEL" --reference results/pages-20261215`.
