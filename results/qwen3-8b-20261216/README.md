# Streaming Qwen3-8B with 64 clients

On one H100, vLLM led on correct answers per second. Flash Exec used
less host CPU time and had a shorter p95 gap between tokens. The
[smaller models](../defaults-20261216/README.md) gave a different
throughput ranking. Each comparison measures the complete engine,
including its kernels, scheduler, cache policy and local client.

[Process reports](reports/qwen3-8b/scale-64) · [Per-question grades](outcomes.tsv) · [Recompute](table.py)

| Pass | Engine | Correct / 1,319 | Correct/s | Output tokens/s | First token p95 ms | Token gap p95 ms | CPU s/pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First | Flash Exec | 1,233 | 37.30 | 6,877 | 36.01 | 10.23 | 7.82 |
| First | vLLM | 1,230–1,233 | 38.57 | 7,180 | 55.34 | 13.00 | 30.62 |
| First | SGLang | 1,232–1,233 | 33.06 | 6,137 | 36.94 | 21.71 | 47.70 |
| Repeated | Flash Exec | 1,233 | 37.32 | 6,881 | 35.34 | 10.21 | 7.66 |
| Repeated | vLLM | 1,225–1,230 | 40.16 | 7,496 | 43.36 | 12.52 | 30.11 |
| Repeated | SGLang | 1,230–1,233 | 29.28 | 5,443 | 43.89 | 24.33 | 53.96 |

We ran the engines one at a time, in the order Flash Exec, vLLM,
SGLang, then in reverse. Each fresh process warmed up twice on the
first 128 GSM8K questions. We timed one full pass, then repeated it
twice in that process. Each first-pass row covers two passes, each
repeated row four. There are only two independent process starts per
engine on a single card.

Rates divide total hits or output tokens by total wall time. Latencies
are medians of per-pass p95s and CPU seconds are the mean across
[warmed process trees](../../tools/host_cpu.py), including the client.
CPU time accumulates across cores. The 64 clients each submit a new
question as soon as their previous reply ends. Timings include streaming
and detokenization. Input tokenization, HTTP, model loading and grading
are outside the timer.

## Did the engines solve the same questions?

In the first order, Flash Exec and vLLM both scored 1,233 on the first
timed pass. Each solved **11 questions the other missed**. In reverse
order, Flash Exec alone solved 17 and vLLM alone solved 14 in the same
pairwise comparison. A hit requires a correct final number in the
[requested format](../defaults-20261216/reproduce.md). We regraded
the saved token IDs for every pass. The grade file records one character
per question in dataset order, `+` for a hit, `-` for a wrong number and
`.` for a reply that didn't parse.

## Separate check with on-demand KV pages

After both orders we repeated the Flash Exec run in one fresh process
with [on-demand KV growth](../kv-growth-20261216/README.md) enabled
by [fc225e9](https://github.com/npuichigo/flash-exec/tree/fc225e9).
The [three passes](reports/qwen3-8b/growth/flash.a.json) reached 37.31
correct/s, matching the pooled rate from the six earlier Flash Exec
passes to two decimals. All nine output hashes matched. This workload
left enough pages for every request. The linked smaller-pool study
tests what happens under memory pressure.

## Reproduce

Use the [Qwen3-8B checkpoint](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)
and the [Hopper build and export](../../docs/guide.md#generate-tokens-on-an-h100)
at [f90d54d](https://github.com/npuichigo/flash-exec/tree/f90d54d).
The BF16 export includes the checkpoint's separate output projection.
Our FXQ2 file had SHA-256
`143aa04f4cf5ccfb75e12e2249c9a77efd8a1faaa37f3f6ae3620cce5c9bd593`.

Use the same [dataset and Python packages](../defaults-20261216/reproduce.md)
as the smaller-model comparison. We used an H100 80 GB and 12 physical
cores with one hardware thread each. Set `MODEL` to the local checkpoint
directory, `data` to the pinned GSM8K test split, and `WEIGHTS` and
`LIB` to the export and `stream.so` for Flash Exec. Run this Bash
command in the corresponding environment for each engine and order.

```bash
engine=flash  # flash, vllm or sglang
order=a       # a or b
mkdir -p build/8b
args=(--engine-defaults --model "$MODEL" --data "$data"
      --clients 64 --seed 1493 --warmup 2 --repeat 3 --max-tokens 512 --host-cpu)
if [[ $engine == flash ]]; then
    args+=(--weights "$WEIGHTS" --lib "$LIB")
fi
python tools/math_sweep.py "$engine" "${args[@]}" --out "build/8b/$engine.$order.json"
```

All engines used identical tokenized prompts, BF16 greedy decoding,
thinking disabled, the same stop IDs and a 512-token limit. The only
constructor argument for vLLM 0.34.0 and SGLang 1.0.0 was the checkpoint
path. Both enabled prefix caching and a 40,960-token context. Flash Exec
used a 2,048-token context, no prefix cache and the default 50 µs
[interruptible wait](../progress-20261216/README.md). The prompts and
output budget fit in every context. Repeats can benefit from cached
prefixes. These runs don't isolate the contribution of any single feature.

Run `python results/qwen3-8b-20261216/table.py` from the project root to
verify the published grades and recompute the table without a GPU.
