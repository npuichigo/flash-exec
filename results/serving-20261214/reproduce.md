# Reproduce the serving comparison

[Interpretation](README.md) · [Streaming harness](../../benchmarks/serving.md) · [Native replay](../../benchmarks/replay.md)

## Check the results on a CPU

From a checkout, these commands need Python 3.10 or newer. No weights,
GPU or network access are needed. They validate the workload and policy
metadata, count per-question outcomes and recompute the aggregate values.
The CSV combines rates using total elapsed time. Percentiles are means
of per-pass percentiles. Different policy rows remain separate.

```sh
r=results/serving-20261214
python3 "$r/summary.py" | diff -u "$r/summary.csv" -
python3 tools/compare_serving.py "$r"/reports/qwen3-0.6b/release/*.json
```

The checkout contains 244 reports covering 779 passes, per-question outcomes,
first-disagreement summaries and completion hashes. The much larger
companion NPZ files contain generated IDs, predictions, labels and
delivery timestamps. These stay outside Git. A fresh run produces the
same pair of file types. Use `--rescore` with the original invocation
and its output path to decode and grade an individual run again.

With a complete copy of the original JSON/NPZ pairs, point `RAW` to
their extracted `reports` directory. Set `Q06`, `Q17`, `Q4` and `Q35`
to their local tokenizer directories. The following check also recomputes
the prompt hashes, every prediction, stop position and delivery metric.
It uses the original test split and the tokenizers listed below.

```bash
mkdir -p build/check
data=build/check/test.jsonl
curl -fLsS https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl -o "$data"
r=results/serving-20261214
python "$r/rescore.py" "$RAW" "$data" qwen3-0.6b "$Q06"
python "$r/rescore.py" "$RAW" "$data" qwen3-1.7b "$Q17"
python "$r/rescore.py" "$RAW" "$data" qwen3-4b "$Q4"
python "$r/rescore.py" "$RAW" "$data" qwen3.5-0.8b "$Q35"
```

## Models and environment

Use one H100 80 GB HBM3 per comparison, tensor parallelism one, and a
fresh process per configuration. Alternatives in each individual series
ran on the same physical card. Series can use different cards. Driver
615.71.09, host clock and power settings unchanged. Other experiments
ran on other GPUs on the same host. GPU process samples at 500 ms
intervals showed a single compute process on each measured card per run.
This can miss shorter activity. The repeats measure run variation on
these GPUs and prompts. They are not independent samples of model quality.

| Component | Revision or environment |
| --- | --- |
| Qwen3 | [0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca), [1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e), [4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) |
| Qwen3.5 | [0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17), text only |
| Flash Exec | Release, C++20, Clang 23.1.4, NVCC 12.8, SM 90, FlashInfer 0.7.4, [pinned stdexec](../../cmake/Stdexec.cmake) |
| Flash Exec client and SGLang | Python 3.12.11, NumPy 2.3.5, SGLang 1.0.0, PyTorch 2.14.1+cu130, Transformers 5.19.0, tokenizers 0.23.2, FlashInfer 0.7.4 |
| vLLM | 0.34.0, PyTorch 2.14.0, Transformers 5.22.2, tokenizers 0.23.3, FlashInfer 0.7.3 |

The adapters disable tokenizer initialization and prefix caching on the
baseline engines. They request incremental token IDs, greedy sampling and
the same explicit inclusive stop IDs. Each engine uses its own memory
allocator and batching policy. See [the actual engine arguments](../../tools/stream_sweep.py)
for the Qwen3.5 attention backend, speculative settings and memory fractions.
Qwen3 uses each baseline's default scheduling policy.

## Qwen3 runs

Set `MODEL` to the checkpoint and `WEIGHTS` to its Flash Exec export.
Build the [Hopper backend](../../cmake/README.md#cuda-and-real-model-checks)
with benchmarks enabled in `build/gpu`. Run the following from a Bash
shell in each engine's environment, changing `engine` to `vllm` or
`sglang`. Set `OMP_NUM_THREADS=2` for vLLM. Use separate directories
for the different models and trials. Set `data` to the pinned test file
from the CPU check.

```bash
engine=flash
out=build/check/qwen3-0.6b
mkdir -p "$out"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
if [[ "$engine" == vllm ]]; then export OMP_NUM_THREADS=2; fi
export FLASH_BACKEND=custom FLASH_OPS=sender FLASH_GRAPHS=1 FLASH_FAST=1
export FLASH_ATTENTION=flashinfer FLASH_KV_TOKENS=131072 FLASH_MMA=0
base=("$engine" --model "$MODEL" --data "$data" --weights "$WEIGHTS"
      --lib build/gpu/stream.so --slots 128 --context 2048 --rows 8192
      --max-tokens 512 --repeat 3 --seed 73)
for n in 8 32 64 128; do
  python tools/math_sweep.py "${base[@]}" --clients "$n" --warmup 2 \
    --out "$out/scale-$n-$engine.json"
done
python tools/math_sweep.py "${base[@]}" --clients 64 --warmup 1 --arrival-rate 160 \
  --out "$out/rate-160-$engine.json"
```

* **Six-pass check.** For the `release` series use the scale command
  with 64 clients, two warmups, three repeats and active polling. Set
  `FLASH_MMA=2` for 4B in all Qwen3 series. Give each process a fresh
  path. For 0.6B run Flash Exec, SGLang, vLLM. For 1.7B run vLLM,
  Flash Exec, SGLang. For 4B run SGLang, vLLM, Flash Exec. Repeat
  each sequence in reverse. The files ending in `.a.json` record
  the first order and `.b.json` the reverse.
* **Scale, stream and grouped.** The scale
  sweep runs three passes per point after two warmups of 128 questions.
  The independent `stream` series ran the 64-client case twice in reversed
  process order. The `grouped` run sets `--stream-interval 8`.
* **Arrivals.** Use 50, 100, 160 and 220 requests/s with 64 clients.
  The `wide` cases repeat the last three rates with 128 clients. Each
  process warms with the complete arrival trace, then reuses the same
  schedule three times. The benchmark writes the microsecond trace and
  checks its SHA-256 when rescoring.
* **Readback.** For 64 clients, select `--depth 1` or `2` and
  `FLASH_COPY_STREAM=0` or `1`. The process order was copy/2, compute/1,
  copy/1, compute/2, then the reverse. The earlier `controls` series used
  the default copy stream with depth one, depth two, `FLASH_GRAPHS=0`
  or `FLASH_OPS=raw`. Each setting ran twice in reverse order.
* **Interface.** Use `--export-prompts` on the 64-client command, then
  `build/gpu/bench-replay --limits 128 2048 8192 --clients 64 --repeat 3 "$WEIGHTS" questions.ids 512`.
  Grade using the [native instructions](../../benchmarks/serving.md) with
  `--context 2048` and the Qwen3 tokenizer. The process order was C++,
  asyncio, asyncio, C++.
* **Refill.** Use the default native limits and `--compare-refill 4` with
  the 0.6B weights. Leave the cache budget unset for this eight-slot test.

## Qwen3.5 runs

Use the 0.8B export, a CUDA build with benchmarks and the same test split.
For all engines use fresh output paths and matching environments.

### Load sweep

Use the same limits at every client count. Use `--draft-tokens` of 0 and 1
for all three engines. Also run 6 for vLLM, 5 for SGLang and the additional
Flash Exec case with one draft and `--draft-vocab 32768`. This last case is
`flash-1s` in the reports. Each process warms twice with the first 64
questions at a 64-token cap and measures three full passes. Set
`OMP_NUM_THREADS=2` for vLLM. Leave Qwen3 tuning variables unset.

```bash
engine=flash
draft=1
out=build/check/load
mkdir -p "$out"
for n in 8 32 64; do
  python tools/math_sweep.py "$engine" --qwen35 --model "$Q35" --data "$data" \
    --weights "$WEIGHTS" --lib build/gpu/stream.so --slots 64 --clients "$n" \
    --context 1020 --rows 8192 --seed 1493 --draft-tokens "$draft" \
    --warmup 2 --repeat 3 --out "$out/$n-$engine-$draft.json"
done
```

The separate `tune` series uses the same command, a new output directory
and the full draft vocabulary. In the table F is Flash Exec, V is vLLM,
S is SGLang and the number is the draft length. The order is left to right.

| Clients | Process sequence |
| --- | --- |
| 8 | V4, S6, V8, S4, F1, V2, S8, V6, S2, V10, S5 |
| 32 | S5, V10, S2, V6, S8, V2, F1, S4, V8, S6, V4 |
| 64 | S2, V2, S8, V6, S6, F1, V10, S4, V4, S5, V8 |

Both sweeps used one GPU per client count. One process per point leaves
some order sensitivity. The smaller study below used a different warmup
and included waves.

### Eight-slot comparisons

```bash
engine=flash
draft=1
out=build/check/qwen3.5-0.8b
mkdir -p "$out"
base=("$engine" --qwen35 --model "$Q35" --data "$data" --weights "$WEIGHTS"
      --lib build/gpu/stream.so --slots 8 --clients 8 --context 1020 --rows 1024
      --draft-tokens "$draft" --seed 1493 --warmup 1 --max-tokens 512 --repeat 2)
python tools/math_sweep.py "${base[@]}" --compare-refill --out "$out/$engine-$draft.json"
python tools/math_sweep.py "${base[@]}" --arrival-rate 26 --out "$out/26-$engine-$draft.json"
```

* **Draft length.** Use zero for AR. Flash Exec supports one draft.
  Test lengths 1 through 8 on both baselines, then 10 and 12 on vLLM.
  The reports group lengths 1 and 3 in `one-draft` and `three-drafts`,
  with a one-token Flash Exec run in each. The remaining lengths are
  in `draft-length`. Continuous and wave runs alternate in the order
  continuous, waves, waves, continuous. The [harness](../../benchmarks/serving.md)
  describes warmup for each policy.
* **Scheduling.** Select `--verification mtp`, `late` or `ahead` on Flash
  Exec. The one-frame controls add `--depth 1` to AR and late. For the
  two baselines with three drafts use `--disable-overlap` for the off case.
* **Projection and refill.** Use `--draft-vocab 32768` for the smaller draft
  projection. [Native replay](../../benchmarks/replay.md) takes a trailing
  draft vocabulary of `0`, `248320` or `32768` with `--compare-refill 4`.
* **Independent arrivals.** Use rates 16 and 26 with Flash Exec AR and
  one draft, vLLM lengths four and six and SGLang length five. Each run
  warms on the whole trace once and times it twice.
* **First disagreement.** Each side in [prefixes.json](prefixes.json)
  identifies its report relative to the raw directory. Both files need
  the associated NPZ. Use pass zero with a full copy of the model.

```bash
pair="$RAW/qwen3.5-0.8b/overlap"
python tools/compare_prefixes.py "$pair/mtp.json" "$pair/ar2.json" \
  --model "$Q35" --data "$data" --index 0 --out build/check/prefix.json
pair="$RAW/qwen3-0.6b"
python tools/compare_prefixes.py "$pair/release/flash.a.json" "$pair/scale-64/flash.json" \
  --model "$Q06" --data "$data" --index 0 --out build/check/repeat.json
```

## Build history

These studies span several versions. Each Python Flash Exec report
stores the loaded library's SHA-256. The first Qwen3.5 comparisons used
the [initial matched client](https://github.com/npuichigo/flash-exec/commit/ad11f66)
and predate the shared frame window. The Qwen3 stream and control series
and the projection and initial draft-length sweeps used the
[shared window with cancellation](https://github.com/npuichigo/flash-exec/commit/9d2d8c7).
The [verification controls](https://github.com/npuichigo/flash-exec/commit/76fd69a)
cover the later Qwen3.5 scheduling runs. Native comparisons use the
[refill](https://github.com/npuichigo/flash-exec/commit/d57c416)
and [client limit](https://github.com/npuichigo/flash-exec/commit/b151394)
replays. The Qwen3 scale series used
[per-engine options](https://github.com/npuichigo/flash-exec/commit/a2ad0c0).
The readback and Qwen3.5 load and tuning studies used the
[copy stream control build](https://github.com/npuichigo/flash-exec/commit/3f8d865).
The six-pass Qwen3 check used the
[updated streaming adapter](https://github.com/npuichigo/flash-exec/commit/aff1242).
Compare alternatives within a series. Changes between series also
include GPU, process launch order and other work on the host.
