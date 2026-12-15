# Reproduce the Qwen3.5 recurrent update comparison

Use the [model, tokenizer and test split](../serving-20261214/reproduce.md#models-and-environment)
and [Qwen3.5 export instructions](../../docs/guide.md#qwen35-with-multi-token-prediction).
Set `Q35` to the local model directory, `WEIGHTS` to its BF16 export and
`data` to the original GSM8K test JSONL. Build both Release libraries
with the [Hopper backend](../../cmake/README.md#cuda-and-real-model-checks)
and SM 90. The reports identify each library by SHA-256. Rebuilding can
change the binary hash.

| Variant | Source or package | Prompt delay | Draft |
| --- | --- | ---: | --- |
| `base` | [Matrix writes](https://github.com/npuichigo/flash-exec/tree/a475777) | 0 | One token, full vocabulary |
| `earlier` | Same as `base` | 4 | One token, full vocabulary |
| `delta` | [Compact updates](https://github.com/npuichigo/flash-exec/tree/a6d8879) | 0 | One token, full vocabulary |
| `delay`, `late`, `ahead` | Same as `delta` | 4 | One token, full vocabulary |
| `short` | Same as `delta` | 4 | One token, first 32,768 entries |
| `vllm-4`, `vllm-jit4`, `vllm-full4` | vLLM 0.34.0 | Engine default | Four tokens |
| `sglang-4`, `sglang-5`, `sglang-mixed5` | SGLang 1.0.0 | Engine default | Four or five tokens |

All three engines use BF16, greedy decoding, no thinking, no prefix
cache and natural stops up to 512 output tokens. Flash Exec checks
every draft against the full 248,320-entry target. The shortened draft
projection can change acceptance. The peer draft lengths follow the
[earlier sweep](../serving-20261214/README.md#choosing-the-draft-length-at-each-load).
For both timed comparisons we used four draft tokens on each peer.
The main series uses default peer graph settings, vLLM async scheduling
and SGLang overlap. In the separate `peers-64` series the suffixes
`full4` and `mixed5` change graph coverage or mixed chunk scheduling.

## Toolkits

Use CUDA 12.8 for the Flash Exec build. For `vllm-4` the CUDA compiler
on the path was 12.8. The engine warned that this disabled DeepGEMM JIT.
For `vllm-jit4`, `vllm-full4` and all SGLang runs, point `CUDA_HOME`
at a CUDA 13.0 toolkit and put its `bin` and library directories first
on the respective search paths. The two toolkit settings were recorded
in the process order, outside of the JSON. They keep the same vLLM wheel.
Compiler availability alone does not establish which kernels ran.
Set `SGLANG_JIT_DEEPGEMM_PRECOMPILE=0` for SGLang.

## One process

Use one idle H100 80 GB HBM3 and pin the process to 12 local CPU cores.
Keep that GPU and affinity fixed for the whole series. Other GPUs on
the host can be active. Run each engine in its own environment.
Select the GPU with `CUDA_VISIBLE_DEVICES` and set `LIB` to the
applicable `stream.so`. Leave Flash Exec tuning variables unset.
Use the [same client](https://github.com/npuichigo/flash-exec/blob/a6d8879/tools/math_sweep.py)
for all engines. The commands below use Bash.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
clients=64
rate=0
variant=delay
order=a
root=build/recurrent
suite=scale-$clients  # use peers-64 for the second GPU
policy=mtp
engine=flash
draft=1
vocab=248320
delay=0
extra=()
case "$variant" in
  base|delta) ;;
  earlier|delay) delay=4 ;;
  late|ahead) delay=4; policy=$variant ;;
  short) delay=4; vocab=32768 ;;
  vllm-4|vllm-jit4|vllm-full4)
    engine=vllm; draft=4; export OMP_NUM_THREADS=2
    if [[ $variant == vllm-full4 ]]; then extra+=(--full-graphs); fi ;;
  sglang-4|sglang-5|sglang-mixed5)
    engine=sglang; draft=${variant: -1}; export OMP_NUM_THREADS=2
    if [[ $variant == sglang-mixed5 ]]; then extra+=(--sglang-mixed-chunk); fi ;;
  *) exit 2 ;;
esac
if [[ $engine == flash ]]; then
  extra=(--verification "$policy" --prefill-delay-steps "$delay" --poll-us 0)
fi
if ((rate)); then
  clients=64
  suite=arrivals-$rate
  extra+=(--arrival-rate "$rate")
fi
out="$root/reports/qwen3.5-0.8b/$suite"
mkdir -p "$out"
python tools/math_sweep.py "$engine" --qwen35 --model "$Q35" --data "$data" \
  --lib "$LIB" --weights "$WEIGHTS" --slots 64 --clients "$clients" \
  --context 1020 --rows 8192 --depth 2 --seed 1493 --max-tokens 512 --limit 1319 \
  --draft-tokens "$draft" --draft-vocab "$vocab" --warmup 2 --repeat 3 \
  --host-cpu "${extra[@]}" --out "$out/$variant.$order.json"
```

## Process order

Run each row left to right as `a`, then in reverse as `b`. Start a fresh
process each time. We allowed at least four seconds between processes
and checked that the card was free. Each process warms twice, then
records three complete passes. For `scale` use the given number of
continuous clients and `rate=0`. Each warmup uses 64 prompts with up
to 64 output tokens. For `arrivals` set `rate` to the suffix. Both
warmups replay the full timed workload with 64 client permits.

| Series | Order a |
| --- | --- |
| scale-8 | base delta delay earlier sglang-4 late short vllm-4 ahead |
| scale-32 | sglang-4 base delta short vllm-4 delay earlier late ahead |
| scale-64 | vllm-4 delta base sglang-5 earlier delay short ahead late |
| arrivals-25 | sglang-4 delta vllm-4 delay |
| arrivals-55 | delta sglang-4 delay vllm-4 |
| arrivals-130 | delay base delta earlier short ahead late |
| arrivals-150 | delta earlier delay base short |
| peers-64 | vllm-jit4 vllm-4 delta vllm-full4 sglang-5 sglang-mixed5 delay |

We also tried `--full-graphs --sglang-prefill-slots 64` together with
`--sglang-mixed-chunk` immediately after `delay` in order a and before
it in order b on the second GPU. Both attempts stopped before timing
with an `IndexError` in `hybrid_linear_attn_backend.py` during prefill
graph capture. The table includes every completed configuration in the
series. Compare peers within a series because device and host load vary.

## Profile the recurrent layers

Use the same 64-client command with `earlier` and `delay`, but set
`--limit 384 --repeat 1` and write into a separate directory. Keep
two warmups. In a working copy of `tools/math_sweep.py` surround
the timed pass with CUDA profiler start and stop. We used this extra
code immediately before `for rep, policy in enumerate(policies)`.

```python
import ctypes
cuda = ctypes.CDLL("libcudart.so.12")
assert cuda.cudaProfilerStart() == 0
```

Insert `assert cuda.cudaProfilerStop() == 0` after
`report["runs"].append(stats)`. Use normal Python mode with assertions
enabled. Prefix the command with the following Nsight Systems
2024.6 options and export a SQLite file for each process.

```bash
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
  --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o "$variant" python tools/math_sweep.py "${args[@]}"
nsys export -t sqlite -o "$variant.sqlite" "$variant.nsys-rep"
```

Here `args` contains the same positional and flag arguments described
above. The query below selects the full 64-slot launches. The short
tail uses other grid shapes. Compare the old mean to the sum of the
three new means after checking that launch counts agree.

```sql
SELECT s.value, k.gridX, k.gridY, COUNT(*), AVG(k.end - k.start) / 1000.0 AS mean_us
FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
JOIN StringIds AS s ON s.id = k.demangledName
WHERE (s.value LIKE '%decode_delta%' AND k.gridX = 1024)
   OR (s.value LIKE '%filter_pairs%' AND k.gridX = 1024)
   OR (s.value LIKE '%advance_pairs%' AND k.gridY = 1024)
   OR (s.value LIKE '%gate_pairs%' AND k.gridX = 2048)
GROUP BY s.value, k.gridX, k.gridY
```

## Validate

Run from the repository root. The first command checks the 108 JSON
reports, process pairs, settings, per-question scores, delivery counts,
CSV and generated tables. It needs only Python. In [outcomes.tsv](outcomes.tsv)
each character marks a correct (`+`), wrong (`-`) or unparsed (`.`)
answer in question order. The last column counts distinct per-request
token timestamps. Multiple tokens delivered together share a timestamp.

```bash
study=results/recurrent-20261215
python3 -B "$study/summary.py" --check
python3 -B results/serving-20261214/rescore.py "$root/reports" "$data" \
  qwen3.5-0.8b "$Q35" --reference "$study"
```

The second command needs the matching original JSON and NPZ archive,
original tokenizer and test split. It replays the score and checks the
saved token and delivery clocks against the published reports. A fresh
GPU run will have different clocks. Use `--rescore` with its own JSON
and NPZ files to check it independently.
