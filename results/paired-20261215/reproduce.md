# Reproduce the Qwen3.5 comparison

Use the [model, tokenizer and test split](../serving-20261214/reproduce.md#models-and-environment)
and [Qwen3.5 export instructions](../../docs/guide.md#qwen35-with-multi-token-prediction).
Set `Q35` to the local model directory, `WEIGHTS` to its BF16 export and
`data` to the original GSM8K test JSONL. Build both Release libraries
with the [Hopper backend](../../cmake/README.md#cuda-and-real-model-checks)
and SM 90. The reports identify each library by SHA-256. Rebuilding can
change the binary hash.

| Variant | Source or package | Prompt delay | Draft |
| --- | --- | ---: | --- |
| `prior` | [Separate attention](https://github.com/npuichigo/flash-exec/tree/5837419) | 0 | One token, full vocabulary |
| `earlier` | Same library as `prior` | 4 | One token, full vocabulary |
| `paired` | [Paired attention](https://github.com/npuichigo/flash-exec/tree/b274611) | 0 | One token, full vocabulary |
| `delay` | Same library as `paired` | 4 | One token, full vocabulary |
| `short` | Same library as `paired` | 4 | One token, first 32,768 entries |
| `vllm-4` | vLLM 0.34.0 | Engine default | Four tokens |
| `sglang-4`, `sglang-5` | SGLang 1.0.0 | Engine default | Four or five tokens |

All three engines use BF16, greedy decoding, no thinking, no prefix
cache and natural stops up to 512 output tokens. Flash Exec checks
every draft against the full 248,320-entry target. The shortened draft
projection can change acceptance. The peer draft lengths follow the
[earlier sweep](../serving-20261214/README.md#choosing-the-draft-length-at-each-load).
For both timed comparisons we used four draft tokens on each peer.
Peer graph settings are defaults, with async scheduling enabled in
vLLM and overlap enabled in SGLang. This is a comparison of specific
configurations. Other settings may be faster.

## One process

Use one idle H100 80 GB HBM3 and pin the process to 12 local CPU cores.
Keep that GPU and affinity fixed for the whole series. Other GPUs on
the host can be active. Run each engine in its own environment.
Select the GPU with `CUDA_VISIBLE_DEVICES` and set `LIB` to the
applicable `stream.so`. Leave Flash Exec tuning variables unset.
Use the [same client](https://github.com/npuichigo/flash-exec/blob/b274611/tools/math_sweep.py)
for all engines. Later clients record extra first-token percentiles.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
clients=64
rate=0
variant=delay
order=a
root=build/paired
suite=scale-$clients
engine=flash
draft=1
vocab=248320
delay=0
extra=()
case "$variant" in
  prior|paired) ;;
  earlier|delay) delay=4 ;;
  short) delay=4; vocab=32768 ;;
  vllm-4) engine=vllm; draft=4; export OMP_NUM_THREADS=2 ;;
  sglang-4|sglang-5) engine=sglang; draft=${variant##*-}; export OMP_NUM_THREADS=2 ;;
  *) exit 2 ;;
esac
if [[ $engine == flash ]]; then
  extra=(--verification mtp --prefill-delay-steps "$delay" --poll-us 0)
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
| scale-8 | prior paired delay earlier sglang-4 short vllm-4 |
| scale-32 | sglang-4 prior paired short vllm-4 delay earlier |
| scale-64 | vllm-4 paired prior sglang-5 earlier delay short |
| arrivals-25 | sglang-4 paired vllm-4 delay |
| arrivals-55 | paired sglang-4 delay vllm-4 |
| arrivals-130 | delay prior paired earlier |
| arrivals-150 | paired earlier delay prior |

## Validate

Run from the repository root. The first command checks the 74 JSON
reports, process pairs, settings, per-question scores, delivery counts,
CSV and generated tables. It needs only Python. In [outcomes.tsv](outcomes.tsv)
each character marks a correct (`+`), wrong (`-`) or unparsed (`.`)
answer in question order. The last column counts distinct per-request
token timestamps. Multiple tokens delivered together share a timestamp.

```bash
study=results/paired-20261215
python3 -B "$study/summary.py" --check
python3 -B results/serving-20261214/rescore.py "$root/reports" "$data" \
  qwen3.5-0.8b "$Q35" --reference "$study"
```

The second command needs the matching original JSON and NPZ archive,
original tokenizer and test split. It replays the score and checks the
saved token and delivery clocks against the published reports. A fresh
GPU run will have different clocks. Use `--rescore` with its own JSON
and NPZ files to check it independently.
