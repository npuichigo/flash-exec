# Reproduce the Qwen3 planning comparison

Use the [same models, export, test set and engine environments](../serving-20261214/reproduce.md#models-and-environment).
Build [this revision](https://github.com/npuichigo/flash-exec/tree/868b20d)
in Release mode for the [Hopper backend](../../cmake/README.md#cuda-and-real-model-checks)
with CUDA 12.8, SM 90 and the FlashInfer 0.7.7 headers. Rebuild after
changing headers. See the [prefill check](../async-20261214/diagnostics/attention.md)
for the reason. Use the same tokenizer and BF16 checkpoint
within each series. For Flash Exec, `LIB` names the built `stream.so` and
`WEIGHTS` its matching FXQ export. The reports identify the exact library
by SHA-256. Rebuilding it may change the hash.

## One process

Select an idle H100 80 GB HBM3, use 12 physical cores on its socket
and keep that assignment through both orders. Other cards on the host
were active. Set `MODEL` to the local model directory and `data` to the
GSM8K test JSONL. Use the selected engine's Python environment.
Start without any `FLASH_*` overrides. For the SGLang 1.0.0 environment
set `CUDA13` to a CUDA 13.0 toolkit. We used its compiler for JIT kernels
and disabled DeepGEMM precompilation.

```bash
size=0.6
rate=0
case_name=late-500
order=a
gpu=0
cores=0-11
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
opts=()
case "$case_name" in
  vllm)
    engine=vllm
    export OMP_NUM_THREADS=2
    grid=$(python3 -c 'print(",".join(map(str,[1,2,4,*range(8,257,8),*range(288,513,32),*range(576,1025,64)])))')
    opts=(--full-graphs --vllm-capture-sizes "$grid")
    ;;
  sglang)
    engine=sglang
    export OMP_NUM_THREADS=2
    export CUDA_HOME="$CUDA13" CC=gcc CXX=g++ SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
    export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib"
    opts=(--sglang-mixed-chunk)
    if [[ $size != 4 ]]; then opts+=(--full-graphs --sglang-prefill-slots 64); fi
    ;;
  one-*|early-*|late-*)
    engine=flash
    export FLASH_ATTENTION=flashinfer FLASH_BACKEND=custom FLASH_OPS=sender
    export FLASH_FAST=1 FLASH_GRAPHS=1 FLASH_KV_TOKENS=131072 FLASH_MMA=0
    if [[ $size == 4 ]]; then export FLASH_MMA=2; fi
    depth=2
    export FLASH_LOOKAHEAD_LAYERS=0
    case "${case_name%-*}" in
      one) depth=1 ;;
      late) export FLASH_LOOKAHEAD_LAYERS=6 ;;
    esac
    opts=(--lib "$LIB" --weights "$WEIGHTS" --depth "$depth" --poll-us "${case_name##*-}")
    ;;
  *) exit 2 ;;
esac

root=build/planning
suite=scale-64
if ((rate)); then
  suite=arrivals-$rate
  opts+=(--arrival-rate "$rate")
fi
family=qwen3-${size}b
out="$root/reports/$family/$suite"
mkdir -p "$out"
taskset -c "$cores" python tools/math_sweep.py "$engine" --model "$MODEL" \
  --data "$data" --slots 128 --context 2048 --rows 8192 --clients 64 \
  --max-tokens 512 --limit 1319 --seed 1493 --warmup 2 --repeat 3 --host-cpu \
  "${opts[@]}" --out "$out/$case_name.$order.json"
```

## Run order

Use `rate=0` for continuous clients. A positive rate replays the same
1,319 seeded arrival times on every engine. Inter-arrival times have
exponential gaps rescaled to the target mean. All engines use greedy
decoding, natural stops, no thinking and no prefix cache. The peer
options come from the [graph sweep](../overhead-20261214/README.md).
The scheduler field in each report verifies that vLLM ran asynchronously
and that SGLang overlap was enabled.

Run each row left to right as `a` and in reverse as `b`. Start a fresh
process each time. We allowed at least four seconds between processes and
checked for an idle card. Each process warms up twice, then times three
passes. Continuous warmups use the first 128 questions, timed warmups the
entire arrival trace. The 512-token cap applies to both.

| Qwen3 | Requests/s | Process order a |
| --- | --- | --- |
| 0.6B | Continuous | one-500 early-500 late-500 vllm late-50 early-50 one-50 sglang early-0 late-0 one-0 |
| 1.7B | Continuous | sglang early-0 late-0 one-0 one-500 early-500 late-500 vllm late-50 early-50 one-50 |
| 4B | Continuous | late-50 early-50 one-50 sglang early-0 late-0 one-0 one-500 early-500 late-500 vllm |
| 0.6B | 140 | early-500 vllm late-500 one-500 late-50 sglang early-50 |
| 1.7B | 90 | late-50 sglang early-50 early-500 vllm late-500 one-500 |
| 4B | 55 | vllm late-500 one-500 late-50 sglang early-50 early-500 |

The suffix on a Flash Exec configuration is the requested wait in
microseconds after a missed poll. Zero yields the CPU. A submission,
queued cancellation or shutdown can end a positive wait early. With one
frame (`one`), the worker must see readback before reusing the frame.
With two it can plan immediately (`early`) or when the GPU reaches
attention six layers from the end (`late`).

## Verify the clocks and answers

```bash
study=results/planning-20261215
python3 -B "$study/summary.py" --check
```

This CPU check uses the Python standard library. Each report and pass in
[outcomes.tsv](outcomes.tsv) records one grade per question (`+` correct,
`-` wrong and `.` unparsed), the count of distinct delivery times within
requests, and one first-token latency in microseconds per question. For
timed arrivals the dispatch column holds the dispatch delay for each
question. Each list is in original question order. For continuous
clients the first 64 items form the initial group and the remaining
1,255 form the refill group.

Recompute p50, p90, p95 and p99 by sorting the relevant times and
interpolating at `(n - 1) * p / 100`. For timed arrivals, subtract each
request’s dispatch delay before computing after-dispatch p95. Each
summary clock is the median of six per-pass percentiles. Rate and CPU
columns divide pooled totals, including the entire ramp and drain.
CPU time is [sampled across the process tree](../../tools/host_cpu.py).

Raw output tokens and subsequent token timestamps remain outside the
repository. With the matching original JSON and NPZ files, set `family`
and `MODEL` for each of the three sizes and run the independent grader.

```bash
python3 -B results/serving-20261214/rescore.py "$root/reports" "$data" \
  "$family" "$MODEL" --reference "$study"
```

A fresh measurement has different timestamps. To check it against its
own archive, use [the client's rescore option](../../benchmarks/serving.md).
