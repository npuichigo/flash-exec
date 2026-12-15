# Reproduce the split-page comparison

Use the [models, tokenizer and dataset](../serving-20261214/reproduce.md#models-and-environment)
and the [Hopper build](../../cmake/README.md#cuda-and-real-model-checks)
with CUDA 12.8, SM 90 and FlashInfer 0.7.7. Both Flash Exec libraries
are Release builds. Build the [baseline](https://github.com/npuichigo/flash-exec/tree/9c2f779)
and [split policy](https://github.com/npuichigo/flash-exec/tree/a475777)
separately. Set `LIB` to the chosen `stream.so` and set `WEIGHTS` to the
corresponding BF16 FXQ export. Use the [same client](https://github.com/npuichigo/flash-exec/tree/a475777/tools)
for all four backends. The saved hashes identify the original binaries.
A rebuild can have a different hash.

## Order

Use an idle H100 80 GB HBM3 and 12 physical CPU cores on the same
socket. Keep both fixed for all runs on one model. The two model
sizes ran on different cards. Other GPUs on the host could be busy.

| Size | Order a |
| --- | --- |
| 0.6B | baseline, split, vllm, sglang |
| 1.7B | sglang, vllm, split, baseline |

Run each row left to right, then in reverse for order `b`. Each entry
starts with the fixed lengths. For **each** Flash Exec entry, follow
that with GSM8K at eight clients, then 64 clients. Use a fresh
process for each workload, leave at least four seconds between
processes and check the device is idle.

## One process

Set `MODEL` to the local model directory and `data` to the GSM8K test
JSONL. Select the GPU with `CUDA_VISIBLE_DEVICES`. Activate the
appropriate Python environment, clear any `FLASH_*` overrides and set
`CUDA13` to a CUDA 13.0 toolkit for the SGLang 1.0.0 JIT compiler.
vLLM 0.34.0 and SGLang use the same explicit prefill graph settings
as in the [planning comparison](../planning-20261215/reproduce.md).

```bash
root=build/slices
size=0.6
cores=0-11
case_name=split
order=a
suite=fixed  # fixed, scale-8 or scale-64
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
family=qwen3-${size}b
opts=()
case "$case_name" in
  baseline|split)
    engine=flash
    export FLASH_ATTENTION=flashinfer FLASH_BACKEND=custom FLASH_OPS=sender
    export FLASH_FAST=1 FLASH_GRAPHS=1 FLASH_KV_TOKENS=131072 FLASH_MMA=0
    export FLASH_LOOKAHEAD_LAYERS=0
    wait=0
    if [[ $suite != fixed ]]; then wait=50; fi
    opts=(--lib "$LIB" --weights "$WEIGHTS" --depth 2 --poll-us "$wait")
    ;;
  vllm)
    engine=vllm
    export OMP_NUM_THREADS=2
    grid=$(python3 -c 'print(",".join(map(str,[1,2,4,*range(8,257,8),*range(288,513,32),*range(576,1025,64)])))')
    opts=(--full-graphs --vllm-capture-sizes "$grid")
    ;;
  sglang)
    engine=sglang
    export OMP_NUM_THREADS=2 CUDA_HOME="$CUDA13"
    export CC=gcc CXX=g++ SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
    export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib"
    opts=(--sglang-mixed-chunk --full-graphs --sglang-prefill-slots 64)
    ;;
  *) exit 2 ;;
esac
out="$root/reports/$family/$suite"
mkdir -p "$out"
common=("$engine" --model "$MODEL" --slots 128 --context 2048 --rows 8192
        --warmup 2 --repeat 3 "${opts[@]}" --out "$out/$case_name.$order.json")
if [[ $suite == fixed ]]; then
  taskset -c "$cores" python tools/stream_sweep.py "${common[@]}" \
    --clients 1,4,8,16,32,64 --shapes 128x128,384x128,256x512,768x128,1536x128 --rounds 2
else
  taskset -c "$cores" python tools/math_sweep.py "${common[@]}" --data "$data" \
    --clients "${suite#scale-}" --max-tokens 512 --limit 1319 --seed 1493 --host-cpu
fi
```

## Correctness and reporting

For the independent BF16 reference, build the split revision's
`flash-exec` CLI with `FLASH_EXEC_BUILD_QWEN35=OFF`. Set `BIN` to that
executable. For each model run with the same Flash Exec environment
as above. The test selects the page budgets and graph modes itself.

```bash
python tests/paged.py "$BIN" --weights "$WEIGHTS" --model "$MODEL" \
  --out "$root/$family.json"
```

From the repository root, the first command below needs only Python
and checks the published reports, question outcomes, reference
summaries and generated tables. The next two also require the
original output and timestamp archives, and the last one uses the
original model tokenizer. Repeat the last command for each size.

```bash
study=results/slices-20261215
python3 -B "$study/summary.py" --check
python -B "$study/summary.py" --check --timings "$root/reports"
python -B results/serving-20261214/rescore.py "$root/reports" "$data" \
  "$family" "$MODEL" --reference "$study"
```

Independent reruns have their own timestamps. Use `tools/math_sweep.py` with
`--rescore` to grade the new run against its
own saved outputs.
