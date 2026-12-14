# Reproduce the graph and scheduling comparisons

[Results](README.md) · [Client and options](../../benchmarks/serving.md) · [Summarizer](summary.py)

## Check the tables without GPUs

Run the following from the checkout root using Python 3.10 or later.
The checks use the standard library. They match the workload, engine
options, build digests, arrival schedules, pass counts and per-question
scores before calculating rates. The process table preserves the order
labels. The pooled rows combine the two rotations only.
There are 190 process reports covering 726 timed passes, or 957,594
graded replies. The per-card rows and their pooled rows share data.

```sh
r=results/overhead-20261214
python3 "$r/summary.py" | diff -u "$r/summary.csv" -
python3 "$r/summary.py" --individual | diff -u "$r/processes.csv" -
python3 tools/compare_serving.py "$r"/reports/qwen3-0.6b/second/*.json
```

Each line of [outcomes.tsv](outcomes.tsv) corresponds to a report and
zero-based pass. Its 1,319 characters follow test file order. A plus
means the strict answer was correct, a minus means it was wrong and a
dot means the grader found no valid final answer. All quoted scores
use the strict grader, including truncated replies in the denominator.

The optional raw archive adds the generated token IDs, predictions,
labels and delivery times in NPZ files. Set `RAW` to the extracted
`reports` directory, `data` to the [pinned test split](../serving-20261214/reproduce.md#check-the-results-on-a-cpu)
and `Q06`, `Q17` and `Q4` to the local tokenizer directories. This
repeats decoding and grading on CPU and checks the stop conditions,
clock order, calculated metrics and completion hashes.

```sh
r=results/overhead-20261214
verify=results/serving-20261214/rescore.py
python "$verify" --reference "$r" "$RAW" "$data" qwen3-0.6b "$Q06"
python "$verify" --reference "$r" "$RAW" "$data" qwen3-1.7b "$Q17"
python "$verify" --reference "$r" "$RAW" "$data" qwen3-4b "$Q4"
```

## Run one configuration

Use the [same models, export and engine environments](../serving-20261214/reproduce.md#models-and-environment).
Build the [Hopper backend](../../cmake/README.md#cuda-and-real-model-checks)
with benchmarks enabled. Each invocation needs one idle H100 80 GB,
the local checkpoint in `MODEL`, the JSONL test file in `data` and the
engine's own Python environment with `nvidia-ml-py` installed. For Flash
Exec, point `WEIGHTS` to the model export and `LIB` to the corresponding
`stream.so`. The primary study used the [parallel attention implementation](https://github.com/npuichigo/flash-exec/commit/ce538a2).
Choose the GPU and 16 physical cores on its local socket, then set
`engine`, `size` and a separate output path per process.

```bash
engine=flash       # flash, vllm or sglang
size=0.6          # 0.6, 1.7 or 4
gpu=0
cores=0-15
out=build/check/$size-$engine-a.json
mkdir -p "$(dirname "$out")"
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
opts=()
case $engine in
  flash)
    export FLASH_BACKEND=custom FLASH_ATTENTION=flashinfer FLASH_FAST=1
    export FLASH_KV_TOKENS=131072 FLASH_GRAPHS=1 FLASH_OPS=sender FLASH_MMA=0
    if [[ $size = 4 ]]; then export FLASH_MMA=2; fi
    opts=(--lib "$LIB" --weights "$WEIGHTS" --depth 2)
    ;;
  vllm)
    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
    grid=$(python3 -c 'print(",".join(map(str,[1,2,4,*range(8,257,8),*range(288,513,32),*range(576,1025,64)])))')
    opts=(--full-graphs --vllm-capture-sizes "$grid")
    ;;
  sglang)
    opts=(--sglang-mixed-chunk)
    if [[ $size != 4 ]]; then opts+=(--full-graphs --sglang-prefill-slots 64); fi
    ;;
esac
load=(--clients 64 --warmup 2 --repeat 4)
numactl --physcpubind="$cores" python tools/math_sweep.py "$engine" \
  --model "$MODEL" --data "$data" --slots 128 --context 2048 --rows 8192 \
  --max-tokens 512 --limit 1319 --seed 73 --gpu-activity --out "$out" \
  "${load[@]}" "${opts[@]}"
```

The script writes a JSON report and an NPZ. Arrival runs also write
a microsecond schedule. Pass `--rescore` to check a run in place. The
recorded arrival reports include the percentile from dispatch to first
token, recomputed from their original per-request timestamps. All
previous metrics were checked before adding that field.

## Process order and variants

Each configuration starts a fresh process. Within it, warm up twice
with the first 128 questions, then measure four passes over the whole
split. The arrival cases below use longer warmups and three passes.
All rates pool total counts over total seconds. For latency we average
the per-pass p95s, with each pass receiving equal weight.

* **Rotation and second.** For 0.6B run vLLM, Flash Exec, SGLang. For
  1.7B run SGLang, vLLM, Flash Exec. For 4B run Flash Exec, SGLang,
  vLLM. Move the first engine to the end after each round. Files labeled
  a, b and c give all three rotations. Repeat on a second card on the
  other socket of the same host. The measured core sets were 24–39 and
  84–99. Each process uses one GPU. Each engine contributes 24 passes
  per model to the pooled comparison.
* **Coverage.** Use the [earlier build](https://github.com/npuichigo/flash-exec/commit/74af2a8)
  with depth two or one. For vLLM try the default, full graphs alone
  and full graphs with the 51 capture sizes above. For SGLang try the
  default, mixed chunks alone, full graphs alone and mixed chunks with
  full graphs covering 64 request slots. Use two process orders, the
  second reversing the first. The last two SGLang cases were separate
  paired runs. These and the next two series allowed all CPUs on the
  card's local socket.
* **Stages.** Use the earlier build, the [mixed-size buckets](https://github.com/npuichigo/flash-exec/commit/333c6d8)
  and the parallel build with two frames, plus the parallel build with
  one frame. Repeat the tuned vLLM case and use SGLang mixed chunks
  with full graphs and 64 slots for every size here. Run in reverse
  order for the second round.
* **Scheduling.** Use 0.6B and the tuned graph settings. Compare Flash
  Exec depths one and two. Compare each baseline with and without
  `--disable-overlap`. Run Flash Exec on, vLLM off, SGLang on,
  Flash Exec off, SGLang off, vLLM on. Then reverse the order.
* **Rate.** On 0.6B replace `load` with
  `(--clients 64 --warmup 2 --repeat 3 --arrival-rate 220)` and repeat
  for 100 and 160. Each warmup and measured pass uses the same 1,319
  arrivals, with exponential gaps rescaled to the requested mean rate.
  The first order was Flash Exec 100, vLLM 160, SGLang 220, SGLang 100,
  Flash Exec 160, vLLM 220, vLLM 100, SGLang 160, Flash Exec 220.
  The second order reversed it. These and the following runs used cores
  40–55 and one other card on the first socket.
* **Client limit.** Keep the 220 trace and engine settings, including
  SGLang's 64 graph slots. Run vLLM 128, Flash Exec 64, SGLang 128,
  vLLM 64, Flash Exec 128, SGLang 64, then reverse, where the number
  is the client limit. Capacity stays at 128.
* **Graph slots.** With 128 clients on that trace, set SGLang's
  `--sglang-prefill-slots` to 128, 64, 64 and 128 in that order.

The early coverage and stages measurements used the same prompt,
streaming, timing and scoring functions with an external counter
reader. Their records were converted to the common schema. A null
seed denotes greedy decoding without a seed override. For those runs
and the first vLLM scheduling-off run the capture grid went through
the shared `cudagraph_capture_sizes` setting. The prefill-specific
option in the command above resolved to the same Qwen3 capture sizes
in this environment. Separate fixed-length probes after those timed
passes are excluded.

## Counters and limits

The [GPU meter](../../benchmarks/serving.md) samples NVML GPM just
outside each timed pass. We observed one GPU process per measured
device when sampling at 200 ms intervals. In the first 64-slot control
the external PID and CPU monitors restarted during warmup. Their
samples span all three timed passes. Short jobs could be missed.
Other cards on this host ran work concurrently. No clocks were locked.

For the rotations and arrival runs a separate process read Linux
`scaling_cur_freq` about every 250 ms. For each core it weighted the
reading by the change in CPU ticks from `/proc/stat` excluding idle
and I/O wait. The saved `host_clock` records contain counts of samples,
busy ticks and the sum of kHz times busy ticks across the selected
cores. These readings include other work and the sampler. They are
context for run variation. They do not isolate the engine's clock
speed or measure the effect of changing CPU frequency. The replay
command needs no host frequency collection.
