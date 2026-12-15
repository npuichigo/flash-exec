# Reproduce the frame controls

## Build the two windows

Use the [model and test split](../serving-20261214/reproduce.md#models-and-environment)
for Qwen3-0.6B, the same BF16 export for both windows, CUDA 12.8 and
FlashInfer 0.7.7. See the [Hopper build](../../cmake/README.md#cuda-and-real-model-checks)
for the header location. Set `FI` to the FlashInfer data directory.
Build from a fresh working copy of [868b20d](https://github.com/npuichigo/flash-exec/tree/868b20d).
Keep `study` set to the absolute path of this results directory in
the checkout with the reports.

```bash
root="$PWD/build/controls"
cmake -S . -B "$root" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=90 -DFLASH_EXEC_BACKEND=hopper \
  -DFLASH_EXEC_BUILD_QWEN35=OFF -DFLASH_EXEC_BUILD_STREAM=ON \
  -DFLASH_EXEC_BUILD_BENCHMARKS=ON -DFLASH_EXEC_TEST_ATTENTION=ON \
  -DFLASH_EXEC_TEST_WEIGHTS="$WEIGHTS" -DFLASH_EXEC_FLASHINFER_ROOT="$FI"
cmake --build "$root"
ctest --test-dir "$root" --output-on-failure
cp "$root/stream.so" "$root/sender.so"
patch --fuzz=0 -p1 <"$study/fifo.patch"
cmake --build "$root"
ctest --test-dir "$root" --output-on-failure
cp "$root/stream.so" "$root/fifo.so"
for window in sender fifo; do
  objcopy --dump-section ".nv_fatbin=$root/$window.bin" \
    "$root/$window.so" "$root/inspection.so"
done
cmp "$root/sender.bin" "$root/fifo.bin"
```

Both builds passed 37 tests each. Both embedded CUDA sections had
SHA-256 `dc57deb66d012df3ee0a4d87e431894c6cb3d55d34e1551a37ce62fdf583ce6b`.
[frames.py](frames.py) pins the two complete library hashes for the
original reports. Local rebuilds can produce different hashes.

## Run the schedule

Use one idle H100 80 GB HBM3 per process, with a fixed set of 12
physical CPU cores on its socket. Card A and card B ran on different
hosts. Other GPUs on each host could be active. Use the same Python
environment for each window with `nvidia-ml-py` installed and NVML GPM
available. Set `MODEL` to the model directory, `WEIGHTS` to the FXQ
export and `data` to the GSM8K test JSONL. Start without `FLASH_*`
overrides. Choose the device with `CUDA_VISIBLE_DEVICES`.

[plan.py](plan.py) emits the 192 processes in order. Set `card` to
`a` or `b`. Use the same card and affinity through all four blocks.
Check that the device is idle before every run.

```bash
set -euo pipefail
card=a
cores=0-11
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export FLASH_ATTENTION=flashinfer FLASH_BACKEND=custom FLASH_FAST=1
export FLASH_KV_TOKENS=131072 FLASH_MMA=0
python3 -B "$study/plan.py" > "$root/plan.csv"
while IFS=, read -r device block pos name window depth layers wait ops graphs copy path; do
  [[ $device == "$card" ]] || continue
  sleep 4
  export FLASH_OPS="$ops" FLASH_GRAPHS="$graphs" FLASH_COPY_STREAM="$copy"
  export FLASH_LOOKAHEAD_LAYERS="$layers"
  out="$root/reports/$path"
  mkdir -p "$(dirname "$out")"
  taskset -c "$cores" python tools/math_sweep.py flash \
    --model "$MODEL" --weights "$WEIGHTS" --lib "$root/$window.so" \
    --data "$data" --context 2048 --slots 128 --rows 8192 --clients 64 \
    --depth "$depth" --poll-us "$wait" --max-tokens 512 --limit 1319 \
    --seed 1493 --warmup 2 --repeat 3 --host-cpu --gpu-activity --out "$out"
done < "$root/plan.csv"
```

The first block shuffles the 12 settings. The two windows for each
setting run consecutively, one process at a time. The following block
reverses the order, including which window runs first. The last two
blocks use a second shuffle. Both windows get two first positions
within each setting on each card.

## Measurement and uncertainty

Each process warms twice on 128 questions. Each measured pass then
runs all 1,319 questions through a local client with continuous refill.
Tokenization, setup, warmup, grading and HTTP are outside the clock.
We sum durations, tokens, CPU time and hits before dividing. The first
token, inter-token gap and completion columns report medians of
per-pass p95s. Refill excludes the initial 64 requests.

- Process CPU includes the Python client, engine worker and helper
  threads. The [reader](../../tools/host_cpu.py) uses Linux process
  counters. A thread asleep between checks uses little CPU time.
- [NVML GPU activity](../../tools/math_sweep.py) covers the entire
  device. We weight each percentage by pass duration. It counts time
  with compute or graphics work active, regardless of SM occupancy.
- The [contrasts](contrasts.csv) use `100 × (candidate / reference − 1)`.
  Each of eight pairs keeps the three passes from a process together.
  The [paired calculation](../blocks.py) draws four matched blocks
  with replacement on each card and pools again. It evaluates all
  65,536 ordered draws using their multiset weights. The endpoints
  are the 2.5th and 97.5th percentiles. These intervals describe
  variation within this experiment. They do not account for choosing
  among multiple comparisons, other workloads or other machines.

## Check the data

Run the first command from the checkout containing the study. It uses
only Python. The second needs the original JSON and NPZ pairs plus the
model tokenizer and the official test split. It independently decodes
and grades the saved tokens and checks their delivery timestamps.

```bash
python3 -B "$study/frames.py" --check
python -B "$study/../serving-20261214/rescore.py" "$root/reports" \
  "$data" qwen3-0.6b "$MODEL" --reference "$study"
```
