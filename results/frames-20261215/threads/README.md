# How much CPU time does the frame window use?

The [first experiment](../README.md#cpu-time-needs-a-separate-measurement)
measured 12.57% more process CPU time for the sender window with a
50 µs wait. The process includes both the serving worker and the
Python streaming client. We repeated the experiment with the **same
two libraries**, measuring those threads separately.

At 12 allowed cores and 50 µs, the sender worker used **0.12 more CPU
µs/token**. The client used **0.27 less**. Total CPU time changed by
−2.04%, with a paired interval from −10.71% to +6.19%. The increase
in whole-process CPU time from the first experiment did not repeat.

[Per-card results](summary.csv) · [Matched comparisons](contrasts.csv) · [Outcomes](outcomes.tsv) · [Measurement patch](measure.patch)

## Time per output token

Each cell lists **sender / manual FIFO** in microseconds. Each number
pools 24 passes with 64 continuously refilled clients. Zero wait means
the worker yields after a miss. At 50 µs it can sleep until new work
arrives or the timeout expires.

| Cores allowed | Wait µs | Worker CPU | Client CPU | Process CPU | Elapsed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 0 | 32.31 / 32.26 | 4.10 / 3.99 | 36.45 / 36.29 | 32.39 / 32.40 |
| 12 | 50 | 2.71 / 2.59 | 4.30 / 4.57 | 7.05 / 7.19 | 32.45 / 32.44 |
| 2 | 0 | 32.25 / 32.28 | 3.59 / 3.62 | 35.85 / 35.90 | 32.37 / 32.36 |
| 2 | 50 | 2.57 / 2.58 | 3.62 / 3.69 | 6.19 / 6.28 | 32.43 / 32.44 |

| Cores | Wait µs | Worker CPU change | Paired 95% interval | Sender higher | Elapsed change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 0 | +0.15% | −0.23% to +0.70% | 3/8 | −0.03% |
| 12 | 50 | +4.70% | +1.05% to +8.73% | 7/8 | +0.01% |
| 2 | 0 | −0.08% | −0.48% to +0.32% | 3/8 | +0.04% |
| 2 | 50 | −0.68% | −1.71% to +0.46% | 2/8 | −0.03% |

The 12-core worker difference at 50 µs is measurable in these eight
pairs. It includes submitting GPU work, checking completions and
waking up. It cannot isolate the CPU cycles spent in sender operations.
The two-core result shows why the CPU affinity belongs in a benchmark.
Both windows spent far less CPU time when the worker could sleep.
Both delivered about 130 correct answers/s in all four settings.

## How the clocks work

The Linux client briefly gives itself a distinct thread name while
opening the library, then restores its name. Threads created during
that call inherit the marker. GPU driver threads can inherit it too.
After warmup the harness requires that one marked thread has used at
least ten times as much CPU as the others combined. It checks that
the same worker is still dominant after each pass.

The worker measurement uses the runtime counter in
`/proc/self/task/<tid>/schedstat`. It excludes time spent waiting for
a CPU. We also record that wait, the number of times the thread ran
and its voluntary and involuntary switches. Client and process time
come from `thread_time_ns` and `process_time_ns`. The process includes
helper threads. Readings use slightly different boundaries and can
differ by a small amount even with no helpers. The checker compares
process time with the original process ticks and client time with the
client's scheduler counter.

Each process warmed up twice and made three timed passes. The paired
intervals [resample whole launch blocks](../../blocks.py) within each
GPU, keeping both windows and all three passes together. They describe
repeatability on these cards. The 20 reported comparisons have no
multiple-testing correction. CPU affinity restricts the whole process,
with no reserved core for either thread. Other software can run on
the same cores.

## Reproduce

Follow [the build and model instructions](../reproduce.md#build-the-two-windows).
Use the same two cards and the same first 12 cores on their respective
sockets throughout. Choose one card and CPU set at a time. Set `study`
to the absolute path of the **parent** frame study, `root` to the
directory containing `sender.so` and `fifo.so`. From the same pinned
source tree, apply the Python-only patch once. Use an idle GPU before
each process. Set `CUDA_VISIBLE_DEVICES` for the selected card.

```bash
set -euo pipefail
patch --fuzz=0 -p1 <"$study/threads/measure.patch"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export FLASH_ATTENTION=flashinfer FLASH_BACKEND=custom FLASH_FAST=1
export FLASH_GRAPHS=1 FLASH_OPS=sender FLASH_KV_TOKENS=131072 FLASH_MMA=0
export FLASH_COPY_STREAM=1 FLASH_LOOKAHEAD_LAYERS=0
card=a
first=0
python3 -B "$study/threads/order.py" "$card" > "$root/$card.txt"
while read -r block pos cores wait window; do
  sleep 4
  group="$root/threads/reports/qwen3-0.6b/cores-$cores-$wait"
  mkdir -p "$group"
  taskset -c "$first-$((first + cores - 1))" python tools/math_sweep.py flash \
    --model "$MODEL" --weights "$WEIGHTS" --lib "$root/$window.so" \
    --context 2048 --slots 128 --rows 8192 --warmup 2 --data "$data" \
    --clients 64 --seed 1493 --max-tokens 512 --depth 2 --poll-us "$wait" \
    --repeat 3 --host-cpu --gpu-activity --limit 1319 \
    --out "$group/$window.$card$block.json"
done < "$root/$card.txt"
```

Repeat the loop and order generation with `card=b` on the second GPU.
The [order generator](order.py) reverses adjacent blocks and alternates
the order of the implementations. From the checkout with the reports,
validate the saved 64 processes, 192 passes and 253,248 question grades
with the standard library.

```bash
python3 -B results/frames-20261215/worker.py --check
```

We regraded the original token IDs using
[rescore.py](../../serving-20261214/rescore.py). To verify the same
archive locally, use those JSON and NPZ files with the original
tokenizer and GSM8K split. A fresh run has its own timestamps.

```bash
python3 -B results/serving-20261214/rescore.py "$root/threads/reports" "$data" \
  qwen3-0.6b "$MODEL" --reference "$study/threads"
```
