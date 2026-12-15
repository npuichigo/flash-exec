# Can the worker sleep without starving the GPU?

At 64 clients, the Flash Exec worker used **0.071 CPU cores** and
delivered **127.64 correct answers/s** with two frames and a 500 µs
wait. With one frame the same wait brought throughput down to
**106.15**. With active polling, both delivered about 128 correct/s.

Here is the [C++ configuration](../../../include/flash/batch.hpp).
The wait is optional. By default the worker yields after a missed poll.

```cpp
flash::Limits limits{.slots = 128, .context = 2048, .rows = 8192,
                     .depth = 2, .poll_us = 500};
```

The [worker](../../../src/engine/engine.cpp#L343-L372) can queue the next
GPU step before it checks the previous readback. The GPU reads its own
last sample. A second stream copies the IDs to the CPU. With only one
frame the worker needs to observe completion before launching again.
Both versions use the same [sender window](../../../include/flash/frames.hpp),
CUDA Graphs and model kernels.

Use the [interactive traces](../timeline/README.md) to see when the
worker submitted the next step, when the GPU started it and when the
worker observed the current result.

## Change the wait and the number of frames

Each row pools six full GSM8K passes. A wait is the requested duration
after a missed check. New submissions, queued cancellations or shutdown
can interrupt it. The operating system can wake the thread late. An
active worker yields between polls. A completion alone does not wake a
sleeping worker in this experiment.

| Clients | Frames | Wait | CPU cores | Correct/s | Output tokens/s | First p95 (ms) | Gap p95 (ms) | Full p95 (ms) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1 | Active | 1.000 | 127.78 | 30,711 | 7.07 | 2.34 | 409.24 |
| 64 | 2 | Active | 0.996 | 128.46 | 30,741 | 7.80 | 2.32 | 406.47 |
| 64 | 1 | 50 µs | 0.102 | 123.87 | 29,772 | 7.75 | 2.40 | 421.93 |
| 64 | 2 | 50 µs | 0.107 | 128.73 | 30,804 | 8.06 | 2.31 | 406.03 |
| 64 | 1 | 200 µs | 0.076 | 121.06 | 29,097 | 7.51 | 2.45 | 431.09 |
| 64 | 2 | 200 µs | 0.085 | 128.52 | 30,755 | 9.31 | 2.36 | 406.89 |
| 64 | 1 | 500 µs | 0.063 | 106.15 | 25,513 | 7.71 | 2.57 | 494.34 |
| 64 | 2 | 500 µs | 0.071 | 127.64 | 30,543 | 8.48 | 2.36 | 408.38 |
| 8 | 1 | Active | 1.000 | 22.46 | 5,412 | 3.82 | 1.51 | 308.40 |
| 8 | 2 | Active | 1.001 | 22.89 | 5,443 | 5.49 | 1.53 | 302.86 |
| 8 | 1 | 50 µs | 0.130 | 21.64 | 5,215 | 4.84 | 1.58 | 319.46 |
| 8 | 2 | 50 µs | 0.140 | 22.83 | 5,429 | 6.22 | 1.56 | 303.57 |
| 8 | 1 | 200 µs | 0.124 | 19.83 | 4,778 | 5.92 | 1.67 | 348.56 |
| 8 | 2 | 200 µs | 0.133 | 22.77 | 5,413 | 6.78 | 1.64 | 303.83 |
| 8 | 1 | 500 µs | 0.107 | 18.31 | 4,412 | 6.59 | 1.82 | 376.54 |
| 8 | 2 | 500 µs | 0.116 | 22.76 | 5,411 | 6.86 | 1.74 | 304.34 |

The gain from two frames at 500 µs was **20.2%** in correct answers/s
and **19.7%** in output tokens/s at 64 clients. With active polling the
token rate differed by just 0.1%. Compared with two frames and active
polling, the 500 µs setting used **93% less process CPU time per second**
with a 0.6% lower answer rate. First-token p95 rose from 7.80 to 8.48 ms.
At eight clients, two frames delivered 22.76 correct/s with a 500 µs
wait, against 18.31 with a single frame.
The best choice depends on the cost of a CPU core and the latency target.

Changing the number of frames can change the batch composition and
therefore the generated answers. At 64 clients one frame scored 664
and two frames scored 667 out of 1,319. At eight clients the respective
counts were 664 and 671. The output token rate helps separate throughput
from this score difference. In these runs, changing the wait alone left
the outputs unchanged for a given client count and depth.

## What if CUDA wakes the worker?

A [separate benchmark build](wakeup.patch) queues a
[`cudaLaunchHostFunc`](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html)
after recording the readback event. It signals the same semaphore used
for new work and calls no CUDA APIs. The worker still checks the event
and completes the sender. The 10 ms timeout is a fallback. Later work on
that stream can proceed once the function returns.

These rows compare settings within that build. The active and timed
controls leave the callback off. Each client count used a different
card from the first experiment.

| Clients | Frames | Wait | CPU cores | Correct/s | Output tokens/s | First p95 (ms) | Gap p95 (ms) | Full p95 (ms) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1 | Active | 0.993 | 126.67 | 30,444 | 7.24 | 2.35 | 412.60 |
| 64 | 2 | Active | 0.999 | 128.59 | 30,771 | 8.04 | 2.33 | 405.96 |
| 64 | 2 | 50 µs | 0.109 | 128.24 | 30,687 | 7.96 | 2.31 | 407.19 |
| 64 | 2 | 200 µs | 0.084 | 127.78 | 30,578 | 8.98 | 2.36 | 408.03 |
| 64 | 1 | Callback | 0.131 | 95.76 | 23,015 | 7.88 | 3.10 | 551.24 |
| 64 | 2 | Callback | 0.142 | 128.39 | 30,724 | 8.63 | 2.35 | 407.06 |
| 8 | 1 | Active | 1.001 | 22.40 | 5,397 | 3.44 | 1.51 | 308.46 |
| 8 | 2 | Active | 1.001 | 22.91 | 5,448 | 4.66 | 1.49 | 302.53 |
| 8 | 2 | 50 µs | 0.120 | 22.85 | 5,432 | 5.20 | 1.55 | 303.40 |
| 8 | 2 | 200 µs | 0.148 | 22.73 | 5,404 | 6.59 | 1.64 | 304.77 |
| 8 | 1 | Callback | 0.208 | 16.12 | 3,885 | 6.48 | 2.30 | 439.76 |
| 8 | 2 | Callback | 0.239 | 22.76 | 5,411 | 6.66 | 1.74 | 304.31 |

At 64 clients the callback delivered 128.39 correct/s on two frames,
close to active polling at 128.59. It used 0.142 cores against 0.084
with a 200 µs wait. With one frame the callback delivered 95.76 correct/s.
At eight clients with two frames, it used 0.239 cores for 22.76 correct/s,
while the 50 µs wait used 0.120 cores for 22.85 correct/s.
The extra notification mechanism offered no clear advantage here.
It stays in the benchmark patch. The prototype assumes one worker per
runner and drains the streams before the worker goes away.

Push completion at the sender boundary and progress on the device are
separate choices. In all cases the worker observes the event and signals
the connected receiver. The [direct FIFO comparison](../window/README.md)
holds the overlap policy fixed to measure the cost of that abstraction.

## Measurement

The [native C++ replay](../../../benchmarks/replay.md) runs Qwen3-0.6B
in BF16 with greedy decoding. Each client immediately takes the next
of 1,319 tokenized questions when its request completes. Generation
stops at EOS or 512 tokens. There is no HTTP or Python in the timed
path. Each process warms twice on 128 questions and then times three
full passes. The table includes the first pass even when it captures
new graph shapes. We ran the process order once in each direction.

One H100 SXM 80 GB ran each series with 16 local logical CPUs. The four
series ran on different cards in the same host. Polling the process list
every 500 ms showed one GPU process on each tested card. Other cards
could run concurrent work.

CPU cores are total process CPU seconds divided by total wall seconds,
including runtime helpers. Rates are ratios of sums. First-token,
inter-token gap and full-response p95s are means of per-pass p95s
measured at host delivery. All saved token streams were rescored. The
[outcome file](outcomes.tsv) records a plus for a strict hit, a minus
for a wrong answer and a dot when no strict answer was found.

## Reproduce

Check the [reports](reports/) and the [pooled CSV](summary.csv) from
the repository root with Python 3.10 or newer.

```sh
r=results/async-20261214/lookahead
python3 "$r/summary.py" | diff -u "$r/summary.csv" -
```

Use the [Hopper build](../../../cmake/README.md#cuda-and-real-model-checks)
with benchmarks enabled, the [Qwen3-0.6B weights and pinned test data](../../serving-20261214/reproduce.md#qwen3-runs)
and [the measured revision](https://github.com/npuichigo/flash-exec/commit/651a801).
For the callback comparison, apply the patch to a fresh copy of the
source and build that copy separately. Keep the grader and binary from
the same build.

```bash
r=results/async-20261214/lookahead
src=$(mktemp -d)
git archive 651a801 | tar -x -C "$src"
git -C "$src" apply "$PWD/$r/wakeup.patch"
cmake -S "$src" -B "$src/build/gpu" -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BACKEND=hopper -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DFLASH_EXEC_BUILD_BENCHMARKS=ON -DFLASH_EXEC_FLASHINFER_ROOT="$FLASHINFER_ROOT"
cmake --build "$src/build/gpu" --target bench-replay -j4
```

Set `MODEL`, `WEIGHTS` and `data` to absolute paths. Use this Bash block
in each build's source root, selecting one GPU and a local CPU set. For
the patched build use `suite=signals`. Run once at each client count.
The number before the hyphen is the frame depth. The second is the wait
in microseconds.

```bash
suite=polling
clients=64
case "$suite/$clients" in
  polling/64) order=(2-0 1-200 2-50 1-500 1-0 2-200 1-50 2-500) ;;
  polling/8)  order=(1-0 2-200 1-50 2-500 2-0 1-200 2-50 1-500) ;;
  signals/64) order=(2-10000 1-10000 2-0 2-200 2-50 1-0) ;;
  signals/8)  order=(2-0 2-10000 2-200 2-50 1-10000 1-0) ;;
esac
out=build/readback/$suite/$clients
mkdir -p "$out"
export FLASH_BACKEND=custom FLASH_ATTENTION=flashinfer FLASH_OPS=sender
export FLASH_GRAPHS=1 FLASH_FAST=1 FLASH_MMA=0 FLASH_KV_TOKENS=131072
common=(--data "$data" --model "$MODEL" --context 2048)
python tools/math_sweep.py flash "${common[@]}" --clients "$clients" --slots 128 \
  --rows 8192 --export-prompts --out "$out/prompts.ids"
function replay_readback() {
  local name=$1 base="$out/$1.$2"
  local flags=()
  if [[ ${name#*-} == 10000 ]]; then flags+=(--wake-on-readback); fi
  build/gpu/bench-replay --limits 128 2048 8192 --clients "$clients" --repeat 3 \
    --depth "${name%-*}" --poll-us "${name#*-}" "${flags[@]}" \
    "$WEIGHTS" "$out/prompts.ids" 512 > "$base.jsonl"
  python tools/grade_replay.py "${common[@]}" --prompts "$out/prompts.ids" \
    --input "$base.jsonl" --keep-tokens --out "$base.json"
  python tools/math_sweep.py flash "${common[@]}" --rescore --out "$base.json"
}
for name in "${order[@]}"; do replay_readback "$name" a; done
for ((i=${#order[@]}-1; i>=0; --i)); do replay_readback "${order[i]}" b; done
```
