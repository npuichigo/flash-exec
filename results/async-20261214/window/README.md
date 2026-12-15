# What do senders cost with continuous batching?

The production frame window delivered **29,433 output tokens/s**.
Replacing it with a hand-written FIFO delivered **29,440**. Across 32
paired passes, the sender window took **0.024% more time per token**.
A 95% resampling interval ranged from −0.58% to +0.68%. This test
could not resolve a speed difference between the two windows.

The [fixed-length comparison](../pipeline/README.md) has a known launch
order. Here 64 clients immediately refill after each answer. The next
batch depends on which requests just stopped. Both implementations can
keep two frames in flight and reuse a slot after its last GPU reader
finishes.

## Two choices in the same engine

* The [production window](../../../include/flash/frames.hpp) connects a
  step to its readback handler with `then`. The [control](direct.patch)
  calls `launch`, checks `poll` and invokes that handler directly.
  This patch applies only to a separate benchmark build. Both builds
  still use senders for request submission and completion.
* The [Qwen3 operator path](../../../include/flash/models/qwen3/model.hpp) submits
  bound operators as senders or calls the forward function directly
  (`raw`). CUDA Graph replay bypasses much of that host work once a
  shape has been captured. Every variant uses the same CUDA kernels,
  paged KV layout, graph policy and device token feedback.

| Window | Operators | Correct / 1,319 | Correct/s | Tokens/s | Production time per token relative to this row |
| --- | --- | ---: | ---: | ---: | ---: |
| Sender | Sender | 660–674 | 124.11 | 29,433 | Reference |
| FIFO | Sender | 671–679 | 124.31 | 29,440 | +0.02% [−0.58%, +0.68%] |
| Sender | Raw | 665–677 | 123.54 | 29,277 | −0.53% [−0.95%, −0.06%] |
| FIFO | Raw | 659–682 | 124.58 | 29,552 | +0.40% [−0.59%, +1.19%] |

A positive number means the production path took longer. Changing only
the operator path slightly favored senders here. That comparison also
includes graph capture, changes in batch composition and ordinary timing
variation. The result gives little reason to predict a general operator
speedup.

Each of two processes kept all four engines resident on one H100 80 GB.
Only one served requests at a time. This used about 62 GiB of device
memory. Use the rows for **within-process contrasts**. Normal serving
runs load just one engine. Both libraries had identical CUDA fatbinary
sections. The control passed the same 35 Hopper tests as the sender build.

Each engine warmed up twice on 128 questions. Each of 16 rounds per
process ran all four variants on the full GSM8K test split. Over four
rounds, each variant occupied every position and immediately followed
each other variant once. The second process reversed the assignment of
variants to positions, including their construction order.

Rates divide totals by total elapsed seconds. [summary.py](summary.py)
compares wall time divided by delivered token count. It resamples
complete four-round rotations within each process 10,000 times, using
the same selected rounds for all variants. The percentile intervals
describe timing variability in these eight rotations on this workload.
The prompts repeat, so the 128 passes give no independent estimate of
model generalization.

## Reproduce

Use Python 3.10+ to rebuild the [summary](summary.csv) from the
[reported passes](reports/).

```sh
r=results/async-20261214/window
python3 "$r/summary.py" | diff -u "$r/summary.csv" -
```

For new measurements use the [Hopper build requirements](../../../cmake/README.md#cuda-and-real-model-checks)
and the [Qwen3-0.6B snapshot and GSM8K test data](../../serving-20261214/reproduce.md).
Set `FLASHINFER` to the package's data directory. In a Git checkout,
use a fresh build directory to keep the FIFO control out of the library
you ship.

```bash
r=results/async-20261214/window
d=build/window-test
mkdir -p "$d/src"
git archive 565dd2f | tar -x -C "$d/src"
cmake -S "$d/src" -B "$d/build" -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BACKEND=hopper -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DFLASH_EXEC_BUILD_BENCHMARKS=ON -DFLASH_EXEC_FLASHINFER_ROOT="$FLASHINFER"
cmake --build "$d/build" --target flash_stream -j4
cp "$d/build/stream.so" "$d/sender.so"
patch --fuzz=0 -d "$d/src" -p1 < "$r/direct.patch"
cmake --build "$d/build" --target flash_stream -j4
cp "$d/build/stream.so" "$d/direct.so"
```

Run on an idle H100 with the same 16 physical CPU cores available to
both processes. Select the GPU by UUID and install `nvidia-ml-py` for
the [optional activity readings](../../../benchmarks/serving.md#measure-gpu-activity-during-a-pass).
Use Python 3.11+ and set `MODEL` and `WEIGHTS` to the local checkpoint
and its Flash Exec export.

```bash
export FLASH_FAST=1 FLASH_BACKEND=custom FLASH_GRAPHS=1 FLASH_MMA=0
export FLASH_ATTENTION=flashinfer FLASH_KV_TOKENS=131072
common=(--model "$MODEL" --weights "$WEIGHTS" --data build/test.jsonl
        --sender "$d/sender.so" --direct "$d/direct.so" --repeat 16 --gpu-activity)
python "$r/replay.py" "${common[@]}" --out "$d/a"
python "$r/replay.py" "${common[@]}" --out "$d/b" --reverse
python tools/compare_serving.py "$d/a/"*.json
python tools/compare_serving.py "$d/b/"*.json
```

Each report's matching NPZ holds token IDs, timestamps, predictions and
labels. Use [the same CPU grader](../../../benchmarks/serving.md#same-streaming-client-for-three-engines)
to check those outputs again. `sender-sender` is the production path.
