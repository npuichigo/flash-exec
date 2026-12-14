# Does the GPU start before the CPU sees the token?

The host **queued** the next readback before observing the current one
on all **16,248** transitions with two frames. Whether the GPU had begun
the next step depended on when the CPU checked. With active polling the
GPU started first on **45.8%** of transitions. With a 500 µs wait after
a missed poll, it started first on **99.0%**.

What stayed almost constant was the median gap between GPU steps.
It was about **11 µs** with two frames. With one frame the worker has
to see the result before it can submit the next step. Its median gap
grew from **86 to 545 µs**.

## Explore a pair of frames

Run from the checkout root with Python 3.10 or newer. Open the HTML
locally in a browser. Use the arrows or slider to walk through a trace.
Zoom in on readback or find the next case where the two-frame worker
observed the current result before the GPU started the next step.

```sh
r=results/async-20261214/timeline
python3 "$r/view.py" -o readback.html
python3 "$r/summary.py" | diff -u "$r/summary.csv" -
```

The viewer aligns each pair at the end of the current GPU step. It
compares frame numbers in independent executions. The requests in the
two batches can differ. The aggregate rows below use every adjacent
pair within each pass, including warm graph replays, new graph captures
and the final drain.

## Three different events

1. **Queued** means the host returned from the call to copy the next
   frame's sampled IDs to the CPU. It has already submitted that step's
   compute work.
2. **Started** means the GPU began the first CUDA Graph or kernel of the
   next step. Staging copies are excluded.
3. **Observed** means the worker's first successful `cudaEventQuery`
   returned for the current frame. The [sender](../../../include/flash/frames.hpp)
   can now deliver the IDs. Client handling follows.

| Frames | Wait | Transitions | Next queued before observation | Next started before copy finished | Next started before observation | Median gap | Median copy end to observation |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Active | 5,392 | 0% | 0% | 0% | 86.16 µs | 3.42 µs |
| 2 | Active | 5,416 | 100% | 22.2% | 45.8% | 10.62 µs | 4.14 µs |
| 1 | 50 µs | 5,392 | 0% | 0% | 0% | 138.99 µs | 57.39 µs |
| 2 | 50 µs | 5,416 | 100% | 22.5% | 93.3% | 10.50 µs | 59.88 µs |
| 1 | 500 µs | 5,392 | 0% | 0% | 0% | 545.04 µs | 438.16 µs |
| 2 | 500 µs | 5,416 | 100% | 21.4% | 99.0% | 10.75 µs | 283.29 µs |

The GPU often finished copying the IDs before the next graph started.
With two frames, the time the CPU took to notice the copy could pass
while the GPU worked on the next batch. The gap above runs from the
end of the last graph or kernel in one frame to the beginning of the
first in the next. It can include transfers and other work. It is
neither an idle-time counter nor a token latency.

Nsight Systems traces every event query in these runs. This can
disturb timings, particularly with active polling. The active two-frame
median start was only 0.76 µs after observation. The ordering of two
events this close is sensitive to instrumentation and clock alignment.
Use [the unprofiled runs](../lookahead/README.md) for CPU use, latency
and throughput.

## How many IDs did the engine discard?

For each two-frame pass the GPU copied **160,921 IDs** and the client
received **159,610**. The difference was 1,311, equal to the number of
questions that stopped at EOS. Eight reached the 512-token cap. A known
length limit can prevent the extra step. With one frame all 159,592 IDs
were delivered. The strict scores were 667 and 664 out of 1,319 with
two and one frames respectively.

The optional raw archive includes the client logs. With `RAW` set to
its extracted `timeline/reports` directory, this checks that delivery is
consistent with discarding one ID for each stop in the preceding frame
at depth two. The test requires one shared offset between the trace and
client clocks for all deliveries in a pass.

```sh
python3 "$r/summary.py" --raw "$RAW" | diff -u "$r/summary.csv" -
```

## Reproduce

We traced Qwen3-0.6B in BF16 on one H100 SXM 80 GB with 64 continuously
refilled native clients, 128 slots, two warmups and one full GSM8K
pass per process. Nsight Systems 2026.5.2 collected CUDA and NVTX data
with whole-graph tracing. [The patch](range.patch) adds one NVTX range
around each measured pass of [the native replay](../../../benchmarks/replay.cpp).

Use a fresh checkout of [the measured code](https://github.com/npuichigo/flash-exec/commit/651a801)
and set `r` to the absolute path of this directory in the current
checkout. Apply the patch with `git apply "$r/range.patch"`. Add the
CUDA toolkit's include directory to `CXXFLAGS` before configuring
the [Hopper build with benchmarks](../../../cmake/README.md#cuda-and-real-model-checks).
Use the same Qwen3-0.6B weights, [test split and prompt export](../lookahead/README.md#reproduce)
as the unprofiled experiment.

Set `prompts` to the exported prompt file. Run the following from the
patched source root in Bash on one available GPU with 16 local logical
CPUs. Cases are named by depth, wait and order. Each pair of depths
appears in both orders.

```bash
out=build/trace
mkdir -p "$out"
export FLASH_BACKEND=custom FLASH_ATTENTION=flashinfer FLASH_OPS=sender
export FLASH_GRAPHS=1 FLASH_FAST=1 FLASH_MMA=0 FLASH_KV_TOKENS=131072
for trial in 2-500.a 1-500.a 2-50.a 1-50.a 1-50.b 2-50.b \
             1-500.b 2-500.b 2-0.a 1-0.a 1-0.b 2-0.b; do
  base="$out/$trial"
  depth=${trial%-*}
  us=${trial#*-}
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --cuda-graph-trace=graph --export=sqlite -o "$base" \
    build/gpu/bench-replay --limits 128 2048 8192 --clients 64 --repeat 1 \
      --depth "$depth" --poll-us "${us%.*}" "$WEIGHTS" "$prompts" 512 > "$base.log"
  grep '^{' "$base.log" > "$base.jsonl"
  python tools/grade_replay.py --model "$MODEL" --context 2048 --data "$data" \
    --prompts "$prompts" --input "$base.jsonl" --out "$base.json" --keep-tokens
  python "$r/frames.py" --depth "$depth" "$base.sqlite" > "$base.csv"
done
```

[The extractor](frames.py) uses the
[Nsight Systems SQLite schema](https://docs.nvidia.com/nsight-systems/AnalysisGuide/)
to associate device activities with host calls by correlation ID. Host
submission order identifies which frame issued a transfer. GPU execution
order alone would be ambiguous across the two streams. Each frame has
one ID copy. The worker checks completions in FIFO order. Extraction
rejects unmatched events, a different stream topology, an invalid time
order or reuse of an outstanding frame.

The [per-frame CSV files](frames/) use nanoseconds relative to the NVTX
range. The final column counts 32-bit IDs in the transfer. The
[graded reports](reports/) preserve each pass separately.
