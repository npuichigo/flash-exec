# Can prompt and decode attention run at the same time?

Yes, on these mixed Qwen3-0.6B batches. After writing the keys and
values, two kernels can work on different rows. The prompt branch uses
FlashInfer. The decode branch processes KV pages and merges the partial
results. The output projection needs both. The [capture helper](../../../../src/cuda/capture.cuh)
records those dependencies in one CUDA Graph on the existing stream.

Each H100 trace contained **1,061 mixed graph launches**, or 29,708
layer executions. The times below are means in microseconds per layer.
The traces include warmup. The last column measures the interval from
the end of page preparation until both branches finish.

| Graph | Prefill | Decode pages | Merge | Overlap | Elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Serial](serial.csv) | 9.58 | 26.87 | 3.17 | 0.08 | 39.56 |
| [Parallel](parallel.csv) | 9.21 | 28.65 | 3.20 | 7.15 | 33.93 |

The parallel version saved **5.63 µs per layer** in this section.
Decode took longer while sharing the device. The observed overlap of
7.15 µs therefore overstates the time saved. Tiny overlaps at a serial
boundary show the limits of the timestamp measurements.

Both [serial](serial.json) and [parallel](parallel.json) runs generated
the same 159,177 IDs and scored 672 of 1,319. A different admission order
can change both outputs and graph counts. Tracing changes execution time.
Use unprofiled runs for throughput.

## Read or reproduce the traces

```sh
r=results/async-20261214/attention/graphs
python3 "$r/overlap.py" | diff -u "$r/summary.csv" -
```

[overlap.py](overlap.py) reads a single-process Nsight Systems SQLite
export. It groups graph nodes by launch correlation ID and keeps graphs
that contain both attention branches. Each launch must contain 28 sets
of the four kernels in layer order. For each layer it intersects the
prefill interval with the union of the page and merge intervals. Each
CSV row contains one launch's totals in nanoseconds.

To collect new data, start from a Git checkout. See the
[Hopper prerequisites](../../../../cmake/README.md#cuda-and-real-model-checks)
and [model and dataset versions](../../../serving-20261214/reproduce.md).
Select an idle GPU and set `MODEL`, `WEIGHTS` and `FLASHINFER` to the
local Qwen3-0.6B snapshot, FXQ export and FlashInfer data directory.

```bash
r=results/async-20261214/attention/graphs
export FLASH_ATTENTION=flashinfer FLASH_BACKEND=custom FLASH_OPS=sender
export FLASH_MMA=0 FLASH_FAST=1 FLASH_GRAPHS=1 FLASH_KV_TOKENS=131072
for variant in parallel serial; do
  rev=ce538a2
  if [ "$variant" = serial ]; then rev=333c6d8; fi
  d=build/attention-$variant
  mkdir -p "$d/src"
  git archive "$rev" | tar -x -C "$d/src"
  cmake -S "$d/src" -B "$d/obj" -DCMAKE_BUILD_TYPE=Release \
    -DFLASH_EXEC_BACKEND=hopper -DCMAKE_CUDA_ARCHITECTURES=90 \
    -DFLASH_EXEC_BUILD_BENCHMARKS=ON -DFLASH_EXEC_FLASHINFER_ROOT="$FLASHINFER"
  cmake --build "$d/obj" --target flash_stream -j4
  nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node \
    --export=sqlite -o "$d/nodes" python tools/math_sweep.py flash \
    --model "$MODEL" --weights "$WEIGHTS" --data build/test.jsonl \
    --lib "$d/obj/stream.so" --warmup 2 --repeat 1 --out "$d/run.json"
  python3 "$r/overlap.py" --extract "$d/nodes.sqlite" > "$d/launches.csv"
done
```

We used Nsight Systems 2026.5.2 with CUDA 12.8 binaries and driver
615.71.09. The full traces each recorded 1,168,703 kernels. Nsight
Systems 2024.6.2 flagged this driver as unsupported and stalled on
some node traces with active polling. Both 2026.5.2 runs completed
with normal polling. Launch Python directly under the profiler and
check that the export includes CUDA kernel events.
