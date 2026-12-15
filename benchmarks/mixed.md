# First use of a mixed Qwen3 graph

When a prompt arrives alongside a group of decode rows, the GPU already
has work to do. Capturing a graph on the worker can delay both groups.
`FLASH_PREPARE_MIXED=1` moves capture and instantiation into the runner
constructor. The first real launch still uploads the graph. The page table,
prompt spans and selected rows can change on every use.

## Run the comparison

Build the [Hopper backend](../cmake/README.md#cuda-and-real-model-checks)
with `-DFLASH_EXEC_BUILD_BENCHMARKS=ON` and export Qwen3-0.6B. The benchmark
sets the options explicitly. Each process warms one runner per policy,
then alternates the order across six pairs of new runners.

```sh
cmake --build build/gpu --target bench-mixed
for run in 1 2 3 4
do
  build/gpu/bench-mixed qwen3.fxq > "mixed-$run.csv"
done
```

Each runner reserves 25 slots with a 1,024-token context. A 60-row step
repeated five times warms the shared sampling and readback paths. Then
[the driver](mixed.cpp) visits all 16 bucket edges from 96 to 1,009 rows
and measures five uses per width. Each step continues eight answers, fills
part of another prompt and finishes one new prompt. The test checks the
next token of every sampled answer. The setup prompt runs outside the
timer and completes before the measured launch.

## H100 SXM, CUDA 12.8, FlashInfer 0.7.7

Median milliseconds across four invocations in a release build, 3,840
timed steps. Both clocks start just before `Runner::launch`. Submit ends
when it returns. Complete includes polling, readback and the answer checks.

| Use of a width | Submit on demand | Submit prepared | Complete on demand | Complete prepared |
|---|---:|---:|---:|---:|
| First | 0.933 | 0.201 | 2.517 | 2.153 |
| Second | 1.313 | 0.017 | 3.269 | 1.961 |
| Third to fifth | 0.017 | 0.017 | 1.928 | 2.017 |

On demand, the first step runs eagerly and the second captures the graph.
Above 512 rows it uses the exact-width cache. The benchmark uses identical
widths for both policies so that both get repeat hits. The biggest difference
is on the second use. By uses three to five, p95 completion was 2.954 and
2.958 ms respectively. These are isolated step times. They do not measure
request throughput.

Construction is a separate cost paid once per runner. It includes weight
transfer and varied from 131 to 264 ms on demand and 151 to 464 ms prepared
across 24 runners each. When aggregating `construction_ms`, count each
process and pass only once. Preparation retains more graphs. The default
keeps on-demand creation for services that rarely see mixed batches.
