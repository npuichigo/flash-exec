# Measure scheduling and readback separately

[bench-pipeline](pipeline.cpp) runs a precomputed Qwen3 prefill and a
fixed number of decode steps. Only one worker submits at a time. One
runner uses a dedicated stream for the token copy and one uses its
compute stream. The runners stay resident across all trials. Each
combination of the following three choices runs once per round.

| Choice | Values | What changes |
| --- | --- | --- |
| API | `direct`, `sender` | A hand-written FIFO over `Runner::launch` and `poll`, or the [production window](../include/flash/frames.hpp) over that same runner |
| Depth | 1, 2 | Whether the next step may start before host delivery of the previous token |
| Readback | `compute`, `copy` | Queue the D2H copy on the compute stream or let another stream wait for the sampling event |

Both paths feed the sampled ID directly to the next step on the GPU.
Both copies are asynchronous and both write to pinned host memory.
Depth one still uses that device feedback. In production C++ code use
`Limits::depth` and `qwen::Options::copy_stream` to select the policy.
For the CLI, set `FLASH_DEPTH=1` or `2` and `FLASH_COPY_STREAM=0` or `1`.
Qwen3 defaults to depth two with a dedicated copy stream.

The engine can also change **when** it chooses the next batch. In the
[continuous serving benchmark](serving.md), compare depth two with
`FLASH_LOOKAHEAD_LAYERS=0` and `6` on Qwen3. Keep the poll interval
fixed. Compare refill TTFT with the full distribution, output rate
and inter-token gaps. A later planning point can include more arrivals
but leaves a shorter interval to overlap the next launch. This policy
belongs to the engine. A fixed pipeline that submits frames directly
does not consult it.

## Run the benchmark

Build [with CUDA or Hopper](../cmake/README.md#cuda-and-real-model-checks)
and `-DFLASH_EXEC_BUILD_BENCHMARKS=ON`. Allow space for two model copies.
The arguments are a checkpoint, a file with one prompt per line, the batch
size, generated length, measured rounds and seed. Batch one uses the
first prompt. Larger batches use the last requested lines. The
[fixture](qwen3.ids) contains a short capital question and eight longer
prompts. The output length includes the token from prefill. EOS has no
effect on fixed-length generation.

```sh
build/gpu/bench-pipeline qwen3.fxq benchmarks/qwen3.ids 8 128 64 596 > build/long.csv
build/gpu/bench-pipeline qwen3.fxq benchmarks/qwen3.ids 1 2 384 596 > build/short.csv
```

After four warmup rounds, the benchmark shuffles the eight combinations
then reverses that order in the next round. Choose an even number of
rounds. `first_ms` and `end_ms` start just before the direct loop or
window construction. They stop when the first batch of IDs is readable
and when the last batch has been appended, respectively. Fingerprinting
runs after the clock stops.

This measures the cost of driving frames, including event polling. Input
preparation, admission, stop handling, client scheduling and asynchronous
arrival patterns belong to the [serving benchmark](serving.md).
