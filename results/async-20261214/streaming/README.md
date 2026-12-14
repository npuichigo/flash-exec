# How much does awaiting a token cost?

The [C++ benchmark](../../../benchmarks/streaming.cpp) runs a single Qwen3-0.6B Hopper engine with two frames in flight. Each round exercises all three delivery methods, rotating their order. Each trial ends at the client’s terminal notification. We time slot release separately and wait for all slots to be free before the next trial.

| Client | 8 requests × 128 tokens | 1 request × 2 tokens |
|---|---:|---:|
| Token callback | 158.119 ms | 2.266 ms |
| Coroutine resumed inline | 158.162 ms | 2.269 ms |
| Coroutine resumed on caller | 158.193 ms | 2.281 ms |

These are median elapsed times on one H100 80 GB with CUDA 12.8, Clang 23 and a Release build. The long batch ran 48 rounds. The short request ran 1,020 rounds and stopped at the second token. It had one additional decode in flight. All three modes produced the same output hashes, frame counts and sampled token counts for each workload. The paired median cost of resuming on the caller was 14.3 µs for the short request. Heavy inline work can delay other requests on the progress thread.

Configure with the Hopper backend and `-DFLASH_EXEC_BUILD_BENCHMARKS=ON`. From the repository root, use the [nine fixed inputs](../data/prompts.txt) and an exported checkpoint.

```sh
build/bench-stream build/qwen.fxq results/async-20261214/data/prompts.txt > trial.csv
python3 results/async-20261214/streaming/summary.py trial.csv
```

Run the [checker](summary.py) without arguments to summarize the [recorded trials](h100.csv). This comparison holds the scheduler and CUDA kernels fixed. It measures the cost of a client API.
