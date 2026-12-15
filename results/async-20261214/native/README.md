# What does native nvexec change?

Both paths use stdexec for admission, generation and readback. The difference
is who submits CUDA work. The default Qwen3 runner owns a CUDA stream.
The optional [NvStream](../../../src/cuda/nv_stream.cuh) obtains one from
NVIDIA's nvexec, schedules onto it and uses `nvexec::launch` for device
functions. cuBLAS calls and graph launches enqueue work on the same stream.
The stream receiver acknowledges submission. Both engines wait for a CUDA
event on the copy stream before exposing token IDs to the caller.

The adapter uses internal stream-provider APIs in the
[pinned revision](https://github.com/NVIDIA/stdexec/tree/3251827c2d6366e638820bbdf811eb71d02755db).
It is opt-in for the plain CUDA Qwen3 backend. The Hopper backend can switch
between streams, while this adapter owns a single ordered compute stream.
Qwen3.5 uses its own CUDA implementation.

## Paired runs

One H100, Qwen3-0.6B BF16, Clang 23.1.4, CUDA 12.8, release build. Each
process loads one runner of each kind. Both use the same `starts_on`
client. A pair times both backends in sequence, reversing order every
other round. Clocks were unlocked. We repeat in fresh processes with
graphs on, off, off and on. Replies, frame counts and number of sampled
tokens agree across all 1,792 pairs. The short reply is Paris and EOS.
The long case always generates 128 tokens on each of eight requests.

| Graphs | Work | Pairs per process | Native minus custom, paired median µs in run A | Run B |
| --- | --- | ---: | ---: | ---: |
| On | 8 × 128 | 64 | +127 | +151 |
| On | 1 × 2 | 384 | +0.7 | −3.5 |
| Off | 8 × 128 | 64 | −1,124 | −449 |
| Off | 1 × 2 | 384 | +63 | +39 |

With graphs, native submission added under 0.1% to the long batches.
The eager results changed direction with reply length. These comparisons
include stream management, kernel wrappers and code generation. They do
not isolate the cost of stdexec. The custom path stays the default.

```sh
CXX=clang++ cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BACKEND=cuda -DFLASH_EXEC_ENABLE_NVEXEC=ON \
  -DCMAKE_CUDA_COMPILER=clang++ -DCUDAToolkit_ROOT="$CUDA_HOME" \
  -DCMAKE_CUDA_ARCHITECTURES=90 -DFLASH_EXEC_BUILD_BENCHMARKS=ON \
  -DFLASH_EXEC_TEST_WEIGHTS="$PWD/build/qwen.fxq"
cmake --build build/native -j4
ctest --test-dir build/native -R 'qwen-(nvexec|stream)' --output-on-failure

r=results/async-20261214
FLASH_GRAPHS=1 build/native/bench-stream --nvexec build/qwen.fxq \
  benchmarks/qwen3.ids 64 384 > build/run.csv
python3 "$r/admission/summary.py" build/run.csv
python3 "$r/admission/summary.py" "$r"/native/{graph,eager}-*.csv
```

Set `FLASH_GRAPHS=0` for eager submission. Use `FLASH_BACKEND=nvexec`
to select native submission for one application. The comparison command
selects both backends through per-engine options.

## Smaller probes

[frames.csv](frames.csv) measures fixed-position submission and host ID
readiness separately. The process rotates four paths for 192 rounds after
three warmups. The first component selects model traversal and the second
selects an explicit launch/poll loop or the frame sender. No frame differed
in any run. Compare paths within a process. Between processes frequencies
and launch costs varied enough to obscure small differences.

[dispatch.txt](dispatch.txt) counts host traversal of 228 opaque calls in a
single-threaded microbenchmark. There were no ordinary C++ heap allocations
in the timed loop. It has no device work or CUDA calls.

```sh
FLASH_BACKEND=nvexec FLASH_GRAPHS=1 build/native/bench-frames build/qwen.fxq 8 128 192
build/native/bench-dispatch
```
