# Inside the Qwen + DiT sender

Run this from the repository root with Python 3.10 or newer. Opening the resulting HTML needs no server, network or GPU.

```sh
python3 tools/sender_graph.py results/async-20261214/graph/*.json -o sender-graph.html
```

![A replay of eight text requests and fifty DiT steps through one sender graph](preview.png)

Choose **Paced**, select **8 × 512 tokens**, and drag the time control. At each gate the image branch waits until *all* eight requests have published enough tokens. Switch to **First token**. The first gate is unchanged, but the remaining waits are satisfied immediately. In these two individual traces the image completed at 864.97 and 452.55 ms respectively. The text branch still took about 864–866 ms.

[Trial::run](../../../src/workloads/paired.cpp) connects the outer `when_all` to one receiver and starts the resulting operation once. The root contains the following expressions.

- `starts_on` starts an inner `when_all` on the engine worker. Each of its eight children is a generation followed by a continuation that stores the answer. On the gated paths, `finally` closes the token counter even on failure.
- A reusable `repeat_n` drives image chunks on the CUDA context owner. In a gated iteration one `let_value` constructs the milestone sender, and a second constructs the CUDA event sender. Completion advances the step counter.

Counting source expressions gives 27 nodes on the gated path, including the sources, adaptors and both joins. This convention counts `starts_on` once, omits its implementation details and excludes the two children created dynamically per iteration. There are 17 nodes in the text join and its children, four more for placement and cleanup, five in the loop, and one outer join. The worker separately connects GPU frame senders as it batches active requests. A CUDA graph can contain many kernels.

| Host objects in this build | Lazy sender | Connected operation |
| --- | ---: | ---: |
| Independent branches | 1,136 B | 3,104 B |
| Gated, 1 through 50 chunks tested | 1,160 B | 3,232 B |

The sizes are measured with `sizeof` on Clang 23, Linux x86-64 and the repository's pinned stdexec. Neither count includes data owned through pointers, model weights, device allocations, the future's shared state or CUDA graphs. Token storage still grows with the output budget.

## Capture a new trace

Use a Hopper build with `FLASH_EXEC_BUILD_GRAPH_LOOP=ON`, the paired workload's [Python dependencies](../../../tools/dit.py) and local model snapshots. The trace option selects its own policies and records one instrumented replay after warmup for each. It leaves the normal benchmark path free of the extra trace collection.

```sh
python3 tools/paired.py --trace --lib build/paired.so --model "$QWEN3_MODEL" \
    --weights build/qwen.fxq --dit "$DIT_MODEL" --image-sms 56 \
    --input 64 --output 512 --steps 50 --warmup 1 --out run.json
python3 tools/sender_graph.py run.json -o run.html
```

These traces used an H100 with a 76/56 SM split. The shorter trace used 128 tokens per request, 25 steps and two warmups. Text token hashes match across the five policies for each length. Seven of the eight padded Qwen3-0.6B completions began with the expected city name. Each image passed the reference tensor checks. The timestamps are host observations and the figures illustrate dependencies. Use repeated trials without `--trace` for performance comparisons.
