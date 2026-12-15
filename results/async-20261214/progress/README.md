# How much CPU does progress need?

For the updated Qwen3 build, see the [lookahead comparison](../lookahead/README.md).
It varies the number of frames and tests longer waits. This earlier
comparison also covers multi-token prediction.

The [engine worker](../../../src/engine/engine.cpp) sleeps when idle. With
device work outstanding, it normally checks for completions and yields
between misses. Giving that thread a **50 µs interruptible wait** after
a miss reduced average CPU use by **71–88%** on one H100. Correct
answers/s fell by **0.3–1.7%**. A submission, a queued stop or shutdown
can wake it early. A GPU completion by itself waits for the next poll.
The OS can also wake the thread late.

| Model | Clients | Wait (µs) | Mean CPU cores | Correct/s | First token p95 (ms) | Full answer p95 (ms) | Correct / 1,319 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 8 | 0 | 1.001 | 22.91 | 4.74 | 303 | 671 |
| | 8 | 50 | 0.128 | 22.84 | 5.54 | 303 | 671 |
| | 64 | 0 | 1.001 | 114.26 | 8.18 | 463 | 667 |
| | 64 | 50 | 0.289 | 112.29 | 8.31 | 476 | 667 |
| Qwen3.5-0.8B MTP | 8 | 0 | 1.000 | 15.87 | 14.09 | 615 | 674 |
| | 8 | 50 | 0.117 | 15.81 | 15.27 | 616 | 674–675 |

The [C++ client](../../../benchmarks/replay.cpp) measures process CPU
time around the same sender as the wall clock. Mean cores are summed
CPU seconds divided by summed wall seconds, including any runtime
helpers. A CPU core here is one logical processor occupied for the
whole interval. This test does not measure power or isolate stdexec
overhead. The [frame experiment](../pipeline/README.md) holds overlap
fixed while switching the host loop.

Each row pools six complete passes in two fresh processes. Percentiles
are means of per-pass p95s. A first measured pass can still encounter
shapes absent from warmup. At 64 clients, active polling and the wait
achieved 107.00 and 102.78 correct/s on the first passes, then 118.27
and 117.74 on the remaining four. The table includes both. Qwen3 output
hashes matched across both wait policies at each client count. Qwen3.5
had three output hashes over twelve passes. All saved tokens were rescored.

## Reproduce

Check the [reports](reports/) and [pooled CSV](summary.csv) with Python
3.10 or newer from the checkout root.

```sh
r=results/async-20261214/progress
python3 "$r/summary.py" | diff -u "$r/summary.csv" -
```

Use the [Hopper build, weights and test file](../../serving-20261214/reproduce.md)
with [the interruptible worker](https://github.com/npuichigo/flash-exec/commit/160739d).
Set `MODEL` to the checkpoint, `WEIGHTS` to its export and `data` to the
pinned test file. Run the Bash block in a fresh shell for each case.
Select `model=q3` and `clients=8` or `64`, or `model=q35` and `clients=8`
for one full-vocabulary draft token. Each series used one card with
identical settings across the two policies. Other cards ran separate
experiments. Process samples every 500 ms saw one process on the tested
GPU per run.

```bash
model=q3
clients=64
out=build/poll/$model-$clients
mkdir -p "$out"
order=(0-a 50-a 50-b 0-b)
flags=()
if [[ $model == q35 ]]; then
  flags=(--qwen35)
  slots=8 context=1020 rows=1024
else
  slots=128 context=2048 rows=8192
  if [[ $clients == 8 ]]; then order=(50-a 0-a 0-b 50-b); fi
  export FLASH_BACKEND=custom FLASH_ATTENTION=flashinfer FLASH_OPS=sender
  export FLASH_GRAPHS=1 FLASH_MMA=0 FLASH_KV_TOKENS=131072
fi
common=(--data "$data" --model "$MODEL" "${flags[@]}" --context "$context")
python tools/math_sweep.py flash "${common[@]}" --clients "$clients" --slots "$slots" \
  --rows "$rows" --export-prompts --out "$out/prompts.ids"
for trial in "${order[@]}"; do
  base="$out/$trial"
  build/gpu/bench-replay --poll-us "${trial%-*}" --limits "$slots" "$context" "$rows" \
    --clients "$clients" --repeat 3 "${flags[@]}" "$WEIGHTS" "$out/prompts.ids" 512 > "$base.jsonl"
  python tools/grade_replay.py "${common[@]}" --prompts "$out/prompts.ids" \
    --input "$base.jsonl" --keep-tokens --out "$base.json"
  python tools/math_sweep.py flash "${common[@]}" --rescore --out "$base.json"
done
python tools/compare_serving.py "$out"/*.json
```

The native replay warms twice on the first `slots` prompts at the
512-token cap. The greedy workload stops naturally. Each completed
client immediately draws another question. For the public C++ API and
CLI settings see [native progress](../../../benchmarks/replay.md).
