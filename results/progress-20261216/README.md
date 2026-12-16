# What does the text worker spend waiting for CUDA?

With 64 clients on Qwen3-4B, a 50 µs interruptible wait cut process CPU
time by **78%**. The tradeoff was visible in token delivery. The p95
gap rose from 6.706 to 7.035 ms. Throughput changed by less than 1%.
Flash Exec now uses this wait by default. Set `Limits::poll_us = 0`
or `FLASH_POLL_US=0` on the CLI for active polling.

[Reports](reports) · [Recompute the table](table.py) · [How text and speech wake up](../../docs/design.md#how-the-worker-wakes-up)

## Same binary, different wait

Each pair uses the same BF16 model, client, GPU and native library.
The worker yields and retries at zero. At 50 µs it parks after a missed
poll when it has no other runnable work. A submission or queued stop
can interrupt the wait. GPU completion is observed on a subsequent poll.

| Model | Clients | Wait | Strict hits | CPU s/pass | Correct/s | First token p95 ms | Token gap p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 64 | 0 µs | 658–664 | 5.97 | 135.22 | 13.15 | 2.324 |
| Qwen3-0.6B | 64 | 50 µs | 662–664 | 1.73 | 135.58 | 13.63 | 2.326 |
| Qwen3-4B | 64 | 0 µs | 1196 | 20.31 | 65.23 | 25.05 | 6.706 |
| Qwen3-4B | 64 | 50 µs | 1194–1196 | 4.43 | 65.36 | 26.70 | 7.035 |
| Qwen3.5-0.8B ordinary | 64 | 0 µs | 670 | 16.82 | 47.75 | 27.08 | 5.383 |
| Qwen3.5-0.8B ordinary | 64 | 50 µs | 670 | 4.11 | 47.82 | 20.45 | 5.376 |
| Qwen3.5-0.8B one-token MTP | 64 | 0 µs | 675 | 11.01 | 76.78 | 18.26 | 5.636 |
| Qwen3.5-0.8B one-token MTP | 64 | 50 µs | 675 | 3.59 | 76.44 | 20.52 | 5.653 |

Each process served all 1,319 GSM8K questions three times after two
warmups. We started four fresh processes per model in the order
0, 50, 50, 0. Each row averages six pass metrics, including the
per-pass p95s. The hit range covers all six. Small timing changes can
alter which requests share a batch. The greedy outputs can differ.
We regraded the saved IDs before publishing.

On Qwen3.5, the output IDs matched across all twelve passes **within
each decoding mode**. With one-token multi-token prediction (MTP), the
wait saved 67% of CPU time. First-token p95 increased by 2.26 ms, while
the p95 gap between tokens changed by 0.017 ms. Changing the wait left
the [difference in strict scores between engines](../targets-20261216/peers.md)
unexplained.

For a single-client latency check, we used the first 64 questions on
0.6B, one warmup and two timed passes per process. CPU time went from
10.09 to 1.49 s/pass. The p95 gap moved from 1.304 to 1.340 ms and
first-token p95 from 3.27 to 3.65 ms. All passes scored 28/64.

## Separate Qwen3-4B comparison

On a second H100 we ran vLLM 0.34.0 with only the model path, then
Flash Exec with the 50 µs wait. Both served the same 64-client prompts.
One process per engine, three timed passes each.

| Engine | Strict hits | CPU s/pass | Correct/s | Token gap p95 ms |
| --- | ---: | ---: | ---: | ---: |
| vLLM | 1196–1198 | 19.25 | 62.62 | 9.048 |
| Flash Exec | 1196 | 3.89 | 65.42 | 6.708 |

CPU seconds count the [warmed process tree](../../tools/host_cpu.py),
including the local client, text decoding and runtime workers. Both
engines had 12 physical cores available, one hardware thread per core.
This is a check on total CPU use. The single order and different engine
defaults limit what it says about throughput or individual threads.

## Reproduce

Follow the [model, dataset and environment instructions](../defaults-20261216/reproduce.md).
For Qwen3 we used that study's native library and the same token-to-text path in
both arms. The benchmark rejects polling overrides in its defaults
profile. To replay the old and new defaults with one library, export
two client copies from [the tested revision](https://github.com/npuichigo/flash-exec/tree/12375f5)
and change only the default value in the second. Run within one allocated
H100 with 12 physical cores. Set `MODEL`, `WEIGHTS`, `LIB` and `data`.

```bash
dir=$(mktemp -d)
git archive 12375f5 tools | tar -x -C "$dir"
cp -r "$dir/tools" "$dir/wait"
sed -i '/"--poll-us"/s/default=0/default=50/' "$dir/wait/stream_sweep.py"
for run in tools-a wait-a wait-b tools-b; do
  python "$dir/${run%-*}/math_sweep.py" flash --engine-defaults \
    --model "$MODEL" --weights "$WEIGHTS" --lib "$LIB" --data "$data" \
    --clients 64 --seed 1493 --warmup 2 --repeat 3 --max-tokens 512 \
    --host-cpu --out "$dir/$run.json"
done
python results/progress-20261216/table.py
```

For Qwen3.5 use the [Qwen3.5 export](../../docs/guide.md#qwen35-with-multi-token-prediction)
and the [fc225e9](https://github.com/npuichigo/flash-exec/tree/fc225e9)
native library for both settings. We used the original `12375f5` client
for active polling and [f90d54d](https://github.com/npuichigo/flash-exec/tree/f90d54d)
for the wait. To reproduce that pair replace the `cp` and `sed` lines
above with `mkdir "$dir/wait"` and `git archive f90d54d tools | tar -x
--strip-components=1 -C "$dir/wait"`. Add `--qwen35 --draft-tokens 1`
to the command for MTP. Repeat in a fresh directory with `--qwen35
--draft-tokens 0` for ordinary decoding. The local checkpoint directory
was called `weights` in these reports.

For the single-client check change to `--clients 1 --limit 64 --warmup 1
--repeat 2`. For the peer run use the same flags as the 64-client test,
select `vllm`, and omit `--weights` and `--lib`. The JSON reports contain
the resolved settings and output hashes. `table.py` reads those reports.
