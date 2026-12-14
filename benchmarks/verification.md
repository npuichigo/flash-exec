# Measure one-token MTP from C++

Build with a CUDA backend and provide an exported Qwen3.5-0.8B checkpoint. The benchmark needs space for four independent copies of the model on one device. It never loads a tokenizer or a Python runtime.

```sh
cmake -S . -B build/compare -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BACKEND=cuda -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DFLASH_EXEC_BUILD_BENCHMARKS=ON -DFLASH_EXEC_BUILD_STREAM=OFF
cmake --build build/compare --target bench-verify -j
build/compare/bench-verify qwen35.fxq benchmarks/qwen35.ids 24 > full.csv
build/compare/bench-verify qwen35.fxq benchmarks/qwen35.ids 24 32768 > shortlist.csv
```

Use the architecture for your GPU. The default draft projection uses all 248,320 rows. An optional smaller multiple of eight selects only the leading rows for the draft. The target always scores the full vocabulary.

## What changes

| Mode | Target | Copy verified IDs | Issue another target pass |
| --- | --- | --- | --- |
| ar | One position | After sampling | Up to two frames in flight |
| mtp | Two positions | Overlaps the next draft | Check the readback when EOS or a length limit is possible |
| late | Two positions | After the next draft | Same check as mtp |
| ahead | Two positions | Overlaps the next draft | Fill the window without the early stop check |

Every batch starts on the engine scheduler. A single `sync_wait` at the boundary joins all generation senders. The engine processes completions on its own thread. On a verified block the readback branch can publish answers immediately. A separate state event must complete before the engine releases the slot. Each trial waits for that release before starting another.

To isolate the inner `when_all`, configure a second build directory with the same options and `-DFLASH_EXEC_MANUAL_VERIFICATION=ON`. The control waits for two flags by hand. Both builds use the same frame sender to launch work, poll for IDs and publish them. Only the join between publication and the state event changes. Both still use stdexec for the outer graph, ordinary decode and the prompt lane. The AR timings are a control for system drift. Interleave runs and reverse their order before interpreting small differences.

## Inputs and timing

The [16 prompts](qwen35.ids) use the Qwen3.5 chat format with thinking disabled. Lines 1–8 cover counting, an LRU cache, virtual memory, merging lists, squares, binary search, fiction and CSV escaping. Lines 9–16 ask for the capitals of France, Germany, Italy, Japan, Spain, Poland, Austria and Portugal.

* `fixed1` rotates through the first eight prompts. `fixed8` uses all eight together. Both force 128 output IDs.
* `short1` and `short8` use the capital questions with a cap of 24. IDs 248046 and 248044 stop the request and count toward the length.
* `mixed` uses lines 1, 3, 5, 7 and 9–12 with the same stop IDs and a cap of 128.

The benchmark runs four warmup rounds. It shuffles cases and balances mode positions every four rounds. Choose a multiple of eight to balance the single-request prompts. A round produces twenty CSV rows. Timing starts after sender construction and before connect and start. All three times are milliseconds from that point.

* `first_ms` measures when every request has received its first token. `end_ms` measures completion on the worker. `released_ms` measures the last slot release.
* `decode_batches` counts target launches after prefill. `decode_rows` counts the sequences in those launches. `accepted` and `rejected` count proposed tokens during verification, including work subsequently discarded.
* `discarded` counts sampled IDs beyond a stop or cap, including the unused tail of an accepted pair. It excludes rejected proposals.
* `hash` folds each reply length and its IDs in input order. A matching hash is a consistency check. Score actual tasks separately.

For throughput, divide total delivered tokens by total elapsed seconds for the same case and mode. Use the release time when estimating the rate at which whole batches could reuse all the slots.
