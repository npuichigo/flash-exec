# Matched serving workloads

Use one GPU and one resident engine per process. Clients submit token IDs,
consume streamed completions and stop at an inclusive end token or the
length cap. These tests exclude network transport, prompt tokenization,
model loading, warmup and answer grading. A client can receive multiple
tokens in one chunk. Every token in that chunk shares the arrival timestamp.

The C++ replay takes the shortest path into Flash Exec. For cross-engine
comparisons, use the same Python client with each engine. Linux Python
3.11+, NumPy and tokenizers 0.23.2 suffice for Qwen3.5 with exported weights.
Qwen3 prompt preparation also uses Transformers. Use separate environments
for vLLM and SGLang. We tested vLLM 0.34.0 and SGLang 1.0.0 on H100.

## GSM8K with natural stops

Set `MODEL` to the local Qwen3.5-0.8B snapshot. Set `WEIGHTS` to the
file produced by [export_qwen35.py](../tools/export_qwen35.py). Build
with `FLASH_EXEC_BACKEND=cuda` and `FLASH_EXEC_BUILD_BENCHMARKS=ON`.
Use a Bash shell from the project root. The grader checks the SHA-256 of
the [original test split](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data).

```bash
curl -fL https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl -o build/test.jsonl
common=(--model "$MODEL" --data build/test.jsonl --qwen35 --clients 8
        --max-tokens 512 --seed 1493 --warmup 1)
python tools/math_sweep.py flash "${common[@]}" --export-prompts --out build/questions.ids
build/bench-replay --compare-refill 4 --qwen35 "$WEIGHTS" build/questions.ids 512 \
  > build/native.jsonl
python tools/grade_replay.py --model "$MODEL" --qwen35 --data build/test.jsonl \
  --prompts build/questions.ids --input build/native.jsonl --keep-tokens --out build/native.json
```

The [replay guide](replay.md) explains the scheduling policies. The native
grader verifies the prompts, stop positions, token timestamps and total
output count. When lease times are present it also checks that every slot
was released before its next admission. Occupancy is the time integral of
leased slots divided by capacity times the last release timestamp.
`mean_rows` counts actual decode participants per launch. Neither metric
measures GPU utilization.

## Same streaming client for three engines

Run each line in the matching environment with the variables above.
The standard comparison gives vLLM and SGLang just the model path.
Each engine chooses its context length, prefix caching, scheduling,
kernel providers and CUDA Graph policy. Start with a clean environment.
Leave engine-specific environment variables unset.

```bash
trial=(--engine-defaults --repeat 3 --host-cpu)
python tools/math_sweep.py flash "${common[@]}" "${trial[@]}" --weights "$WEIGHTS" \
  --lib build/stream.so --out build/flash.json
python tools/math_sweep.py vllm "${common[@]}" "${trial[@]}" --out build/vllm.json
python tools/math_sweep.py sglang "${common[@]}" "${trial[@]}" --out build/sglang.json
python tools/compare_serving.py build/{flash,vllm,sglang}.json
```

* The example uses continuous clients and greedy decoding. Each new
  request starts as soon as a client finishes. The JSON records the
  ordered prompt hash, stop IDs, cap, precision and effective settings.
  `slots: null` means the engine left the request limit on automatic.
  For vLLM `rows` is the scheduler's token budget. For SGLang it is the
  chunked prefill size. These settings serve different purposes.
* Text decoding is timed. Flash Exec uses a request-local
  `tokenizers.decoders.DecodeStream` to produce cumulative text and IDs.
  vLLM and SGLang use their own default output paths. The adapter counts
  only newly delivered IDs, including the stop ID. Token timestamps mark
  delivery to the Python client, even if a partial character has no
  printable text yet. The grader decodes the saved IDs independently.
* To measure Qwen3.5 one-token MTP, append `--draft-tokens 1` to
  `trial` and use fresh output names. vLLM gets `method="mtp"` and one
  speculative token. SGLang uses its EAGLE interface for the built-in
  MTP head, with one step, top-k one and two positions including the target.
  Flash Exec uses the full vocabulary for both target and draft.
* Warmup uses the first 128 questions, capped at 64 output tokens for
  Qwen3.5. Shorter datasets use all their questions. With prefix caching
  enabled, repeated prompts can reuse earlier work. Report the first
  measured pass separately when studying repeated traffic.

Each run produces JSON and a companion NPZ containing generated IDs,
predictions, reference answers and compressed timestamps. Time to first
token (TTFT) includes every request at p50, p90, p95 and p99. In a
continuous run with 64 clients, the initial 64 submissions account for
4.85% of 1,319 questions. A slow first batch can put p95 right on that
boundary. The additional `refill_ttft_*` percentiles cover questions
65 through 1,319 in submission order. These fields appear only when
continuous clients issue more requests than the initial group. Waves
and timed arrivals retain their full distributions.

With the original tokenizer and test file, recheck a run without a GPU.

```bash
python tools/math_sweep.py flash "${common[@]}" --rescore --out build/flash.json
python tools/math_sweep.py flash "${common[@]}" --rescore --out build/native.json
python tests/test_math.py
```

The strict grader requires a single integer-valued answer after the final
`####`. It permits commas, a trailing period and one surrounding pair
of angle brackets. A separate last-number score helps diagnose formatting
errors. Correct answers per second uses the strict score. Neither captures
all semantically correct explanations.

## Reporting multiple passes

[compare_serving.py](../tools/compare_serving.py) reads the saved JSON
reports using only the Python standard library. It writes one CSV row per
file and policy. The two throughput columns divide total correct answers
and total generated IDs by total wall time. The seconds column is mean
wall time per pass. Latencies are means of per-pass p95s. Use the minimum
and maximum correct counts to see whether repeated runs scored alike.

Summarize native runs separately. The tool compares recorded workload
hashes, caps, clients, warmup and precision. With `--engine-defaults`,
engine capacities, prefix caching and stream intervals can differ and
appear in the CSV. Mixing standard and fixed-budget reports is an error.
Keep the checkpoint and hardware fixed. Directory names alone cannot
verify the weights.

## Qwen3

For Qwen3, omit `--qwen35` and the MTP controls. Point the variables at
the corresponding Qwen3 model and FXQ file. To compare fixed shapes and
arrival spacing, use [stream_sweep.py](../tools/stream_sweep.py).

```bash
python tools/stream_sweep.py flash --model "$MODEL" --weights "$WEIGHTS" \
  --lib build/stream.so --clients 1,8 --shapes 64x128,1024x128 \
  --out build/stream.json
```

### Replaying older experiments

`--engine-defaults` is the default for both streaming scripts. To replay
the archived fixed-capacity studies with the current scripts, add
`--fixed-budgets` to the recorded commands. That profile uses token IDs
only and restores the previous capacity, cache and tokenizer settings.
It also enables the historical graph and overlap controls. When using
the original pinned revision, follow its commands unchanged.

### Measure host CPU work per output token

On Linux, add `--host-cpu` to `math_sweep.py` for all three engines.
Use the same client count and streaming interval. Pin the process to a
set of physical cores local to the GPU if you want a fixed CPU budget.

```bash
taskset -c 0-15 python tools/math_sweep.py flash --model "$MODEL" --weights "$WEIGHTS" \
  --lib build/stream.so --data build/test.jsonl --host-cpu --clients 64 \
  --out build/host.json
python tools/compare_serving.py build/host.json
```

The CSV reports `cpu_cores` (CPU seconds divided by elapsed seconds)
and `cpu_us_per_token` (CPU microseconds divided by delivered output IDs).
Both use totals over the timed passes for a given policy. CPU work can
overlap GPU work and run on several cores at once. Read it separately
from wall time and GPU activity.

The [sampler](../tools/host_cpu.py) reads [Linux process counters](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html)
at the boundaries of each pass. This includes the client, runtime threads
and local worker processes, with user and system time in clock ticks.
Use a stable, warmed process tree and passes lasting several seconds.
The sampler checks the process identities and union of allowed CPUs
at both boundaries. It cannot account reliably for detached workers or
changing process trees. The JSON keeps the raw ticks, sampling span,
process count and CPU allowance. It also records the resolved vLLM or
SGLang scheduler setting. For Flash Exec check `depth`, `poll_us` and
the [prompt grouping settings](replay.md#group-prompts-that-arrive-on-different-steps)
`prefill_delay_steps` and `prefill_delay_min_decode`.

### Measure GPU activity during a pass

On a dedicated GPU with NVML GPM support and the `nvidia-ml-py` bindings,
add `--gpu-activity` to `math_sweep.py`. Select the idle GPU by its full
UUID so the benchmark and NVML agree on the device. For example, on a
machine where GPU 0 is free, run the following in the Flash Exec environment.

```bash
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
python tools/math_sweep.py flash --model "$MODEL" --weights "$WEIGHTS" \
  --lib build/stream.so --data build/test.jsonl --gpu-activity --out build/activity.json
python tools/compare_serving.py build/activity.json
```

The tool reads [NVML's graphics and compute activity counter](https://docs.nvidia.com/deploy/pdf/NVML_API_Reference_Guide.pdf#page=347)
immediately before and after each timed pass. Use multi-second passes.
The JSON holds one `gpu_active_pct` per pass. The CSV weights them by
elapsed time for each policy. All processes on the GPU contribute.
The percentage estimates the time when any compute or graphics work
was active. It says little about how many SMs were busy. Time outside
that activity can include host work, transfers and device dependencies.
The counter alone cannot identify a CPU bottleneck.

## Independent arrival times

Pass `--arrival-rate` to offer a fixed trace of requests per second.
For example, use the Qwen3.5 `common` array above with eight clients,
one draft token and 24 arrivals/s.

```bash
timed=(--arrival-rate 24 --draft-tokens 1 --repeat 3)
python tools/math_sweep.py flash "${common[@]}" "${timed[@]}" --weights "$WEIGHTS" \
  --lib build/stream.so --out build/flash-24.json
python tools/math_sweep.py vllm "${common[@]}" "${timed[@]}" --out build/vllm-24.json
python tools/math_sweep.py sglang "${common[@]}" "${timed[@]}" --out build/sglang-24.json
python tools/compare_serving.py build/{flash,vllm,sglang}-24.json
```

Each arrival has its own due time. The first is zero. The remaining
gaps are exponential draws using `--seed`, rescaled together so the last
arrival is at `(requests - 1) / rate` seconds. The resulting offsets
are rounded to microseconds. Each warmup and measured repetition replays
the entire trace with the same output cap. A sibling `.us` file contains
the offsets in the format used by [bench-replay](replay.md#independent-arrivals).
The report includes its digest. The comparison rejects different traces.

For bursts, replace `--arrival-rate 24` with `--arrival-trace requests.us`.
Supply one unsigned integer per prompt in dataset order. Each line is an
absolute offset from the start of the pass, in microseconds. Start at
zero and keep offsets nondecreasing. Repeated offsets are simultaneous
arrivals. For example, this trace offers two prompts immediately and
two more after a 100 ms pause.

```sh
printf '0\n0\n100000\n100000\n' > build/requests.us
python tools/math_sweep.py flash "${common[@]}" --weights "$WEIGHTS" \
  --lib build/stream.so --limit 4 --arrival-trace build/requests.us \
  --out build/burst.json
```

The report records `arrival_source` as `trace` and the mean offered
rate over the first-to-last interval. A simultaneous batch has no
such interval, so its rate is `null`. Keep the sibling `.us` file with
the JSON and NPZ. Regrading reads those offsets and verifies the
digest. The recorded clocks must fit in signed 32-bit microseconds,
including the last completion.

The Python driver limits concurrent submissions to `--clients`. Late
requests wait in arrival order. Their deadlines stay fixed even when
earlier requests are still running. The p95 dispatch delay covers both
client backlog and timer jitter. Time to first token and time to the full
answer start at the scheduled arrival, including that delay.
`post_dispatch_ttft_p95_ms` measures the interval from the client calling
the engine to the first returned token. This includes engine queueing
and client delivery. Calculate it from the paired clocks on each request.
The slowest dispatches and slowest first tokens can belong to different
requests, so the percentiles need not add up. The native C++ benchmark
submits on arrival and queues in the engine instead.

Use `--rescore` to verify an older report as recorded. To recover the
additional percentiles from the same saved timestamps, use `--regrade`
with a fresh output path and the original tokenizer.

Rate measurements include the initial ramp and final drain. At low
load, the arrival rate limits throughput. At high load, inspect queue
delay and latency alongside correct answers per second. Results describe
a finite trace. An overloaded run cannot establish a steady-state rate.

## Investigate different greedy answers

Run [compare_prefixes.py](../tools/compare_prefixes.py) on a pair of
saved JSON and NPZ reports with the same snapshot, tokenized questions,
stop IDs and output cap. For example, pass the reports from two Qwen3.5
runs and their common model directory.

```bash
python tools/compare_prefixes.py build/flash.json build/vllm.json \
  --model "$MODEL" --data build/test.jsonl --index 0 --out build/prefixes.json
```

The tool verifies the token hashes, reconstructs the prompts and rescores
each pass. For each different response it finds the first unequal token.
The two decoders had the same history up to this point. A fresh BF16
Transformers forward pass on CUDA scores both choices against that history.
The reference uses eager attention without a KV cache. Qwen3.5 uses the
text decoder and excludes the draft head. We tested Transformers 5.19.0.

* `left_only` and `right_only` count questions answered correctly by just
  one engine. Their difference gives the net score difference.
* `at_maximum` counts choices that share the highest reference logit.
  `tied_at_maximum` counts positions where both choices reach it.
  A choice is in the top five if fewer than five logits exceed its score.
* Each gap is the best reference logit minus the logit for the chosen ID.
  All these statistics use only first differences. A small gap indicates
  a close decision in this reference. Later tokens, after the two histories
  diverge, receive no score in this diagnostic.

Use matching checkpoints even when different model sizes share a tokenizer.
The prompt digest alone cannot identify the weights.
