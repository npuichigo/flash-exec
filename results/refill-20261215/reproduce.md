# Reproduce the prompt scheduling study

Use the [pinned model, tokenizer, software and GSM8K test split](../serving-20261214/reproduce.md#models-and-environment)
and [Qwen3.5 export](../../docs/guide.md#qwen35-with-multi-token-prediction).
We used the Release Hopper build for SM 90 with
`-DFLASH_EXEC_BUILD_BENCHMARKS=ON`. Set `Q35` to the local snapshot,
`WEIGHTS` to the exported BF16 file and `data` to the original test JSONL.

| Artifact | Build |
| --- | --- |
| Exact `stream.so` | [Bounded prompt delay](https://github.com/npuichigo/flash-exec/tree/b59a215) |
| Native `bench-replay` | [Exact widths with launch counters](https://github.com/npuichigo/flash-exec/tree/93e3f7f) |
| Grouped `stream.so` | [Shared decode graphs](https://github.com/npuichigo/flash-exec/tree/5837419) |

The reports identify each streaming library by SHA-256. A new build can
have a different hash. Use the same weights and tokenizer throughout.
Both versions group complete prompt shapes. The graph comparison changes
decode grouping, the frame output address and the graph cache budget
together.

## Streaming client

Use one H100 80 GB HBM3 per series and pin each client process to the
same 12 local CPU cores throughout that series. We checked for an idle
card before each process. Other GPUs on the host ran jobs concurrently.
Each table row below specifies a process order. Run that order as `a`
then its reverse as `b`, starting a fresh process for every entry.
Separate series may run on different GPUs. Leave Qwen3 tuning variables
unset. Use the same [client](../../tools/math_sweep.py) for both builds.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
root=build/refill
clients=64
rate=0
poll=0
delay=4
order=a
suite=scale-64
variant=delay
LIB=build/exact/stream.so
out="$root/reports/qwen3.5-0.8b/$suite"
mkdir -p "$out"
arrival=()
if ((rate)); then arrival=(--arrival-rate "$rate"); fi
python tools/math_sweep.py flash --qwen35 --model "$Q35" --data "$data" \
  --weights "$WEIGHTS" --lib "$LIB" --slots 64 --clients "$clients" \
  --context 1020 --rows 8192 --seed 1493 --max-tokens 512 --limit 1319 \
  --depth 2 --verification mtp --draft-tokens 1 --warmup 2 --repeat 3 \
  --poll-us "$poll" --host-cpu --prefill-delay-steps "$delay" "${arrival[@]}" \
  --out "$out/$variant-$delay.$order.json"
```

In `scale` and `wait` use the indicated client count. In `arrivals` set
`rate` to the suffix with 64 client permits. Set `poll=50` only for `wait`.
A number is the delay. For graph comparisons E and G select the
`exact` and `grouped` variants and corresponding libraries. All other
comparisons use the exact library and `variant=delay`.

| Suite | Order a |
| --- | --- |
| scale-8 | 1 0 4 2 |
| scale-32 | 2 4 0 1 |
| scale-64 | 0 1 2 4 |
| wait-64 | 4 0 |
| arrivals-110 | 2 4 0 |
| arrivals-130 | 4 0 2 |
| arrivals-150 | 0 2 4 |
| graphs-scale-32 | E4 G0 G4 E0 |
| graphs-scale-64 | G4 E0 E4 G0 |
| graphs-arrivals-110 | G0 E4 E0 G4 |
| graphs-arrivals-130 | E0 G4 G0 E4 |

Each process warms twice. Closed clients warm on the first 64 questions
with a 64-token cap. Timed arrivals warm on the whole trace with the full
512-token cap. The client draws exponential intervals with seed 1493 and
rescales them to give the specified mean rate. It records the trace hash
and queues excess requests at the client without moving future arrivals.
Dispatch measures time until the client starts its request. The first
token and completion clocks include this delay. For closed clients those
clocks start at submission. Completion includes the end of the stream.
Token gaps measure consecutive deliveries within one reply. CPU time
uses process ticks during each measured pass and excludes offline grading.

## Native counter control

Build the native replay binary at the revision above. Export the prompts
once. Run `0 2 4` in order `a`, then `4 2 0` in order `b`.

```bash
out="$root/reports/qwen3.5-0.8b/refill"
mkdir -p "$out"
python tools/math_sweep.py flash --qwen35 --model "$Q35" --data "$data" \
  --context 1020 --limit 1319 --max-tokens 512 --export-prompts --out "$root/gsm.ids"

delay=0
order=a
stem="$out/delay-$delay.$order"
build/counters/bench-replay --clients 64 --limits 64 1020 8192 --depth 2 \
  --prefill-delay-steps "$delay" --compare-refill 2 --qwen35 \
  "$WEIGHTS" "$root/gsm.ids" 512 > "$stem.jsonl"
python tools/grade_replay.py --qwen35 --data "$data" --model "$Q35" \
  --prompts "$root/gsm.ids" --input "$stem.jsonl" --out "$stem.json" --keep-tokens
```

The [replay](../../benchmarks/replay.cpp) warms on 64 short answers
and then 32 full-length questions per policy. It measures continuous
refill, waves, waves and continuous refill in that order. The client
records the slot lease through release, which can follow answer completion.
These runs include extra bookkeeping. Compare within the native series.

## Check the data

```bash
python3 -B results/refill-20261215/report.py --check
```

This checks the reports, strict grades, launch counters, CPU samples,
CSV and tables offline with Python 3.10 or newer. The [grade file](outcomes.tsv)
uses one character per question in test order. `+` is correct, `-` is an
incorrect number and `.` is an unparsed answer. The CSV counts gains and
losses against immediate prefill within the same suite, policy, order
and pass. The graph suites use exact widths as their reference.
`delivery_pct` counts distinct per-request delivery timestamps as a
percentage of output tokens.

The raw output IDs and per-token clocks stay outside the repository.
We regraded all 340,302 answers from the saved IDs. To repeat that check
with the matching JSON and NPZ archive, run the following command.

```bash
python results/serving-20261214/rescore.py "$root/reports" "$data" \
  qwen3.5-0.8b "$Q35" --reference results/refill-20261215
```
