# Reproduce the prompt grouping comparison

Use the [model and test split](../serving-20261214/reproduce.md#models-and-environment)
and [Qwen3.5 export](../../docs/guide.md#qwen35-with-multi-token-prediction).
The library used [the threshold change](https://github.com/npuichigo/flash-exec/tree/8731e1a).
Use [the trace reader](https://github.com/npuichigo/flash-exec/tree/3e51c8c)
or newer for the client. Build a Release Hopper `stream.so` with SM 90,
Qwen3.5 enabled and FlashInfer 0.7.7 headers. This model uses its own
attention kernels. One library SHA-256 covers all 36 launches.

Each comparison used one H100 80 GB, a 12-core CPU affinity mask, CUDA
12.8 and a local streaming client. Keep both orders of a workload on
the same card. The traces A and B ran on separate cards. Compare policies
within each trace. Set `Q35` to the tokenizer directory, `WEIGHTS` to
the exported file, `LIB` to the library and `data` to the GSM8K test JSONL.
Start without any Flash Exec environment overrides.

```bash
study=results/admission-20261215
mkdir -p build/admission
python3 "$study/bursts.py" build/admission/bursts.us
python3 "$study/bursts.py" build/admission/bursts2.us --seed 73
common=(flash --qwen35 --model "$Q35" --weights "$WEIGHTS" --lib "$LIB"
        --data "$data" --clients 64 --slots 64 --context 1020 --rows 8192
        --draft-tokens 1 --seed 1493 --warmup 2 --repeat 3 --host-cpu)
run_workload() {
  local suite=$1 order mode steps minimum
  shift
  local dir=build/admission/reports/qwen3.5-0.8b/$suite
  mkdir -p "$dir"
  for order in a b; do
    modes=(immediate delay threshold)
    if [[ $order == b ]]; then modes=(threshold delay immediate); fi
    for mode in "${modes[@]}"; do
      steps=4
      minimum=0
      if [[ $mode == immediate ]]; then steps=0; fi
      if [[ $mode == threshold ]]; then minimum=32; fi
      python3 tools/math_sweep.py "${common[@]}" "$@" \
        --prefill-delay-steps "$steps" --prefill-delay-min-decode "$minimum" \
        --out "$dir/$mode.$order.json" || return 1
    done
  done
}
run_workload scale-64
for rate in 55 130 150; do run_workload "arrivals-$rate" --arrival-rate "$rate"; done
for suite in bursts bursts2; do
  run_workload "$suite" --arrival-trace "build/admission/$suite.us"
done
```

The two warmups replay the whole arrival trace at the measured output cap.
The continuously refilled case warms 64 requests capped at 64 tokens.
The measured runs always use 1,319 questions and a 512-token cap, greedy
BF16, thinking off, the full draft vocabulary, two frames, early readback
and active polling. Each process has its own warmup. Each trace starts
fresh. Within a trace, queued requests carry over across phase boundaries.

The [trace generator](bursts.py) draws exponential gaps and rescales
each phase to its target mean. Each cycle has 140 intervals at 40/s
and 519 at 160/s. Both cycles together take 13.4875 seconds from first
to last scheduled arrival. Only the gap seed changes between A and B.
An initial pilot used trace A to explore the threshold. B uses a
second draw. The test questions stay in the same order on both.

## Audit the data

```bash
python3 results/admission-20261215/summary.py --check
python3 tools/compare_serving.py build/admission/reports/qwen3.5-0.8b/bursts/*.json
```

The first command needs only the Python standard library. It matches
settings, clocks, pass counts, per-question grades and the two generated
trace digests. The second command compares new runs of the same trace.

[Outcomes](outcomes.tsv) use `+` for a strict hit, `-` for a wrong number
and `.` for no parseable final number. [Clocks](clocks.tsv) list times
in microseconds for each question in dataset order, measured from the
scheduled arrival. Subtract the dispatch time from the first-token time
per request before taking a percentile. The tables use linear interpolation
and then take the median of the six per-pass percentiles.

For your own reports use `tools/math_sweep.py` with `--rescore` and the
same model and data flags, leaving out arrival options. Keep each
JSON with its NPZ and any `.us` sidecar. As in the [other serving
studies](../serving-20261214/README.md), raw token arrays stay local.
Given the original files, the following checks also replay the grader and
compare every published burst time with its original recording.

```bash
python3 results/serving-20261214/rescore.py "$original_reports" "$data" \
  qwen3.5-0.8b "$Q35" --reference results/admission-20261215
python3 results/admission-20261215/summary.py --check --raw "$original_reports"
```
