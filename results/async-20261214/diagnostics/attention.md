# Checking paged attention under racecheck

On H100, we observed incorrect attention outputs when running under
`compute-sanitizer --tool racecheck`. Racecheck reported zero hazards
in the same runs. The executable failed its own numerical check. We
reproduced this with eager launches and with graph replay on three
H100s. The cause is open.

[The test](../../../tests/attention.cpp) calls the
[FlashInfer provider](../../../src/cuda/attention/flashinfer.cu) directly.
It needs no checkpoint, inference scheduler, cuBLAS calls or token
sampling. A table maps two slots to two physical pages. The slots
swap pages on every repetition. Each repetition submits eight prompt
rows, followed by three rows that continue their prefixes. There are
16 query heads, eight KV heads and 128 components per head.

**Oracle.** Queries and keys are zero, so each causal prefix has uniform
attention. For physical page `p`, KV head `h` and position `t`, each
value component is `2 + 8p + h + 2t`. The expected output at position
`t` is exactly `2 + 8p + h + t`. The test poisons the output before
submission and checks every component to 0.125 absolute tolerance
after synchronizing the stream. The largest expected value is 22.

## Results on one H100 80 GB

CUDA 12.8, FlashInfer headers from `flashinfer-python` 0.7.4, BF16 and
Compute Sanitizer 2026.4. Each row is a separate process. Graph mode
starts with an eager pass, then captures a graph per shape and replays
it with the same buffer addresses. Each repetition checks 22,528
values from two launches.

| Execution | Repetitions | Wrong components | Values checked |
| --- | ---: | ---: | ---: |
| Eager | 100,000 | 0 | 2,252,800,000 |
| Graph | 100,000 | 0 | 2,252,800,000 |
| Eager with `CUDA_LAUNCH_BLOCKING=1` | 100,000 | 0 | 2,252,800,000 |
| Graph with `CUDA_LAUNCH_BLOCKING=1` | 100,000 | 0 | 2,252,800,000 |
| Graph under `memcheck` | 128 | 0 | 2,883,584 |
| Graph under `initcheck` | 128 | 0 | 2,883,584 |
| Graph under `synccheck` | 128 | 0 | 2,883,584 |
| Graph under `racecheck` | 128 | 384 | 2,883,584 |
| Eager under `racecheck` | 128 | 768 | 2,883,584 |

In the graph run the first mismatch was on pass 4, position 2, query
head 3 of slot 1. The value was 15 instead of 13. The count varies
between runs. On two other H100s the same check also failed with
`--force-blocking-launches` or standard racecheck settings.

A separate end-to-end check under forced racecheck occasionally
returned a comma after “Paris” where the test expects a period. Both
city names were correct. The same pair of requests passed 4,000
ordinary checks on that card, including early stop and slot reuse.
The standalone test establishes an attention mismatch under similar
instrumentation. Its connection to the punctuation change remains
unconfirmed. Passing stress tests outside racecheck cannot rule out
a timing-dependent kernel issue.

## Reproduce

Follow the [standalone build](../../../cmake/README.md#reuse-hopper-attention-in-another-model).
Check the program's return code and the component counts as well as
the sanitizer summary. A short run can miss the failure.

```bash
test_bin=build/attention/test-attention
"$test_bin" --repeat 100000
"$test_bin" --repeat 100000 --eager
CUDA_LAUNCH_BLOCKING=1 "$test_bin" --repeat 100000
CUDA_LAUNCH_BLOCKING=1 "$test_bin" --repeat 100000 --eager
for tool in memcheck initcheck synccheck racecheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 99 "$test_bin" --repeat 128
done
compute-sanitizer --tool racecheck --error-exitcode 99 "$test_bin" --repeat 128 --eager
```

The [separate cuBLAS diagnostic](README.md) covers a different failure
mode where `initcheck` warns and the numerical check passes.
