# Hopper prefill correction

**Upgrade the FlashInfer headers and rebuild.** FlashInfer 0.7.4 can
return incorrect BF16 prefill results. Use 0.7.7 or a checkout with
[FlashInfer #6160](https://github.com/flashinfer-ai/flashinfer/pull/6160).
The fix removes a second arrival at the same barrier. Some warps could
read the shared output before the other warps finished writing it.
[Hopper.cmake](../../../cmake/Hopper.cmake) checks for the affected code
during configuration. Changing the Python package alone leaves compiled
executables unchanged.

## What isolated the problem?

We linked one [test object](../../../tests/attention.cpp) against three
builds of the same [provider](../../../src/cuda/attention/flashinfer.cu).
Only the FlashInfer headers changed. The middle build uses the 0.7.4
wheel with just the redundant `NamedBarrier::arrive` removed from
`attention/hopper/epilogue.cuh`. The last uses the unmodified 0.7.7 wheel.
This isolates the change without relying on differences between releases.

On an H100 with CUDA 12.8 and Compute Sanitizer 2026.4, the batched
test uses 25 slots. Each slot has a five-token prompt and a one-token
continuation. The second step reverses the order of the slots. Physical
pages rotate between repetitions. For each run the table shows the
number of incorrect BF16 components over all repetitions.

| 25 slots | Components per run | 0.7.4 | Single change | 0.7.7 |
| --- | ---: | ---: | ---: | ---: |
| Graph, memcheck | 157,286,400 | 268,368 | 0 | 0 |
| Eager, memcheck | 157,286,400 | 249,144 | 0 | 0 |
| Graph, racecheck | 9,830,400 | 5,328 | 0 | 0 |
| Eager, racecheck | 9,830,400 | 7,040 | 0 | 0 |
| Graph or eager, ordinary execution | 1,258,291,200 each | 0 | 0 | 0 |
| Graph or eager, initcheck | 39,321,600 each | 0 | 0 | 0 |
| Graph or eager, synccheck | 39,321,600 each | 0 | 0 | 0 |

Memcheck and racecheck reported zero errors even for the failed numerical
checks.
The counts vary across runs. Instrumentation changes timing, so these
counts do not estimate the failure rate in ordinary serving.

The values use the two-slot formula below with the physical page number
taken modulo two. Every repetition checks 307,200 components. There is
no checkpoint, serving scheduler, cuBLAS call or sampling kernel in this
test. In a separate end-to-end check, the Qwen3-0.6B
[mixed-batch test](../../../tests/mixed.cpp) occasionally selected a comma
instead of a period under memcheck with 0.7.4. All eight memcheck runs
with 0.7.7 passed, four per attention math mode.

## Original two-slot test

We first saw the numerical mismatch under racecheck on three H100s.
On one card we repeated the three-way comparison for 128 passes
(2,883,584 components per run). Racecheck with 0.7.4 gave 896 wrong
components with graphs and 384 in eager mode. Both corrected builds
gave zero in both modes.

A table maps two slots to two physical pages. The slots swap pages on
every repetition. Each repetition submits eight prompt
rows, followed by three rows that continue their prefixes. There are
16 query heads, eight KV heads and 128 components per head.

**Oracle.** Queries and keys are zero, so each causal prefix has uniform
attention. For physical page `p`, KV head `h` and position `t`, each
value component is `2 + 8p + h + 2t`. The expected output at position
`t` is exactly `2 + 8p + h + t`. The test poisons the output before
submission and checks every component to 0.125 absolute tolerance
after synchronizing the stream. The largest expected value is 22.

### Initial results on one H100 80 GB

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
The standalone test isolates the attention failure. It does not establish
the cause of each individual token change.

## Reproduce

Follow the [standalone build](../../../cmake/README.md#reuse-hopper-attention-in-another-model).
Check the program's return code and the component counts as well as
the sanitizer summary. A short run can miss the failure.
Use the batched commands for the release comparison above. The current
build guard rejects the affected headers.

```bash
test_bin=build/attention/test-attention
for mode in "" --eager; do
    compute-sanitizer --tool memcheck --error-exitcode 99 "$test_bin" --batched --repeat 512 $mode
    compute-sanitizer --tool racecheck --error-exitcode 99 "$test_bin" --batched --repeat 32 $mode
    "$test_bin" --batched --repeat 4096 $mode
    for tool in initcheck synccheck; do
        compute-sanitizer --tool "$tool" --error-exitcode 99 "$test_bin" --batched --repeat 128 $mode
    done
done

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
