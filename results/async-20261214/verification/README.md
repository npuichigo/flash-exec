# When is it safe to reuse a slot?

A verified token can go to the client while the GPU prepares the next draft.
A new request must wait until both the readback and the GPU state update
finish. [VerificationWindow](../../../src/engine/verification.hpp) represents that
dependency with `when_all`. These measurements separate the cost of expressing
the dependency from the cost of the work it controls.

## What changes the runtime?

One H100 80 GB ran [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)
with BF16 weights, greedy decoding, CUDA Graphs and eight slots. The table
uses the full 248,320-row vocabulary. Times are medians over 64 trials.
The two clocks start together. One stops when the worker completes all
answers and the other when the last device slot becomes available.

| Requests | Policy | All answers (ms) | All slots free (ms) | Target launches after prefill | Discarded IDs |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 × 128 IDs | Autoregressive | 186.122 | 186.125 | 127 | 0 |
| | One draft token | 145.726 | 145.964 | 80 | 5 |
| | Delay the copy until after the draft | 145.996 | 146.001 | 80 | 5 |
| | Always launch ahead | 145.759 | 146.002 | 80 | 11 |
| 8 capitals, 22 IDs total | Autoregressive | 7.272 | 8.495 | 4 | 8 |
| | One draft token | 6.436 | 6.660 | 2 | 4 |
| | Delay the copy until after the draft | 6.702 | 6.705 | 2 | 4 |
| | Always launch ahead | 6.636 | 8.357 | 3 | 20 |

**Speculation** accepted 443 of 578 drafts on the fixed batch. The rate
through final slot release increased from 5,617 to 7,131 IDs/s (+27%).
That rate divides all delivered IDs by the sum of the release times.
Time to the last first token increased from 5.17 to 5.48 ms.

**Early readback** delivered the short answers 0.27 ms sooner than a
delayed copy. The GPU still performed the state update. The time to reuse
the slots changed by only 0.045 ms.

**The stop check** saved a launch on the short batch and made the slots
available 20% sooner than always running ahead. On the fixed batch it
saved no launches. Discarded IDs include the unused tail of an accepted
block and any outputs from work already in flight.

The [other trials](summary.py) include single requests, mixed lengths and
a 32,768-row draft projection. The target always scores every token in the
vocabulary. Shortlisting reduced the fixed batch's median release time to
132.32 ms. The 16 prompts had consistent output fingerprints across these
policies. They cannot establish accuracy on other prompts or languages.

## How much does the sender join cost?

The [control](../../../benchmarks/manual_join.hpp) tracks two flags.
Both variants use the same launch sender, CUDA kernels, publication logic,
scheduler and outer request graph. Each row covers 256 pairs across two
processes. The second process reverses the model load order and changes the
shuffle seed. The paired difference is sender time minus manual time.
It can differ from the difference of the two medians.

| Workload | Sender (ms) | Manual (ms) | Load sender first (µs) | Load manual first (µs) | Combined median (µs) | 95% block interval (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One fixed | 112.634 | 112.530 | −61.4 | +128.0 | −9.5 | [−65.0, +112.5] |
| Eight fixed | 138.931 | 139.020 | −224.6 | +76.6 | −84.9 | [−177.3, +7.4] |
| One short | 3.589 | 3.587 | −4.4 | +4.6 | +0.9 | [−5.2, +8.6] |
| Eight short | 6.244 | 6.262 | −22.3 | +7.6 | −5.8 | [−16.9, −0.5] |
| Mixed | 130.320 | 130.265 | +146.8 | +88.5 | +105.2 | [−141.3, +231.2] |

All 1,280 pairs agreed on request count, lengths and output fingerprint.
Every combined median difference was below 0.1% of the corresponding
manual median in magnitude. Four signs changed between processes.
Even the short batch's interval excludes zero only for answer time.
For slot release it spans −17.1 to +2.2 µs. These results support choosing
the join for how clearly it states the lifetime rule. They give little
evidence of an inherent speed advantage.

## Recheck

Follow the [benchmark instructions](../../../benchmarks/verification.md)
at [a044601](https://github.com/npuichigo/flash-exec/commit/a044601).
Use 32 rounds for each four-mode file. We ran full, shortlist, shortlist,
full in separate processes on the same card. The two 128-round paired
files ran on another H100. Compare inside each experiment. Different GPU
clocks and load order affect absolute times. The host also ran independent
experiments on other GPUs. Sampling GPU processes every 500 ms showed one
compute process on each measured card. This check can miss shorter events.

We used Clang 23.1.4, NVCC 12.8, Release mode and SM 90. From the repo root
the following commands check the counters and print the timing tables.

```sh
d=results/async-20261214/verification
python3 "$d/summary.py"
python3 tools/compare_joins.py "$d/join-first.csv"
python3 tools/compare_joins.py "$d/join-reverse.csv"
python3 tools/compare_joins.py "$d"/join-*.csv
python3 tools/compare_joins.py --clock released_ms "$d"/join-*.csv
```
