# What does the stdexec frame window cost?

We ran the same Qwen3-0.6B BF16 kernels through two host loops on one
H100. One loop calls `Runner::launch` and `poll` directly. The other
uses the production [frame window](../../../include/flash/frames.hpp),
where starting a sender launches a step and `then` receives its host IDs.
Both loops reuse the **same runner** for a given stream policy. Both
consume the same precomputed batches and use GPU feedback.

The default is the sender window with two frames and a dedicated copy
stream. Each entry is its median paired completion time **minus** the
named control, in microseconds. Negative values favor the default.
Brackets give a 95% bootstrap interval. The two columns are independent
processes with different order seeds.

| Control | Run A (µs) | Run B (µs) |
| --- | ---: | ---: |
| **8 requests × 128 tokens** | | |
| Direct FIFO, same overlap | −1.0 [−10.9, +7.7] | −4.8 [−10.5, +4.8] |
| Sender, one frame | −1,715 [−1,739, −1,697] | −1,764 [−1,781, −1,742] |
| Sender, copies on compute stream | −1,196 [−1,225, −1,185] | −1,042 [−1,055, −1,016] |
| Sender, one frame and one stream | −1,696 [−1,713, −1,681] | −1,624 [−1,659, −1,611] |
| **1 request × 2 tokens** | | |
| Direct FIFO, same overlap | −0.02 [−0.80, +0.50] | −0.32 [−0.94, +0.10] |
| Sender, one frame | −15.0 [−15.4, −14.2] | −14.3 [−15.3, −13.5] |
| Sender, copies on compute stream | −1.9 [−2.7, −1.2] | +0.3 [−0.6, +1.1] |
| Sender, one frame and one stream | −7.2 [−8.0, −6.5] | −4.4 [−5.0, −3.2] |

The long batch finished in 158.61 and 158.53 ms with the default.
The direct FIFO finished in 158.62 and 158.53 ms. Neither paired interval
resolved an advantage for the host loop itself. One-step lookahead and
overlapping copies both helped the long batch. Their effects interact.
With one outstanding frame the GPU must wait for the next host submission
even when a separate copy stream is available.

The short response took 2.46 and 2.28 ms. The shift between processes
was much larger than the difference between host loops within a process.
This is why we interleave policies. The clocks cover frame execution
through the final host copy. They exclude request admission, prompt
construction and client transport. These timings cannot establish
zero abstraction overhead on other workloads.

## Reproduce

Use the [benchmark build instructions](../../../benchmarks/pipeline.md)
with the Hopper backend, FlashInfer 0.7.4 and CUDA 12.8. Run from the
root of a checkout with Qwen3-0.6B weights. The four processes below ran
in this order. Each includes four warmup rounds. One block is a shuffled
order of all eight combinations followed by its reverse. The analysis
resamples whole blocks within each process 2,000 times.

```sh
export FLASH_ATTENTION=flashinfer FLASH_KV_TOKENS=4096 FLASH_GRAPHS=1
export FLASH_BACKEND=custom FLASH_OPS=sender FLASH_FAST=1
b=build/gpu/bench-pipeline
p=benchmarks/qwen3.ids
"$b" qwen3.fxq "$p" 8 128 64 596 > build/long-a.csv
"$b" qwen3.fxq "$p" 1 2 384 596 > build/short-a.csv
"$b" qwen3.fxq "$p" 1 2 384 877 > build/short-b.csv
"$b" qwen3.fxq "$p" 8 128 64 877 > build/long-b.csv
r=results/async-20261214/pipeline
python3 "$r/summary.py" build/long-*.csv build/short-*.csv
python3 "$r/summary.py" | diff -u "$r/summary.csv" -
```

All 7,168 measured trials had the same token fingerprint for their
respective workload, including across the two loops. These fingerprints
also match the [token delivery benchmark](../streaming/README.md).
The [summary](summary.csv) includes first and last token clocks.
