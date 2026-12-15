# Where does the offline lead disappear?

With eight requests, Flash Exec had the lowest median batch time across all
15 Qwen3 cases that generated 32 to 512 tokens. Long prompts followed by
only one token favored the two small engines. At 256 requests with mixed
lengths, vLLM and Flash Exec were close on the two smaller checkpoints.
On 4B, vLLM was faster until we changed the attention and GEMM settings.

All rows use BF16 greedy decoding on one H100 80 GB HBM3. The clock runs
from submitting a list of token IDs to receiving the last output ID on
the host. It includes each engine's API or subprocess overhead. Model
loading, warmup, text encoding and answer checks are outside the clock.
Prefix reuse is off. Every request runs for its specified length even
if the model produces EOS. [Reports](reports/) retain each observation,
the input and output hashes, software versions and execution settings.

## Eight requests at a time

Times are milliseconds per batch, with five warmups and ten measured
passes per shape. Each row shows the prompt and generated length **per
request**. A one-token pass includes prefill, token selection and host
delivery. It gives no information about sustained decode.

| Model | In × out | Flash Exec | vLLM | SGLang | Nano | Mini |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6B | 64 × 1 | **2.14** | 22.10 | 8.22 | 19.46 | 8.55 |
| 0.6B | 512 × 1 | 11.86 | 22.66 | 13.91 | 21.72 | **11.26** |
| 0.6B | 1024 × 1 | 24.67 | 29.69 | 25.49 | 24.70 | **21.10** |
| 0.6B | 64 × 32 | **39.87** | 73.91 | 57.90 | 72.82 | 60.16 |
| 0.6B | 64 × 128 | **164.47** | 279.25 | 205.25 | 236.99 | 222.66 |
| 0.6B | 1024 × 128 | **231.54** | 284.43 | 265.46 | 283.67 | 273.12 |
| 0.6B | 64 × 512 | **720.79** | 1,004.84 | 832.25 | 955.65 | 902.03 |
| 0.6B | 1024 × 512 | **866.47** | 1,079.79 | 1,012.06 | 1,071.80 | 1,054.83 |
| 1.7B | 64 × 1 | **3.91** | 23.78 | 8.70 | 20.63 | 9.42 |
| 1.7B | 512 × 1 | 25.06 | 32.99 | 26.71 | **24.66** | 25.00 |
| 1.7B | 1024 × 1 | 48.74 | 54.96 | 48.56 | 48.84 | **46.42** |
| 1.7B | 64 × 32 | **64.75** | 108.00 | 81.45 | 100.15 | 82.63 |
| 1.7B | 64 × 128 | **259.97** | 330.65 | 306.22 | 348.41 | 317.61 |
| 1.7B | 1024 × 128 | **347.69** | 386.63 | 387.58 | 414.02 | 389.64 |
| 1.7B | 64 × 512 | **1,102.14** | 1,227.21 | 1,237.77 | 1,324.77 | 1,287.61 |
| 1.7B | 1024 × 512 | **1,266.88** | 1,400.12 | 1,432.43 | 1,441.69 | 1,451.49 |
| 4B | 64 × 1 | **7.63** | 34.70 | 11.77 | 21.18 | 10.59 |
| 4B | 512 × 1 | 55.17 | 67.39 | 57.33 | 56.64 | **53.92** |
| 4B | 1024 × 1 | 111.56 | 119.02 | 114.63 | 115.70 | **110.88** |
| 4B | 64 × 32 | **127.52** | 165.93 | 146.80 | 164.11 | 150.49 |
| 4B | 64 × 128 | **508.02** | 557.05 | 559.49 | 611.52 | 588.69 |
| 4B | 1024 × 128 | **650.25** | 692.40 | 711.35 | 748.71 | 740.27 |
| 4B | 64 × 512 | **2,048.36** | 2,209.21 | 2,250.92 | 2,470.21 | 2,373.12 |
| 4B | 1024 × 512 | **2,328.54** | 2,487.51 | 2,556.41 | 2,698.74 | 2,668.52 |

The padded capital questions are a smoke test. Depending on the checkpoint
and prompt length, seven or eight of the eight replies began with the
requested name. All five engines had the same count on each shape. See
the [serving procedure](../../benchmarks/serving.md) for the separate
natural-stop task.

## Mixed lengths, 256 requests

The same seed-0 batch has 142,827 input and 133,966 output tokens.
The entries below divide output tokens by median batch seconds. There
are two warmups and three measured passes. The random input IDs exercise
capacity, with no semantic score.

| Model | Flash Exec | vLLM | SGLang | Nano | Mini |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.6B | 20,140 | 20,110 | 19,050 | 18,274 | 18,915 |
| 1.7B | 16,804 | 16,629 | 15,968 | 15,823 | 16,007 |
| 4B | 9,775 | 10,419 | 10,103 | 10,065 | 10,087 |

## Can the kernels close the 4B gap?

We reran the mixed workload with four configurations of the same Flash
Exec binary and fresh vLLM and SGLang processes. All four configurations
use the same stdexec scheduler, graph settings and memory budget.
[XQA](../../src/cuda/attention/xqa.cu) changes paged decode attention and the
[cuBLASLt search](../../src/models/qwen3/gemm.cuh) tunes the matrix multiplications.
Each process warmed up twice and measured three batches. The second
series reversed the launch order.

All rates are generated tokens per second. A and B are process medians.

| Configuration | A | B | Six-pass median | Full range |
| --- | ---: | ---: | ---: | ---: |
| Base | 9,772 | 9,773 | 9,772 | 9,705–9,878 |
| XQA | 10,461 | 10,470 | 10,462 | 10,459–10,484 |
| GEMM search | 9,875 | 9,859 | 9,867 | 9,782–9,988 |
| Both | 10,579 | 10,583 | 10,581 | 10,577–10,600 |
| vLLM | 10,572 | 10,413 | 10,479 | 10,408–10,586 |
| SGLang | 10,113 | 10,107 | 10,108 | 10,104–10,123 |

Together the two changes raised throughput 8.3% from the base. XQA alone
gave 7.1%. The combined result was within 1% of vLLM across the six
passes and the ranges overlap. Treat that as a tie. SGLang trailed the
combined configuration by about 4.5%. The order of the first series
was base, vLLM, XQA, GEMM search, SGLang, then both.

## Reproduce

From the repository root, Python 3.10 or newer can check the recorded
conditions and hashes and recalculate every median and range.

```sh
r=results/offline-20261214
python3 "$r/summary.py" | diff -u "$r/summary.csv" -
```

For fresh measurements follow the [offline commands](../../benchmarks/offline.md).
Use the same H100 for all alternatives, one process at a time. The host
also ran work on other cards. We left clocks unlocked. GPU process
sampling at 500 ms found one compute process per measured card during
each run. Short activity could fall between samples.

* Use [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca),
  [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e)
  and [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c).
  Set `FLASH_MMA=0` on 0.6B and 1.7B and `FLASH_MMA=2` on 4B.
* Use the [Hopper build](../../cmake/README.md#cuda-and-real-model-checks)
  in Release mode, CUDA 12.8, SM 90, Clang 23.1.4 and FlashInfer 0.7.4.
  The original [benchmark](https://github.com/npuichigo/flash-exec/commit/add64e9)
  used the CLI from before per-engine options. The 4B follow-up used
  [per-engine options](https://github.com/npuichigo/flash-exec/commit/a2ad0c0)
  and `-DFLASH_EXEC_XQA_GROUP=4`. Each Flash Exec report contains the
  SHA-256 of the measured executable.
* Use vLLM 0.34.0 and SGLang 1.0.0. The two smaller engines use the
  [pinned revisions and adapters](../../benchmarks/offline.md#baseline-adapters)
  for greedy decoding, prefix handling and token output. Their numbers
  apply to these adapted versions.

For the 4B follow-up, use the mixed command with the same exported
environment as above and set the following two variables per row.

| Case | `FLASH_XQA` | `FLASH_TUNE_GEMM` |
| --- | ---: | ---: |
| Base | 0 | 0 |
| XQA | 1 | 0 |
| GEMM search | 0 | 1 |
| Both | 1 | 1 |
