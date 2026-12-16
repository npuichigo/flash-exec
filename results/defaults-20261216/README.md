# Streaming with each engine’s default settings

At 64 concurrent clients on one H100, Flash Exec answered **132.59
GSM8K questions correctly per second** with Qwen3-0.6B, vLLM 66.72
and SGLang 58.45. With Qwen3-4B the rates were much closer at 65.33,
62.53 and 51.83. On the repeated 4B passes vLLM led with 66.17.

[Reproduce](reproduce.md) · [All metrics](summary.csv) · [Process reports](reports) · [Per-question scores](outcomes.tsv) · [Explore offline](../README.md#explore-the-data-offline)

These runs predate the switch to an interruptible 50 µs wait for text.
See the [polling comparison](../progress-20261216/README.md) for CPU
and latency measurements with both settings.

Each client submits the next question when its previous reply ends.
All three engines stream text and token IDs. The client times the
stream from pretokenized input through the final output. This includes
the local API and detokenization. HTTP, model loading, warmup and
grading are outside the timer.

We pass just the checkpoint path to **vLLM 0.34.0** and **SGLang 1.0.0**.
The one exception is enabling the model's built-in **multi-token
prediction** (MTP) for the Qwen3.5 runs marked MTP. All engines verify
one draft token there. AR means ordinary autoregressive decoding.
Every run uses BF16, greedy decoding, thinking disabled, the same stop
IDs within a family and a 512-token limit. We did not match the
[engine capacities](reproduce.md#what-each-engine-chose). Flash Exec
uses a 2,048-token context and no prefix cache. Both peers keep their
longer default contexts and prefix caching.

## First timed pass

Each cell gives **correct answers/s** and the range of **strict hits
out of 1,319**. A reply must produce the correct final number in the
requested format. The rate is total hits divided by total seconds over
two processes, one on each of two GPUs with opposite engine orders.
Each process warmed up twice on the first 128 questions. This leaves
1,191 questions unseen by that process. Each timed pass uses all 1,319.

| Model | Clients | Flash Exec | vLLM | SGLang |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 8 | 28.46 (663–678) | 18.36 (662–675) | 17.66 (674–681) |
| Qwen3-0.6B | 16 | 52.01 (662–664) | 30.50 (666–676) | 28.12 (671–674) |
| Qwen3-0.6B | 32 | 85.25 (670) | 43.83 (663–664) | 42.38 (670–672) |
| Qwen3-0.6B | 64 | 132.59 (663–664) | 66.72 (652–674) | 58.45 (670–671) |
| Qwen3-1.7B | 8 | 18.05 (935) | 14.45 (900) | 13.59 (924) |
| Qwen3-1.7B | 16 | 33.67 (944) | 26.12 (896) | 23.83 (921–923) |
| Qwen3-1.7B | 32 | 56.23 (938) | 43.56 (887–907) | 37.71 (924–925) |
| Qwen3-1.7B | 64 | 96.80 (938) | 69.52 (901–902) | 59.30 (931–937) |
| Qwen3-4B | 8 | 11.21 (1196) | 11.11 (1200–1204) | 10.24 (1198–1202) |
| Qwen3-4B | 16 | 21.36 (1197) | 20.83 (1200–1202) | 18.53 (1196–1197) |
| Qwen3-4B | 32 | 39.10 (1200) | 36.56 (1200–1201) | 31.73 (1197) |
| Qwen3-4B | 64 | 65.33 (1196) | 62.53 (1198–1200) | 51.83 (1194–1196) |
| Qwen3.5-0.8B AR | 8 | 12.45 (670) | 7.91 (674–688) | 8.77 (676–677) |
| Qwen3.5-0.8B AR | 16 | 20.77 (670) | 11.68 (674–692) | 12.77 (679–684) |
| Qwen3.5-0.8B AR | 32 | 32.49 (670) | 17.06 (683–698) | 17.49 (679–681) |
| Qwen3.5-0.8B AR | 64 | 47.17 (670) | 20.66 (687–690) | 21.81 (675–678) |
| Qwen3.5-0.8B MTP | 8 | 22.14 (679) | 9.54 (687–692) | 8.93 (681–683) |
| Qwen3.5-0.8B MTP | 16 | 36.10 (679) | 13.33 (685–689) | 13.13 (687–690) |
| Qwen3.5-0.8B MTP | 32 | 54.59 (679) | 20.84 (679–686) | 17.65 (675–676) |
| Qwen3.5-0.8B MTP | 64 | 74.68 (675) | 26.62 (686–693) | 18.83 (679–681) |

## What changes when prompts repeat?

Each process repeats the same workload twice. The repeat rate pools
these four later passes across both orders. The cache contents and the
order in which clients refill can both change. Keeping these passes
separate shows how much the comparison depends on prompt reuse.

The table below uses **64 clients**. Token rate, p95 time to first
token and p95 end-to-end latency refer to the first timed pass. Each
p95 is the median of the two per-pass p95 values.

| Model | Engine | First correct/s | Repeat correct/s | Output tokens/s | First p95 (ms) | End p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | Flash Exec | 132.59 | 135.75 | 31,943 | 13.66 | 409.11 |
| Qwen3-0.6B | vLLM | 66.72 | 71.75 | 15,864 | 32.95 | 768.99 |
| Qwen3-0.6B | SGLang | 58.45 | 39.14 | 13,839 | 26.31 | 919.92 |
| Qwen3-1.7B | Flash Exec | 96.80 | 97.39 | 21,016 | 24.87 | 835.60 |
| Qwen3-1.7B | vLLM | 69.52 | 69.52 | 15,594 | 34.43 | 1,162.14 |
| Qwen3-1.7B | SGLang | 59.30 | 40.14 | 12,918 | 28.77 | 1,396.85 |
| Qwen3-4B | Flash Exec | 65.33 | 65.43 | 10,847 | 27.78 | 1,518.83 |
| Qwen3-4B | vLLM | 62.53 | 66.17 | 10,412 | 38.45 | 1,610.78 |
| Qwen3-4B | SGLang | 51.83 | 38.68 | 8,689 | 36.02 | 1,951.69 |
| Qwen3.5-0.8B AR | Flash Exec | 47.17 | 47.95 | 18,905 | 36.42 | 1,624.86 |
| Qwen3.5-0.8B AR | vLLM | 20.66 | 19.99 | 8,017 | 107.37 | 3,530.44 |
| Qwen3.5-0.8B AR | SGLang | 21.81 | 21.05 | 8,621 | 62.66 | 3,486.49 |
| Qwen3.5-0.8B MTP | Flash Exec | 74.68 | 76.01 | 29,725 | 36.65 | 1,002.19 |
| Qwen3.5-0.8B MTP | vLLM | 26.62 | 27.91 | 10,341 | 101.08 | 2,808.15 |
| Qwen3.5-0.8B MTP | SGLang | 18.83 | 20.55 | 7,379 | 629.99 | 3,288.95 |

## How to read the differences

- **Model size matters.** On the first pass at 64 clients Flash Exec
  delivered 1.99× vLLM's correct answers/s on Qwen3-0.6B, 1.39× on
  1.7B and 1.04× on 4B. This pattern is consistent with overhead mattering
  more on short GPU steps. Kernels and output lengths also vary.
- **MTP depends on the engine and the load.** At 64 clients Flash Exec
  went from 47.17 to 74.68 correct answers/s and vLLM from 20.66 to
  26.62. SGLang went from 21.81 to 18.83. With MTP, SGLang resolved
  its request limit to 48. First-token p95 was 630 ms at 64 clients
  and 51 ms at 32. These runs do not isolate the cause.
- **Check accuracy alongside throughput.** On Qwen3.5 MTP at 64 clients
  Flash Exec got 675 right in each first pass. vLLM got 686–693 and
  SGLang 679–681. The gap was present with MTP off too. On both cards,
  turning on MTP in Flash Exec fixed 45 answers and lost 40 relative
  to the first AR pass. Of the 644 MTP misses, 499 were parsed wrong
  answers and 145 had no valid final answer. [Matching target shapes
  and attention](../targets-20261216/README.md) isolates two sources
  of differences in the generated IDs. A [paired check against vLLM and
  SGLang](../targets-20261216/peers.md) breaks down the score gap and
  evaluates the first differing tokens on a shared prefix.
- **Verification.** All 360 passes were regraded from saved
  IDs, covering 474,840 replies. The [BF16 cuBLAS diagnostic](../async-20261214/diagnostics/README.md)
  remains open.
- **These are end-to-end comparisons.** They include the CUDA work,
  scheduler, model implementation and client. To isolate the cost of
  expressing a schedule with stdexec, compare the [same kernels under
  two frame windows](../frames-20261215/README.md) and the [per-thread
  CPU measurements](../frames-20261215/threads/README.md).

The [CSV](summary.csv) also includes each order's rate, token gaps,
refill latency, cap counts and process-tree CPU time. With only two
independent orders, small differences warrant a repeat on your workload.
