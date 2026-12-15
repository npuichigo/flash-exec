# Does splitting a KV page help small batches?

At eight continuous clients on an H100, the new decode policy delivered
**9.2% more output tokens/s on Qwen3-0.6B** and **9.1% more on 1.7B**
with natural stops. At 64 clients the throughput difference was under
0.2% for both models. This comparison changes one attention policy
and keeps the same scheduler and sender operations.

[Full tables](tables.md) · [CSV](summary.csv) · [Commands and run order](reproduce.md) · [Viewer](../README.md#explore-the-data-offline)

## When the kernel changes

The KV cache stores 256 tokens per page. With a few requests and only a
few pages per request, too few blocks may be available to fill the GPU.
The [split kernel](../../src/models/qwen3/split_decode.cuh) assigns
two blocks to a page. Each processes up to 128 tokens and two query
heads that share a KV head. A second kernel combines partial softmax
results. The cache layout and slot ownership stay the same.

This [dispatch rule](../../src/models/qwen3/paged_backend.cuh) targets
pure decode with two query heads per KV head, FP32 softmax weights,
a page bucket from 2 through 8, and at most 32 row/page pairs in the
bucket. For example, eight rows and four pages fit. Eight rows and
eight pages exceed the limit. One-page batches already have a path
that skips the merge. The mixed prompt and decode path stays unchanged.

## Continuous refill with natural stops

Each rate pools six passes over all 1,319 GSM8K questions, three in
each process order. The two builds use greedy BF16 decoding, two
frames, immediate planning, the same FlashInfer 0.7.7 headers and
a 50 µs wait after a missed readback check.

| Qwen3 | Clients | Tokens/s before | Tokens/s after | Correct/s before | Correct/s after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.6B | 8 | 5,556 | 6,069 | 23.15 | 25.73 |
| 0.6B | 64 | 30,919 | 30,929 | 130.35 | 130.62 |
| 1.7B | 8 | 3,595 | 3,923 | 16.35 | 17.99 |
| 1.7B | 64 | 21,000 | 21,031 | 96.73 | 96.87 |

Correct answers/s includes changes to both output lengths and grades.
At eight clients, 0.6B went from 663 strict hits to 671–672. Attention
reduction order can change which token wins a close decision. The
[per-question grades](outcomes.tsv) cover all 63,312 generations.
The separate [BF16 reference](tables.md#greedy-choices-against-the-bf16-reference)
scores the actual generated prefixes with a Transformers model.
Across 10,074 token choices on ragged batches, the largest gap to the
highest reference logit was 0.125.

## Fixed lengths with vLLM and SGLang

Each cell gives pooled output tokens/s over six passes. A client starts
its second request when its first finishes. The workload streams token
IDs to a local client and forces generation through EOS to hold the
per-request token count fixed. These runs use active polling in Flash
Exec. All three engines disable prefix caching.

| Model | Input × output | Clients | Baseline | Split policy | vLLM | SGLang |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.6B | 384 × 128 | 8 | 5,342 | 6,049 | 4,357 | 4,565 |
| 0.6B | 256 × 512 | 8 | 5,456 | 6,035 | 4,738 | 4,699 |
| 0.6B | 1,536 × 128 | 8 | 4,070 | 4,070 | 3,481 | 3,470 |
| 0.6B | 384 × 128 | 64 | 22,094 | 22,083 | 18,184 | 18,794 |
| 1.7B | 384 × 128 | 8 | 3,447 | 3,743 | 3,096 | 3,080 |
| 1.7B | 256 × 512 | 8 | 3,599 | 3,856 | 3,337 | 3,211 |
| 1.7B | 1,536 × 128 | 8 | 2,692 | 2,681 | 2,425 | 2,387 |
| 1.7B | 384 × 128 | 64 | 15,088 | 15,114 | 13,462 | 13,368 |

The [full grid](tables.md#fixed-lengths) covers 60 combinations of
model, shape and concurrency, with 60,000 requests and 12,288,000
generated tokens in total. The split build had higher pooled throughput
than both peer configurations across this grid. The narrowest lead
was 3.0% over vLLM at 1,536 × 128 on 1.7B with 32 clients. The peers
differ in kernels, graph coverage and host scheduling. The two Flash
Exec columns isolate the effect of the split policy.

The fixed-length city prompts check answer prefixes only. See
[the natural-stop comparison with peer engines](../planning-20261215/README.md)
for answer quality at 64 clients on the earlier corrected build.
