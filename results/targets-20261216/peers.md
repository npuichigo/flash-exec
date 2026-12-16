# Why did Flash Exec miss 11–18 more questions than vLLM?

On Qwen3.5-0.8B with one-token MTP, Flash Exec scored 675/1,319 in
both [64-client first passes](../defaults-20261216/README.md). vLLM
scored 686 and 693. A gap of 11 in the first run hides **105 questions
where the two engines disagreed on correctness**.

| Peer and order | Flash Exec only correct | Peer only correct | Net in favor of peer |
| --- | ---: | ---: | ---: |
| vLLM A | 47 | 58 | 11 |
| vLLM B | 39 | 57 | 18 |
| SGLang A | 47 | 51 | 4 |
| SGLang B | 44 | 50 | 6 |

A and B used different H100s and reversed the engine order. Each ran
the same questions. We compared the first timed pass in each process
and regraded the saved output IDs against the same labels.

## Was it the length cap or the answer format?

We assigned each question to one group. A reply without a stop ID used
up the 512-token limit. For the rest, the grader looks for a final
`####` line containing one integer-valued answer. The numbers below are
vLLM-only hits minus Flash Exec-only hits within each group.

| MTP group | Questions A | Net A | Questions B | Net B |
| --- | ---: | ---: | ---: | ---: |
| Both stopped and both answers parsed | 1,136 | +5 | 1,138 | +12 |
| Both stopped and at least one answer failed to parse | 92 | +3 | 89 | +6 |
| At least one reply reached the cap without a stop | 91 | +3 | 92 | 0 |
| All questions | 1,319 | +11 | 1,319 | +18 |

Even when both engines stopped and supplied a number, Flash Exec
lost more answers than it gained. Scoring the last number anywhere in
the response instead gives 684 for Flash Exec and 695 or 698 for vLLM.
These are diagnostics. The published strict scores stay unchanged.

## Did a runner choose an implausible token?

Consider the first token where the replies differ. Up to that point
both engines have read exactly the same prompt and produced the same
tokens. After that point even a perfect replay could take a different
path through the arithmetic.

We fed that shared prefix into the Transformers text model with the
checkpoint weights cast to FP32, eager attention and no KV reuse.
We scored both actual choices against the same next-token logits.
We repeated the check for ordinary autoregressive decoding (AR).
There were 2,057 distinct prefixes across the eight comparisons.
Each row counts replies, so one prefix can appear in multiple rows.

| Mode | Peer | Different replies | Both choices in top two | Flash Exec ranked first | Peer ranked first | Neither ranked first |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MTP | vLLM A | 703 | 683 | 362 | 338 | 3 |
| MTP | vLLM B | 734 | 713 | 369 | 360 | 5 |
| MTP | SGLang A | 716 | 695 | 353 | 361 | 2 |
| MTP | SGLang B | 715 | 694 | 359 | 354 | 2 |
| AR | vLLM A | 712 | 685 | 367 | 335 | 10 |
| AR | vLLM B | 740 | 715 | 381 | 353 | 6 |
| AR | SGLang A | 713 | 693 | 351 | 357 | 5 |
| AR | SGLang B | 709 | 689 | 351 | 353 | 5 |

**Every first differing choice ranked in the top five.** The largest
distance from the highest reference logit was 0.247 or less. The table
uses [one prefix at a time](peers-1.json). A [batch of 16](peers-16.json)
gave the same counts for the highest-ranked choices. The top-two
counts differed by at most one per comparison.

The [controlled experiment](README.md) shows that changing only the
target shape or attention kernel can change greedy replies. With the
same target and attention, accepting valid drafts and rejecting them
all produced identical tokens on this workload. A gap to vLLM also
appeared with MTP disabled, at 670 versus 687 and 690.

The evidence is consistent with close numerical decisions sending
generation down different paths. A higher FP32 logit at the first
difference does not tell us which continuation solves the problem.
The reason the net score favors vLLM in these runs remains open.

## Reproduce

Keep the JSON and NPZ pairs from [both orders of the 64-client
benchmark](../defaults-20261216/reproduce.md). Set `REPORTS` to the
`qwen3.5-0.8b/scale-64` directory containing `flash-1.a.json` and the
other reports. The checked-in results contain hashes and aggregate
counts. The replay needs the generated IDs from a local run.

We used PyTorch 2.14.0+cu130 and Transformers 5.22.2 on an H100.
The gated delta rule and causal convolution used the PyTorch fallback.
The [probe](peers.py) checks the hashes of inputs and outputs, regrades
both sets of IDs and counts how many vocabulary logits strictly exceed
each selected value. It disables TF32 for the reference. The serving
runs use BF16.

```bash
mkdir -p build/prefixes
for batch in 1 16; do
  python results/targets-20261216/peers.py \
    --reports "$REPORTS" --model "$MODEL" --data "$data" \
    --batch "$batch" --out "build/prefixes/peers-$batch.json"
done
```
