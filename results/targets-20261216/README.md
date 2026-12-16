# Why did the answers change with MTP?

On [Qwen3.5-0.8B at 64 clients](../defaults-20261216/README.md), Flash Exec
got 670/1,319 GSM8K questions right with ordinary decoding and 675
with one-token multi-token prediction (MTP). Turning on MTP changes how
many rows the target evaluates and which attention kernel runs. It also
changes how often the scheduler can refill the batch.

**Holding the target shape fixed, accepting valid proposals and rejecting
every proposal generated identical token IDs on all 1,319 questions.**
We also got matching outputs from ordinary decoding and MTP when we
matched both the target row count and the attention implementation.

The [cross-engine follow-up](peers.md) checks where the 11–18 question
gap to vLLM came from, including an FP32 replay of the first differing
choice at 2,057 distinct input prefixes.

[Comparisons](summary.csv) · [Reports](reports) · [Grades](outcomes.tsv) · [Reply groups](groups.tsv) · [Sender controls](../joins-20261216/README.md)

## Change one thing at a time

One pass per build on each of two H100s, with launch order reversed.
All ten cases reproduced their own token-array fingerprints on the
second card. The table counts each question once. A changed reply
can have the same final number. Gains and losses count changes to the
strict correct/incorrect grade.

| Left → right | Changed replies | Gained | Lost | Hits |
| --- | ---: | ---: | ---: | --- |
| Ordinary → MTP, default widths | 631 | 45 | 40 | 670 → 675 |
| Accept matches → reject all, default widths | 5 | 0 | 1 | 675 → 674 |
| Ordinary 64 → 128 target rows | 652 | 50 | 41 | 670 → 679 |
| Ordinary → MTP, 128 rows, ordinary attention | 0 | 0 | 0 | 679 → 679 |
| Ordinary → paired attention, MTP, 128 rows | 622 | 36 | 40 | 679 → 675 |
| Accept matches → reject all, MTP, 128 rows | 0 | 0 | 0 | 675 → 675 |

**Padding alone** changes greedy outputs with MTP disabled. Both runs
have 64 clients. The wider run adds unused rows to the dense computations.
**Attention also matters.** The [paired kernel](../../src/models/qwen35/paired.cuh)
uses tensor cores, shared KV reads and a tiled softmax. The
[ordinary kernel](../../src/models/qwen35/attention.cuh) accumulates each
query separately. Both produce BF16 outputs. The arithmetic within a
row can differ even when the same prefix is visible.

**Rejection** keeps the two-position target computation and the draft
head. It forces the [verifier](../../src/models/qwen35/operators.cuh)
to advance by just one position every time, including on a match.
The provisional state of the second position is then discarded. With
normal decoding widths, changing the number of steps can also change
the shapes used while draining the last batch.

This check gives evidence for the acceptance and state update paths
on this model and workload. It does not explain every difference
between engines or establish that either attention implementation is
more accurate. The [paired attention](../../tests/paired_attention.cu)
and [recurrent state](../../tests/gated_delta.cu) tests check the CUDA
operations against independent references. The separate
[cuBLAS diagnostic](../async-20261214/diagnostics/README.md) remains open.

## Reproduce

Use the [default serving setup](../defaults-20261216/reproduce.md)
and revision [400b0d6](https://github.com/npuichigo/flash-exec/tree/400b0d6).
Run Flash Exec alone with 64 clients, `--repeat 1`, two warmups,
one full-vocabulary draft unless marked AR and the standard 512-token
limit. Work on disposable copies of the source. The edits below are
diagnostics for this specific load. They are for checking scores,
not for timing or production use.

Apply just the listed changes to the original [CUDA runner](../../src/models/qwen35/cuda.cu)
and [verification kernel](../../src/models/qwen35/operators.cuh), then
rebuild `flash_stream` for each case. A fixed batch of 64 slots puts
128 dense rows through the target in MTP and 64 in AR. The AR run
padded to 128 slots uses the same 128-row shape with 64 active clients.

| Case | Mode | Decode batch in `Gpu::launch` | Attention | Commit |
| --- | --- | --- | --- | --- |
| base | MTP | default | paired | matches |
| reject | MTP | default | paired | one |
| ar | AR | default | ordinary | one |
| reject-ordinary | MTP | default | ordinary | one |
| ar-double | AR | double | ordinary | one |
| paired64 | MTP | 64 | paired | matches |
| reject64 | MTP | 64 | paired | one |
| ordinary64 | MTP | 64 | ordinary | matches |
| ar-64 | AR | 64 | ordinary | one |
| ar-128 | AR | 128 | ordinary | one |

- For fixed width `N`, use `std::min(slot_capacity, std::max(N, f.count))`
  for `batch`. For double width, pass `std::min(2 * batch, slot_capacity)`
  as both trailing arguments to `forward<1>`.
- For ordinary attention during MTP, disable the `if constexpr (W == 2)`
  branch of `full_attention`. This affects both target and draft.
- For forced rejection, replace `n += ids[id] == old.draft;` with
  `n = 1;` in `verify_tokens`. Leave both positions in the forward pass.

Run in table order on card A and in reverse on B. Every pass used a
fresh process. All 26,380 replies were regraded from token IDs. The
`engine_defaults` flag records the client profile. The case and library
digest identify the modified binaries.

```sh
d=results/targets-20261216
python3 "$d/summary.py" | diff -u "$d/summary.csv" -
```

In `groups.tsv` each column of digits compares a single question across
cases. The first distinct token sequence is group 0, the next is 1,
and so on. The checker verifies grade consistency, both cards' full
output hashes and all comparison counts. To also verify the group
assignments against the optional raw ID arrays, add
`--arrays path/to/reports` with NumPy installed. Use the same directory
layout as the reports here, with a `.npz` file next to each JSON.
