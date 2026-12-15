# Where does Qwen3.5-0.8B spend its time?

At 64 clients on one H100, Flash Exec went from **47.99 to 63.80
correct answers/s**. The biggest gain came from parallelizing the convolution
for new prompts joining a batch of live decoders. The Flash Exec MTP runs use the same
[verification sender](../../src/engine/verification.hpp) throughout.

[Full tables](tables.md) · [Per-pass reports](reports) · [Question grades](outcomes.tsv) · [Interactive comparison](../README.md#explore-the-data-offline)

## Engines

Each client submits another GSM8K question as soon as its reply ends.
All engines serve the same 138,788 input tokens per pass, stop at EOS
or 512 output tokens and deliver individual token IDs to local clients.
K counts draft tokens. For the two peers we chose K by load using the
[earlier sweep](../serving-20261214/README.md#choosing-the-draft-length-at-each-load)
and ran both process orders again. Every entry includes six full passes.

| Clients | Flash Exec K=1 | vLLM K=4 | SGLang K=4/4/5 |
| ---: | ---: | ---: | ---: |
| 8 | 18.38 (670) | 14.13 (680–694) | 11.16 (692–694) |
| 32 | 45.15 (670) | 29.28 (680–693) | 23.76 (686–691) |
| 64 | 63.80 (678) | 34.42 (681–698) | 31.15 (684–692) |

Each cell gives **correct answers/s** followed by **strict hits per
1,319 questions**. vLLM and SGLang each solved more questions per pass.
Different BF16 paths, decoding policies and output lengths can change both
measures. At 64 clients Flash Exec delivered 25,035 tokens/s, vLLM
13,427 and SGLang 12,140. This comparison includes the model kernels,
runtime, scheduler and client interface together.

## Isolating CUDA changes

Each row compares two builds in both process orders. For each new change
we ran the preceding build again. The table gives correct answers/s with
one full-vocabulary draft token and two frames.

| Change | 8 clients | 32 clients | 64 clients |
| --- | ---: | ---: | ---: |
| Parallel convolution | 15.99 → 17.25 | 35.80 → 42.65 | 47.99 → 57.97 |
| Grouped prompt graphs | 17.38 → 17.54 | 42.64 → 44.08 | 58.36 → 62.16 |
| Fused decode | 17.64 → 18.38 | 44.17 → 45.15 | 61.87 → 63.80 |

1. **Parallel prompt convolution.** A new prompt can delay every live
   decoder in its batch. Independent tiles filter it in parallel. The
   recurrent kernel still visits the filtered rows in order and now
   splits each value row across eight lanes. At 64 clients p95 time
   to first token fell from 21.95 to 14.22 ms.
2. **Grouped prompt graphs.** Nearby prompt lengths can reuse a captured
   graph. Dense layers see a little padding. The recurrent state and
   samples use the original lengths. At 64 clients p95 token gap fell
   from 6.97 to 6.53 ms while p95 first-token time rose from 11.94 to
   13.15 ms. Rounding changes with matrix shape. Across six passes 30
   answers became correct and 42 became incorrect.
3. **Fused decode.** A single block owns a complete recurrent head.
   It filters, updates FP32 state and applies the gate. This takes 18
   launches across the recurrent layers instead of 54. With two tokens
   the second state update stays factored until acceptance is known.
   [A CPU reference](../../tests/gated_delta.cu) checks the GPU results
   after acceptance, rejection and slot reordering. Across both decode
   comparisons, fusion changed no question’s correct/incorrect grade.

With MTP disabled, the same decode change moved the answer rate from
12.02 to 12.51 at 8 clients, 32.35 to 32.46 at 32 and 47.18 to 47.05
at 64. The largest gain for single-token decoding was at eight clients.
See the [four-pass control](tables.md#decode-fusion-with-mtp-disabled).

See the [implementation notes](../../docs/design.md#prompt-chunks-and-recurrent-state)
and [all paired counts](tables.md#paired-changes). The standalone recurrence
test passed memcheck, initcheck, racecheck and synccheck. Full-model
initcheck still reports reads after BF16 cuBLAS output. See the
[standalone reproduction](../async-20261214/diagnostics/README.md).

## Which operation needs to finish first?

The target produces the accepted IDs before the draft network finishes
preparing the next step. The worker can deliver the IDs and check for
stops immediately. It can release the frame only after both operations
finish. The key join in [the code](../../src/engine/verification.hpp) is

```cpp
auto join(auto publish) { return ex::when_all(std::move(publish), updated.wait()); }
```

The CUDA backend places the copy [before or after the draft](../../src/models/qwen35/cuda.cu).
The worker decides whether to wait for the stop check before launching
again. One frame serializes reuse. Two frames allow the next step to
start before the previous frame retires. All the schedules use stdexec.

| Schedule | Frames | 8 clients | 32 clients | 64 clients | First p95 at 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Autoregressive | 2 | 12.00 | 31.72 | 46.12 | 21.20 ms |
| Late readback | 1 | 17.11 | 41.25 | 58.19 | 12.55 ms |
| Early readback | 1 | 17.22 | 41.87 | 56.97 | 25.52 ms |
| Late readback | 2 | 17.03 | 41.31 | 55.89 | 24.30 ms |
| Early readback | 2 | 17.24 | 42.05 | 56.55 | 22.18 ms |
| Launch ahead | 2 | 17.03 | 41.41 | 59.18 | 31.76 ms |

The first row uses autoregressive decoding. The other five verify one
draft token. They all improved correct answers/s at every load. Early
delivery with two frames led at 8 and 32 clients. At 64, launching ahead
led on throughput and had the longest wait for a first token. Waiting
for the draft with one frame gave the shortest wait at that load.
The [six schedules](tables.md#verification-schedules) used the parallel
convolution build, before graph grouping and decode fusion.

This is a use for stdexec's composition rules. A single join defines
when the frame is safe to recycle across different delivery and launch
policies. To measure the cost of the join itself, see the separate
[controlled comparison](../async-20261214/verification/README.md).

## Method

We used one H100 80 GB HBM3 per process. All engine and CUDA comparisons
used the same physical card. The schedule study used one card per load.
The four-pass autoregressive control used a separate card from the engine
comparison. Other cards on the host could be busy. Compare matched runs
within a panel. Repeating the 1,319 questions measures timing variation
on the same quality sample.

Each process warms twice on the first 64 questions with a 64-token
output limit. We keep every measured pass, including the first one with
new graph captures. Pool hits and tokens over total measured wall time,
including prefill, decoding, delivery and drain. Model setup, tokenization,
grading and HTTP are outside the measurement. For each p95 we take the
median across per-pass p95 values. [The CSV](summary.csv) also gives
the range of single-pass answer rates.

Use the [environment, snapshots and test split](../serving-20261214/reproduce.md#models-and-environment)
and [Qwen3.5 setup](../serving-20261214/reproduce.md#qwen35-runs).
Use the same BF16 FXQ export and tokenizer for every Flash Exec build.
The binaries in the reports are identified by SHA-256. For a run set
`LIB` to the corresponding `stream.so`. Use vLLM 0.34.0 and SGLang 1.0.0
in their own environments.

| Name | Flash Exec source | Used again as |
| --- | --- | --- |
| original | [Before the prompt changes](https://github.com/npuichigo/flash-exec/tree/6a931ba) | |
| parallel | [Parallel convolution](https://github.com/npuichigo/flash-exec/tree/2e23e82) | recheck and all six schedules |
| grouped | [Prompt graph grouping](https://github.com/npuichigo/flash-exec/tree/16a9a3f) | reference |
| fused | [Fused decode](https://github.com/npuichigo/flash-exec/tree/c90a56e) | |

For each pair A and B run A64, B64, B32, A32, A8, B8, then the reverse
with fresh processes. This gives orders `a` and `b`. Run the pairs in
the order original/parallel, vLLM/SGLang, recheck/grouped, reference/fused.
For the last pair also repeat both orders on the control card with no
draft and two passes per process.

```bash
# Example point for order a of the reference/fused pair.
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
engine=flash
clients=64
draft=1
depth=2
repeat=3
variant=fused
order=a
root=build/qwen35
out="$root/reports/qwen3.5-0.8b/scale-$clients"
mkdir -p "$out"
extra=()
if [[ "$engine" == flash && "$draft" == 1 ]]; then
  extra=(--verification mtp)
elif [[ "$engine" == vllm ]]; then
  export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
fi
python tools/math_sweep.py "$engine" --qwen35 --model "$Q35" --data "$data" \
  --lib "$LIB" --weights "$WEIGHTS" --slots 64 --clients "$clients" \
  --context 1020 --rows 8192 --seed 1493 --limit 1319 --max-tokens 512 \
  --draft-tokens "$draft" --depth "$depth" "${extra[@]}" --warmup 2 --repeat "$repeat" \
  --out "$out/$variant.$order.json"
```

Use `vllm-4`, `sglang-4` or `sglang-5` as the variant for peer engines.
Use a separate output root for each of `schedule` and `ar`. In the
schedule study, the final digit gives the frame depth. Set `draft=0` for
`ar2`. Otherwise set `draft=1` and pass `--verification` with the name
before the digit. Reverse each order for the second pass through the
configurations.

| Clients | Schedule order a |
| ---: | --- |
| 8 | mtp2 late2 ahead2 mtp1 late1 ar2 |
| 32 | mtp1 ahead2 late2 mtp2 ar2 late1 |
| 64 | ar2 late1 mtp1 ahead2 late2 mtp2 |

## Check the data

Run `python3 -B results/qwen35-20261215/summary.py --check` to validate
the process settings, scores, rates and tables for all 276 passes. The
three sets of [engine](outcomes.tsv), [schedule](schedule/outcomes.tsv)
and [autoregressive](ar/outcomes.tsv) grades preserve question order.
`+` is a correct number, `-` a wrong number and `.` an unparsed reply.

The full token and timing archives stay outside the checkout. With the
matching JSON and NPZ pairs, regrade each of the three sets. Point
`root` and `study` at the same suite.

```bash
study=results/qwen35-20261215
python results/serving-20261214/rescore.py "$root/reports" "$data" \
  qwen3.5-0.8b "$Q35" --reference "$study"
```
