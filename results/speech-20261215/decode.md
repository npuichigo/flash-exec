# When should speech start with a faster decoder?

On one H100 with 16 concurrent clients, changing the sender graph
cut median time to the first audio from **2.10 to 1.06 seconds**.
The p95 time to start playing without a gap fell from **3.38 to
1.95 seconds**. Both runs gave each stage its own CUDA stream and
used the same direct KV attention kernel.

<picture>
  <source media="(max-width: 640px)" srcset="../../docs/omni-decode-small.svg">
  <img src="../../docs/omni-decode.svg" alt="Nine schedules on Qwen2.5-Omni-3B. Overlap with two streams delivered a median first chunk in 0.97 seconds. Overlap with three streams delivered 20.92 seconds of audio per wall second.">
</picture>

[All loads and individual passes](decode/README.md) ·
[Server comparison](servers.md) ·
[Same experiment with PyTorch attention](streams.md) ·
[Using the decoder](../../docs/omni.md#continuous-batching)

## Two independent choices

**When can a stage run?** The [sender graph](../../src/models/qwen25_omni/pipeline.hpp)
expresses this per request. With `serial` the Talker waits for all
the text features, then the renderer waits for all speech codes.
`text-first` removes the second wait. With `overlap` both consumers
can use partial results.

```cpp
return ex::when_all(until_finished(features_, think()),
                    until_finished(codes_, talk()),
                    render());
```

The renderer suspends at `co_await codes_.after_or_end(...)` until
a window is ready or the Talker finishes. The Talker can keep working
on later codes while the renderer consumes the first window.

**Where does a ready stage run?** The [batcher](../../src/models/qwen25_omni/batch.py)
places replays on one, two or three streams. One stream interleaves
work from all stages. Two give the renderer its own stream. Three
also let the Thinker and Talker submit independently. A batch can
include requests with different schedules.

At 16 clients on **one stream**, overlap brought the first chunk
forward from 3.23 to 1.09 seconds. Throughput fell from 17.02
to 14.46 audio seconds per second. Moving just the renderer to its
own stream raised throughput to **20.30** with the same sender graph.
With three streams throughput reached **20.92**. Two streams finished
slightly more requests per second, 3.73 versus 3.63, with shorter
average replies, 5.47 versus 5.79 seconds. Small differences between
these placements are sensitive to the generated speech.

## How much work does early playback add?

Here each stage has its own stream. First PCM and full are median
times to the first audio and complete reply. The p95 is for the
earliest uninterrupted playback start. Throughput includes the initial
arrival stagger and final drain.

| Clients | Schedule | First PCM | Gap-free p95 | Full | Requests/s | Audio s/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4 | Serial | 1.29 s | 1.61 s | 1.72 s | 2.34 | 13.36 |
| 4 | Overlap | 0.58 s | 0.65 s | 1.66 s | 2.25 | 12.84 |
| 8 | Serial | 1.76 s | 2.32 s | 2.34 s | 3.01 | 16.90 |
| 8 | Overlap | 0.82 s | 1.10 s | 2.21 s | 3.08 | 17.30 |
| 16 | Serial | 2.10 s | 3.38 s | 3.59 s | 3.58 | 20.06 |
| 16 | Overlap | 1.06 s | 1.95 s | 3.40 s | 3.63 | 20.92 |

With 16 clients, serial rendered **9,264 code positions** across
69 chunks and overlap rendered **10,992** across 94 chunks. Positions
include context and padded rows. In the [earlier SDPA series](streams.md),
overlap rendered **13,392** across 141 chunks. The [renderer](waveform.md)
uses a wider window when the Talker has already produced enough codes.
Speeding up the producer changes how much work the consumer sees.

The [CUDA decoder](../../src/models/qwen25_omni/decode.cu) reads each
live KV slot directly, appends the next token during attention and
combines residual addition with RMS normalization. The prompt path,
BF16 weights and PyTorch projections are unchanged. These are kernel
changes. The nine cells above all use stdexec and measure how a
schedule interacts with the faster decoder. They do not estimate the
cost of stdexec itself.

## Reproduce

We repeated the [three-pass rotation](streams.md#reproduce) on the same
H100 80 GB with the [direct KV build](https://github.com/npuichigo/flash-exec/commit/e4b17cd).
Use the [waveform setup](waveform.md#reproduce) for the checkpoint,
question and Whisper. Start a fresh server for each combination.
For example, the first run uses three streams and overlap.

```bash
mode=overlap
count=3
pass=1
name="$mode$count-$pass"
python -u benchmarks/speech/loopback.py omni --snapshot "$omni" --port 19637 \
  --max-batch 16 --waveform-log "$name.csv" --replay-streams "$count" \
  --waveform-batch-budget 384 --wider-windows 144 192 240 288 336 \
  --dit-projection split-bf16 --vocoder-activation cuda \
  --decode-attention cuda >"$name.server" 2>&1
```

In the client shell set the same variables. Stop the server after
`continuous.py` finishes so the event log is complete.

```bash
python benchmarks/speech/continuous.py omni --output "$name" --port 19637 \
  --question "$question" --clients 4 8 16 --repeat 8 --schedule "$mode"
python benchmarks/speech/transcribe.py --asr "$asr" "$name"
python results/speech-20261215/streams.py --cuda --extract "$name" \
  --case "$mode$count" --pass-number "$pass" --directory build/export
```

Each load warmed up once per client. Three questions repeated eight
times gave 24 measured requests per load. Clients started 30 ms apart
and refilled on completion. **All 1,944 replies** included the expected
answer in the generated text and in the transcription. This checks
delivery on a small set of prompts. It gives limited information about
general accuracy, pronunciation or sound quality.

Each cell is the median of three pass statistics. The [playback
metric](../../benchmarks/speech/metrics.py) uses actual chunk arrival
times and durations, including any leading silence. The p95 is the
23rd of 24 ordered values in each pass.

Rebuild the tables and figures from the published traces by omitting
`--check` from the following commands.

```bash
python3 results/speech-20261215/streams.py --cuda --check
python3 results/speech-20261215/stream_figure.py --cuda --check
```
