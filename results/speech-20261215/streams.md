# What does overlap buy on a single CUDA stream?

With 16 clients, **starting the Talker and renderer as soon as they
have inputs cuts median time to first audio from 5.61 to 1.67 seconds**.
All three stages submit their GPU work to one stream. Giving them three
streams brings that down to **1.44 seconds** and raises throughput from
9.60 to 11.81 seconds of audio per wall second.

<picture>
  <source media="(max-width: 640px)" srcset="../../docs/omni-streams-small.svg">
  <img src="../../docs/omni-streams.svg" alt="At 16 clients, overlap on three CUDA streams gives the earliest first audio at 1.44 seconds and p95 gap-free start at 2.44 seconds. Serial on three streams gives the highest throughput at 12.42 audio seconds per second.">
</picture>

[All loads and individual passes](streams/README.md) ·
[Repeat with direct KV access](decode.md) ·
[Sender graph](../../src/models/qwen25_omni/pipeline.hpp) ·
[Batching and placement](../../docs/omni.md#continuous-batching)

## Change one dependency at a time

The Thinker generates text and features. The Talker converts features
to speech codes. The renderer converts code windows to PCM. For one
request we can change which stages are allowed to start.

| Schedule | When can the Talker start? | When can rendering start? |
| --- | --- | --- |
| `serial` | After the last feature | After the last code |
| `text-first` | After the last feature | As soon as a window is ready |
| `overlap` | As soon as a feature is ready | As soon as a window is ready |

The [pipeline](../../src/models/qwen25_omni/pipeline.hpp) expresses
the last row as a single sender.

```cpp
return ex::when_all(until_finished(features_, think()),
                    until_finished(codes_, talk()),
                    render());
```

Each consumer suspends at the point it needs data. For example,
`co_await codes_.after_or_end(begin + minimum + 1)` wakes the renderer
once enough codes arrive or the Talker ends. To defer speech until
text finishes, put the two speech operations behind `let_value`.

```cpp
return until_finished(features_, think()) |
       ex::let_value([this] {
           return ex::when_all(until_finished(codes_, talk()), render());
       });
```

The [batch driver](../../src/models/qwen25_omni/batch.cpp) joins
the selected sender with text delivery. Every schedule still admits
new requests, reuses slots and batches work across requests. Even
with `serial`, one request can be speaking while another generates text.

The backend assigns the replay streams separately. One stream orders
all launches. It can interleave the stages at graph boundaries. Two
streams give the renderer its own stream while the Thinker and Talker
share. Three allow all three stages to run concurrently when GPU
resources permit. Each cell uses the same kernels, stdexec runtime
and batch limits. This measures what the scheduling decisions change.
It does not isolate the cost of the sender implementation.

## How much work does earlier audio cost?

Here we fix placement at three streams. The second latency is the
earliest playback start that could have avoided every later gap, at
the 95th percentile. Full measures time to receive the complete reply.

| Clients | Schedule | First PCM | Gap-free p95 | Full | Audio s/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | Serial | 2.54 s | 3.03 s | 2.78 s | 7.68 |
| 4 | Overlap | 0.74 s | 0.84 s | 2.79 s | 7.66 |
| 8 | Serial | 3.85 s | 4.64 s | 4.06 s | 10.50 |
| 8 | Overlap | 1.02 s | 1.37 s | 4.40 s | 9.94 |
| 16 | Serial | 4.56 s | 6.23 s | 5.43 s | 12.42 |
| 16 | Overlap | 1.44 s | 2.44 s | 5.59 s | 11.81 |

At 16 clients, serial delivered the 24 replies in **68 audio chunks**
and rendered **9,024 code positions** in the median pass. Overlap
delivered **141 chunks** and rendered **13,392 positions**. A renderer
that starts sooner often has fewer codes ready. The [window selection
policy](waveform.md) can combine a larger backlog into fewer passes
over the same context. Positions include context and padded lanes.
The amount of audio produced can also change slightly with batching.

This explains why an offline workload might prefer serial even when
a listener prefers overlap. The difference between two and three
streams for overlap was relatively small at 16 clients. The larger
effect came from letting rendering begin before generation finished.

## Measurement

We ran Qwen2.5-Omni-3B on one H100 80 GB. Each fresh server handled
4, 8 and 16 closed-loop clients in order. Each level warmed up once
per client and then measured 24 requests including the 30 ms arrival
stagger and final drain. A free client took the next request. All
**1,944 replies** contained the expected word in both generated text
and a Whisper transcription. Three questions repeated eight times
per level exercise speech and image inputs. They give a delivery
check with limited coverage of speech quality.

Each figure cell is the median of three pass statistics. First PCM
and full are request medians within a pass. The [gap-free start](../../benchmarks/speech/metrics.py)
uses the actual client arrival time and byte count of each chunk.
The p95 is the 23rd ordered start out of 24, so small tail differences
should be treated with caution. Neither first PCM nor gap-free start
accounts for leading silence.

## Reproduce

Follow the [waveform setup](waveform.md#reproduce) for the checkpoint,
spoken input and Whisper. We used the [CUDA vocoder build](https://github.com/npuichigo/flash-exec/commit/85ee1af)
and [loopback placement controls](https://github.com/npuichigo/flash-exec/commit/da7409e).
The suffix on each schedule below is the stream count. Run one server
at a time, left to right in each pass.

| Pass | Order |
| ---: | --- |
| 1 | overlap3, serial1, text-first2, overlap1, serial2, text-first3, overlap2, serial3, text-first1 |
| 2 | serial2, text-first3, overlap1, serial3, text-first1, overlap2, serial1, text-first2, overlap3 |
| 3 | text-first1, overlap2, serial3, text-first2, overlap3, serial1, text-first3, overlap1, serial2 |

For example, start the first server from the repository root.

```bash
mode=overlap
count=3
pass=1
name="$mode$count-$pass"
python -u benchmarks/speech/loopback.py omni --snapshot "$omni" --port 19637 \
  --max-batch 16 --waveform-log "$name.csv" --replay-streams "$count" \
  --waveform-batch-budget 384 --wider-windows 144 192 240 288 336 \
  --dit-projection split-bf16 --vocoder-activation cuda >"$name.server" 2>&1
```

In the client shell use the same `mode`, `count`, `pass` and `name`.

```bash
python benchmarks/speech/continuous.py omni --output "$name" --port 19637 \
  --question "$question" --clients 4 8 16 --repeat 8 --schedule "$mode"
```

Stop the server to close the waveform log. Transcribe the recordings
and export the three traces to a separate directory.

```bash
study=results/speech-20261215
python benchmarks/speech/transcribe.py --asr "$asr" "$name"
python "$study/streams.py" --extract "$name" --case "$mode$count" \
  --pass-number "$pass" --directory build/export
```

To check the published results offline, run the two commands below.
The [audit](streams.py) checks the server configuration, slots, batch
sizes, durations, playback timings, replay shapes and text and speech
answers. Omit `--check` to rebuild the tables and both figures.

```bash
python3 results/speech-20261215/streams.py --check
python3 results/speech-20261215/stream_figure.py --check
```
