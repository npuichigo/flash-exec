# When should a speech coroutine wake up?

A single audio frame buys 80 ms of playback. At 64 concurrent clients,
waiting for 16 more frames before starting the codec left a gap in
**all 3,061 complete replies** if playback started with the first PCM.
Allowing an early refill and ranking ready work by playback deadline
reduced this to **one of 3,058**. The p95 wait for uninterrupted
playback fell from **59.44 to 21.59 ms**. Throughput fell 2.8%.

The default **four-frame** refill already avoided gaps on this workload.
With 16 frames, always sending a second small chunk also worked well.
These results measure two decisions inside the same stdexec engine.
They do not estimate the cost of using senders.

[Trace the tick](../../docs/tick.md) · [Enable the policy](../../docs/tts.md#schedule-around-playback) · [Reproduce](reproduce.md) · [Summary](summary.csv) · [All passes](passes.csv)

## What does a listener get?

Qwen3-TTS-0.6B, 64 continuously refilled HTTP clients on one H100
per server. Each row represents **3,072 attempts**. Every pass
reached a Talker batch of 64. Both policies send one frame first.
FIFO waits for the configured refill or the end of speech. A 20 ms
reserve lets the codec send another single frame when the estimated
playback buffer runs low.

| Policy, frames | First p95 | Gap-free p95 | Gaps / complete | Over 10 ms | Failed | Calls | Audio s/s | WER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FIFO, 4 | 25.26 | 25.26 | 0 / 3,060 | 0 | 12 | 21.83 | 667.48 | 0.319% |
| Reserve, 4 | 20.14 | 20.14 | 0 / 3,058 | 0 | 14 | 21.84 | 643.85 | 0.295% |
| FIFO, 16 | 26.27 | 59.44 | 3,061 / 3,061 | 3,057 | 11 | 6.61 | 653.66 | 0.287% |
| Reserve, 16 | 21.59 | 21.59 | 1 / 3,058 | 0 | 14 | 7.53 | 635.32 | 0.309% |

* **First p95** is elapsed time to the first PCM read, in milliseconds.
  **Gap-free p95** is the time a listener would have to wait before
  starting playback to cover all later delays, also in milliseconds.
  Both columns give the median of four per-pass p95s.
* **Gaps** count complete replies that would pause if playback started
  immediately at the first read. **Over 10 ms** counts the subset
  requiring more than 10 ms of additional buffering. The test infers
  playback from client arrivals. A real player can choose a larger buffer.
* **Calls** are mean server codec deliveries per complete reply.
  HTTP reads can split a callback's output. **Audio s/s** counts complete
  audio seconds per elapsed second, including startup stagger, failed
  attempts and drain. Both columns use the median of pass statistics.
* **WER** is the pooled word error rate of a local Whisper transcription
  against each input, for complete replies only. The
  [normalizer](../speech-20261215/report.py) folds case, drops punctuation
  and maps 9 and 2 to words.

The model also generates leading quiet audio. With 16 frames and the
reserve, the first 10 ms block at or above −40 dBFS RMS would play
after **454 ms** at the median, assuming a gap-free start. The same
estimate was **487 ms** for FIFO. A fast first PCM read says little
about when someone will hear the first word.

## Which change helped?

The [playback coroutine](../../src/models/qwen3_tts/pipeline.hpp)
can wake on each new frame to offer an early refill. The
[planner](../../src/speech/plan.hpp) can rank rows that have already
been offered. Separate controls change those decisions independently,
with the same 16-frame refill and 64 clients.

| 16-frame policy | First p95 | Gap-free p95 | Gaps / complete | Over 10 ms | Failed | Calls | Audio s/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FIFO | 26.27 | 59.44 | 3,061 / 3,061 | 3,057 | 11 | 6.61 | 653.66 |
| Priority only | 25.64 | 62.51 | 3,057 / 3,057 | 3,052 | 15 | 6.61 | 623.83 |
| Early refill only | 28.07 | 28.13 | 19 / 3,059 | 1 | 13 | 7.54 | 627.44 |
| Both changes | 21.59 | 21.59 | 1 / 3,058 | 0 | 14 | 7.53 | 635.32 |
| Fixed second chunk + priority | 20.95 | 20.95 | 0 / 3,060 | 0 | 12 | 7.54 | 647.38 |
| Promote generation too | 31.23 | 31.23 | 0 / 3,060 | 0 | 12 | 7.54 | 640.98 |

* **Priority only** leaves the original 16-frame wait in place.
  Every complete reply still has a gap. The planner cannot schedule
  a codec operation it has yet to receive.
* **Early refill only** keeps FIFO for GPU dispatch and CPU delivery.
  It prevents most gaps. Adding priority cuts first PCM p95 from
  28.07 to 21.59 ms and the number of replies with gaps from 19 to one.
* **Fixed second chunk + priority** always sends one frame twice,
  then switches to 16. It keeps the same deadline ranking. A second
  frame buys enough time here. This simpler control even had a
  slightly lower p95 than the adaptive rule. It spends an extra
  callback even at light load.
* **Promote generation too** moves future Talker steps for low-buffer
  listeners ahead of startup. The first PCM p95 increases to 31.23 ms.
  The [shipped rule](../../src/models/qwen3_tts/playback.hpp) only gives
  top priority to an urgent codec or delivery that can add audio now.

All four controls are separate builds for this study. Only FIFO and
the reserve are public configuration options. They run the same
binary and use the same request sender, worker pool, graph widths,
two replay streams and slot ownership.

## Does load matter?

Here the normal refill is 16 frames. With eight clients the full
chunk usually arrives on time. By 32 clients most complete replies
would pause under FIFO.

| Clients, policy | First p95 | Gap-free p95 | Gaps / complete | Over 10 ms | Failed | Calls | Audio s/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8, FIFO | 16.94 | 17.00 | 5 / 3,060 | 0 | 12 | 6.55 | 135.44 |
| 8, Reserve | 15.87 | 15.87 | 0 / 3,060 | 0 | 12 | 7.32 | 136.70 |
| 32, FIFO | 20.57 | 34.08 | 2,882 / 3,056 | 1,312 | 16 | 6.54 | 422.50 |
| 32, Reserve | 18.31 | 18.31 | 0 / 3,056 | 0 | 16 | 7.47 | 424.65 |
| 64, FIFO | 26.27 | 59.44 | 3,061 / 3,061 | 3,057 | 11 | 6.61 | 653.66 |
| 64, Reserve | 21.59 | 21.59 | 1 / 3,058 | 0 | 14 | 7.53 | 635.32 |

The reserve is a heuristic. Its clock advances when the audio callback
returns. It has no view into the network or a remote audio player,
and it cannot preempt a running graph. The number of delivered
chunks and the scheduling order can also change the batches in which
the GPU computes the next frame.

## What if new prompts share the Talker batch?

[Mixed prompts](../../docs/tts.md#mix-prompts-with-live-frames) let
the Talker process prompt tokens alongside live generation. These
runs use 64 clients. The long-refill result persists. With four
frames the reserve again trades throughput for earlier first PCM.

| Policy, frames | First p95 | Gap-free p95 | Gaps / complete | Over 10 ms | Failed | Calls | Audio s/s | WER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FIFO, 4 | 27.10 | 27.10 | 0 / 3,059 | 0 | 13 | 21.73 | 741.48 | 0.445% |
| Reserve, 4 | 23.34 | 23.34 | 0 / 3,047 | 0 | 25 | 21.72 | 722.12 | 0.472% |
| FIFO, 16 | 29.36 | 48.66 | 2,936 / 3,059 | 2,703 | 13 | 6.58 | 734.91 | 0.485% |
| Reserve, 16 | 26.61 | 26.61 | 0 / 3,057 | 0 | 15 | 7.51 | 702.43 | 0.390% |

## Coverage and limits

We ran 48 fresh server processes. Each saw 8, 32 and 64 clients in
order, with one warmup request per client before each level.
There were 10 warmup failures. Initial sends were staggered by
5 ms, then each client immediately submitted another request when
its previous one ended. We used three fixed English prompts in the
Ryan voice and 256 seeds per prompt at each level. A and B run the
profiles in opposite orders on one GPU. C and D do the same on a
second GPU, starting C with mixed prompts.

Of **110,592 measured attempts**, 110,071 completed and 521
ended in incomplete HTTP reads. A missing end-of-speech token by
the 256-frame limit can truncate a response. The client error alone
doesn't identify the cause. We counted every such attempt as failed
and excluded its partial audio from throughput. Four passes and
three prompts are too few to establish a general reliability or
speech quality difference.

These runs predate [graceful truncation](../../benchmarks/speech/README.md#what-happens-at-the-frame-limit).
The original counts include all incomplete reads.

We verified the PCM length, digest and timing of every complete reply,
then transcribed it with Whisper base.en. 105,166 transcripts matched
after normalization. Pooled WER was 0.388%. This is a content check.
It cannot establish voice quality or whether a listener would notice
a brief gap in a quiet section.

The [client calculation](../../benchmarks/speech/metrics.py) uses one
clock. At each read, subtract the duration of complete samples received
**before** the read from its elapsed arrival time. The largest difference
is the earliest feasible uninterrupted start in hindsight. This counts
network and scheduling delays inside the loopback test. It excludes any
extra player buffer or sound hardware delay.
