# When can the client start playing speech?

For concurrent arrivals, see [TTS and Omni under load](load.md) and
the [waveform scheduling study](waveform.md).

On one H100, the same Qwen3-TTS session delivered its first PCM
samples in **7.2 ms** with the codec running alongside the Talker.
Making the codec wait for the full utterance took **229.4 ms**.
All 30 pairs produced byte-identical audio. Both paths use stdexec.

These are **single-request** tests. For arrivals during active generation,
see the [continuous batching study](load.md) and [repeated runs up to 64 clients](batches.md).
For a comparison of two GPU implementations behind the same sender
graph, see the [Hopper projection study](projections.md).
A [separate placement experiment](placement.md)
keeps the same CUDA Graphs and changes both the dependency and the
number of replay streams. The codec can start early even on one stream.

The [loopback client](../../benchmarks/speech/README.md) recorded
every delivery. We tested one warm request at a time. All times here
are medians, including tokenization, preparation, HTTP and delivery.
Model loading, graph capture, WAV storage and transcription are
outside the clocks.

[Original tables](tables.md) · [Native decoder follow-up](#after-fusing-the-predictor) · [Replay a pair](reproduce.md#replay-a-pair) · [Request records](data) · [Reproduce](reproduce.md)

## What does changing the sender graph buy?

A frame of 80 ms of speech is ready once the Talker has produced
all 16 codes. In [the pipeline](../../src/models/qwen3_tts/pipeline.hpp)
the producer publishes a count after each completed frame. Both
policies decode one frame first, then four at a time, and flush the
tail on EOS. Only the dependency changes.

```cpp
auto stream() { return ex::when_all(until_finished(ready_, speak()), play()); }
auto serial() {
    return until_finished(ready_, speak()) | ex::let_value([this] { return play(); });
}
```

| Text | First PCM serial | First PCM overlap | Total serial | Total overlap |
| --- | ---: | ---: | ---: | ---: |
| Paris, 6 words | 120.6 ms | 7.1 ms | 129.5 ms | 124.9 ms |
| Meeting, 12 words | 229.4 ms | 7.3 ms | 249.2 ms | 238.5 ms |
| Saturday, 30 words | 430.7 ms | 7.2 ms | 466.5 ms | 440.4 ms |
| All 30 pairs | 229.4 ms | **7.2 ms** | 249.2 ms | **238.5 ms** |

For each prompt and seed we ran both policies on one native CUDA
session, reversing the order each round. This controls for the model,
sampling, kernels, graph captures and output length. The first
nonquiet block arrived at 33.5 ms with overlap and 231.7 ms with
serial delivery. Completing the whole request improved less because
the Talker still had to produce the same codes.

## What does the client actually receive?

We then ran each server separately with the same three texts, full
text conditioning, Ryan, English, 24 kHz mono PCM16 and ten seeds.
These standalone results use a separate set of requests from the
paired test.

<picture>
  <source media="(max-width: 640px)" srcset="../../docs/speech-small.svg">
  <img src="../../docs/speech.svg" alt="Median arrival in milliseconds for first PCM and first nonquiet block. Flash Exec CUDA 6.9 and 33.1, PyTorch 20.6 and 104.8, vLLM-Omni fused 13.9 and 102.9, priority 12.6 and 106.0, SGLang-Omni 23.2 and 50.8, CuTeDSL 23.6 and 49.7.">
</picture>

**Receiving audio and hearing words are different events.** A
nonquiet block is the first 10 ms with RMS at least −40 dBFS. The
client records when that block has arrived. A player can receive it
while still playing earlier silence.

* On Flash Exec CUDA the first samples arrived at 6.9 ms and the
  first nonquiet block at 33.1 ms. With the leading quiet preserved,
  an ideal player would reach that block at **442.2 ms**.
* SGLang-Omni had less leading quiet, 360 ms versus 435 ms. Its
  [Ryan and English settings](https://github.com/sgl-project/sglang-omni/blob/1b604a55df239f3b6c4d537a02e2e11b3397f367/sglang_omni/models/qwen3_tts/request_builders.py#L721-L778)
  suppress an initial silent frame. The estimated onset was **384.1 ms**
  by default and **383.2 ms** with CuTeDSL. Samples and lengths also
  differed across implementations.
* Giving first audio priority in the fused vLLM-Omni profile moved
  first PCM from 13.9 to 12.6 ms. The earliest uninterrupted playback
  start moved from 22.9 to 25.9 ms. Starting on the first read alone
  would have left a gap over 5 ms on 29 of 30 fused requests and all
  30 priority requests. The [arrival calculation](../../benchmarks/speech/metrics.py)
  assumes an ideal player with no additional buffering.

**The backends do different work.** Both Flash Exec paths use the
same two coroutines. The [native backend](../../docs/tts.md#native-cuda)
uses specialized projections and an incremental codec. The PyTorch
path records the reference model and replays previous frames for
context. The measured 42.5 and 145.0 ms of wall time per second of
generated speech reflect the full backend change. The client and
server still use Python for HTTP and prompt handling.

**Check the words too.** A local Whisper base.en pass gave 29 of 30
normalized matches on Flash Exec CUDA, with two word edits out of
480. SGLang-Omni with CuTeDSL had 30 of 30 matches. The
[transcript counts](tables.md#standalone-tts-runs) ignore case and
punctuation and expand 9 and 2. A recognition error can come from
either model. These three repeated texts do not measure voice identity,
prosody or general speech quality.

## After fusing the predictor

The comparison above used [55bb214](https://github.com/npuichigo/flash-exec/commit/55bb214).
We then [fused the final normalization and embedding work](https://github.com/npuichigo/flash-exec/pull/91)
in the native residual predictor. A Talker frame now takes 662 kernels,
down from 692. We kept the two senders and timed another 30 pairs on the
same H100 at [7cf18f6](https://github.com/npuichigo/flash-exec/commit/7cf18f6).

| Client event | Serial | Overlap |
| --- | ---: | ---: |
| First PCM | 220.2 ms | 7.0 ms |
| First nonquiet block received | 221.9 ms | 31.4 ms |
| HTTP complete | 238.6 ms | 220.7 ms |

All 30 pairs still had identical PCM within each pair. Compare [one
recording at a time](reproduce.md#replay-a-pair) to see why the gap
widens with utterance length. On the 30-word prompt, the first PCM
arrived at 407.7 ms with serial delivery and 6.9 ms with overlap.

In [30 separate requests](decoder.md#standalone-tts-runs), the client
measured 39.7 ms per second of speech. Keeping the initial quiet gave
an estimated onset of 446.7 ms. Whisper matched 28 transcripts and
found two word edits across 480 words. The FP32 reduction order
changed between revisions, which affected the sampled codes and
lengths. The other servers were only measured in the original study.

## What changes with an image and a spoken question?

Qwen2.5-Omni-3B uses three coroutines. The client requested streamed
text and audio on the same connection. Each cell shows **first audio /
complete request** in milliseconds over six runs per prompt.

| Prompt | Flash Exec | vLLM-Omni | Returned seconds, Flash Exec / vLLM-Omni |
| --- | ---: | ---: | ---: |
| Text about Paris | 629 / 3,021 | 3,054 / 3,055 | 6.12 / 8.10 |
| Red square and speech | 717 / 1,914 | 2,094 / 2,095 | 3.44 / 4.04 |
| Blue square and speech | 726 / 2,723 | 2,465 / 2,466 | 5.34 / 5.34 |

On the blue prompt both engines returned the same words in 5.34
seconds of audio. Flash Exec streamed six chunks. Its first arrived
about 1.74 seconds earlier and its last about 257 ms later. The
tested vLLM-Omni configuration returned one audio event. All 36 replies
answered correctly in text and in the independent speech transcripts.
SGLang-Omni at the tested revision offered Qwen3-Omni. We used
Qwen3-TTS for the three-engine comparison.

These comparisons describe the tested configurations. Flash Exec uses
a single-session loopback adapter. The other servers support additional
workloads and batching. Chunk sizes, leading silence, sampler
implementations, CUDA versions and server overhead differ. The
[paired test](#what-does-changing-the-sender-graph-buy) isolates the
scheduling decision. The standalone runs cannot establish the
cost of stdexec or predict throughput under load.
