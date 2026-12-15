# How much speech should one diffusion replay render?

At 16 clients, Qwen2.5-Omni-3B went from **3.57 to 11.95 audio
seconds per second** on one H100. Two changes to batching avoided
padding and repeated work. Most of the gain came from running the
diffusion model and vocoder faster. The same prompts on vLLM-Omni
reached **5.49**.

[All passes](waveform/README.md) · [Waveform work](waveform/README.md#where-the-work-went) · [Reproduce](#reproduce)

## What reached the listener?

Each entry gives **Flash Exec with both CUDA options / vLLM-Omni**.
Delays are in seconds. The first audio can arrive well before a player
can start without ever running out of samples.

| Clients | Requests/s | Audio s/s | First PCM | Gap-free p50 | Gap-free p95 | Full response |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1.367 / 0.811 | 7.59 / 4.74 | 0.75 / 4.79 | 0.75 / 4.79 | 0.87 / 6.20 | 2.77 / 4.79 |
| 8 | 1.740 / 0.850 | 9.97 / 5.04 | 1.06 / 8.68 | 1.20 / 8.68 | 1.35 / 10.99 | 4.37 / 8.68 |
| 16 | 2.188 / 0.920 | 11.95 / 5.49 | 1.57 / 13.81 | 2.05 / 13.81 | 2.49 / 19.01 | 5.56 / 13.81 |

Each point is the median of **three passes**. Each pass has 24 requests
at each load. One client starts every 30 ms. When a client finishes a
reply it takes the next prompt immediately. The wall interval includes
the initial stagger and the final drain. Servers ran one at a time on
the same H100 80 GB. Connection setup, model loading, graph capture,
warmup and offline transcription are outside the measurements.

[Gap-free start](../../benchmarks/speech/metrics.py) uses the recorded
arrival of every audio chunk. First PCM and full response are request
medians. The p95 is the 23rd ordered value out of 24 in each pass.
At 16 clients the three Flash Exec p95s ranged from 2.42 to 2.52 s,
and vLLM-Omni from 18.14 to 19.18 s. Larger studies would be needed
to estimate tail latency for a given deployment.

**Different work per reply matters.** The tested vLLM-Omni server
delivered the full utterance in one audio event. Flash Exec streamed
windows. At 16 clients the median of the per-pass mean audio lengths
was 5.36 s for Flash Exec and 5.92 s for vLLM-Omni. The numbers compare
complete servers, including sampling, kernels and delivery. Neither
server sustained 16 real-time audio streams.

## How much work does batching save?

All four Flash Exec configurations run the [same sender graph](../../src/models/qwen25_omni/pipeline.hpp)
with 16 live slots. The Thinker, Talker and waveform renderer can batch
different rows. Each row of the table adds one change to the row above.

| 16 clients | Audio s/s | Gap-free p95 | Replays | Positions | Padding |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 48 and 96-code windows | 3.57 | 22.07 s | 32 | 17,472 | 4,512 |
| Cap each replay at 384 positions | 4.17 | 18.54 s | 39 | 12,768 | 240 |
| Combine pending codes in wider windows | 4.84 | 16.11 s | 35 | 9,600 | 144 |
| Use split BF16 projections in diffusion | 7.79 | 8.24 s | 37 | 10,416 | 144 |

* **Fewer empty lanes.** A graph with 16 lanes and width 96 renders
  1,536 positions even if only nine rows are real. With a 384-position
  [budget](../../docs/omni.md), at most four rows enter that graph at a
  time. The extra launches cost less here than the avoided padding.
* **Less repeated context.** The renderer can take a wider window if
  the Talker has already advanced far enough. It keeps the first
  48-code window and never waits just to fill a larger one. At 16
  clients the median number of audio events fell from 142 to 77.
  At four clients, p95 gap-free start rose from 3.90 to 4.36 s.
* **Faster projections.** The opt-in [split BF16 path](../../src/models/qwen25_omni/projection.py)
  decomposes each FP32 activation into three BF16 terms. A single
  wide Tensor Core product accumulates into FP32. It checks that the
  loaded weights round-trip through BF16. Bias, diffusion state and
  integration stay in FP32. Arithmetic and sampled audio can change.
  With a faster renderer, fewer codes accumulate between launches.
  This explains why the last row can do more work and still finish sooner.

The first three policies keep the default FP32 projection path.
Only the last policy in this series exceeded the tested vLLM-Omni
throughput at all three loads.

## How much do the kernels help?

We repeated the last configuration alongside two new builds. All three
use the same split BF16 arithmetic, slot count, waveform budget and
sender dependencies. Each cell gives **audio s/s** and **p95 gap-free
start in seconds**.

| Flash Exec | 4 clients | 8 clients | 16 clients |
| --- | ---: | ---: | ---: |
| Repeat split BF16 | 5.18 / 1.63 | 6.76 / 4.07 | 7.87 / 7.80 |
| Fuse diffusion blocks | 7.13 / 0.92 | 9.03 / 1.62 | 10.44 / 3.08 |
| Also fuse vocoder activation | 7.59 / 0.87 | 9.97 / 1.35 | 11.95 / 2.49 |

1. **Use the local structure of diffusion.** [Attention](../../src/models/qwen25_omni/attention.cu)
   only visits visible 24-frame regions. The surrounding
   [projections](../../src/models/qwen25_omni/projection.py) share
   the input for Q, K and V and combine normalization and modulation
   with preparation of the next matrix multiply.
2. **Keep intermediate samples on the GPU chip.** The
   [vocoder kernel](../../src/models/qwen25_omni/vocoder.cu) upsamples,
   applies SnakeBeta and downsamples using shared memory. Only the final
   output of that sequence goes back to device memory.

At 16 clients the median number of replays **rose from 37 to 65**.
The faster renderer picked up work sooner, so fewer codes accumulated
in each window. The measurements include this change to the batches.
The [TTS schedule experiment](load.md#change-the-dependency) instead
holds the kernels fixed and changes the sender dependency.

## What did we check?

The same three prompts recur eight times per level. One asks for the
capital of France. The other two use the same recorded question with
red and blue images. All **1,728** measured responses contained the
expected word in both text and an independent Whisper transcript.
The test checks whether the answer survived delivery. It cannot
establish audio quality, speaker similarity or general model accuracy.

The [audit](waveform.py) checks client timing against recorded byte
counts, server durations against delivered audio, slots, replay
buckets and the waveform budget. For every Flash Exec pass it also
matches waveform rows to audio events and checks the number of shared
rows and peak batch against the independent per-request counters.
The public data omit audio samples. They include transcripts, PCM
digests and timings.

## Reproduce

Start with the [environment and model revisions](reproduce.md#environment),
the [spoken question](../omni-20261215/reproduce.md#run-on-a-gpu) and
the [concurrent server setup](load.md#reproduce). The FP32 runs used
the waveform policy in [6a931ba](https://github.com/npuichigo/flash-exec/commit/6a931ba).
The split projections used [c9cc996](https://github.com/npuichigo/flash-exec/commit/c9cc996).
The follow-up compared that implementation with
[10d8d22](https://github.com/npuichigo/flash-exec/commit/10d8d22)
and [85ee1af](https://github.com/npuichigo/flash-exec/commit/85ee1af).
The tested SGLang-Omni revision lacked this Qwen2.5-Omni checkpoint.

Use a fresh Flash Exec server and a new trace file for each pass.
The three FP32 passes per policy rotated their run order. The split
runs followed in a separate series. For the three kernel builds we
ran prior, attention and vocoder in that order, then moved the first
build to the end after each pass. The comparison above reuses the
original vLLM-Omni results on the same card.

The vLLM-Omni 0.34.0 passes reused
one warm server with the [16/16/1 configuration](load.md#reproduce)
and `async_chunk` disabled. Its waveform stage retained one sequence.
Allowing 16 there failed the earlier spoken-answer check. Each server
warms up at every client count before the measured requests.

```bash
bench=benchmarks/speech
runs="$PWD/build/omni-windows"
mkdir -p "$runs"
policy=vocoder
pass=1
name="$runs/$policy-$pass"
options=()
if [[ $policy != default ]]; then
  options+=(--waveform-batch-budget 384)
fi
if [[ $policy != default && $policy != budget ]]; then
  options+=(--wider-windows 144 192 240 288 336)
fi
if [[ $policy =~ ^(split|prior|attention|vocoder)$ ]]; then
  options+=(--dit-projection split-bf16)
fi
if [[ $policy == vocoder ]]; then
  options+=(--vocoder-activation cuda)
fi
python -u "$bench/loopback.py" omni --port 19635 --snapshot "$omni" \
  --max-batch 16 --waveform-log "$name.csv" "${options[@]}" >"$name.server" 2>&1
```

Use the same `name` in a client shell. Set `port=19633` for the
vLLM-Omni server. Stop the Flash Exec server after its pass to close
the trace. Then transcribe the recordings and export the measurements.

```bash
port=19635
python benchmarks/speech/continuous.py omni --output "$name" --port "$port" \
  --question "$question" --clients 4 8 16 --repeat 8
python benchmarks/speech/transcribe.py --asr "$asr" "$name"
study=results/speech-20261215
exported="$name-requests.csv"
# Omit --server and --slots for vLLM-Omni.
python "$study/load_records.py" "$name" "$exported" --omni --clients 4 8 16 \
  --server "$name.server" --slots 16
# Flash Exec only
python "$study/waveform.py" --extract "$name.csv" "$name/warmup.jsonl" "$exported"
```

To verify the published logs offline, run
`python3 results/speech-20261215/waveform.py --check` from the repository
root with Python 3.10 or later. Omit `--check` to regenerate the
[full tables](waveform/README.md).
