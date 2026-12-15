# When can a branch start, and where does it run?

One CUDA stream was enough to deliver the first chunk early. A separate stream
for the renderer also improved the time to finish. This is a controlled
**single-request** experiment. It measures dependencies and replay
placement with one set of captured graphs. For sustained arrivals, use
the [concurrent client](../../benchmarks/speech/README.md#continuous-arrivals).

* **Schedule** selects the sender expression. Serial uses `let_value`
  after the producer finishes. Overlap uses `when_all` and waits only
  for enough data to process the next chunk.
* **Replay stream count** selects the [launch descriptors](../../src/speech/batching.py).
  Graphs on a shared stream execute in order. Different streams permit
  independent GPU execution when resources allow it. The timing test
  measures the effect of placement. It does not trace concurrent kernels.

## Qwen3-TTS

The Talker and codec share one replay stream or each use their own.
Medians in milliseconds for a 5.92-second reply, native CUDA on one H100.

| Streams | Schedule | First PCM | All codes | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | serial | 229.2 | 228.4 | 250.0 |
| 1 | overlap | 8.4 | 246.0 | 248.8 |
| 2 | serial | 228.1 | 227.3 | 249.3 |
| 2 | overlap | 5.8 | 236.2 | 237.9 |

80 measured replies, 20 per cell. The number of distinct float32 PCM hashes was 1.

With one stream, interleaving moved first audio forward by 221 ms.
Generating all 74 frames took longer because codec work ran between
Talker steps. The whole utterance finished about as quickly. With
both streams available the overlapping schedule finished 11 ms sooner.

## Qwen2.5-Omni

The two-stream layout puts the Thinker and Talker together and gives
Token2Wav its own stream. The three-stream default gives each stage
its own. Medians in milliseconds for a 5.34-second answer about a blue
image, with nine diffusion steps per window.

| Streams | Schedule | First PCM | All codes | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | serial | 1,631.1 | 1,366.8 | 3,353.2 |
| 1 | overlap | 666.3 | 2,990.7 | 3,333.8 |
| 2 | serial | 1,626.6 | 1,362.0 | 3,348.1 |
| 2 | overlap | 665.2 | 1,858.9 | 2,668.9 |
| 3 | serial | 1,626.2 | 1,361.8 | 3,344.6 |
| 3 | overlap | 606.7 | 1,798.3 | 2,608.6 |

36 measured replies, 6 per cell. The number of distinct float32 PCM hashes was 36.

Separating the renderer shortened completion by 665 ms under the
overlapping schedule. Giving the Thinker and Talker independent streams
saved another 60 ms. In the serial schedule the
dependencies kept the next stage waiting in all three placements.
All 36 replies contained 19 text tokens and 267 speech codes. Every
waveform had Pearson correlation above 0.999999 with the first.

## How to read these numbers

The same H100 80 GB ran each model alone. One warm round precedes
measurement. The order rotates by one setting each round. First PCM
and all codes use the C++ clock from submission. First PCM is measured
just before the first callback, including leading silence. The
**All codes** column ends when the Talker reports EOS. **Complete** times the Python session
call including callback delivery. TTS tokenizes the sentence during
that call. Omni uses an already prepared image and spoken question.
HTTP, load, capture, waveform checking and file I/O are outside these
measurements. Both schedules use stdexec.

The [records](placement) include SHA-256 of the raw float32 samples.
For each setting we also checked one WAV with Whisper. The TTS transcript
matched the sentence after normalizing the number nine. All six Omni
transcripts said the image was blue.

## Reproduce

Use the [speech environments and snapshots](reproduce.md#environment)
with the replay option from [e61befb](https://github.com/npuichigo/flash-exec/commit/e61befb)
or later. Prepare the 16 kHz mono question as in the
[Omni instructions](../omni-20261215/reproduce.md#run-on-a-gpu).
Use the native CUDA environment for TTS and the PyTorch environment
for Omni. The [measurement client](../../benchmarks/speech/placement.py)
writes the timings and a WAV per setting to a new directory.

```sh
study=results/speech-20261215
python "$study/placement_report.py" --check
bench=benchmarks/speech/placement.py
python "$bench" tts --snapshot "$tts" --output build/placement/tts
python "$bench" omni --snapshot "$omni" --question "$question" --output build/placement/omni
python "$study/placement_report.py" --root build/placement
```
