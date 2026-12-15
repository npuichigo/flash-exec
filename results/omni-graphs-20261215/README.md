# Can one CUDA Graph stop between diffusion steps?

Yes. On this question, moving the stop check inside a conditional
graph saved about 235 ms on a failed request compared with unrolling
all nine steps in one graph. It changed first audio by less than 1 ms.
The default per-step submission remains a good choice when building
with just the driver API.

## Measurements

Medians in milliseconds on one H100 80 GB HBM3. The last column gives
the number of steps run in the first window and the number of trials
with that outcome.

| Graph | First audio | Complete | Thread CPU | Budget error | Steps before stop |
| --- | ---: | ---: | ---: | ---: | --- |
| step | 595.7 | 2,533.1 | 22.1 | 311.0 | 1 × 12 |
| window | 595.7 | 2,527.2 | 20.5 | 545.5 | 9 × 12 |
| conditional | 595.7 | 2,522.9 | 17.4 | 310.4 | 1 × 12 |

* **First audio** is the native time from submission until just before
  the first callback. **Complete** and **budget error** measure wall
  time around `Session.run`, including delivery or draining. **Thread CPU**
  counts CPU time of the calling thread on complete requests. It excludes
  helper threads. All measurements exclude model loading, graph capture,
  prompt preparation and transcription.
* All 36 completed replies had the same text, speech codes, 267 codes
  per reply, six chunks and 5.34 seconds of audio. Whisper transcribed
  all of them as “The image is blue. If you have any other questions
  about it, feel free to ask.” The floating-point PCM hashes varied.
  Correlation with the first per-step WAV exceeded 0.99999 for both
  other first-round WAVs.
* Every budget trial reported the original Talker limit error and
  delivered zero chunks. A 48-code window needs 49 codes to start.
  The cap of 50 Talker steps leaves one more decode while the first
  diffusion step is in flight. A later stop could save fewer steps.
  The device counter is read after the error returns, outside timing.

The [benchmark](../../benchmarks/omni_diffusion.py) uses three sessions
with the same weights, prepared prompt, seed, window sizes and schedule.
After one warm request per case and mode, each round runs all three
budget requests followed by all three complete requests. The order
cycles through all six permutations twice. This also tests that a
cancelled session can deliver the next complete reply.

## What changes

* `step` checks the stop token on the host after each submission. The
  first submission includes setup and the last includes the vocoder.
* `window` records the whole sequence once. Even if the caller discards
  the output, the GPU executes all nine steps and the vocoder.
* `conditional` captures setup, one step and the vocoder separately.
  A [parent graph](../../src/models/qwen25_omni/conditional.cu) contains
  a WHILE node and an IF node. A stdexec stop callback publishes a
  flag to mapped pinned memory. The GPU reads it between steps, and
  only the final IF branch writes the completed samples. The host
  checks stop again before delivery.

All three use [cached conditioning](../../src/models/qwen25_omni/conditioning.py).
The [earlier experiment](../omni-20261215#what-does-awaiting-one-diffusion-step-buy)
queued repeated launches of the step executable and predates that
optimization. Compare policies within a study.

## Reproduce

The [timings and transcripts](runs.json) and [summary script](report.py)
are in this directory. Python 3.10+ suffices for the summary.

```sh
python3 results/omni-graphs-20261215/report.py
```

For a new run, use the [Omni Python environment](../../docs/omni.md#run-a-spoken-reply)
and [NVCC build](../../docs/omni.md#put-an-entire-window-in-one-graph) with
CUDA 12.8. We used Python 3.12, PyTorch 2.9.1+cu128, Transformers 4.57.3,
BF16 Thinker and Talker, and FP32 Token2Wav. Set `model` and `question`
using the [spoken question recipe](../omni-20261215/reproduce.md#run-on-a-gpu).
Use the same blue square and the 16 kHz mono question. The benchmark
creates the square. The question digest in the JSON is the SHA-256
of the decoded float32 samples.

```sh
python -m pip install faster-whisper==1.2.1
asr=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Systran/faster-whisper-base.en", revision="3d3d5dee26484f91867d81cb899cfcf72b96be6c"))')
python benchmarks/omni_diffusion.py --model "$model" --question "$question" \
  --output build/speech/graphs.json --audio-dir build/speech/graphs --asr "$asr"
python results/omni-graphs-20261215/report.py build/speech/graphs.json
```

Omit `--asr` to skip transcription. Use a new audio directory for
each run. For a quick check pass `--rounds 1`.
