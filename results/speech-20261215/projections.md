# Sharing Hopper projections across a batch of speech requests

On one H100, Qwen3-TTS-0.6B produced **767.44 audio seconds per second**
with 64 concurrent HTTP clients, up **9.3%** from the cuBLAS build.
At 32 clients the increase was **18.5%**. Both builds ran the same
sender graph, admitted new prompts alongside ongoing speech and used
two CUDA streams. The change was in the BF16 matrix kernels.

[Every pass, batch counters and transcript checks](projections/README.md) ·
[Kernel source](../../src/cuda/projections.cu) ·
[Earlier server comparisons](sustained.md)

| Clients | Build | Audio s/s | Replies/s | First PCM | Gap-free p95 | Failed / 2,304 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32 | CUDA | 423.36 | 64.70 | 19.45 ms | 21.97 ms | 21 |
| 32 | Hopper | 501.66 | 76.42 | 16.97 ms | 20.07 ms | 14 |
| 64 | CUDA | 701.97 | 106.61 | 23.62 ms | 26.94 ms | 7 |
| 64 | Hopper | 767.44 | 117.12 | 21.51 ms | 25.14 ms | 16 |

Each cell for a rate or a latency is the median of three pass
statistics. First PCM uses the median within each pass. Gap-free p95
measures how long the slowest 5% of listeners would need to wait to
avoid a pause during playback. The rate counts complete responses only
and charges all elapsed time, including the stagger, failures and drain.
The Talker reached batches of 32 and 64 in every pass.

## Where the work changes

The Talker generates the first code of each speech frame. Its predictor
generates 15 more codes in sequence. Both models have the same projection
shapes. The [Hopper build](../../docs/tts.md#hopper-projections) can run
a single kernel for the gate and up projections and SwiGLU. It splits
each long output projection across blocks, then computes the residual
update and the next normalization while reducing the partial sums.
It also replaces the QKV projection. This test measures those changes
together, with the codec, sampler and request policy held fixed.

For context, the [earlier server study](sustained.md#what-a-listener-gets)
measured 620.71 audio s/s for vLLM-Omni with first-audio priority and
238.47 for SGLang-Omni with CuTeDSL at 64 clients. Those servers used
their own samplers, codecs and scheduling policies. They ran separately.
Use the two Flash Exec builds above to estimate the kernel effect.

## What happens at the frame limit?

The server [ends the stream with an error](../../src/models/qwen3_tts/pipeline.hpp)
if a request reaches 256 frames without EOS. The client recorded
`IncompleteRead` on 58 of 9,216 measured attempts. In each server
process the frame-limit count matched the failed HTTP count, including
four additional warmup failures excluded from the tables. **At 64
clients the faster build had more failures**. At 32 it had fewer.
These samples use unseeded generation and three short English texts.
They cannot establish a change in failure probability.

Whisper matched 4,309 of 4,578 completed responses exactly after
normalizing the prompt and transcript for the Hopper build. For CUDA
it matched 4,307 of 4,580. These checks can catch missing words but
do not measure voice quality, prosody or similarity to the speaker.

## Reproduce

Use [the tested source](https://github.com/npuichigo/flash-exec/commit/6d48ef4),
[model and ASR snapshots](reproduce.md#environment) and the
[native CUDA](../../docs/tts.md#native-cuda) and
[Hopper](../../docs/tts.md#hopper-projections) build instructions.
Use the current report script for extraction. Both servers use the
same H100 80 GB, CUDA 12.8, BF16 checkpoint and Ryan voice.
Choose 12 CPU cores local to the GPU for the client and server.

Run one server process per pass. The order was Hopper 1, CUDA 1,
CUDA 2, Hopper 2, Hopper 3, CUDA 3. Set the same variables in both
shells from the repository root. Set `tts` to the CustomVoice snapshot.

```bash
profile=hopper    # or cuda
pass=1
cores=0-11
bench=benchmarks/speech
runs="$PWD/build/tts-projections"
mkdir -p "$runs"
name="$runs/$profile-$pass"
export PYTHONPATH="$PWD/build/tts-$profile"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
export TOKENIZERS_PARALLELISM=false
```

In the server shell run the native engine.

```bash
taskset -c "$cores" python -u "$bench/loopback.py" tts \
  --snapshot "$tts" --backend cuda --mix-prompts --max-batch 64 \
  --port 19634 >"$name.server" 2>&1
```

Start the client after the server is ready. Each client warms up
once per load. First requests arrive 5 ms apart. Each completion
opens room for the next request. The client returns a nonzero status
on any failed request. Keep the failed attempts in the logs.

```bash
taskset -c "$cores" python "$bench/continuous.py" tts --port 19634 \
  --clients 32 64 --repeat 256 --output "$name"
```

Stop the server and [transcribe the audio](reproduce.md#run-clients-and-verify-the-audio).
Export both records for each pass. After six passes omit `--extract`
and the profile and pass arguments to rebuild the summary.

```bash
study=results/speech-20261215
python "$bench/transcribe.py" --asr "$asr" "$name"
python "$study/sustained.py" --projections --directory "$runs/summary" \
  --extract "$name" --profile "$profile" --pass-number "$pass"
```

```bash
python "$study/sustained.py" --projections --directory "$runs/summary"
python "$study/sustained.py" --projections --check
```

The last command checks the published summary using only Python
and the committed compressed CSV files.
