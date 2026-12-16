# Qwen3-TTS at 32 and 64 concurrent clients

With 64 clients on one H100, Flash Exec produced **673.9 seconds of
audio per wall second** with mixed prompt batches. Keeping prompts
separate reduced throughput to **638.4** but let listeners start
earlier. The p95 delay for uninterrupted playback fell from **27.9
to 23.2 ms**.

<picture>
  <source media="(max-width: 640px)" srcset="../../docs/sustained-tts-small.svg">
  <img src="../../docs/sustained-tts.svg" alt="Qwen3-TTS-0.6B at 32 and 64 clients. At 64 clients mixed Flash Exec produced 673.9 audio seconds per second, vLLM-Omni with first-audio priority 620.7, and SGLang-Omni with CuTeDSL 238.5. Flash Exec mixed completed 2,293 of 2,304 requests at this load.">
</picture>

[Tables and compressed CSVs](sustained/README.md) ·
[Later Hopper kernel comparison](projections.md) ·
[How mixing works](../../docs/tts.md#mix-prompts-with-live-frames) ·
[Shorter runs at 8–64 clients](batches.md) · [Reproduce](#reproduce)

## What a listener gets

Each row below uses **three runs of 768 attempts** at 64 clients.
First is the median time to first PCM. Gap-free p95 is the 95th
percentile of the earliest start that avoids a stall later in the
reply. Audible is the median time to reach speech if playback begins
at that gap-free start. It includes leading silence.

| Server | Replies/s | Audio s/s | First | Gap-free p95 | Audible |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flash Exec · mixed | 101.96 | 673.87 | 23.1 ms | 27.9 ms | 460 ms |
| Flash Exec · separate | 97.10 | 638.40 | 17.5 ms | 23.2 ms | 456 ms |
| vLLM-Omni · fused | 92.87 | 615.01 | 30.5 ms | 180.7 ms | 575 ms |
| vLLM-Omni · first audio | 93.49 | 620.71 | 25.0 ms | 214.0 ms | 572 ms |
| vLLM-Omni · two stages with MPS | 53.83 | 359.08 | 32.0 ms | 414.8 ms | 816 ms |
| SGLang-Omni · CuTeDSL | 35.58 | 238.47 | 36.9 ms | 154.0 ms | 477 ms |

At this load, vLLM-Omni's first-audio setting delivered the first
bytes within 2 ms of mixed Flash Exec at the median. Starting
immediately would have stalled on **2,304 of 2,304** complete
responses from that profile and **0 of 2,293** from mixed Flash Exec.
This [client-side calculation](../../benchmarks/speech/README.md#understand-the-clocks)
uses every chunk's arrival time and sample count. The sound detector
uses a 10 ms block at −40 dBFS RMS. It can also detect noise.

At 32 clients, mixed Flash Exec delivered **433.75** audio s/s,
the fused vLLM-Omni profile **418.09** and SGLang-Omni **194.40**.
The [per-pass results](sustained/README.md#per-pass-records)
show how the ranking and spread vary by load and configuration.

## What changes when a prompt joins a frame batch?

A new request needs prompt embeddings. Existing requests need a
residual code prediction for their next frame. With
`model.batcher(max_batch=64, mix_prompts=True)`, both can share
one main Talker forward. The [batch planner](../../src/models/qwen3_tts/mixed.hpp)
packs the tokens and keeps slot identities separate. The
[sender graph](../../src/models/qwen3_tts/pipeline.hpp) and the
independent codec stream stay the same. Mixing is optional.

To isolate this choice, we also sent the **same seed per prompt
index** in both orders on the same backend. Each cell is the mean
of two pass statistics, 768 requests per pass. Changing the
matrix shapes can still change the sampled audio.

| Clients | Separate → mixed audio s/s | Change | Separate → mixed p95 gap-free |
| ---: | ---: | ---: | ---: |
| 32 | 402.78 → 434.70 | +7.9% | 19.93 → 21.38 ms |
| 64 | 621.03 → 689.02 | +11.0% | 24.48 → 27.15 ms |

Across 64-client runs without explicit seeds, mixing gained **5.6%**.
The mixed runs ranged from 664.38 to 699.95 audio s/s. The separate
runs ranged from 631.96 to 641.63. This measures a batching policy.
The [sender experiment](load.md#change-the-dependency) changes
when playback can start with the same model kernels.

## How did the servers handle the frame limit?

These runs predate [graceful truncation](../../benchmarks/speech/README.md#what-happens-at-the-frame-limit).
The original results below retain the transport failures.

At 64 clients the mixed profile hit the 256-frame budget before EOS on
**11 of 2,304 requests**. The client recorded `IncompleteRead` for
those streams. The separate profile had 10 such errors. All the peer
requests completed at the HTTP level, including some that returned
20.48 seconds of PCM, exactly the frame budget. We cannot infer EOS
from a successful HTTP response.

The main tables count audio and timings from complete responses and
include every attempt in elapsed time. We also [recalculated rates](sustained/README.md#same-duration-cutoff-on-all-servers)
excluding **all** responses at or above the duration limit. At 64
clients the mixed profile delivered 673.87 audio s/s, vLLM-Omni with
first-audio priority 613.23 and SGLang-Omni 233.72.

Whisper matched 4,341 of 4,589 complete mixed responses exactly after
normalization. Across the same two loads, it matched 4,321 of 4,608
for vLLM-Omni with priority and 4,347 of 4,608 for SGLang-Omni.
The same three texts recur throughout. Transcription checks content
on those texts. Listening tests and a wider prompt set would be
needed to evaluate voice quality.

## Reproduce

Use [the pinned snapshots and environments](reproduce.md#environment)
and the [native CUDA TTS build](../../docs/tts.md#native-cuda) with
[mixed prompt support](https://github.com/npuichigo/flash-exec/commit/363d2c8).
Run one server at a time on an H100 80 GB. Each fresh process handles
32 then 64 loopback HTTP clients. Warm once per client at each load,
stagger the first requests by 5 ms and refill as requests finish.
Each pass repeats the three texts 256 times per load. Wall time
includes the stagger and final drain. All configurations use BF16
model weights and the Ryan voice. Each backend controls its own
sampling, scheduling and codec implementation.

Run the Flash Exec commands from the repository root with `tts`
pointing to the 0.6B CustomVoice snapshot. Use a new name for each
run and save the server log next to the output directory.

```bash
bench=benchmarks/speech
runs="$PWD/build/tts-long"
mkdir -p "$runs"
profile=mixed
pass=1
name="$runs/$profile-$pass"
options=()
case "$profile" in
  mixed|seeded-mixed) options+=(--mix-prompts) ;;
esac
python -u "$bench/loopback.py" tts --snapshot "$tts" --backend cuda \
  --port 19634 --max-batch 64 "${options[@]}" >"$name.server" 2>&1
```

For `vllm` and `first`, follow the [vLLM-Omni 0.34.0 instructions](reproduce.md#vllm-omni-servers)
with the shipped fused profile and the priority variant respectively.
For `sglang`, use the [SGLang-Omni CuTeDSL command](reproduce.md#sglang-omni-servers).
For `mps` use the experimental two-stage preset in the same vLLM-Omni
installation. It starts a private MPS daemon. The initial launch
timed out during setup. We used the following timeouts for all three
measured launches.

```bash
vllm-omni serve "$tts" --omni --host 127.0.0.1 --port 19631 \
  --deploy-config "$deploy/qwen3_tts_high_concurrency_mrv2_single_gpu.yaml" \
  --api-server-count 4 --stage-init-timeout 1800 --init-timeout 2400
```

In the client shell set the same `profile`, `pass`, `name` and `bench`.
The client saves all attempts and exits nonzero on any failed request.
Check the server log before continuing. Retain all measured attempts.
Four additional Flash Exec warmup requests reached the frame limit,
one in each Flash Exec profile. Warmups stay out of the results.

```bash
port=19634
args=()
case "$profile" in
  vllm|first|mps) port=19631; args+=(--vllm) ;;
  sglang) port=19632 ;;
  seeded|seeded-mixed) args+=(--seeded) ;;
esac
python "$bench/continuous.py" tts --port "$port" --clients 32 64 \
  --repeat 256 --output "$name" "${args[@]}"
```

We rotated process order. The two-stage MPS profile finished its
third pass after the other profiles.

| Group | Process order |
| --- | --- |
| 1 | vllm, first, sglang, flash, mixed |
| 2 | mixed, flash, mps, sglang, first, vllm |
| 3 | sglang, mps, first, vllm, mixed, flash, mps |

The fixed-seed control ran `seeded`, `seeded-mixed`, `seeded-mixed`,
`seeded`. The client sets the seed to 42 plus the repeat index.
These four runs preceded the addition of `mix_prompts` to the server
log. Their policy labels come from the launch commands. The unseeded
Flash Exec logs record both scheduling and mixing choices.

Stop the server. [Transcribe the recordings](reproduce.md#run-clients-and-verify-the-audio)
and export per-request and Flash Exec batch data to a new directory.
Use pass numbers 1–3 separately for each profile and 1–2 for the
fixed-seed controls.

```bash
study=results/speech-20261215
python "$bench/transcribe.py" --asr "$asr" "$name"
python "$study/sustained.py" --extract "$name" --profile "$profile" \
  --pass-number "$pass" --directory build/export
```

Verify the published CSVs, tables and both figure sizes offline.
Omit `--check` to regenerate the tables and figures.

```bash
python3 results/speech-20261215/sustained.py --check
python3 results/speech-20261215/sustained_figure.py --check
```
