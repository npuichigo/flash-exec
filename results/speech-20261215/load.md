# Streaming speech with concurrent clients

A client can receive the first audio in milliseconds and still have
to wait for the next chunk. We measured **what arrived**, **when a
player could start without gaps** and **how many requests finished**.
Each server ran alone on the same H100 80 GB. The clients used persistent
loopback HTTP connections and submitted prompts independently.

[Full tables and CSVs](load/README.md) · [How many slots?](#how-many-slots) · [Multimodal replies](#multimodal-replies) · [Reproduce](#reproduce)

## Text to speech

The [follow-up study](batches.md) repeats the comparison up to 64
clients with a newer native CUDA build. The measurements below retain
the original kernels and shorter workload.

Each point covers 96 attempts with Qwen3-TTS-12Hz-0.6B-CustomVoice.
Clients start 5 ms apart. Each client submits its next prompt as soon
as its current request ends. Every level has 32 requests apiece for
the [6, 12 and 30 word texts](../../benchmarks/speech/workloads.py).
All servers receive the full text, Ryan, English, a 256-frame budget
and a request for streamed 24 kHz mono PCM16. Output lengths vary.

<picture>
  <source media="(max-width: 640px)" srcset="../../docs/speech-load-small.svg">
  <img src="../../docs/speech-load.svg" alt="Qwen3-TTS with 4–32 concurrent clients. At 32 clients, Flash Exec CUDA, vLLM-Omni with first-audio priority and SGLang-Omni CuTeDSL reached 232.7, 324.2, and 162.9 audio seconds per second. Their gap-free starts at p95 were 24.5, 149.9, and 212.0 ms.">
</picture>

We show the configuration that produced the most audio at **32 clients**
for each stack. These were native CUDA with 32 slots, vLLM-Omni fused
with first-audio priority, and SGLang-Omni with CuTeDSL. The figure uses
those same configurations throughout. [All eight levels](load/README.md#qwen3-tts)
include one and two clients, PyTorch, the original vLLM-Omni fused
preset and SGLang-Omni without CuTeDSL.

### What happens at eight clients?

| Server | Completed | Requests/s | Audio s/s | First PCM | Gap-free | Audible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flash Exec CUDA | 95/96 | 16.69 | 106.37 | 11.7 | 11.7 | 451.7 |
| Flash Exec PyTorch | 95/96 | 3.33 | 22.16 | 50.7 | 75.1 | 514.2 |
| vLLM-Omni fused | 96/96 | 21.57 | 145.95 | 16.7 | 33.2 | 472.1 |
| vLLM-Omni priority | 96/96 | 19.23 | 132.10 | 16.3 | 41.6 | 482.0 |
| SGLang-Omni | 96/96 | 14.24 | 92.88 | 35.7 | 35.7 | 400.9 |
| SGLang-Omni CuTeDSL | 96/96 | 15.69 | 102.56 | 32.1 | 32.1 | 391.4 |

The last three columns are client medians in ms. **Gap-free** is the
earliest possible playback start with enough audio to bridge every
subsequent delivery. **Audible** adds each waveform's leading silence
before taking the median. We use the first complete 10 ms block at
or above −40 dBFS RMS. This estimate excludes audio device latency.
[Clock definitions](../../benchmarks/speech/README.md#understand-the-clocks).

* The fused vLLM-Omni path delivered an initial 80 ms of audio to all
  96 requests. In each response the next bytes arrived more
  than 80 ms later. Immediate playback would have stalled.
* Every completed Flash Exec CUDA response at this load could start
  playing on its first bytes. Its longer leading silence meant speech
  would still become audible later than with SGLang-Omni.
* The two Flash Exec backends use the same sender dependencies. The
  native path uses different kernels and keeps codec history on the GPU.
  These measurements compare complete backends. The
  [single-request controls](placement.md)
  keep the kernels and captured graphs fixed.

### Change the dependency

What can the [sender graph](../../src/models/qwen3_tts/pipeline.hpp)
change **on the same service**? We kept the native model, captured
graphs, 32 slots and two CUDA streams. The serial policy starts the
codec with `let_value` after all codes are ready. The overlapping policy
starts it with `when_all` and waits for each required prefix. The Talker
can continue through a slow delivery.

| Clients | Policy | First PCM | Full response | Requests/s | Audio s/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | Serial | 362 ms | 398 ms | 15.45 | 102.54 |
| 8 | Overlap | 13 ms | 370 ms | 16.63 | 110.39 |
| 32 | Serial | 507 ms | 570 ms | 35.07 | 232.44 |
| 32 | Overlap | 19 ms | 530 ms | 38.37 | 254.52 |

These are [medians of four passes](load/README.md#scheduling-control)
per setting. Each pass had 96 measured attempts. All 1,536 completed.
At 32 clients, the throughput difference was about 9.5% in generated
audio per second. **Both policies use stdexec.** Changing dependencies
changes the order in which work becomes eligible. The largest effect
was on when the listener could start.

This control ran separately on [16d0b7d](https://github.com/npuichigo/flash-exec/commit/16d0b7d).
We reversed policy order every pass and sent identical texts and seeds
42–73 to both policies. Different batch shapes can change sampled codes
and output lengths. Across 12,288 reference words per policy, Whisper
transcripts differed from the prompts by 56 word edits for serial
and 52 for overlap. For an experiment that holds the waveform fixed,
see the [single-request pairs](README.md#what-does-changing-the-sender-graph-buy).

### How many slots?

A slot holds live request state. A replay contains only the rows ready
for a compatible operation. For example, at **32 clients** the largest
native Talker batch had **32** rows and the largest codec batch had
**15**. Among completed replies, 99.3% of Talker steps and 96.1% of
codec steps shared a replay with another request. These counts exclude
padding. Each request contributes a step to the count when it runs.

What happens when more clients arrive? Below are **median first PCM
in ms / audio seconds per wall second**, using the same native server
with a different slot budget.

| Clients | 8 slots | 16 slots | 32 slots |
| ---: | ---: | ---: | ---: |
| 8 | 13.8 / 103.1 | 12.1 / 104.9 | 11.7 / 106.4 |
| 12 | 238.9 / 106.3 | 12.7 / 137.7 | 12.9 / 148.6 |
| 16 | 445.8 / 111.6 | 13.4 / 179.5 | 13.9 / 179.4 |
| 24 | 897.4 / 106.6 | 264.7 / 182.2 | 15.9 / 222.1 |
| 32 | 1,431.8 / 100.4 | 517.1 / 182.6 | 17.4 / 232.7 |

An eight-slot service accepted 32 clients. It could keep only eight
requests resident at a time. Waiting to acquire a slot dominated
latency at that load. Six, one and four requests respectively exhausted
the frame budget in the full 768-attempt sweeps with 8, 16 and 32
slots. See the [per-level counts](load/README.md#qwen3-tts).

## Multimodal replies

These runs use fixed windows. A [follow-up at 4–16 clients](waveform.md)
measures a smaller waveform batch budget, wider windows and an optional
change to the diffusion projections with three passes per configuration.

We sent a text question about France and a spoken color question about
red and blue images to Qwen2.5-Omni-3B. There were 24 requests per
level, eight per prompt, with the initial clients staggered by 30 ms.
The adapter streams text and audio over server-sent events. Every
successful answer must contain the expected word in the text and the
independent speech transcript.

All **120 replies per engine** passed both checks. Times below are
medians in seconds, shown as **Flash Exec / vLLM-Omni**. Both servers
ran with clients arriving during generation. Flash Exec used 16 live
slots. The vLLM-Omni configuration allowed 16 sequences in each decoder
and one at a time in Token2Wav.

| Clients | First audio | Gap-free start | Full response | Audio s/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.76 / 2.37 | 0.76 / 2.37 | 2.81 / 2.37 | 1.99 / 2.30 |
| 2 | 1.18 / 2.93 | 1.37 / 2.93 | 4.91 / 2.94 | 2.32 / 3.67 |
| 4 | 1.82 / 4.70 | 2.88 / 4.70 | 7.47 / 4.70 | 2.93 / 4.82 |
| 8 | 2.70 / 8.52 | 8.47 / 8.52 | 12.35 / 8.52 | 3.33 / 5.07 |
| 16 | 3.59 / 13.94 | 17.00 / 13.94 | 20.56 / 13.94 | 3.47 / 5.70 |

Flash Exec delivered the first audio sooner across the sweep. At four
clients that let uninterrupted playback start about 1.82 s earlier.
At eight the difference narrowed to 53 ms. At sixteen, vLLM-Omni
finished the whole response before Flash Exec could sustain playback.

With Flash Exec at sixteen clients, the largest Thinker, Talker and
waveform batches had 11, 16 and 11 real rows. The median first text
arrived in 367 ms, first PCM in 3.59 s and the full response in 20.56 s.
**Sixteen live slots do not guarantee sixteen real-time audio streams.**
The server produced 3.47 seconds of speech per wall second including
ramp and drain. The recording log showed that a player would need to
wait a median of 17.00 s for uninterrupted playback.

The servers do different work. Flash Exec used 48 codes for the first
window and 96 for subsequent windows. It returned 4–9 audio events per
request. The tested vLLM-Omni setup renders a full utterance as one
event. Text and speech lengths can differ even for the same input.
The tested SGLang-Omni revision supported Qwen3-Omni. We restricted this
comparison to the same Qwen2.5-Omni checkpoint.

## What the numbers include

* The client connects before starting the clock. It warms all prompts
  with at least one attempt per client at each load level. Rates divide
  completed requests or their audio duration by the full time from
  first measured POST to last response, including the initial stagger,
  inter-request work, queueing, failures and drain. Each connection
  has one request outstanding. The last clients can be draining while
  others have finished. This is a finite workload with one sweep per
  configuration. It does not measure sustained capacity or an SLO.
* Latency uses completed requests only. A first-byte time is measured
  before playback. Nearest-rank p95 is the 92nd observation for 96
  completions. The tail depends on a small number of requests.
* For comparisons across servers the load client omitted TTS request
  seeds. The [vLLM-Omni 0.34.0 scheduler](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/core/sched/seeded_isolation.py)
  isolates client-seeded speech requests. With eight clients we observed
  one running and seven waiting with explicit seeds, then eight running
  and none waiting without them. Server sampling, batching, chunking,
  kernel versions and HTTP overhead differ. This comparison cannot
  isolate the cost of stdexec.
* All successful recordings were checked against their SHA-256 and
  PCM arrival log and transcribed offline with Whisper base.en. The
  [tables](load/README.md) include normalized TTS prompt matches and
  word edits. Recognition can make errors. Word matches do not measure
  naturalness or speaker similarity.
* A server may terminate a response normally at the frame cap. We
  count it as a completed HTTP response and report the number at the
  20.48 s limit. Flash Exec instead closes the stream with an error
  when EOS is missing. The 32-slot CUDA run had four such failures
  in 768 attempts. The PyTorch run had six. We kept every measured
  failure, including its time, and excluded partial audio. One warmup
  at 24 clients ended early in the CUDA run. We restarted from that
  untimed warmup without rerunning any measured requests.

## Reproduce

Use the [environment and checkpoint revisions](reproduce.md#environment)
and the [server commands](reproduce.md#flash-exec-servers) from the
single-request study with the changes below. The Flash Exec model
code was [01e1b9d](https://github.com/npuichigo/flash-exec/commit/01e1b9d)
for Omni and [e61befb](https://github.com/npuichigo/flash-exec/commit/e61befb)
for TTS. Use the current benchmark client for separate warmup logs and
audio validation. Run the servers one at a time. In a second terminal
use the [client and ASR setup](reproduce.md#run-clients-and-verify-the-audio) with a new output
directory per server.

```sh
bench=benchmarks/speech
runs="$PWD/build/speech-load"
mkdir -p "$runs"
# Use 8, 16 and 32 for separate native runs. Use 32 for the PyTorch run.
python -u "$bench/loopback.py" tts --snapshot "$tts" --backend cuda \
  --max-batch 32 >"$runs/cuda.log" 2>&1
python -u "$bench/loopback.py" tts --snapshot "$tts" --backend torch \
  --max-batch 32 >"$runs/torch.log" 2>&1
python -u "$bench/loopback.py" omni --snapshot "$omni" \
  --max-batch 16 >"$runs/omni.log" 2>&1
```

For vLLM-Omni TTS run the fused and first-audio priority servers as
[described here](reproduce.md#vllm-omni-servers). Use the [SGLang-Omni
servers](reproduce.md#sglang-omni-servers) with and without CuTeDSL.

For Qwen2.5-Omni, use the single-GPU memory split in the same
recipe. Increase the sequence limit on the Thinker and Talker
stages to 16 and keep the waveform stage at its shipped limit of
one. Leave `async_chunk` disabled. An initial trial that raised all
three limits failed the spoken-answer check. Its timings are excluded.

```sh
python - "$runs/omni.yaml" "$runs/online.yaml" <<'PY'
from pathlib import Path
import sys
import yaml

source, target = map(Path, sys.argv[1:])
config = yaml.safe_load(source.read_text())
for stage in config["stages"]:
    stage["max_num_seqs"] = 1 if stage["stage_id"] == 2 else 16
target.write_text(yaml.safe_dump(config))
PY
vllm-omni serve "$omni" --deploy-config "$runs/online.yaml" --omni \
  --host 127.0.0.1 --port 19633
```

Run the matching client for each active server. Use the same
[spoken question](../omni-20261215/reproduce.md#run-on-a-gpu) for both
Omni servers. The TTS command for vLLM-Omni adds `--vllm` to request
the same full-text conditioning and streaming PCM format.

```sh
python "$bench/continuous.py" tts --port 19634 --output "$runs/cuda" \
  --clients 1 2 4 8 12 16 24 32 --repeat 32
python "$bench/continuous.py" tts --port 19631 --vllm --output "$runs/vllm" \
  --clients 1 2 4 8 12 16 24 32 --repeat 32
python "$bench/continuous.py" tts --port 19632 --output "$runs/sglang" \
  --clients 1 2 4 8 12 16 24 32 --repeat 32
python "$bench/continuous.py" omni --port 19635 --output "$runs/omni" \
  --clients 1 2 4 8 16 --repeat 8 --question "$question"
python "$bench/continuous.py" omni --port 19633 --output "$runs/omni-vllm" \
  --clients 1 2 4 8 16 --repeat 8 --question "$question"
```

For the dependency control start a fresh 32-slot CUDA service on the
same port with per-request schedules enabled in the code above. Keep
it running for both policies. Use the current Flash Exec adapter and
client.

```sh
for pass in 1 2 3 4; do
  case "$pass" in
    1|3) modes="overlap serial" ;;
    2|4) modes="serial overlap" ;;
  esac
  for mode in $modes; do
    python "$bench/continuous.py" tts --port 19634 --clients 8 32 \
      --repeat 32 --seeded --schedule "$mode" --output "$runs/$mode-$pass"
  done
done
```

The client exits nonzero on a failed attempt. Inspect `runs.jsonl`
and the warmup log before proceeding. Run [transcription](reproduce.md#run-clients-and-verify-the-audio)
for each directory. To export a new sweep and validate server counters
use one server log covering exactly that sweep.

```sh
study=results/speech-20261215
python "$bench/transcribe.py" --asr "$asr" "$runs/cuda" "$runs/omni"
python "$study/load_records.py" "$runs/cuda" "$runs/cuda.csv" \
  --server "$runs/cuda.log" --slots 32
python "$study/load_records.py" "$runs/omni" "$runs/omni.csv" \
  --omni --server "$runs/omni.log" --slots 16
```

For a transcribed schedule pass use, for example,
`python "$study/load_records.py" "$runs/serial-1" "$runs/serial-1.csv" --control serial`.
For external TTS servers omit `--server` and `--slots`, adding
`--vllm` for vLLM-Omni. For external Omni add only `--omni`. The
server and client records are checked by comparing the complete
multiset of audio durations at each level. Warmup responses are
excluded. Rebuild the published tables and figures with Python 3.10+
and its standard library.

```sh
python "$study/load_report.py" --check
python "$study/load_figure.py" --check
```
