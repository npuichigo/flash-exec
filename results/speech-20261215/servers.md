# Qwen2.5-Omni under continuous load

With 16 clients on one H100, **the first text arrived in about
a quarter of a second from both servers**. The speech paths differed.
Flash Exec finished the median reply in **3.32 seconds** and
vLLM-Omni in **13.78 seconds**. The two servers delivered **20.46**
and **5.69** seconds of audio per wall second.

[All passes and traces](servers/README.md) ·
[Waveform batching](#how-much-comes-from-waveform-batching) ·
[Decoder scheduling](decode.md) ·
[Waveform kernels](waveform.md) ·
[Reproduce](#reproduce)

## What reached the client?

Each row summarizes three passes of 24 questions at that load.
All latency columns are in seconds. Text and PCM measure time to
the first text and first audio. Full measures time to receive the
whole response. These are medians. Gap-free p95 is the 95th percentile
of the earliest start that could have avoided later playback stalls.

| Clients | Server | Text | PCM | Gap-free p95 | Full | Replies/s | Audio s/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | Flash Exec | 0.162 | 0.59 | 0.73 | 1.70 | 2.25 | 12.80 |
| 4 | vLLM-Omni | 0.259 | 4.73 | 6.15 | 4.73 | 0.82 | 4.83 |
| 8 | Flash Exec | 0.190 | 0.87 | 1.12 | 2.37 | 3.09 | 17.08 |
| 8 | vLLM-Omni | 0.267 | 8.60 | 10.98 | 8.60 | 0.86 | 5.07 |
| 16 | Flash Exec | 0.270 | 1.15 | 1.97 | 3.32 | 3.64 | 20.46 |
| 16 | vLLM-Omni | 0.262 | 13.78 | 18.13 | 13.78 | 0.95 | 5.69 |

Both servers handled 16 live clients. Flash Exec used the direct
KV decoder, three streams, the overlap sender and a 48-code first
window. It can render several windows together, then send more audio
while the Talker produces the rest. vLLM-Omni 0.34.0 used up to
16 sequences each for the Thinker and Talker. The
[Code2Wav forward](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/model_executor/models/qwen2_5_omni/qwen2_5_omni.py#L388-L415)
processes one request at a time. Its response contained one audio
chunk. We retained that stage's original limit of one after a
[trial with 16](load.md#reproduce) failed the speech check.

These are **whole-server results**. Kernel choice, precision inside
the waveform model, request scheduling, batching, sampling and
delivery can all change the numbers. At 16 clients the average
reply lengths were 5.67 and 5.97 seconds respectively. The
[dependency study](decode.md) holds the decoder and renderer fixed
to measure the effect of earlier starts. We could only test
SGLang-Omni on [Qwen3-TTS](sustained.md) because the revision used
here lacked this Qwen2.5-Omni checkpoint.

## What changed within Flash Exec?

With the same overlap sender, switching from PyTorch SDPA to
[direct KV access](../../docs/omni.md#continuous-batching) raised
throughput at 16 clients from **12.14 to 20.46 audio s/s** and
**2.24 to 3.64 replies/s**. The Thinker and Talker now read the
active range in each slot directly and combine residual addition
with RMS normalization. Both versions keep PyTorch projections and
BF16 decoder weights. The change in throughput comes from this
decoder change and how the resulting work batches.

Halving the first window brought the first chunk forward at every
load. At 16 clients it **increased** the buffer needed for smooth
playback. A client may run out of a short first chunk before its
next one arrives.

| Clients | First window | First PCM | Median gap-free | Gap-free p95 | Audio s/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 48 | 0.59 s | 0.59 s | 0.73 s | 12.80 |
| 4 | 24 | 0.47 s | 0.51 s | 0.63 s | 12.57 |
| 8 | 48 | 0.87 s | 0.87 s | 1.12 s | 17.08 |
| 8 | 24 | 0.67 s | 0.81 s | 1.09 s | 17.44 |
| 16 | 48 | 1.15 s | 1.30 s | 1.97 s | 20.46 |
| 16 | 24 | 0.99 s | 1.40 s | 2.29 s | 20.12 |

## How much comes from waveform batching?

The two servers differ in many ways. To separate two decisions, we
ran four more Flash Exec configurations on the **same H100 as the
server comparison**. The Thinker and Talker could batch up to 16
requests throughout. We changed only the request dependency and the
number of requests the renderer could process together.

| Schedule at 16 clients | Waveform rows | First PCM | Gap-free p95 | Full | Audio s/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Serial | One | 2.25 s | 3.98 s | 4.26 s | 17.53 |
| Overlap | One | 1.48 s | 2.92 s | 4.18 s | 17.67 |
| Serial | Batched | 2.04 s | 3.37 s | 3.57 s | 20.23 |
| Overlap | Batched | 1.11 s | 2.07 s | 3.28 s | 20.15 |

**Change the dependency.** With the renderer allowed to batch,
switching the [sender graph](../../src/models/qwen25_omni/pipeline.hpp)
from `serial` to `overlap` cut median time to first PCM by **46%**
and p95 gap-free start by **39%**. Audio throughput moved by less
than 0.5%. Even a renderer handling one request per replay could
start **0.77 seconds** sooner when it could consume partial results.

**Change the batch limit.** Keeping `overlap` and allowing several
requests per replay raised throughput by **14%** at 16 clients.
The renderer delivered 90 audio chunks with 39 replays, compared
with 73 chunks and 73 replays at a limit of one. At four clients
throughput barely changed, from 12.82 to 12.83. See the
[replay counts at every load](servers/README.md#waveform-batching-and-dependencies).

Even with the one-row limit, Flash Exec uses different kernels,
window sizes and stage scheduling from vLLM-Omni. This control
measures the effect of batching within Flash Exec. It cannot predict
how the other server would perform with a different renderer.

## Does one graph for all nine steps help?

This second series used another H100. It held the decoder, window
sizes, streams and sender graph fixed. Only the [diffusion graph
layout](../../docs/omni.md#put-an-entire-window-in-one-graph) changed.

| Clients | One step per replay | Conditional loop | Unrolled window |
| ---: | ---: | ---: | ---: |
| 4 | 12.88 | 12.73 | 12.70 |
| 8 | 17.34 | 17.22 | 16.89 |
| 16 | 20.62 | 20.27 | 20.83 |

Values are seconds of audio per wall second. The unrolled window
led by 1% at 16 clients and trailed at four and eight. No clients
cancelled in this test. When every row of a shared window stops,
the per-step version can stop at the next host boundary and the
conditional graph can stop on device. The unrolled graph runs to
completion. See the [cancellation experiment](../omni-graphs-20261215/README.md)
for the difference in work after stop.

## Reproduce

Use the [concurrent server setup](load.md#reproduce) for the
Qwen2.5-Omni-3B snapshot, spoken question, ASR model and vLLM-Omni
0.34.0 YAML with `async_chunk: false` and limits 16/16/1. Build the
[CUDA backend](../../docs/omni.md#put-an-entire-window-in-one-graph)
for the H100. We used the [direct KV build](https://github.com/npuichigo/flash-exec/commit/e4b17cd)
with the [benchmark switches](https://github.com/npuichigo/flash-exec/commit/3ad2ece).
All Flash Exec runs used [split BF16 diffusion projections and
the CUDA vocoder](waveform.md#how-much-do-the-kernels-help).

Start a fresh server for each Flash Exec run. Use `sdpa`, `cuda` and
`early` for the three server configurations. In the second series
use `step`, `conditional` and `window`. For the waveform batching
control, use the [row limit option](https://github.com/npuichigo/flash-exec/commit/319a153)
with `one-serial`, `one-overlap`, `many-serial` and `many-overlap`.

```bash
profile=cuda
pass=1
name="$profile-$pass"
backend=cuda
first=48
graph=step
limits=()
case "$profile" in
  one-*) limits+=(--waveform-max-batch 1) ;;
  sdpa) backend=sdpa ;;
  early) first=24 ;;
  conditional|window) graph="$profile" ;;
esac
python -u benchmarks/speech/loopback.py omni --snapshot "$omni" --port 19635 \
  --max-batch 16 "${limits[@]}" --replay-streams 3 --waveform-log "$name.csv" \
  --decode-attention "$backend" --first-window "$first" --window 96 \
  --diffusion "$graph" --waveform-batch-budget 384 \
  --wider-windows 144 192 240 288 336 --dit-projection split-bf16 \
  --vocoder-activation cuda >"$name.server" 2>&1
```

Use the same `profile`, `pass` and `name` in the client shell. For the
vLLM-Omni server set `profile=vllm`, `name="vllm-$pass"` and use
the port in the linked setup. Stop each Flash Exec server after its
client run to close the replay log.

```bash
port=19635
args=(--schedule overlap)
if [[ "$profile" == *-serial ]]; then args=(--schedule serial); fi
if [[ "$profile" == vllm ]]; then
  port=19633
  args=()
fi
python benchmarks/speech/continuous.py omni --output "$name" --port "$port" \
  --question "$question" --clients 4 8 16 --repeat 8 "${args[@]}"
python benchmarks/speech/transcribe.py --asr "$asr" "$name"
python results/speech-20261215/servers.py --extract "$name" --case "$profile" \
  --pass-number "$pass" --directory build/export
```

The server series ran `sdpa, cuda, early`, then all three passes
on one vLLM-Omni process, then `early, sdpa, cuda` and finally
`cuda, early, sdpa`. The graph series ran `conditional, window, step`,
then `window, step, conditional` and finally `step, conditional, window`.

The waveform batching control ran on the first GPU after the server
series. Run the four profiles in this order for each pass.

| Pass | Process order |
| ---: | --- |
| 1 | one-serial, one-overlap, many-serial, many-overlap |
| 2 | many-overlap, many-serial, one-overlap, one-serial |
| 3 | many-serial, one-serial, many-overlap, one-overlap |

Each level warmed up once per client, staggered starts by 30 ms
and refilled as clients finished. Measured wall time includes the
stagger and drain. The [playback calculations](../../benchmarks/speech/metrics.py)
use the time and byte count of each audio delivery including leading
silence. We report medians of three pass statistics. Each p95 uses the
23rd of 24 replies and can vary between runs.

Across the three series **all 2,376 measured replies** contained the
expected word in the generated text and in a Whisper transcript.
The same three prompts repeated eight times per load. One asked for
the capital of France and two combined a spoken question with a red
or blue image. Keyword checks have limited coverage of speech quality
and general accuracy.

Run `python3 results/speech-20261215/servers.py --check` offline to
check the published request, batch and replay logs against the tables.
