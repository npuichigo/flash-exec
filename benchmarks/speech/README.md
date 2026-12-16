# Measure speech at the client

Time [one request at a time](client.py) or [staggered concurrent
clients](continuous.py) on persistent HTTP/1.1 connections. Both clients
work with an existing server. The optional [loopback adapter](loopback.py)
exposes one Flash Exec session or a shared batcher for these fixed
workloads. It binds to `127.0.0.1` for local benchmarking only.

See [the concurrent H100 runs](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/load.md)
for client and server settings, timing distributions and checks on
the audio that reached each client.

## Qwen3-TTS

Build the [CUDA or PyTorch backend](../../docs/tts.md) and set
`PYTHONPATH` as in that guide. Set `tts` to a local
`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` snapshot. Start the adapter in
the corresponding environment.

```sh
python benchmarks/speech/loopback.py tts --snapshot "$tts" --backend cuda
```

In a second terminal, use Python 3.10+ for the PCM client. Run from
the repository root. Each call creates a new directory with
`runs.jsonl` and one 24 kHz WAV per measured reply.

```sh
python benchmarks/speech/client.py tts --port 19634 --output build/speech/stream
python benchmarks/speech/client.py tts --port 19634 --paired --output build/speech/pairs
```

The [three texts](workloads.py) have 6, 12 and 30 words. The client
warms each once, then sends all three in order for ten rounds using
seeds 42 through 51. Each request includes the complete English text,
Ryan, CustomVoice, a budget of 256 tokens and streaming PCM16. Use
`--repeat 1` for a quick check.

At the 256-frame limit Flash Exec sends the remaining PCM and completes
the chunked response. The HTTP trailer `X-Flash-Exec-Finish-Reason` is
`length` for truncated speech or `eos` for a natural end. The server logs
`truncated` for each reply. Python's `http.client` discards trailers, so
the load client counts `at_frame_limit` by PCM length. This includes EOS
on the last permitted frame. Report that count alongside throughput.
Older measurements counted a disconnect at the limit as a failed request.

* `--paired` asks the same Flash Exec session to run each prompt and
  seed twice. A header selects overlap or serial delivery. The order
  reverses each round, including both schedules during warmup.
  Compare the output hashes as well as the times.
* For SGLang-Omni, use the first client command with its port. For
  vLLM-Omni, add `--vllm` to request raw audio and condition on the
  complete text. Use a fresh output directory for each server.

## Qwen2.5-Omni

Build the [Omni adapter](../../docs/omni.md#run-a-spoken-reply). Set
`omni` to a local snapshot. Use the same Python dependencies on the
client for image and WAV handling. Set `question` to a 16 kHz mono WAV
of “What color is the image? Answer in one complete sentence.”

```sh
python benchmarks/speech/loopback.py omni --snapshot "$omni"
```

In the client terminal run the following command. For vLLM-Omni use
its port and another directory.

```sh
python benchmarks/speech/client.py omni --port 19635 --question "$question" \
  --output build/speech/omni
```

The [request builder](workloads.py) sends a text question about Paris
and a spoken question about red and blue squares. The client warms up
with Paris and blue, then repeats all three cases six times. It records
text and audio from the same streamed response.

## Isolate stream placement

Use [placement.py](placement.py) for the in-process, single-request
control. The [reproduction guide](https://github.com/npuichigo/flash-exec/blob/main/results/speech-20261215/placement.md#reproduce)
crosses the sender schedule with the CUDA replay stream count.
The script uses one session per model and saves timings and a sample
WAV from every combination.

## Continuous arrivals

Launch one adapter at a time. Set `--max-batch` to reserve that many
live request slots. Each connection submits individual prompts to the
same service. The C++ scheduler chooses compatible rows separately on
each stream. Eight slots can serve sixteen concurrent clients. At most
eight requests occupy slots, with the rest waiting for admission. The
adapter uses blocking sockets on CPU workers, so use a local client
that reads continuously. To change only the dependencies, run the
client with `--schedule serial` or `--schedule overlap` (default on
Flash Exec). Omni also supports `--schedule text-first`. This sets
the per-request `X-Flash-Exec-Schedule` header and checks that the
adapter acknowledges it. Omit the flag when measuring other servers.

```sh
python benchmarks/speech/loopback.py tts --snapshot "$tts" --backend cuda --max-batch 8
python benchmarks/speech/loopback.py omni --snapshot "$omni" --max-batch 4
```

**Mix prompts with live frames.** Add `--mix-prompts` to the TTS
server above to let new prompts share the main Talker forward with
requests that are already speaking. Keep the client workload and
slot count fixed. Check [both playback delay and throughput](../../docs/tts.md#mix-prompts-with-live-frames).
The server records the policy in its completion log.

For a [playback deadline](../../docs/tts.md#schedule-around-playback)
comparison, start the TTS server with `--chunk 16`. Repeat with
`--chunk 16 --playback-reserve-ms 20` and the same `--max-batch`,
workload and seeds. The adapter always starts with one 80 ms frame.
Its default refill is four frames. With the reserve enabled the
server can send extra one-frame refills when the buffer runs low.
Compare `first_ms`, the fraction of completed replies with
`continuous_ms > first_ms`, failed requests and audio seconds per
second. The server's `chunks` counts deliveries. One delivery may
take several HTTP reads at the client.

**Change placement and dependencies independently.** The server's
`--replay-streams` selects where captured GPU work runs. With one
stream, ready batches from different stages interleave in launch
order. The default gives every stage its own stream, two for TTS and
three for Omni. With two Omni streams, the Thinker and Talker share
one and Token2Wav uses the other. The server logs the count for each
completion. The same option works without `--max-batch`.

The client's `--schedule` sets the dependency for each request.
`overlap` starts a consumer when enough input is ready. `serial`
waits for the previous stage to finish. Omni also accepts `text-first`
to finish the text, then overlap the Talker and renderer. For example,
run the Omni server above with `--replay-streams 2` and compare
`--schedule overlap` with `--schedule text-first` on the same server.
The client checks the schedule echoed by Flash Exec. Leave this
option unset when running against a peer server.

For Omni, add `--waveform-batch-budget 384` to limit each waveform replay
to 384 speech codes, including context and padded lanes. This can
[bound the audio work](../../docs/omni.md#continuous-batching) independently
of the number of requests decoding tokens.
Use `--max-batch 16 --waveform-max-batch 1` to keep 16 slots while
rendering one request at a time. If you also set a code budget, each
replay respects both limits.

By default the first window covers 48 codes and later windows cover 96.
Set `--first-window 24 --window 96` to test an earlier first delivery.
Add `--wider-windows 192 288` to let the renderer process a longer
prefix when the Talker has already produced it. The first delivery
still uses the first window. Every width must fit the replay budget.

**Choose a diffusion graph.** Try the three [capture modes](../../docs/omni.md#put-an-entire-window-in-one-graph)
with identical inputs and window sizes. The default `--diffusion step`
returns control after each RK4 step. With `--diffusion conditional`,
one CUDA graph loops while work remains and can observe a stop flag.
It requires the CUDA 12.8 build. With `--diffusion window`, a single
unrolled graph always finishes the window. All three modes support
continuous batching. The server records the mode and both window
widths with each completed response.

```sh
python benchmarks/speech/loopback.py omni --snapshot "$omni" --max-batch 16 \
  --first-window 24 --window 96 --wider-windows 144 192 240 288 336 \
  --waveform-batch-budget 384 --diffusion conditional
```

Measure both the time to first PCM and the earliest start without
later gaps. A short first chunk can arrive sooner but cover less of
the wait for the next one.

With a CUDA 12.8 build, `--dit-projection split-bf16` selects the
[optimized diffusion blocks](../../docs/omni.md). Add
`--vocoder-activation cuda` to fuse resampling and SnakeBeta in the
vocoder. For a batched server, `--decode-attention cuda` lets the
Thinker and Talker [read directly from KV slots](../../docs/omni.md#continuous-batching)
during decode. The default is `sdpa`. Each option works independently.
Keep all three flags fixed when comparing batching or stream placement.

To count the work in those graphs, add `--waveform-log replays.csv`
and stop the server with Ctrl+C after the sweep. The new file records
one row per waveform replay, including warmups. Multiply `width` by
`rows` for real requests or by `lanes` to include padding. The trace
uses a Python callback on the worker. Enable it on both sides of a
comparison or leave it off for both.

Run the matching client from another terminal. For TTS on vLLM-Omni,
add `--vllm`. Use a different output directory for each configuration.

```sh
python benchmarks/speech/continuous.py tts --port 19634 --clients 1 4 8 16 \
  --output build/speech/load-tts
python benchmarks/speech/continuous.py omni --port 19635 --clients 1 2 4 8 \
  --question "$question" --output build/speech/load-omni
```

Each client has one outstanding request. The first requests start
`--stagger-ms` apart (5 ms for TTS, 30 ms for Omni). Whichever client
finishes takes the next prompt immediately. Each level warms all three
prompts and runs at least one warmup per client. It then measures
`3 × --repeat` requests in total (48 for TTS, 24 for Omni by default).
Every level uses the same prompt mix. The client checks
the expected city or color in each Omni response and saves WAVs and
timings for the [same transcript check](#verify-the-output).

The TTS load client omits the request seed by default. This matters
when measuring batching. The [vLLM-Omni 0.34.0 speech scheduler](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/core/sched/seeded_isolation.py) gives an
explicitly seeded request exclusive use of the autoregressive batch.
Use `--seeded` to study that policy separately. It sends seeds starting
at 42, increasing once per group of three prompts. The Flash Exec
adapter draws fresh samples when no seed is supplied. Its batched path
can change the sampled codes with batch shape even for a fixed seed.
The [single-client comparison](#qwen3-tts) still supplies paired seeds.

The client prints one JSON summary per level with medians and
nearest-rank p95s. Throughput uses the interval from the first timed
POST to the last response end. It includes startup stagger, server
queueing, client work between requests and the final drain. Connections
are opened before the first POST and WAVs are written after the drain.
The `start_ms` field in each record is relative to the common start
of that level.

The client logs warmups separately in `warmup.jsonl` without saving
their audio. It stops early if every warmup in a level fails. Otherwise
it measures that level and reports `warmup_failures` separately. During
measurement it records failed requests once in `runs.jsonl`, closes the
affected connection and continues with the next prompt. Only successful
replies count toward latency percentiles, completions and audio seconds.
All attempts count toward elapsed time. A failed request has an
`error` field and no WAV. The
client exits with a nonzero status if any warmup or measured request failed.

### What happens at the frame limit?

On one H100 we replayed the same 768 seeded requests on each side of
[the truncation change](https://github.com/npuichigo/flash-exec/pull/173).
We used the native CUDA server with `--max-batch 64`, separate prompts,
one frame in the first chunk and four in later chunks. Each run had
64 warmups, excluded below.

| Revision | HTTP responses completed | Incomplete reads | Truncated responses delivered |
| --- | ---: | ---: | ---: |
| `12375f5` | 764 | 4 | 0 |
| `fed15d3` | 768 | 0 | 4 |

The same four measured requests (indices 41, 101, 230 and 738) reached
the cap. The new server delivered 20.48 seconds of PCM for each and
reported `truncated`. The client received the final HTTP chunk in each
case. The utterances can still end mid-sentence. A fifth truncated
response occurred during warmup on the new server.

To repeat the check, rebuild the native library and Python adapter
together at each revision. Use the [continuous arrivals](#continuous-arrivals)
TTS server command with 64 slots and a fresh output directory per run.

```sh
python benchmarks/speech/continuous.py tts --port 19634 \
  --clients 64 --seeded --repeat 256 --output build/speech/limit
```

## Understand the clocks

Times start before the POST and exclude input construction. For TTS
the client timestamps each raw HTTP read. For Omni it timestamps
each parsed text or audio delta before base64 decoding. Wall time
ends at the end of the HTTP response. The concurrent throughput interval
includes [client processing](metrics.py) between requests. Both clients
exclude saving WAVs and running speech recognition from the timings.

| Field | Meaning |
| --- | --- |
| `first_ms` | First audio data at the client, including silence |
| `continuous_ms` | Earliest possible playback start with no subsequent starvation |
| `lead_ms` | Silence before the first 10 ms block at or above −40 dBFS RMS |
| `active_ms` | Arrival of the last byte needed to detect that block |
| `wall_ms` | Whole HTTP request including response delivery |
| `seconds` | Duration of the returned audio |
| `rtf` | Wall time divided by returned audio duration, in the same units |

For each arrival subtract the duration of complete samples already
received. The maximum of these differences is `continuous_ms`. This
is a retrospective lower bound. A player that starts at this instant
and preserves the leading quiet will reach the first active block at
`continuous_ms + lead_ms`. Sound hardware, buffering policy and human
perception can all affect when someone actually hears speech.

## Verify the output

Both clients check for identical PCM across different prompts after the
run. Repeating the same prompt may produce the same recording. The three
distinct prompts in each workload require different spoken answers.
The check exits with a nonzero status on a conflict and retains the
recordings for inspection.

The optional transcript check validates each WAV against its saved
SHA-256 and arrival metrics before running Whisper on the CPU. Set
`asr` to a local `Systran/faster-whisper-base.en` snapshot. The
command writes `checked.jsonl` alongside the original data. For Omni,
it also checks for the expected city or color in each transcript. A
missing word returns a nonzero status after all runs have been saved.
Inspect flagged recordings since transcription itself can make errors.

```sh
python -m pip install numpy scipy faster-whisper==1.2.1
python benchmarks/speech/transcribe.py --asr "$asr" build/speech/stream build/speech/pairs
python tests/test_speech.py
```

The [clock and protocol tests](../../tests/test_speech.py) use only the
Python standard library. They cover late chunks, split samples, quiet
audio, truncated event streams and paired request order.
