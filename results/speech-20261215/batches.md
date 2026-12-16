# Streaming Qwen3-TTS with 8 to 64 clients

At **64 clients**, Flash Exec and vLLM-Omni produced nearly the same
amount of audio per second. The difference was when playback could
start. The p95 delay for uninterrupted playback was **26 ms** for
Flash Exec, **164 ms** for vLLM-Omni and **369 ms** for SGLang-Omni.

[Tables, arrival times and transcripts](batches/README.md) · [Reproduce](#reproduce) · [Earlier runs at 1–32 clients](load.md)
· [Longer runs with prompt mixing](sustained.md)

<picture>
  <source media="(max-width: 640px)" srcset="../../docs/speech-batches-small.svg">
  <img src="../../docs/speech-batches.svg" alt="At 64 clients Flash Exec CUDA, vLLM-Omni and SGLang-Omni delivered 483, 484 and 227 seconds of audio per wall second. Their p95 delays for gap-free playback were 26, 164 and 369 milliseconds.">
</picture>

Each point is the median of three passes of 192 requests each. All
servers used the same H100 80 GB and the same 0.6B CustomVoice model.
We sent the [same three texts](../../benchmarks/speech/workloads.py)
with 6, 12 and 30 words, using Ryan in English and streaming mono PCM16
at 24 kHz. Each request included the whole text and a 256-frame cap.
Audio seconds per wall second includes the initial stagger and the time
it takes the last requests to finish. The 64-client passes ranged from
460 to 524 for Flash Exec and from 456 to 516 for vLLM-Omni. The
1.47 difference between the medians is small compared with that spread.

## What would a listener hear?

| Server at 64 clients | Completed | First PCM | Gap-free | Audible | Last byte | Would stall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flash Exec CUDA | 569/576 | 17 ms | 17 ms | 456 ms | 492 ms | 0 |
| vLLM-Omni | 576/576 | 25 ms | 145 ms | 586 ms | 521 ms | 576 |
| SGLang-Omni | 576/576 | 42 ms | 44 ms | 488 ms | 1,374 ms | 95 |

Times in this table are medians of per-pass medians. Counts are totals.
A reply would stall if the player started with the first PCM bytes and
ever ran out before the next delivery. For each response we replay the
arrival times to find the earliest start that avoids all such gaps.
An actual player has to choose a buffer without seeing the future.

**Audible** adds the leading quiet in each waveform before taking the
median. The threshold is one 10 ms block at −40 dBFS RMS. SGLang-Omni
was fastest to audible speech at eight clients with **392 ms**, followed
by Flash Exec at **450 ms** and vLLM-Omni at **480 ms**. A low
first-byte time alone cannot tell a listener when speech starts.
[Clock definitions](../../benchmarks/speech/README.md#understand-the-clocks)

## What ran together?

Flash Exec used 64 live slots with the Talker and codec running on
separate CUDA streams. At 64 clients the largest Talker batch had
64 requests. The largest codec batch had 24. The Talker shared 99.48%
of its steps with at least one other request and the codec shared
97.08%. Each request contributes one observation each time it joins
a batch. The counters exclude padding and failed replies.

The [sender control](load.md#change-the-dependency) tests when the
codec starts, keeping the same kernels. Here we compare entire servers,
including their HTTP paths, sampling, CUDA kernels and buffering.
The vLLM-Omni fused preset has first-audio priority and a limit of
128 sequences. SGLang-Omni used the 0.6B CustomVoice preset with
CuTeDSL and a limit of 64 running requests. The client counts are
the same across servers. Internal batch sizes can differ.

We also repeated the original 32-slot workload with 96 attempts per
point after changing [vocoder projections](https://github.com/npuichigo/flash-exec/pull/110)
and [Talker normalization](https://github.com/npuichigo/flash-exec/pull/111).
At 32 clients the earlier run produced **232.70** audio s/s and the
[new run](batches/README.md#flash-exec-cuda-with-the-earlier-load-settings)
produced **292.79**. These are separate, unseeded runs. The **354.68**
in the chart also uses a longer test and 64 slots.

## Completion and transcripts

| Server | HTTP completions | Completed at 20.48 s | Exact transcripts | Word edits / words |
| --- | ---: | ---: | ---: | ---: |
| Flash Exec CUDA | 2,862/2,880 | 0 | 2,706 | 239 / 45,630 |
| vLLM-Omni | 2,880/2,880 | 7 | 2,688 | 339 / 46,080 |
| SGLang-Omni | 2,880/2,880 | 9 | 2,711 | 361 / 46,080 |

All 18 Flash Exec failures reached the 256-frame budget before EOS.
The server ended those streams with an error and the client recorded
`IncompleteRead`. Elapsed time includes failures. Audio throughput,
latency and transcripts use complete HTTP responses only. We counted
full-length peer responses as returned, even at the 20.48-second limit.
An HTTP success does not establish that the model reached EOS.
Whisper transcripts check word content on three recurring prompts.
They cannot establish naturalness or voice quality.

These runs predate [graceful truncation](../../benchmarks/speech/README.md#what-happens-at-the-frame-limit).
The current server delivers the remaining audio and reports truncation.

## Reproduce

Use [the same snapshots and server environments](reproduce.md#environment).
The native build includes [7332c68](https://github.com/npuichigo/flash-exec/commit/7332c68).
Start each server in a fresh process. Use the [vLLM-Omni priority preset](reproduce.md#vllm-omni-servers)
and [SGLang-Omni CuTeDSL configuration](reproduce.md#sglang-omni-servers).
For Flash Exec, capture the server log in a new file for each pass.

```sh
pass=1
study=results/speech-20261215
python -u "$bench/loopback.py" tts --snapshot "$tts" --backend cuda \
  --max-batch 64 > "$runs/flash-$pass.log" 2>&1
```

For the three passes use the orders Flash Exec / vLLM / SGLang,
vLLM / SGLang / Flash Exec, and SGLang / Flash Exec / vLLM. Run only
the client for the active server. Set `pass` in both terminals.
Use a new directory for each pass.
The [client](../../benchmarks/speech/continuous.py) staggers each
connection's first request by 5 ms and refills on completion. Warm
each level with one request per client. Each measured level repeats
the three texts 64 times without an explicit seed.

```sh
run_speech_level() {
  stack=$1
  port=$2
  shift 2
  python "$bench/continuous.py" tts --port "$port" --clients 8 16 32 48 64 \
    --repeat 64 --output "$runs/$stack-$pass" "$@"
}
run_speech_level flash 19634
run_speech_level vllm 19631 --vllm
run_speech_level sglang 19632
```

The client saves failures and exits nonzero if a warmup or measured
request fails. Inspect the logs and retain all attempts. One Flash Exec
warmup also hit the limit in pass one. Transcribe each run with
[Whisper on CPU](reproduce.md#run-clients-and-verify-the-audio) and pack the results. With
`asr`, `bench` and `runs` set as in the reproduction guide, use a
fresh checkout or output path when rebuilding the tables.

```sh
study=results/speech-20261215
for pass in 1 2 3; do
  for stack in flash vllm sglang; do
    run=$stack-$pass
    python "$bench/transcribe.py" --asr "$asr" "$runs/$run"
    set --
    case "$stack" in
      flash) set -- --server "$runs/$run.log" --slots 64 ;;
      vllm) set -- --vllm ;;
    esac
    python "$study/load_records.py" "$runs/$run" "$study/batches/$run.csv" \
      --clients 8 16 32 48 64 --attempts 192 "$@"
  done
done
```

To reproduce the separate 32-slot check, use the [earlier settings](load.md)
and name the file `flash-32.csv`. To verify the published measurements,
run `python results/speech-20261215/high_load.py --check` and
`python results/speech-20261215/load_figure.py --check`. Both use only
the Python standard library.
