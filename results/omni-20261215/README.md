# When can playback begin?

A spoken question about a blue image produced 19 text tokens and
5.34 seconds of speech. On one H100, **starting the waveform decoder
early saved 934 ms to first audio**. Starting the Talker early saved
another 61.5 ms but delayed text completion by 24 ms. The three schedules
used one set of captured CUDA Graphs in Flash Exec.

<picture>
  <source media="(max-width: 640px)" srcset="../../docs/omni-small.svg">
  <img src="../../docs/omni.svg" alt="First audio at 1,660 ms for serial, 726 ms for text-first, and 664 ms for full overlap. The text-first schedule overlaps the two speech stages.">
</picture>

[Run the model](../../docs/omni.md) · [Reproduce the measurements](reproduce.md) · [Summary CSV](summary.csv) · [Default runs](measurements.json) · [Sender implementation](../../src/models/qwen25_omni/pipeline.hpp)

## Replay a measured request

Run this from the repository root with Python 3.10 or newer. Open
`speech.html` locally to switch prompts and schedules. The viewer
uses the first measured round so that each chunk and its arrival time
belong to the same reply. The figure above uses median boundaries.

```sh
python3 results/omni-20261215/view.py -o speech.html
```

The timing replay works offline without a GPU. To hear the replies,
[generate the audio locally](reproduce.md#hear-the-reply).

## How much does each dependency cost?

* **Serial** uses `let_value` twice. Each stage waits for the previous
  one to finish.
* **Text-first** finishes the Thinker, then starts the Talker and
  Token2Wav together with `when_all`. The latter waits for enough codes
  to synthesize one window.
* **Overlap** starts all three with `when_all`. The Talker can use the
  first reply hidden state as soon as it exists. It continues to wait
  for each required state until the Thinker finishes.

Each number below is a median of six replays, in milliseconds. Each
prompt ran once in each of the six possible schedule orders. The two
image cases used the same spoken question and a solid 224 × 224 image.
The text case asked for the capital of France.

| Input | Schedule | Text done | First audio | Last audio | Prepare + replay |
| --- | --- | ---: | ---: | ---: | ---: |
| Red + speech | Serial | 97 | 1,190 | 2,346 | 2,397 |
| | Text-first | 96 | 683 | 1,961 | 2,021 |
| | Overlap | 112 | 643 | 1,923 | 1,973 |
| Blue + speech | Serial | 135 | 1,660 | 3,582 | 3,638 |
| | Text-first | 136 | 726 | 2,905 | 2,958 |
| | Overlap | 160 | 664 | 2,842 | 2,894 |
| Paris text | Serial | 162 | 1,865 | 4,175 | 4,176 |
| | Text-first | 162 | 751 | 3,371 | 3,373 |
| | Overlap | 191 | 677 | 3,292 | 3,293 |

The replay clock starts at native submission with the prompt prepared.
Text ends when the Thinker returns the stop token. First audio is the
first chunk ready for delivery. Last audio includes all callbacks and
the final join. The final column starts before `Session.prepare`, so
it includes media encoding and padding. All columns exclude loading,
tokenization, media preprocessing, graph capture, HTTP and actual audio
device playback. Each column is aggregated independently.

On blue, text-first accounts for **94%** of the reduction from serial to
overlap in time to first audio. The first token still arrived in about
9 ms in all three schedules. The Talker itself took longer to finish
when it shared the GPU with synthesis. Its last code arrived at 1,359 ms
in serial and 1,814 ms with overlap. The complete reply still reached
the client 740 ms sooner with overlap.

## The first chunk can be too short

For the blue question we varied the first window and held subsequent
windows at 96 codes. Each setting used a separate capture. These are
the six full-overlap replays per setting. Lead is the audio remaining
when a later chunk arrives, assuming immediate playback at 24 kHz.
A negative value means playback would have run out.

| First window | First chunk duration | First audio | Worst lead | Replies with a gap | Earliest continuous start | Last audio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [24 codes](start24.json) | 320 ms | 509 ms | −274 ms | 6/6 | 779 ms | 2,780 ms |
| [48 codes](measurements.json) | 680 ms | 664 ms | +155 ms | 0/6 | 665 ms | 2,842 ms |
| [96 codes](start96.json) | 1,400 ms | 1,001 ms | +916 ms | 0/6 | 1,001 ms | 2,680 ms |

For each reply, [the report](report.py) compares every callback time
with the duration already received. It adds the largest deficit to
the first callback time to estimate the earliest continuous start.
The table gives the median of that estimate and the worst lead across
the six runs. These use Python callback timestamps. First audio comes
from the native timer just before the callback.

We chose 48 codes for live playback. For a file that needs to be
complete before use, 96 finished sooner. The gap calculation assumes
an ideal player with no device or network jitter.

## Which kernels actually ran together?

A stage can be alive while waiting for input. To check actual GPU
concurrency, we profiled one more blue round with Nsight Systems.
[The analysis](kernels.py) merges the intervals of CUDA Graph kernels
on each stream and intersects the resulting timelines. Every schedule
launched 35,100 Thinker, 329,909 Talker and 255,297 Token2Wav kernels.

| Schedule | Thinker and Talker active | Talker and Token2Wav active |
| --- | ---: | ---: |
| Serial | 0 ms | 0 ms |
| Text-first | 0 ms | 874 ms |
| Overlap | 66 ms | 903 ms |

The trace excludes copies and prompt preparation. Node tracing perturbs
timing, so these intersections show concurrency and cannot be read as
latency savings. The profiled runs are separate from the table above.
[Kernel totals](kernels.json) · [Profiled replays](profile.json)

## What does awaiting one diffusion step buy?

We forced the speech budget to run out just after the first render
started. The [previous implementation](https://github.com/npuichigo/flash-exec/blob/eacdf2b82eb32fdf4ae13a2839c77a2e0412909a/src/models/qwen25_omni/cuda.cpp)
queued nine diffusion passes before returning to the progress loop.
[Awaiting each step](../../src/models/qwen25_omni/pipeline.hpp) lets
the owner advance the Talker and observe failure between passes.

| Window and speech limit | Submission | Diffusion steps run | Time to error | Submitting thread CPU |
| --- | --- | ---: | ---: | ---: |
| 48 and 50 | Queue the whole window | 9 | 562 ms | 5.6 ms |
| | Await each step | 1 | 294 ms | 5.1 ms |
| 24 and 26 | Queue the whole window | 9 | 448 ms | 225.5 ms |
| | Await each step | 1 | 214 ms | 6.9 ms |

Each row reports six runs in alternating pairs on the same captured
graphs. Neither policy returned a partial chunk. The small window
also exposed host time spent resubmitting a busy graph. Per-step waits
add completion callbacks to successful replies. These error-path
measurements apply to the forced budget failure.
[All pairs](cancel.json) · [Replay the comparison](cancel.py)

## Scope and checks

All 90 timed runs across the three window settings returned the expected
color or city in the decoded text and in a separate CPU Whisper
transcription of the audio. For each input, both the text and the digest
of the speech codes agreed across schedules. The experiment allows waveform
differences. Matching a keyword in three short answers is a functional
check and says little about voice quality or general accuracy.

This is one request at a time, one model, one H100 per run. The tests
compare dependencies inside Flash Exec. They establish what changing
the schedule did here. They do not measure stdexec against another
runtime or compare serving engines.
