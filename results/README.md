# Flash Exec on one H100

The studies answer different questions. Pick a workload before comparing
the numbers. Each uses a single H100 80 GB. The text serving tests
time local clients with tokenized inputs and exclude HTTP. The speech
studies cover native scheduling and delivery of audio over HTTP.

Start with the [default settings comparison](defaults-20261216/README.md).
It keeps the model path as the only vLLM and SGLang constructor argument
unless the run enables one-token MTP. Older studies sometimes fix the
memory budget, disable prefix caching or vary other engine settings.
Use the revision recorded with each study to replay it. The current
benchmark tools use `--fixed-budgets` to select the earlier profile.

The original default-settings runs used active polling. The
[text worker comparison](progress-20261216/README.md) measures the
current 50 µs wait against that baseline, including process CPU time.

**Hopper prefill correction.** The [default settings](defaults-20261216/README.md),
[planning](planning-20261215/README.md),
[frame controls](frames-20261215/README.md) and [split-page](slices-20261215/README.md)
studies use FlashInfer 0.7.7.
Earlier Qwen3 studies used 0.7.4.
Those headers can produce incorrect prefill results. We retain the
historical data for inspection. Check the study's build revision
and the [matched attention tests](async-20261214/diagnostics/attention.md)
before drawing conclusions about accuracy. Our Qwen3.5 and speech
implementations do not call that provider.

| Question | Workload | What to compare |
| --- | --- | --- |
| [How does the ranking change at 8B?](qwen3-8b-20261216/README.md) | Qwen3-8B BF16, 64 clients with vLLM and SGLang | First pass and repeats, correct answers/s, CPU time, token gaps and paired grades |
| [What does waiting for CUDA cost?](progress-20261216/README.md) | Qwen3 and Qwen3.5 with ordinary decoding and one-token MTP | Active polling vs an interruptible 50 µs wait, CPU time and latency |
| [When does on-demand KV growth help?](kv-growth-20261216/README.md) | Qwen3-0.6B, 64 clients, two fixed KV pool sizes | Admission, first-token delay, token gaps and accuracy under memory pressure |
| [When should a speech coroutine wake up?](playback-20261216/README.md) | Qwen3-TTS at 8–64 clients, 110,592 HTTP attempts | FIFO, a playback reserve, fixed and early refills, priority and mixed prompts |
| [Why do answers change with MTP?](targets-20261216/README.md) | Qwen3.5 with 64 continuously refilled clients on two H100s | Target rows, attention kernel, draft acceptance and question-level score changes |
| [When can a verified token reach the client?](joins-20261216/README.md) | Qwen3.5 MTP with 8 and 64 clients | `when_all` vs two flags, then publishing before vs after the join |
| [How do the engines perform at their defaults?](defaults-20261216/README.md) | Qwen3 and Qwen3.5 at 8–64 clients across 360 GSM8K passes | First timed pass and repeats, strict hits, output rate, latency and CPU use |
| [How long should a prompt wait?](admission-20261215/README.md) | Qwen3.5-0.8B with continuous requests, fixed rates and alternating bursts | First-token, dispatch and completion p95 with immediate, delayed and load-dependent admission |
| [Which thread spends the CPU time?](frames-20261215/threads/README.md) | Qwen3-0.6B with 64 clients, 192 passes | Worker, streaming client and process CPU clocks with 2 and 12 allowed cores |
| [What does the sender window cost?](frames-20261215/README.md) | Qwen3-0.6B with 64 clients, 576 passes | Two frame windows, sender operations, poll intervals, copy streams and graph replay |
| [When does splitting a page help?](slices-20261215/README.md) | Qwen3-0.6B and 1.7B at 1–64 clients | Two decode paths, vLLM and SGLang across five shapes, plus natural stops |
| [When should we plan the next batch?](planning-20261215/README.md) | Three Qwen3 sizes with continuous and timed requests | 427,356 first-token times, frame depth, planning time, worker waits and peer engines |
| [When can 64 listeners start playback?](speech-20261215/batches.md) | Qwen3-TTS with 8–64 clients on three servers | 8,640 attempts, audio throughput, playback delays, errors and transcripts |
| [Can new TTS prompts share a batch with ongoing speech?](speech-20261215/sustained.md) | Qwen3-TTS with 32 and 64 clients | 33,792 attempts, prompt mixing, three vLLM-Omni profiles and SGLang-Omni |
| [How much do fused BF16 projections help?](speech-20261215/projections.md) | Qwen3-TTS on the same 64-slot scheduler | 9,216 HTTP attempts, kernel comparison, time to uninterrupted playback and failure counts |
| [How soon does a complete Omni reply arrive?](speech-20261215/servers.md) | Flash Exec and vLLM-Omni with 4, 8 and 16 clients | 2,376 replies, waveform batching, scheduling, decoder and diffusion graph comparisons |
| [Which schedule works best with direct KV access?](speech-20261215/decode.md) | Qwen2.5-Omni with 4, 8 and 16 clients | 1,944 replies, first audio, uninterrupted playback and throughput |
| [Does overlap need a second CUDA stream?](speech-20261215/streams.md) | Qwen2.5-Omni with 4, 8 and 16 clients | 1,944 replies, three dependency schedules and three stream counts |
| [How much speech should a diffusion replay render?](speech-20261215/waveform.md) | Qwen2.5-Omni with 4, 8 and 16 clients | 1,728 replies, adaptive windows, diffusion and vocoder kernels, vLLM-Omni |
| [How does speech scale with concurrent clients?](speech-20261215/load.md) | TTS with 1–32 clients and Omni with 1–16 | Completed requests, real batch sizes, throughput, first PCM and uninterrupted playback |
| [How soon does speech arrive for one client?](speech-20261215/README.md) | Qwen3-TTS and Qwen2.5-Omni | Serial versus overlapped delivery, native CUDA versus PyTorch, vLLM-Omni and SGLang-Omni |
| [Can one graph stop early?](omni-graphs-20261215/README.md) | Nine diffusion steps and a speech budget | Compute after cancellation, CPU time and delivery in three CUDA Graph layouts |
| [When can playback begin?](omni-20261215/README.md) | Qwen2.5-Omni-3B with spoken, visual and text inputs | Time to first audio, playback gaps, text latency and cancellation |
| [What does streaming cost on the CPU?](host-20261215/README.md) | Qwen3-0.6B, 64 clients, all three schedulers enabled | CPU µs per output token, correct answers/s and the effect of each overlap control |
| [Where does the time go?](overhead-20261214/README.md) | Tuned CUDA Graphs, continuous clients and timed arrivals | Correct answers/s, GPU activity, queueing and first-token latency |
| [Where does Qwen3.5 spend its time?](qwen35-20261215/README.md) | Qwen3.5-0.8B with 8, 32 and 64 clients | Three CUDA changes, six verification schedules and two peer engines |
| [When should a new prompt join the batch?](refill-20261215/README.md) | Qwen3.5-0.8B with 8–64 clients and 110–150 arrivals/s | Admission delay, prompt launches, queueing, CPU time and decode graph reuse |
| [Can verification avoid writing the full recurrent matrix?](recurrent-20261215/README.md) | Qwen3.5-0.8B at 8–64 clients and timed arrivals | Recurrent updates, prompt delay, readback timing and peer settings |
| [Can two verification positions share KV reads?](paired-20261215/README.md) | Qwen3.5-0.8B with 8–64 clients and 25–150 arrivals/s | Paired attention, prompt delay, draft vocabulary, vLLM and SGLang |
| [How does serving scale?](serving-20261214/README.md) | Earlier GSM8K runs, varying load, readback and draft length | Correct answers/s, score range and p95 latency |
| [When does page fusion help?](pages-20261215/README.md) | Qwen3 on three fixed prompt lengths and GSM8K | Grouped attention, rounding and the 256-token page boundary |
| [How does length affect streaming?](fixed-20261214/README.md) | Three Qwen3 sizes, 45 combinations of lengths and concurrency | Output tokens/s and p95 time to first and last token |
| [Where do smaller engines win?](offline-20261214/README.md) | Five engines, batches of eight and mixed batches of 256 | Median time until every reply is complete |
| [Which changes help inside Flash Exec?](async-20261214/README.md) | Paired comparisons of host scheduling, readback, MTP and DiT | Relative costs with specific parts held fixed |

## Explore the data offline

From the repository root, run these commands with Python 3.10 or newer.
The viewers are self-contained HTML files. Open them locally in a browser
with JavaScript enabled. Neither generation nor viewing needs a GPU.

```sh
python3 results/explore.py -o flash-exec-h100.html
python3 results/omni-20261215/view.py -o speech.html
python3 results/async-20261214/timeline/view.py -o readback.html
python3 tools/sender_graph.py results/async-20261214/graph/*.json -o sender-graph.html
```

**When can speech start?** shows the first warm round and its three
sender compositions. Change the prompt, choose a schedule and seek
through the measured chunk deliveries. [Add locally generated speech](omni-20261215/reproduce.md#hear-the-reply)
to hear the effect of changing the first audio window.

**Inference on one GPU** opens on the first timed pass at 64 clients.
Use **More studies** for the earlier comparisons.

- **Engine defaults** opens at `flash-exec-h100.html#defaults`. Change
  the model, client count or pass group. Compare grades question by
  question across engines, cards, repeat passes and Qwen3.5 draft modes.
- **Frame controls** opens at `flash-exec-h100.html#frames`. Compare the
  sender window with a hand-written FIFO, then change the frame depth,
  planning point, copy stream, operator implementation or graph replay.
  The time bars split GPU activity from the rest of the elapsed time.
- **Split pages** opens at `flash-exec-h100.html#slices`. Compare
  throughput, first token, token gaps and completion at five fixed
  lengths. The viewer starts at eight clients and 384 × 128 tokens.
- **GSM8K · archive** shows the earlier 24-pass comparison. Select either
  card for its 12 passes. The agreement panel compares any two passes
  one question at a time.
- **First token** opens at `flash-exec-h100.html#planning`. Move the
  percentile slider to compare the initial 64 requests with the 1,255
  refills. Select timed arrivals to separate dispatch from service.
  The wait selector changes only the Flash Exec worker. Both peers
  retain their original measurements.
- **Prompt grouping** opens at `flash-exec-h100.html#admission`. Select
  either burst trace or its light and busy phases to separate queueing
  from the time between dispatch and the first token.
- **Qwen3.5** compares Flash Exec with vLLM and SGLang at three loads.
  Open `flash-exec-h100.html#hybrid` to start here. **Recurrent update**
  holds attention fixed. **Readback timing** changes when IDs are copied
  and when the worker checks for a stop. **Peer settings** repeats the
  64-client test on another GPU. **Paired attention** and **MTP schedule**
  cover earlier builds. **Qwen3.5 arrivals** separates dispatch from
  first-token latency for both kernel studies.
- **Host CPU** shows client and worker CPU time for a separate 32-pass
  comparison. Open `flash-exec-h100.html#host` to start here. Choose
  **ms / 64 tokens** to compare elapsed time with and without GPU
  activity in the same runs. Change the core count, delivery interval
  or frame depth. **Sender vs FIFO** holds the GPU code fixed.
- **GPU time** breaks down the time to deliver 64 output tokens. Change
  the model or graph coverage to see how much falls outside measured GPU
  activity.
- **Arrivals** separates waiting for a free client slot from the time
  between dispatch and the first token.
- **Lookahead** shows how keeping two frames in flight changes CPU use,
  token gaps and throughput when the worker waits between checks.
- **Original** shows the earlier six-pass check. Choose Flash Exec on both
  sides and passes 1 and 2 on 0.6B to see the score change from 659 to 672.
- **Draft length** compares Qwen3.5 settings. **Qwen + DiT** explores where
  to run a diffusion job alongside eight requests.

The [generator](explore.py) rebuilds the summaries from the checked-in
measurements and rejects stale CSV files.

**Before the CPU sees the token** aligns two [Nsight Systems traces](async-20261214/timeline/README.md).
Pick a frame pair to compare GPU execution with transfer and host
observation. Change the wait, switch process order or jump to a case
where the worker sees the result before the next GPU step begins.

**Inside the sender graph** replays individual host traces. Select a
policy and scrub the timeline to see which dependency holds up the image
branch. The [trace guide](async-20261214/graph/README.md) explains the
nodes. Use the repeated [diffusion runs](async-20261214/diffusion/README.md)
for performance comparisons.

## Recheck a claim

The [README figure](../README.md#h100-results) uses the
[default settings study](defaults-20261216/README.md) at 64 clients.
The [renderer](qwen_figure.py) recomputes the summary from the
reports before drawing first-pass bars and repeat markers. Run
`python3 results/qwen_figure.py --check` to verify both SVGs, or
omit `--check` to regenerate them.

Start with the study's instructions, version information and raw reports.
The [serving grader](serving-20261214/reproduce.md) can recount every
answer from the saved outcomes without model weights. Regenerating
answers or regrading raw token IDs requires the corresponding checkpoint
or tokenizer. The large token archives are separate from this checkout.

A comparison between engines measures all of their differences together.
For the cost of using stdexec in the same engine, compare the
[MTP join](joins-20261216/README.md), [frame window](frames-20261215/README.md)
and [worker clock](frames-20261215/threads/README.md). The separate
[BF16 cuBLAS diagnostic](async-20261214/diagnostics/README.md) remains open.
