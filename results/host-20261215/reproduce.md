# Reproduce the host CPU comparison

## Check the measurements on a CPU

Use Python 3.10 or newer from the repository root. These checks need
only the standard library. They rebuild the tables from the launch
reports and per-question grades. The summary checks the model, prompts,
generation settings, process counters and resolved scheduler settings
against the [launch plan](plan.py).

```sh
r=results/host-20261215
python3 "$r/plan.py" | head
python3 "$r/summary.py" | diff -u "$r/summary.csv" -
python3 "$r/summary.py" --processes | diff -u "$r/processes.csv" -
python3 "$r/summary.py" --sensitivity
python3 "$r/contrasts.py" | diff -u "$r/contrasts.csv" -
python3 "$r/figure.py" --out build/figures
cmp docs/host.svg build/figures/host.svg
cmp docs/host-small.svg build/figures/host-small.svg
```

The [figure generator](figure.py) reads the launch reports directly.
Bars show pooled rates, with whiskers at the smallest and largest
four-pass launch values. Each launch used one GPU.

Each row of [outcomes.tsv](outcomes.tsv) identifies a launch and a
zero-based pass. The 1,319 symbols in `strict` follow test-file order.
A plus marks a correct answer, a minus a wrong answer and a dot an
answer without a valid final number. All three count toward the total.
`distinct_times` sums distinct output timestamps **within** each reply.
Two deliveries in the same microsecond can count as one. This measures
the granularity visible to the client.

The optional raw archive, `flash-exec-host-20261215.zip`, holds the
generated IDs and their delivery timestamps. Set `RAW` to the extracted
`reports` directory. Set `MODEL` to the local Qwen3-0.6B tokenizer directory and
`data` to the [pinned GSM8K test split](../serving-20261214/reproduce.md#check-the-results-on-a-cpu).
Use the Flash Exec Python environment described below. The verifier
decodes and grades the saved IDs, then checks stops, timestamps,
completion hashes, per-question grades and summary metrics.

```sh
(cd "$RAW/.." && sha256sum -c SHA256SUMS)
python results/serving-20261214/rescore.py --reference results/host-20261215 \
  "$RAW" "$data" qwen3-0.6b "$MODEL"
cmp results/host-20261215/extra/short-monitor.json "$RAW/../extra/short-monitor.json"
python tools/math_sweep.py vllm --rescore --model "$MODEL" --data "$data" \
  --context 2048 --max-tokens 512 --limit 1319 --out "$RAW/../extra/short-monitor.json"
```

## Run one case

We used the [Qwen3-0.6B checkpoint, BF16 export and Python environments](../serving-20261214/reproduce.md#models-and-environment)
from the earlier serving study. Flash Exec used the
[Hopper build](../../cmake/README.md#cuda-and-real-model-checks)
from [0ca9740](https://github.com/npuichigo/flash-exec/commit/0ca9740)
and the [CPU accounting tool](../../tools/host_cpu.py) from
[510b396](https://github.com/npuichigo/flash-exec/commit/510b396).
The library digest identifies this build. A new build may have a
different digest.

Choose a free H100 and physical cores on its socket. Use the environment
for the selected engine with `nvidia-ml-py` installed. Set `MODEL` to the
checkpoint directory and `data` to the test file. For Flash Exec, set
`LIB` to the absolute path of `stream.so` and `WEIGHTS` to the FXQ export.
The following example runs the 50 µs case. Use a fresh output path for
each launch.

```bash
gpu=0
cores=0-15
engine=flash
interval=1
out=build/host/flash-2-50.a1.json
mkdir -p "$(dirname "$out")"
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
opts=()
case "$engine" in
  flash)
    export FLASH_BACKEND=custom FLASH_MMA=0 FLASH_FAST=1 FLASH_GRAPHS=1
    export FLASH_ATTENTION=flashinfer FLASH_KV_TOKENS=131072 FLASH_OPS=sender
    opts=(--weights "$WEIGHTS" --lib "$LIB" --depth 2 --poll-us 50)
    ;;
  vllm)
    grid=$(python3 -c 'print(",".join(map(str,[1,2,4,*range(8,257,8),*range(288,513,32),*range(576,1025,64)])))')
    opts=(--full-graphs --vllm-capture-sizes "$grid")
    ;;
  sglang)
    opts=(--full-graphs --sglang-mixed-chunk --sglang-prefill-slots 64)
    ;;
esac
taskset -c "$cores" python tools/math_sweep.py "$engine" \
  --data "$data" --model "$MODEL" --slots 128 --clients 64 --context 2048 --rows 8192 \
  --warmup 2 --repeat 4 --max-tokens 512 --stream-interval "$interval" \
  --host-cpu --gpu-activity "${opts[@]}" --out "$out"
python tools/compare_serving.py "$out"
```

* **Flash Exec** cases are named `flash-<depth>-<poll_us>`. Set
  `--depth` to 1 or 2. Zero for `--poll-us` yields between checks. A
  positive value requests an interruptible wait after a missed poll.
  New work can wake the worker early, and OS scheduling can delay its return.
* **vLLM 0.34.0** uses 51 prefill capture sizes and its default decode
  sizes. **SGLang 1.0.0** uses mixed chunks and full prefill graphs for
  up to 64 requests. Both use the graph choices from the
  [coverage study](../overhead-20261214/README.md#changing-graph-coverage).
  For `-off` add `--disable-overlap`. Check `scheduler.async_scheduling`
  for vLLM and `scheduler.disable_overlap_schedule` for SGLang in the
  saved report. The flags have opposite polarity.

## Repeat the study

Each engine loads once per launch, warms up twice on 128 questions,
then runs four full passes. Include the first measured pass even if it
encounters new graph shapes. Every client takes the next question as
soon as its previous reply completes. All three use pretokenized prompts,
BF16 greedy decoding, no thinking, no prefix cache and EOS or 512 IDs.
Timing includes prompt processing and continues until the last client
finishes. It excludes loading, tokenization, HTTP, grading and any
cleanup after that final delivery.

| Suite | Allowed physical cores | Stream interval | Controls |
| --- | ---: | ---: | --- |
| `per-token` | 16 | 1 | Flash Exec at two depths and three waits, both baseline schedulers on and off |
| `two-cores` | 2 | 1 | Overlap on, Flash Exec at 0 and 50 µs |
| `interval-8` | 16 | 8 | Same four configurations, first token then groups of eight and a final partial group |

We chose 50 µs for the comparison based on the
[earlier native worker measurements](../async-20261214/lookahead/README.md).
We also measured the default active polling policy and used 500 µs
to stress the dependency on prompt host checks.

Follow `plan.py` in order on each card. Each card has four blocks.
The three suites rotate across blocks. Four launch orders balance the
position of Flash Exec at 0 and 50 µs, vLLM and SGLang. Scheduling
controls stay adjacent and alternate which setting runs first. The
500 µs control follows the main rotation. The two cards ran concurrently
on the same host, with one GPU per launch. An interrupted launcher
retried the two-core 50 µs case on card B in block 1. We used the
complete retry and checked GPU process samples over that launch.
Pilot runs are separate.

On card A in block 2 the GPU process monitor stopped early in the
per-token vLLM run with overlap enabled. The benchmark finished and
we rescored all four passes. We used a fresh launch with uninterrupted
monitoring for the main results. The [first attempt](extra/short-monitor.json)
remains available for the `--sensitivity` check. This substitutes the
four earlier passes and leaves the other seven launches unchanged.

We used two H100 SXM 80 GB GPUs on opposite sockets of a Xeon Platinum
8480+ host with driver 615.71.09. We pinned the client before startup
and checked the process tree at the boundaries of every measured pass.
Card A used CPUs 24–39 or 24–25 and card B used 84–99 or 84–85, one
hardware thread per core. We left other host work and clocks uncontrolled.
An external `nvidia-smi` query every 200 ms saw one compute process per
tested GPU per launch. Shorter activity can escape that check. The
optional raw archive includes the number of observations and maximum
sampling interval per launch in `monitor.csv`.

## Isolate the frame window

The `window` phase uses the same hardware, 16 cores, 64 clients, a
50 µs wait and delivery at every ID. Run it after the three suites
above. The four cases vary the window implementation and depth.
Each card runs all four cases in each of four new blocks. Use one
library per process.

Build the two libraries in a separate tree from a clone that includes
the tested revision. Use the same FlashInfer data directory as the
main build. The
[FIFO control](../async-20261214/window/direct.patch) replaces the
connected operations in the frame window with explicit submission
and polling. Both implementations use the same readback handler and
request and operator senders.

```bash
d=build/host-window
mkdir -p "$d/src"
git archive 0ca9740 | tar -x -C "$d/src"
cmake -S "$d/src" -B "$d/out" -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BACKEND=hopper -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DFLASH_EXEC_BUILD_BENCHMARKS=ON -DFLASH_EXEC_FLASHINFER_ROOT="$FLASHINFER"
for window in sender fifo; do
  if [[ "$window" == fifo ]]; then
    patch --fuzz=0 -d "$d/src" -p1 < results/async-20261214/window/direct.patch
  fi
  cmake --build "$d/out" --target flash_stream -j4
  cp "$d/out/stream.so" "$d/$window.so"
  objcopy --dump-section .nv_fatbin="$d/$window.fatbin" "$d/$window.so" "$d/copy.so"
done
cmp "$d/sender.fatbin" "$d/fifo.fatbin"
```

Use the Flash Exec command above with `LIB` set to the corresponding
library. For example, `fifo-1` uses `fifo.so` with `--depth 1` and
`--poll-us 50`. Keep `FLASH_OPS=sender` in every case. We built both
versions from the same offline source bundle, validated both with
all 36 Hopper tests and verified identical embedded CUDA code. The
SHA-256 of the two `.nv_fatbin` sections was
`612c186ab76196324fe7a9f0c35032a7308f073d0e0f51068e43534111c2765e`.

## Interpret the counters

* **Host CPU work** sums user and system time for the local client
  and its worker processes, including all threads. We walked the workers
  at both boundaries and read [process counters](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html)
  in 10 ms ticks. We included waited-for children and checked that live
  process identities and the union of allowed CPUs were stable. This
  counter covers runtime and IPC work as well as scheduling. Detached
  services and work in unrelated processes are outside its scope.
  `max_extra_ms` is the largest difference between the counter span and
  the timed pass, including allocation of the two client arrays.
* **CPU µs per output token** divides total CPU time by all delivered
  output IDs, including stop tokens. Mean cores divide the same total
  by elapsed seconds. CPU work can overlap GPU work and use several
  cores at once. A lower CPU cost per token is compatible with higher
  average core use if the system produces more tokens per second.
* **Correct answers/s** and **tokens/s** use ratios of totals. The
  latency columns average the per-pass p95s at host delivery. Multiple
  IDs delivered together get the same timestamp. Token gaps therefore
  depend on the streaming interval.
* **GPU activity** uses [NVML GPM](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlGpmEnums.html)
  around the pass and its CPU measurements. It counts any compute or
  graphics activity on the device. The complement includes copies,
  dependencies and host delays. It cannot isolate scheduler overhead.
  We weight the percentages by pass duration. Multiplying the resulting
  fraction by wall time per 64 output tokens gives the estimated time
  with GPU activity. Subtract that estimate from wall time for the rest.
  Both durations include prefill and drain. The 64 tokens can come from
  many requests and do not need to belong to the same GPU step.
* **Wall time per token** divides elapsed time by all output IDs across
  clients. It is the reciprocal of aggregate throughput. It differs
  from the gap between tokens in one response.
* **Paired changes** in [contrasts.csv](contrasts.csv) are
  `100 × (candidate / reference − 1)`. A negative change saves CPU
  work or latency. A positive throughput change means more correct
  answers per second. The [calculation](contrasts.py) keeps the four
  passes of a process together. It draws four matched blocks with
  replacement on each card and enumerates all 65,536 ordered draws.
  The interval uses the 2.5th and 97.5th percentiles of the pooled
  changes. It describes variation across the observed launches on this
  host. It cannot capture different prompts, hardware or long-term
  host load.
