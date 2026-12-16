# Reproduce the two MTP controls

Use the [same H100 setup, Qwen3.5 checkpoint, test split and client](../defaults-20261216/reproduce.md).
The measurement patches below run against revision [400b0d6](https://github.com/npuichigo/flash-exec/tree/400b0d6).
They have no effect on an ordinary Flash Exec build.

## Build one library per comparison

Run once with `experiment=manual` and once with `experiment=placement`.
Start in the repository root. Set `FI` to the FlashInfer 0.7.7 data
directory as in the [Hopper guide](../../docs/guide.md#generate-tokens-on-an-h100).
Keep `work` for the next command.

```bash
experiment=manual
study=$PWD/results/joins-20261216
work=$(mktemp -d)
git archive 400b0d6 -- CMakeLists.txt README.md LICENSE cmake src tests \
  examples benchmarks include tools | tar -x -C "$work"
(
  set -e
  cd "$work"
  git apply --unidiff-zero "$study/$experiment.patch"
  git apply --unidiff-zero "$study/../frames-20261215/threads/measure.patch"
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DFLASH_EXEC_BACKEND=hopper -DCMAKE_CUDA_ARCHITECTURES=90 \
    -DFLASH_EXEC_FLASHINFER_ROOT="$FI" -DFLASH_EXEC_BUILD_STREAM=ON \
    -DFLASH_EXEC_BUILD_BENCHMARKS=ON -DFLASH_EXEC_MANUAL_VERIFICATION=ON
  cmake --build build -j8 --target flash_stream bench-verify test-verification
  ctest --test-dir build --output-on-failure -R '^verification(-control)?$'
)
```

For each comparison, both policies run from one binary. The worker
selects a C++ type once at construction, before any requests arrive.
The log records the branch the worker actually took. The library
digests in [the summary script](summary.py) identify these builds.
A fresh binary may have a different digest.

## Run a process

Set `MODEL`, `WEIGHTS` and `data` to the local checkpoint, FX35 export
and GSM8K test file. Use absolute paths. Choose a free GPU with 12
physical cores local to its socket. Start with the same clean environment
as for the [engine comparison](../defaults-20261216/reproduce.md#one-process).
This run requires Linux thread statistics in `/proc`.

```bash
mode=sender
clients=64
order=a0
gpu=0
cores=0-11
out=$PWD/build/joins/reports/qwen3.5-0.8b/scale-$clients
mkdir -p "$out"
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
unset BENCH_MANUAL_JOIN BENCH_AFTER_JOIN
case "$experiment/$mode" in
  manual/sender|placement/before) ;;
  manual/manual) export BENCH_MANUAL_JOIN=1 ;;
  placement/after) export BENCH_AFTER_JOIN=1 ;;
  *) echo "wrong library for selected mode" >&2; exit 1 ;;
esac
args=(flash --engine-defaults --lib "$work/build/stream.so"
      --weights "$WEIGHTS" --model "$MODEL" --data "$data"
      --qwen35 --draft-tokens 1 --clients "$clients" --host-cpu
      --seed 1493 --repeat 3 --out "$out/$mode.$order.json")
taskset -c "$cores" python "$work/tools/math_sweep.py" "${args[@]}" \
  2> "$out/$mode.$order.log"
grep -x "Verification join $mode" "$out/$mode.$order.log"
python "$work/tools/math_sweep.py" "${args[@]}" --rescore
```

The two experiments used separate pairs of H100s on the same host.
For each pair, run 64 clients, then 8. Each block starts a new process
per policy. The first policy means `sender` or `before` and the second
means `manual` or `after`. We used the following order for both loads.

| GPU | Block 0 | Block 1 | Block 2 | Block 3 |
| --- | --- | --- | --- | --- |
| A | first, second | second, first | second, first | first, second |
| B | second, first | first, second | first, second | second, first |

Set `order` to the lowercase card and block, for example `b2`. Both
members of each block use the same device, core set, full draft head,
graph policy, two frames, active polling and early CUDA readback.
Two warmups on the first 128 questions precede three full passes. The
128-question development checks are excluded. Other GPUs on the host
were in use.

## Check the measurements

```sh
d=results/joins-20261216
python3 "$d/summary.py" | diff -u "$d/summary.csv" -
```

Use Python 3.10 or newer. The checker verifies every report, workload,
clock record and question grade. It compares full token-array SHA-256
digests between corresponding passes. The [clock sampler](../frames-20261215/threads/README.md#how-the-clocks-work)
measures the engine worker separately from the client. Process CPU
includes both threads and runtime helpers.

We pool time, output tokens and hits before computing rates. For latency
we average the per-pass 95th percentiles. The [paired calculation](../blocks.py)
uses each process pair as one block. It resamples four blocks with
replacement within each card and enumerates all 65,536 ordered draws
over both cards. The intervals use the 2.5th and 97.5th percentiles of
the relative change. The three passes in one process always stay together.
These intervals describe the measured blocks on these cards.
