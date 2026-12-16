# Reproduce the playback study

From a Git checkout, run the following with Python 3.10 or newer.
It uses the standard library. There is no model or GPU requirement
for recomputing [the published tables](README.md).

```sh
study=results/playback-20261216
python3 "$study/playback.py"
```

Each `.csv.gz` contains 2,304 measured attempts in issue order.
Times are in nanoseconds except for the leading quiet audio in
milliseconds. A zero frame count records an incomplete HTTP stream.
The client observed `IncompleteRead` for every failed measurement.
`limiting_ns` is the elapsed time of the read that sets the earliest
uninterrupted start. `prior_samples` counts complete samples received
before that read. These two fields preserve the maximum over all
reads, within rounding. The extractor checks that rounding preserves
both gap classifications.

[servers.csv](servers.csv) holds the Talker batch peak, number of
codec deliveries for complete replies, warmup failures, library SHA-256
and a checksum of the ordered raw PCM digests per level. In that
checksum each failure contributes 32 zero bytes. The raw audio and
full read logs stay outside the checkout. The offline check can
recompute the clocks and score transcripts. To check the waveforms
themselves, record a fresh run.

## Build the backend

The test used the code in [aafa424](https://github.com/npuichigo/flash-exec/commit/aafa424),
Clang 23, CUDA 12.8, H100 SXM 80 GB and Python 3.12.11. Use the current
checkout for the report scripts and export the measured source tree
for the builds. Start in the repository root in Bash. Set `CUDA_HOME`
to the toolkit directory and put NVCC on the path. See
[Hopper projections](../../docs/tts.md#hopper-projections) for the
backend requirements. Use the Hugging Face CLI to get the weights.

```bash
set -euo pipefail
root="$PWD/build/playback-study"
study="$PWD/results/playback-20261216"
runs="$root/runs"
tts="$root/tts"
mkdir -p "$runs" "$root/source"
git archive aafa424 | tar -x -C "$root/source"
bench="$root/source/benchmarks/speech"
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --revision 85e237c12c027371202489a0ec509ded67b5e4b5 --local-dir "$tts"
python3.12 -m venv "$root/server"
py="$root/server/bin/python"
"$py" -m pip install numpy==2.2.6 tokenizers==0.22.2 soundfile==0.14.0

build_tts() {
  cmake -G Ninja -S "$1" -B "$root/$2" -DCMAKE_BUILD_TYPE=Release \
    -DPython3_EXECUTABLE="$py" -DFLASH_EXEC_BUILD_QWEN=OFF \
    -DFLASH_EXEC_BUILD_TTS=ON -DFLASH_EXEC_BACKEND=hopper \
    -DCMAKE_CUDA_ARCHITECTURES=90
  cmake --build "$root/$2" --target flash_tts -j8
}
build_tts "$root/source" main
```

FIFO and deadline use the same library, including both mixed-prompt
variants. The four controls each change a single decision relative to
a reference policy. Build them in separate copies. The changes below
are only for this measurement.

```bash
for variant in rank refill fixed broad; do
  src="$root/source-$variant"
  cp -R "$root/source" "$src"
  t="$src/src/models/qwen3_tts"
  case "$variant" in
    rank|fixed)
      sed -i 's/playback.enabled() ? \&playback : nullptr/nullptr/' "$t/batch.cpp"
      if [[ $variant == fixed ]]; then
        sed -i 's/first ? options_.chunk/first > options_.first ? options_.chunk/' "$t/pipeline.hpp"
      fi ;;
    refill)
      sed -i 's/if (options.playback_reserve_ms < 0) return speech::serve/return speech::serve/' "$t/batch.cpp" ;;
    broad)
      sed -i 's/refill, first_audio, first_frame, generate/refill, generate, first_audio, first_frame/' "$t/playback.hpp" ;;
  esac
  build_tts "$src" "$variant"
done
```

## Measure one configuration

Each server starts fresh. Use one free GPU per server. We ran the
A/B sequence and the C/D sequence on two different cards in parallel,
pinning each server and client pair to a disjoint set of 12 CPU cores.
The code below can also run all four blocks in sequence. Use the
same binaries for all blocks. Allow about 35 GB for the raw recordings.

```bash
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
port=18460

measure_tts() (
  set -euo pipefail
  name="$runs/$1.$2"
  test ! -e "$name"
  key=${2#mixed-}
  mode=${key//[0-9]/}
  lib=main
  flags=()
  if [[ $2 != "$key" ]]; then flags+=(--mix-prompts); fi
  if [[ $mode != fifo ]]; then flags+=(--playback-reserve-ms 20); fi
  if [[ $mode != fifo && $mode != deadline ]]; then lib=$mode; fi
  export PYTHONPATH="$root/$lib"
  sha256sum "$PYTHONPATH/qwen3_tts/_pipeline.so" | cut -d' ' -f1 > "$name.sha"
  env --default-signal=INT "$py" -u "$bench/loopback.py" tts \
    --backend cuda --snapshot "$tts" --max-batch 64 --port "$port" \
    --chunk "${key//[!0-9]/}" "${flags[@]}" > "$name.server" 2>&1 &
  pid=$!
  trap 'kill -INT "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
  until grep -q 'Ready on loopback' "$name.server"; do
    kill -0 "$pid"
    sleep 1
  done
  "$py" -u "$bench/continuous.py" tts --port "$port" --seeded \
    --clients 8 32 64 --repeat 256 --output "$name" > "$name.log" 2>&1 ||
    grep -q 'measured requests and' "$name.log"
)
measure_tts a fifo4
```

The client exits nonzero if any HTTP request fails. Preserve all
attempts when the final counts are present. Inspect the log and stop
on any other error. For a full run, continue in the same shell.
B reverses A. C starts with the mixed profiles, and D reverses C.

```bash
a=(fifo4 deadline4 fifo16 deadline16 rank16 refill16 fixed16 broad16
   mixed-fifo4 mixed-deadline4 mixed-fifo16 mixed-deadline16)
c=("${a[@]:8}" "${a[@]:0:8}")
for profile in "${a[@]:1}"; do measure_tts a "$profile"; done
for ((i=11; i>=0; i--)); do measure_tts b "${a[i]}"; done
for profile in "${c[@]}"; do measure_tts c "$profile"; done
for ((i=11; i>=0; i--)); do measure_tts d "${c[i]}"; done
```

## Verify the waveform and transcribe

Use a separate environment with a GPU and the cuBLAS and cuDNN runtime
libraries for CTranslate2. The check reads the complete PCM16 files,
recomputes all client clocks and hashes, resamples to 16 kHz, and
transcribes up to 48 independent clips per batch. Each fits a single
Whisper window. We used English, FP16 and beam size three, with voice
activity detection disabled. The verifier runs outside the timing
interval. Use a separate GPU if verifying while another test runs.

```bash
hf download Systran/faster-whisper-base.en \
  --revision 3d3d5dee26484f91867d81cb899cfcf72b96be6c --local-dir "$root/asr"
python3.12 -m venv "$root/checker"
check="$root/checker/bin/python"
"$check" -m pip install numpy==2.2.6 scipy==1.18.1 \
  faster-whisper==1.2.1 ctranslate2==4.9.3
"$check" "$study/verify_audio.py" --asr "$root/asr" \
  --out "$root/checked" "$runs"/[abcd].*/
"$py" "$study/playback.py" --logs "$runs" --checked "$root/checked" \
  --out "$root/report"
```

The extractor matches server and client frame-count distributions
for complete replies and checks batch counters, settings, prompt
order, seeds, warmups and read timings. Repeated measurements can
produce different grouping, audio and completion counts even with
the same seed.
