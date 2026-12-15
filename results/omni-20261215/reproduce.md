# Reproduce the speech schedules

Use a Git checkout for the reports and viewer. Run the commands below
from the repository root. The engine for the measurements was
[9d932e9](https://github.com/npuichigo/flash-exec/commit/9d932e98642040ff7052dbab8b7fd5a824ccb0f5).
The measurements use one H100 80 GB HBM3 per process, CUDA 12.8, Python
3.12, PyTorch 2.9.1+cu128 and Transformers 4.57.3. The Thinker and
Talker run in BF16. Token2Wav runs in FP32.

## Recompute from the recorded data

Use Python 3.10 or newer. The scripts here need only the standard library.

```sh
study=results/omni-20261215
python3 "$study/report.py" | diff - "$study/summary.csv"
python3 "$study/figure.py" --check
python3 "$study/view.py" -o speech.html
python3 "$study/view.py" --report "$study/start24.json" -o short-window.html
```

Open the HTML files locally. The first round is a real sequence of
events. The playback lane uses the intervals between callbacks with the
first chunk aligned to the native first-audio timestamp. Playback begins
immediately and pauses when it runs out of samples. This simulates the
player. The speaker device was outside the benchmark.

## Run on a GPU

Follow the [build and environment instructions](../../docs/omni.md#run-a-spoken-reply)
through the `PYTHONPATH` export. Select one idle GPU. The benchmark uses
the first visible device. To use the same input, synthesize a question
with eSpeak NG 1.52.0 and resample with FFmpeg 4.4.2.

```sh
study=results/omni-20261215
mkdir -p build/speech
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
espeak-ng -v en-us -s 155 -w build/speech/original.wav \
  'What color is the image? Answer in one complete sentence.'
ffmpeg -loglevel error -i build/speech/original.wav -ar 16000 -ac 1 build/speech/question.wav
model=$(python -c 'from huggingface_hub import snapshot_download; from qwen25_omni import CHECKPOINT, REVISION; print(snapshot_download(CHECKPOINT, revision=REVISION))')
question=build/speech/question.wav
```

Alternatively, set `model` to an existing local snapshot. The JSON field
`question_digest` is the SHA-256 of the decoded mono float32 samples
at 16 kHz. Voice databases and resamplers can change that digest.
The recorded value is
`b91aa0669a27a1639e1d93450e196f2b0f44d93f72555bd43279fc60d22d9e3d`.

For the independent speech check we used
[Systran/faster-whisper-base.en](https://huggingface.co/Systran/faster-whisper-base.en)
on the CPU with six threads, FP32 and beam size three. To skip this
check, omit this block and the `--asr "$asr"` arguments below.

```sh
python -m pip install faster-whisper==1.2.1 ctranslate2==4.9.3
asr=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Systran/faster-whisper-base.en", revision="3d3d5dee26484f91867d81cb899cfcf72b96be6c"))')
```

The [benchmark](../../benchmarks/omni.py) makes red and blue images
with Pillow and constructs the Paris prompt locally. It captures once
per process with a 256-token prompt capacity, seed 42 and the default
voice. One untimed overlap replay per prompt warms the session. Each
round then runs all three schedules on each prompt. The order cycles
through all six permutations. Speech transcription runs after timing.

```sh
python benchmarks/omni.py --model "$model" --question "$question" --asr "$asr" \
  --output build/speech/measurements.json --audio-dir build/speech/audio
for count in 24 96; do
  python benchmarks/omni.py --model "$model" --question "$question" --asr "$asr" \
    --blue-only --first-window "$count" --output "build/speech/start$count.json" \
    --audio-dir "build/speech/audio$count"
done
python "$study/report.py" build/speech/measurements.json \
  build/speech/start24.json build/speech/start96.json
```

For a quick listen, `--rounds 1` is sufficient. Use six rounds to
reproduce the comparison. Each JSON entry includes callback times and
sample counts, the decoded text, a SHA-256 digest of the speech code
IDs, and optionally the transcript. Times are milliseconds. The native
timer includes callback work. `thread_ms` uses the CPU clock of the
submitting thread around `Session.run` and excludes other threads.

## Hear the reply

`--audio-dir` creates a new directory for the first round’s mono PCM16
WAVs. Use that run’s report and directory together. The resulting HTML
contains the generated replies and runs offline.

```sh
python "$study/view.py" --report build/speech/measurements.json \
  --audio-dir build/speech/audio -o build/speech/replay.html
python "$study/view.py" --report build/speech/start24.json \
  --audio-dir build/speech/audio24 -o build/speech/short-window.html
```

## Check GPU concurrency

We used Nsight Systems 2024.6.2. Trace one separate blue round with
individual CUDA Graph nodes visible. Each NVTX range covers one
schedule, with serial first. The [extractor](kernels.py) maps the three
streams by first kernel activity in the serial control. It counts
only graph kernels inside each range.

```sh
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
  --cuda-graph-trace=node -c cudaProfilerApi --capture-range-end=stop \
  -o build/speech/nodes python benchmarks/omni.py --profile \
  --model "$model" --question "$question" --output build/speech/profile.json
nsys export -t sqlite -o build/speech/nodes.sqlite build/speech/nodes.nsys-rep
python "$study/kernels.py" build/speech/nodes.sqlite
```

[Kernel aggregates](kernels.json) and [profiled request times](profile.json)
are included. The raw system trace stays local.

## Stop a window in progress

Build the earlier adapter from the same repository. The
[paired test](cancel.py) loads both shared libraries into one process.
These revisions have the same C interface. For each first window width
it captures one session, warms both implementations once and alternates
their order over six pairs. The speech budget allows the extra lookahead
code and one more decode step, which triggers the expected limit error.

```sh
mkdir -p build/speech/previous
git archive eacdf2b | tar -x -C build/speech/previous
cmake -S build/speech/previous -B build/speech/old -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BUILD_QWEN=OFF -DFLASH_EXEC_BUILD_OMNI=ON
cmake --build build/speech/old --target flash_omni -j4
python "$study/cancel.py" --previous build/speech/old/qwen25_omni/_pipeline.so \
  --model "$model" --question "$question" --output build/speech/cancel.json
```

The test reads the diffusion step counter after the native adapter has
drained all submitted work. It also checks that the expected error
reaches the caller and no partial window reaches the audio callback.
