# Reproduce the speech comparison

For multiple clients, use the [continuous batching recipe](load.md#reproduce)
or [repeat the 64-client study](batches.md#reproduce).
The commands below measure one request at a time.

Run commands from the repository root. The original comparison used
[55bb214](https://github.com/npuichigo/flash-exec/commit/55bb214).
The [native decoder follow-up](decoder.md) used
[7cf18f6](https://github.com/npuichigo/flash-exec/commit/7cf18f6).
Use the current Git checkout to read both sets of measurements.
The records, tables and plots here are in the Git checkout. The
benchmark client and adapter are also in the source ZIP.

## Check the published data

Use Python 3.10 or newer. The scripts read the saved JSONL and CSV
files using only the standard library.

```sh
study=results/speech-20261215
python "$study/report.py" --check
python "$study/report.py" --decoder --check
python "$study/figure.py" --check
python "$study/placement_report.py" --check
python "$study/waveform.py" --check
python "$study/load_report.py" --check
python "$study/high_load.py" --check
python "$study/load_figure.py" --check
python tests/test_speech.py
```

Each line contains one measured request, a PCM16 digest, the local
Whisper transcript and the arrival log. Each arrival records elapsed
milliseconds and new PCM bytes. For Omni these are complete audio
events after stripping the WAV header. For TTS they are raw HTTP
reads. The report checks request order, coverage, timing arithmetic,
prompt and seed pairing and the color or city in the Omni replies.
To verify the waveform digests and threshold crossings on a new run,
use the transcript step below.

## Replay a pair

Build a self-contained HTML file and open it in a browser. Pick a
prompt and seed to see the recorded arrivals for both schedules.
The header shows the median over all pairs. The plot and table show
the selected pair. Slow replay stretches the delivery interval to
three seconds.

```sh
study=results/speech-20261215
python "$study/view.py" -o decoder.html
python "$study/view.py" --root "$study/data" -o original.html
```

The repository contains timings and hashes. To listen, run the
[paired client](../../benchmarks/speech/README.md#qwen3-tts) and
pass its output directory to the viewer. This works before
transcription. The viewer verifies the two WAVs against the local
arrival logs and embeds one copy of their identical PCM per pair.

```sh
python results/speech-20261215/view.py --audio-dir build/speech/pairs -o listen.html
```

Playback uses the earliest uninterrupted start calculated from each
arrival log. It preserves leading quiet. Browser and hardware latency
are outside the experiment.

## Environment

Each server ran alone on its GPU. All TTS servers used the same
physical H100 80 GB HBM3. The two Omni servers shared another H100
at different times. We used driver 615.71.09, Linux and Python 3.12.11.
Select a free GPU with `CUDA_VISIBLE_DEVICES` and start one server
at a time. Use a separate environment for each stack.

| Stack | Versions and settings |
| --- | --- |
| Flash Exec native | CUDA 12.8, SM90, cuBLAS, NumPy 2.2.6, tokenizers 0.22.2, soundfile 0.14.0, no PyTorch installed |
| Flash Exec with PyTorch | CUDA 12.8, PyTorch 2.9.1+cu128, Transformers 4.57.3, qwen-tts 0.1.1, SDPA |
| vLLM-Omni | vllm-omni 0.34.0, vllm 0.34.0, PyTorch 2.14.0, Transformers 5.22.2, FlashInfer 0.7.3, CUDA 13.0 |
| SGLang-Omni | [1b604a5](https://github.com/sgl-project/sglang-omni/tree/1b604a55df239f3b6c4d537a02e2e11b3397f367), sglang 1.0.0, PyTorch 2.14.1, Transformers 5.19.0, FlashInfer 0.7.4, qwen-tts 0.1.1, CUDA 13.0 |

Set the environment variables below in each terminal. Use a new
output directory for each study. Download the models from an
environment with `huggingface_hub` installed. The server environments
can then run offline.

```sh
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
bench=benchmarks/speech
runs="$PWD/build/speech-http"
tts="$PWD/build/models/Qwen3-TTS-12Hz-0.6B-CustomVoice"
omni="$PWD/build/models/Qwen2.5-Omni-3B"
mkdir -p "$runs"
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --revision 85e237c12c027371202489a0ec509ded67b5e4b5 --local-dir "$tts"
hf download Qwen/Qwen2.5-Omni-3B \
  --revision f75b40e3da2003cdd6e1829b1f420ca70797c34e --local-dir "$omni"
```

For the two CUDA 13 servers we set `CUDA_HOME` to the CUDA 13.0
toolchain and included its binaries and libraries in the search
paths. With the wheel toolkit the compiler packages were
`nvidia-cuda-nvcc==13.0.88`, `nvidia-cuda-crt==13.0.88`,
`nvidia-cuda-cccl==13.0.85` and `nvidia-nvvm==13.0.88`.
The runtime was 13.0.96. We used `MAX_JOBS=6` and set
`VLLM_WORKER_MULTIPROC_METHOD=spawn` for vLLM-Omni.

## Flash Exec servers

Use the [native TTS](../../docs/tts.md#native-cuda),
[PyTorch TTS](../../docs/tts.md#pytorch) and
[Omni](../../docs/omni.md#run-a-spoken-reply) setup instructions.
For each test set `PYTHONPATH` to the build containing its adapter.
Our build enabled both speech packages and used the CUDA backend.
Run the corresponding client commands below before stopping each server.

```sh
# cuda and pairs
python "$bench/loopback.py" tts --snapshot "$tts" --backend cuda
# torch
python "$bench/loopback.py" tts --snapshot "$tts" --backend torch
# omni
python "$bench/loopback.py" omni --snapshot "$omni"
```

The native TTS and PyTorch backends use a capacity of 96 positions,
a 256-frame limit, a first chunk of one frame, then chunks of four.
The [Omni adapter](../../benchmarks/speech/loopback.py) uses a capacity
of 256, overlap, per-step diffusion and 48/96-code windows.

## vLLM-Omni servers

Use the shipped single-GPU fused configuration. For the priority
run change the first-audio queue option only. For Qwen2.5-Omni,
start from the distributed configuration and put all three stages on
one GPU with adjusted memory fractions. The shipped `async_chunk: false`
remains in effect for that model.

```sh
deploy=$(python -c 'import pathlib, vllm_omni; print(pathlib.Path(vllm_omni.__file__).parent / "deploy")')
fused="$deploy/qwen3_tts_fused_single_gpu.yaml"
sed 's/talker_stream_first_audio: false/talker_stream_first_audio: true/' \
  "$fused" >"$runs/priority.yaml"
python - "$deploy/qwen2_5_omni.yaml" "$runs/omni.yaml" <<'PY'
from pathlib import Path
import sys
import yaml

source, output = map(Path, sys.argv[1:])
config = yaml.safe_load(source.read_text())
for stage, fraction in zip(config["stages"], [0.41, 0.32, 0.18], strict=True):
    stage.update(devices="0", gpu_memory_utilization=fraction)
output.write_text(yaml.safe_dump(config))
PY
# vllm
vllm-omni serve "$tts" --deploy-config "$fused" --omni --host 127.0.0.1 --port 19631
# vllm-first
vllm-omni serve "$tts" --deploy-config "$runs/priority.yaml" --omni \
  --host 127.0.0.1 --port 19631
# omni-vllm
vllm-omni serve "$omni" --deploy-config "$runs/omni.yaml" --omni \
  --host 127.0.0.1 --port 19633
```

## SGLang-Omni servers

Use the [TTS installation instructions](https://github.com/sgl-project/sglang-omni/blob/1b604a55df239f3b6c4d537a02e2e11b3397f367/docs/cookbook/qwen3_tts.md)
including SoX. Set `sgo` to the checkout at the revision above. The
second run enables [optional CuTeDSL decode](https://github.com/sgl-project/sglang-omni/blob/1b604a55df239f3b6c4d537a02e2e11b3397f367/docs/cookbook/qwen3_tts/tuning.md#optional-cutedsl-decode).
We confirmed CuTeDSL Talker, predictor and 25 vocoder convolutions in
the startup log. The default run used FA3 decode and CUDA Graphs.

```sh
python -m pip install -e "$sgo[qwen3-tts-cutedsl]"
python -m pip install --no-deps sox einops qwen-tts==0.1.1
config="$sgo/examples/configs/qwen3_tts_0_6b_customvoice.yaml"
# sglang
sgl-omni serve --model-path "$tts" --config "$config" --host 127.0.0.1 --port 19632
# sglang-cute
SGLANG_OMNI_QTTS_BACKEND=cutedsl sgl-omni serve --model-path "$tts" \
  --config "$config" --host 127.0.0.1 --port 19632
```

## Run clients and verify the audio

Use a second terminal with the Omni Python dependencies, plus
`faster-whisper==1.2.1`. Set `question` using the
[spoken question recipe](../omni-20261215/reproduce.md#run-on-a-gpu).
The WAV file SHA-256 was
`6b1396f49c812b0ec862e4266590e1b34356696a7a4e1c50595946bc0c05e6ac`.
Voice data and FFmpeg versions can change the WAV. Run each command
against its matching server.

```sh
python "$bench/client.py" tts --port 19634 --paired --output "$runs/pairs"
python "$bench/client.py" tts --port 19634 --output "$runs/cuda"
python "$bench/client.py" tts --port 19634 --output "$runs/torch"
python "$bench/client.py" tts --port 19631 --vllm --output "$runs/vllm"
python "$bench/client.py" tts --port 19631 --vllm --output "$runs/vllm-first"
python "$bench/client.py" tts --port 19632 --output "$runs/sglang"
python "$bench/client.py" tts --port 19632 --output "$runs/sglang-cute"
python "$bench/client.py" omni --port 19635 --question "$question" --output "$runs/omni"
python "$bench/client.py" omni --port 19633 --question "$question" --output "$runs/omni-vllm"
```

For TTS we warmed each text and schedule once with seed 41. For Omni
we warmed the text case and blue square once. We kept every timed
request, including the first SGLang-Omni read at 268.8 ms.
[Client details and clock definitions](../../benchmarks/speech/README.md#understand-the-clocks)
explain the measured intervals. Whisper ran on the CPU with beam
size three after resampling to 16 kHz.

```sh
asr=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Systran/faster-whisper-base.en", revision="3d3d5dee26484f91867d81cb899cfcf72b96be6c"))')
python "$bench/transcribe.py" --asr "$asr" "$runs"/*/
python results/speech-20261215/report.py --root "$runs"
```

The saved [data](data) are the resulting `checked.jsonl` files named
after their run directories. We keep the recordings and server logs
out of the repository.

For the decoder follow-up, use a fresh directory, the native CUDA
server and only the `pairs` and `cuda` client commands, in that order.
Transcribe both directories as above, then run
`python results/speech-20261215/report.py --decoder --root "$runs"`.
