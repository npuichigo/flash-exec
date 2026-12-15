# Stream speech from text

Run [Qwen3-TTS-12Hz-0.6B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/tree/85e237c12c027371202489a0ec509ded67b5e4b5)
with one reusable session on a CUDA GPU. The model accepts a complete
text prompt and a built-in voice. It produces mono 24 kHz audio.
For an image or a spoken question, see [Qwen2.5-Omni](omni.md).

## Build and run

The following commands use Linux, CMake 3.24+, a C++20 compiler,
CUDA 12.8 and a BF16-capable GPU. Install the SoX executable on your
system for the Qwen package. We tested with Python 3.12 on an H100.

```sh
python3.12 -m venv .venv-tts
. .venv-tts/bin/activate
python -m pip install torch==2.9.1 torchaudio==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install qwen-tts==0.1.1 numpy==2.2.6 soundfile

cmake -S . -B build/tts -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BUILD_QWEN=OFF -DFLASH_EXEC_BUILD_TTS=ON
cmake --build build/tts --target flash_tts -j4
export PYTHONPATH="$PWD/build/tts"
python -m qwen3_tts 'The capital of France is Paris.' --output paris.wav
```

The first run downloads the pinned checkpoint. For offline operation,
pass `--model /path/to/snapshot` with the tokenizer files, weights and
`speech_tokenizer` directory. To check a local checkpoint, set
`-DFLASH_EXEC_TEST_TTS=/path/to/snapshot` at configure time and run
`ctest --test-dir build/tts -R tts-checkpoint --output-on-failure`.
The [host test](../tests/tts.cpp) also runs in a CPU-only build.

## Choose the delivery policy

```python
from qwen3_tts import Model
import soundfile as sf

model = Model()
speech = model.capture(capacity=96, limit=256, first=1, chunk=4)
for i, text in enumerate(["The meeting starts at nine.", "Please bring a pencil."]):
    with sf.SoundFile(f"line-{i}.wav", "w", 24000, 1, subtype="PCM_16") as out:
        times = speech.run(text, out.write, voice="Ryan", language="English", seed=42)
    print(times["first_audio"], times["done"], times["frames"])
```

* `capacity` reserves prompt positions, including control tokens.
  A long prompt reports the required size. Capture a larger session to fit it.
* `limit` caps 80 ms frames. Reaching the cap before EOS raises an error.
  A client may already have received complete chunks. The CLI replaces
  its output file only on success.
* `first` and `chunk` set the frame counts for initial and later deliveries.
  The default starts with 80 ms, then sends up to 320 ms each time.
  A smaller chunk gives the client more frequent updates and costs more
  codec work. Use `overlap=False` or `--serial` to generate all codes first.
* `sample=False` or `--greedy` selects the highest scoring code. The
  default samples the top 50 at temperature 0.9 with a main-code repetition
  penalty of 1.05. Each request resets its random draws from the seed.
  Sampling can alter timing and pronunciation.

The callback runs on the submitting thread and receives an owned
one-dimensional NumPy float32 array. Keep it short. A slow consumer
delays the next completion. Raising an exception requests cancellation
of the sibling sender. Already submitted work drains before the exception
reaches the caller. One session serves one request at a time.

## What runs where

PyTorch loads the checkpoint and records BF16 CUDA Graphs on two streams.
It also embeds the input text. The [C++ driver](../src/models/qwen3_tts/cuda.cpp)
replays the graphs and reads pinned completion mailboxes. A CUDA callback
only wakes the submitting thread. That thread resumes both coroutines.
There is no Python token loop.

1. Prefill predicts the first code. Each subsequent replay predicts
   the 15 residual codes of a frame and the main code of the next frame.
   The stop decision crosses to the host once per frame.
2. The [producer](../src/models/qwen3_tts/pipeline.hpp) publishes complete
   frames. The renderer waits for its target count or the end of the stream.
3. The codec reads up to 72 preceding frames for context. It fills unused
   graph positions from the last available code so it can never read a
   frame still being written. Only the new PCM samples reach the callback.

The returned times are milliseconds from native submission. They exclude
loading, capture, tokenization and prompt preparation. `first_audio` ends
just before the first callback. `done` includes all callback work.
For playback measurements, time the receiving client as well.

This package covers the 0.6B CustomVoice checkpoint, one GPU and a fixed
prompt capacity. It omits cloning, voice design, dynamic batching and
network admission. The codec uses a bounded left context, so the waveform
can differ from decoding the whole utterance in one pass.
