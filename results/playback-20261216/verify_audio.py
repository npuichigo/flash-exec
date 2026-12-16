"""Check streamed PCM and transcribe independent TTS replies in GPU batches."""

import argparse
import itertools
import json
import sys
import wave
from pathlib import Path

import numpy as np
from faster_whisper import BatchedInferencePipeline, WhisperModel
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "speech"))
from metrics import RATE, measure

from workloads import reply_errors


def audio(run, row):
    with wave.open(str(run / f"{row['id']}.wav"), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
            raise ValueError("expected mono PCM16 at 24 kHz")
        pcm = wav.readframes(wav.getnframes())
    if any(row[k] != v for k, v in measure(pcm, row["arrivals"], row["wall_ms"]).items()):
        raise ValueError(f"audio and timings differ for {row['id']}")
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768
    return resample_poly(samples, 2, 3).astype(np.float32)


def check(verifier, run, batch):
    items = [row for row in batch if "error" not in row]
    if not items:
        return
    signals = [audio(run, row) for row in items]
    if any(len(signal) > 30 * 16000 for signal in signals):
        raise ValueError("expected a single Whisper window per utterance")
    ends = np.cumsum([0, *map(len, signals)])
    # The wrapper multiplies seconds by 16000 and truncates to integer samples.
    # Stay inside the intended sample even after floating-point conversion.
    clips = [
        {"start": (a + 0.25) / 16000, "end": (b + 0.25) / 16000}
        for a, b in itertools.pairwise(ends)
    ]
    segments, _ = verifier.transcribe(
        np.concatenate(signals),
        language="en",
        beam_size=3,
        without_timestamps=True,
        batch_size=len(signals),
        clip_timestamps=clips,
        vad_filter=False,
    )
    for row, clip, segment in zip(items, clips, segments, strict=True):
        if abs(segment.start - clip["start"]) > 0.001:
            raise ValueError(f"crossed speech boundary {row['id']}")
        row["transcript"] = segment.text.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    verifier = BatchedInferencePipeline(
        WhisperModel(
            str(args.asr),
            device="cuda",
            compute_type="float16",
            cpu_threads=2,
            local_files_only=True,
        )
    )
    for run in args.runs:
        with (run / "runs.jsonl").open() as f:
            rows = [json.loads(line) for line in f]
        for i in range(0, len(rows), 48):
            check(verifier, run, rows[i : i + 48])
        if problems := reply_errors(rows):
            raise RuntimeError(problems)
        with (args.out / f"{run.name}.jsonl").open("x") as f:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=f)
        print(run.name, len(rows), "attempts verified")


if __name__ == "__main__":
    main()
