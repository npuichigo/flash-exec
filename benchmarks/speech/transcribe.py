"""Check saved PCM and add local Whisper transcripts outside the timed run."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel
from metrics import RATE, measure
from scipy.signal import resample_poly

from workloads import reply_errors


def annotate(run, verifier):
    with (run / "runs.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            if "error" in row:
                yield row
                continue
            with wave.open(str(run / f"{row['id']}.wav"), "rb") as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
                    raise ValueError("expected mono PCM16 at 24 kHz")
                pcm = wav.readframes(wav.getnframes())
            check = measure(pcm, row["arrivals"], row["wall_ms"])
            if any(row[key] != value for key, value in check.items()):
                raise ValueError(f"audio and timings differ for {row['id']}")
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768
            audio = resample_poly(audio, 2, 3).astype(np.float32)
            segments, _ = verifier.transcribe(audio, language="en", beam_size=3)
            text = " ".join(segment.text.strip() for segment in segments)
            yield {**row, "transcript": text}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr", type=Path, required=True, help="local Whisper snapshot")
    parser.add_argument("runs", type=Path, nargs="+", help="client output directories")
    args = parser.parse_args()
    verifier = WhisperModel(
        str(args.asr),
        device="cpu",
        cpu_threads=6,
        compute_type="float32",
        local_files_only=True,
    )
    problems = []
    for run in args.runs:
        records = list(annotate(run, verifier))
        with (run / "checked.jsonl").open("x") as report:
            for row in records:
                print(json.dumps(row, allow_nan=False), file=report)
        print(run.name, sum("transcript" in row for row in records), "transcripts", flush=True)
        problems.extend(f"{run}: {issue}" for issue in reply_errors(records))
    if problems:
        raise SystemExit("\n".join(problems))


if __name__ == "__main__":
    main()
