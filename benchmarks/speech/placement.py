"""Vary speech dependencies and replay streams without recapturing graphs."""

import argparse
import json
import wave
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

from metrics import RATE

from workloads import TEXTS


def settings(model):
    # Rotate the order between rounds, including the two-decoder placement.
    cases = [
        ("shared", "serial"),
        ("shared", "overlap"),
        ("split", "serial"),
        ("split", "overlap"),
    ]
    if model == "omni":
        cases.extend([("decoders", "overlap"), ("decoders", "serial")])
    return cases


def streams(model, layout):
    return {"shared": 1, "split": 3 if model == "omni" else 2, "decoders": 2}[layout]


def configure(args):
    if args.model == "tts":
        from qwen3_tts import Model

        session = Model(args.snapshot, backend="cuda").capture()

        def run_tts(pieces, mode, count):
            start = perf_counter()
            times = session.run(
                TEXTS[1], pieces.append, overlap=mode == "overlap", replay_streams=count
            )
            return times, 1000 * (perf_counter() - start)

        return run_tts

    import soundfile as sf
    from PIL import Image
    from qwen25_omni import Model

    model = Model(args.snapshot)
    audio, rate = sf.read(args.question, dtype="float32")
    if rate != 16000 or audio.ndim != 1:
        raise ValueError("expected a 16 kHz mono question")
    prompt = model.prompt(audio=audio, image=Image.new("RGB", (224, 224), "blue"))
    session = model.capture(prompt, capacity=256)

    def run_omni(pieces, mode, count):
        ids = []
        start = perf_counter()
        times = session.run(ids.append, pieces.append, schedule=mode, replay_streams=count)
        elapsed = 1000 * (perf_counter() - start)
        if "blue" not in model.decode(ids).lower():
            raise ValueError("missing color in reply")
        return times, elapsed

    return run_omni


def measure(args):
    import numpy as np

    execute = configure(args)
    profiles = settings(args.model)
    reference = None
    for trial in range(args.repeat + 1):
        offset = trial % len(profiles)
        for layout, schedule in profiles[offset:] + profiles[:offset]:
            pieces = []
            times, wall = execute(pieces, schedule, streams(args.model, layout))
            y = np.concatenate(pieces)
            if args.model == "tts":
                units, samples = times["frames"], 1920
            else:
                units, samples = times["speech_codes"], 480
            if len(y) != units * samples or not np.isfinite(y).all() or np.abs(y).max() < 0.001:
                raise ValueError("invalid waveform")
            if trial == 0:
                continue
            if reference is None:
                reference = y
            if trial == 1:
                path = args.output / f"{layout}-{schedule}.wav"
                with wave.open(str(path), "wb") as out:
                    out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                    out.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
            yield {
                "trial": trial,
                "layout": layout,
                "schedule": schedule,
                "correlation": (
                    float(np.corrcoef(reference, y)[0, 1])
                    if y.shape == reference.shape
                    else None
                ),
                **times,
                "units": units,
                "wall": wall,
                "sha": sha256(y.tobytes()).hexdigest(),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="model", required=True)
    for name, repeat in (("tts", 20), ("omni", 6)):
        command = sub.add_parser(name)
        command.add_argument("--snapshot", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--repeat", type=int, default=repeat)
        if name == "omni":
            command.add_argument("--question", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat <= 0:
        parser.error("--repeat must be positive")
    args.output.mkdir(parents=True)
    grouped = {key: [] for key in settings(args.model)}
    with (args.output / "times.jsonl").open("x") as report:
        for row in measure(args):
            print(json.dumps(row, allow_nan=False), file=report, flush=True)
            grouped[row["layout"], row["schedule"]].append(row)
    print("streams schedule first_audio_ms wall_ms")
    for (layout, mode), rows in grouped.items():
        values = [median(r[k] for r in rows) for k in ("first_audio", "wall")]
        print(streams(args.model, layout), mode, *(round(v, 2) for v in values))


if __name__ == "__main__":
    main()
