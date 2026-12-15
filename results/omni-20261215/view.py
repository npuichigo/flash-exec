"""Build a self-contained replay of the first measured round for each prompt."""

import argparse
import base64
import json
import wave
from pathlib import Path

from report import HERE, SCHEDULES, playback


def clip(path, samples):
    with wave.open(str(path), "rb") as audio:
        if (
            audio.getnchannels() != 1
            or audio.getframerate() != 24000
            or audio.getsampwidth() != 2
            or audio.getnframes() != samples
        ):
            raise ValueError(f"expected {samples} mono PCM16 samples at 24 kHz in {path.name}")
    return base64.b64encode(path.read_bytes()).decode()


def replay(report, directory=None):
    runs = {}
    for row in report["runs"]:
        if row["round"] != 1:
            continue
        case, mode = row["case"], row["schedule"]
        if case not in ("red", "blue", "paris") or mode not in SCHEDULES:
            raise ValueError("unknown prompt or schedule")
        group = runs.setdefault(case, {})
        if mode in group:
            raise ValueError("duplicate replay")
        lead, _ = playback(row)
        group[mode] = item = {
            "text": row["text"],
            "timing": row["replay"],
            "deliveries": row["deliveries"],
            "lead": lead,
        }
        if directory:
            path = directory / f"{case}-{mode}.wav"
            item["clip"] = clip(path, sum(n for _, n in row["deliveries"]))
    if not runs or any(set(group) != set(SCHEDULES) for group in runs.values()):
        raise ValueError("expected one replay per schedule in round one")
    return {"runs": runs, "gpu": report["gpu"], "settings": report["settings"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=HERE / "measurements.json")
    parser.add_argument("--audio-dir", type=Path, help="first-round WAV files from this report")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    data = replay(json.loads(args.report.read_text()), args.audio_dir)
    template = (HERE / "viewer.html.in").read_text()
    payload = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    args.output.write_text(template.replace("/*REPLAYS*/", payload))


if __name__ == "__main__":
    main()
