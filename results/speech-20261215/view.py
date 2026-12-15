"""Build a self-contained timeline of paired Qwen3-TTS deliveries."""

import argparse
import base64
import json
import wave
from pathlib import Path
from statistics import median

from report import HERE, PROMPTS, metrics, paired, read, records


def audio(directory, row):
    path = directory / f"{row['prompt']}-{row['round'] - 1:02d}-{row['schedule']}.wav"
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (metrics.RATE, 1, 2):
            raise ValueError(f"expected mono 24 kHz PCM16 in {path.name}")
        pcm = wav.readframes(wav.getnframes())
    check = metrics.measure(pcm, row["arrivals"], row["wall_ms"])
    if any(check[k] != row[k] for k in check):
        raise ValueError(f"PCM does not match the recording for {path.name}")
    return pcm


def replay(root, audio_dir):
    if audio_dir:
        rows = records(audio_dir / "runs.jsonl", "pairs", transcripts=False)
    else:
        rows = read(root, "pairs")
    pairs = list(paired(rows))
    groups = zip(*pairs, strict=True)
    data = {
        "prompts": PROMPTS,
        "first": [median(r["first_ms"] for r in group) for group in groups],
        "rate": metrics.RATE,
        "runs": [],
    }
    keys = ("first_ms", "active_ms", "continuous_ms", "wall_ms", "arrivals")
    for serial, overlap in pairs:
        for key in ("sha256", "lead_ms", "seconds"):
            if serial[key] != overlap[key]:
                raise ValueError(f"different {key} for {serial['id']} and {overlap['id']}")
        request = serial["request"]
        item = {
            "text": request["input"],
            "seed": request["seed"],
            "prompt": serial["prompt"],
            "seconds": serial["seconds"],
            "lead": serial["lead_ms"],
            "timings": [{k: row[k] for k in keys} for row in (serial, overlap)],
        }
        if audio_dir:
            pcm = audio(audio_dir, overlap)
            if audio(audio_dir, serial) != pcm:
                raise ValueError(f"PCM differs for {serial['id']} and {overlap['id']}")
            item["pcm"] = base64.b64encode(pcm).decode("ascii")
        data["runs"].append(item)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--root", type=Path, default=HERE / "data" / "decoder")
    source.add_argument("--audio-dir", type=Path, help="paired client output with WAV files")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    data = replay(args.root, args.audio_dir)
    template = (HERE / "viewer.html.in").read_text()
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    args.output.write_text(template.replace("/*DATA*/", payload), encoding="utf-8")


if __name__ == "__main__":
    main()
