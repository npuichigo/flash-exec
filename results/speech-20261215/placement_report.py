"""Validate the dependency/stream comparison and regenerate its tables."""

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "benchmarks" / "speech"))

from placement import settings, streams


def summarize(root, model):
    path = root / f"{model}.jsonl"
    if not path.exists():
        path = root / model / "times.jsonl"
    cases = settings(model)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    groups = {key: [] for key in cases}
    if not records or len(records) % len(cases):
        raise ValueError("incomplete experiment")
    for index, item in enumerate(records):
        trial, offset = divmod(index, len(cases))
        case = item["layout"], item["schedule"]
        if trial + 1 != item["trial"] or cases[(trial + 1 + offset) % len(cases)] != case:
            raise ValueError("unexpected rotation")
        first = item["first_audio"]
        if not 0 < first <= item["done"] <= item["wall"] or item["chunks"] < 2:
            raise ValueError("inconsistent playback times")
        if (first < item["codes_done"]) != (item["schedule"] == "overlap"):
            raise ValueError("unexpected dependency order")
        if model == "omni":
            if (item["talk_start"] < item["text_done"]) != (item["schedule"] == "overlap"):
                raise ValueError("unexpected Talker start")
            if item["units"] != item["speech_codes"]:
                raise ValueError("missing speech codes")
        elif item["units"] != item["frames"]:
            raise ValueError("missing frames")
        if not re.fullmatch("[a-f0-9]{64}", item["sha"]):
            raise ValueError("missing audio digest")
        groups[case].append(item)
    yield "| Streams | Schedule | First PCM | All codes | Complete |"
    yield "| ---: | --- | ---: | ---: | ---: |"

    def order(item):
        layout, mode = item[0]
        return streams(model, layout), mode == "overlap"

    for (layout, mode), rows in sorted(groups.items(), key=order):
        values = (median(row[k] for row in rows) for k in ("first_audio", "codes_done", "wall"))
        data = " | ".join(f"{v:,.1f}" for v in values)
        yield f"| {streams(model, layout)} | {mode} | {data} |"
    yield ""
    yield (
        f"{len(records)} measured replies, {len(records) // len(cases)} per cell. "
        f"The number of distinct float32 PCM hashes was {len({row['sha'] for row in records})}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "placement")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for model in ("tts", "omni"):
        table = "\n".join(summarize(args.root, model))
        if args.check:
            if table not in (HERE / "placement.md").read_text():
                raise SystemExit(f"stale {model} table")
        else:
            print(table)


if __name__ == "__main__":
    main()
