"""Summarize warm replays, matching one request under three schedules."""

import argparse
import csv
import io
import json
from collections import defaultdict
from itertools import accumulate
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SCHEDULES = ("serial", "text-first", "overlap")
TIMES = (
    "first_text",
    "text_done",
    "talk_start",
    "first_code",
    "codes_done",
    "render_start",
    "first_audio",
    "done",
)


def playback(row):
    """Return minimum queued audio and earliest continuous playback in ms.

    Evaluate each chunk against a clock started on the first callback.
    A negative lead means that much extra buffering was necessary.
    """
    arrivals, frames = zip(*row["deliveries"])
    if tuple(sorted(arrivals)) != arrivals or min(frames) <= 0:
        raise ValueError("invalid chunk order or size")
    if sum(frames) != row["replay"]["speech_codes"] * 480:
        raise ValueError("sample count disagrees with the number of speech codes")
    if len(arrivals) != row["replay"]["chunks"]:
        raise ValueError("missing audio chunk")
    deadlines = (arrivals[0] + n / 24 for n in accumulate(frames))
    lead = min((due - t for due, t in zip(deadlines, arrivals[1:])), default=0)
    return lead, arrivals[0] - min(0, lead)


def summarize(report):
    groups, trials = defaultdict(list), defaultdict(dict)
    for row in report["runs"]:
        name, mode = row["case"], row["schedule"]
        trial = trials[(name, row["round"])]
        if mode in trial:
            raise ValueError("duplicate replay in one round")
        trial[mode] = row
        groups[(name, mode)].append(row)
    for trial in trials.values():
        if set(trial) != set(SCHEDULES):
            raise ValueError("expected all three schedules in each round")
    for name in dict.fromkeys(r["case"] for r in report["runs"]):
        for mode in SCHEDULES:
            rows = groups[(name, mode)]
            times = [r["replay"] for r in rows]
            lead, smooth = zip(*(playback(r) for r in rows))
            matches = sum(
                all(
                    r[k] == trials[(name, r["round"])]["serial"][k] for k in ("text", "code_digest")
                )
                for r in rows
            )
            yield {
                "case": name,
                "first_window": report["settings"]["first_window"],
                "window": report["settings"]["window"],
                "schedule": mode,
                "runs": len(rows),
                "match_serial": matches,
                **{k + "_ms": median(t[k] for t in times) for k in TIMES},
                "first_audio_min_ms": min(t["first_audio"] for t in times),
                "first_audio_max_ms": max(t["first_audio"] for t in times),
                "min_lead_ms": min(lead),
                "late_replies": sum(v < 0 for v in lead),
                "smooth_start_ms": median(smooth),
                **{
                    k: median(r[k] for r in rows) for k in ("prepare_ms", "request_ms", "thread_ms")
                },
                **{
                    k: median(t[k] for t in times)
                    for k in ("text_tokens", "speech_codes", "chunks")
                },
            }


def table(files):
    out = io.StringIO()
    writer = None
    for path in files:
        for row in summarize(json.loads(path.read_text())):
            if writer is None:
                writer = csv.DictWriter(out, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*", help="JSON reports from benchmarks/omni.py")
    args = parser.parse_args()
    files = args.files or [
        HERE / name for name in ("measurements.json", "start24.json", "start96.json")
    ]
    print(table(files), end="")


if __name__ == "__main__":
    main()
