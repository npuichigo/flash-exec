"""Audit the waveform replays and derive the concurrent Qwen2.5-Omni tables."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median

from load_records import HERE, check_batches, levels, read_rows, write_csv
from load_report import statistics

DATA = HERE / "waveform"
LOADS = (4, 8, 16)
NAMES = {
    "default": "Fixed windows",
    "budget": "Limit replay size",
    "adaptive": "Combine pending codes",
    "split": "Add split BF16 projections",
    "prior": "Split BF16, repeated",
    "attention": "Fused diffusion blocks",
    "vocoder": "Add CUDA vocoder activation",
    "vllm": "vLLM-Omni",
}
PASSES = (1, 2, 3)


def requests(path):
    groups = dict(levels(read_rows(path), True, clients=LOADS))
    if any("error" in r for rows in groups.values() for r in rows):
        raise ValueError(f"unexpected failure in {path}")
    return groups


def extract(trace, warmup, records):
    """A level starts after its warmup drains. Each rendered row emits one event."""
    with warmup.open() as f:
        warm = [json.loads(line) for line in f]
    if Counter(r["clients"] for r in warm) != Counter({c: c for c in LOADS}):
        raise ValueError("unexpected warmup counts")
    groups = requests(records)
    with trace.open() as f:
        events = iter(csv.DictReader(f))
        measured = []
        for c, group in groups.items():
            for keep, replies in ((False, [r for r in warm if r["clients"] == c]), (True, group)):
                remaining = sum(len(r["arrivals"]) for r in replies)
                while remaining:
                    event = next(events, None)
                    if not event or tuple(event) != ("width", "rows", "lanes"):
                        raise ValueError("missing or invalid waveform event")
                    if not 1 <= int(event["rows"]) <= min(remaining, c):
                        raise ValueError("waveform batch crosses a measurement boundary")
                    remaining -= int(event["rows"])
                    if keep:
                        measured.append({"clients": c, **event})
        if next(events, None):
            raise ValueError("replay log extends past last reply")
    write_csv(records.with_name(records.stem + "-replays.csv"), measured)


def replays(stem, kind, groups, root, configuration):
    batches = dict(
        check_batches(
            root / f"{stem}-batches.csv", groups, True, 16, configuration=configuration
        )
    )
    with (root / f"{stem}-replays.csv").open() as f:
        reader = csv.reader(f)
        if next(reader, []) != ["clients", "width", "rows", "lanes"]:
            raise ValueError(f"unexpected replay columns for {stem}")
        rows = [tuple(map(int, r)) for r in reader]
    if sorted({c for c, *_ in rows}) != list(LOADS):
        raise ValueError(f"unexpected replay loads for {stem}")
    first = (configuration or {}).get("first_window", 48)
    regular = (configuration or {}).get("window", 96)
    row_limit = (configuration or {}).get("waveform_max_batch", 16)
    widest = 96 if kind in ("default", "budget") else 336
    widths = {first, *range(regular, widest + 1, 48)}
    for c, replies in groups.items():
        workload = [(w, n, lanes) for clients, w, n, lanes in rows if clients == c]
        for w, n, lanes in workload:
            if (
                not 1 <= n <= c
                or lanes > row_limit
                or lanes != 1 << (n - 1).bit_length()
                or w not in widths
                or (kind != "default" and w * lanes > 384)
            ):
                raise ValueError(f"unexpected waveform shape {stem} at {c} clients")
        actual = sum(n for w, n, lanes in workload)
        shared = sum(n for w, n, lanes in workload if n > 1)
        if (
            actual != sum(len(r["arrivals"]) for r in replies)
            or actual != sum(b["waveform_steps"] for b in batches[c])
            or shared != sum(b["waveform_shared"] for b in batches[c])
            or max(n for _, n, _ in workload) != max(b["waveform_peak"] for b in batches[c])
        ):
            raise ValueError(f"server, graph and client counts disagree for {stem} at {c}")
        yield c, {
            "replays": len(workload),
            "events": actual,
            "shared": shared,
            "positions": sum(w * lanes for w, _, lanes in workload),
            "padding": sum(w * (lanes - n) for w, n, lanes in workload),
            "peak": max(n for _, n, _ in workload),
        }


def measurements(kind, run, *, root=DATA, configuration=None):
    stem = f"{kind}-{run}"
    groups = requests(root / f"{stem}.csv")
    extra = {} if kind == "vllm" else dict(replays(stem, kind, groups, root, configuration))
    for c, rows in groups.items():
        stats = statistics(rows)
        sizes = [len(r["arrivals"]) for r in rows]
        if not extra and any(n != 1 for n in sizes):
            raise ValueError(f"unexpected audio streaming at {c} clients in {stem}")
        yield c, {
            "first_text": median(r["first_text_ms"] for r in rows) / 1000,
            "last_text": median(r["last_text_ms"] for r in rows) / 1000,
            "first": stats["median_first_ms"] / 1000,
            "start": stats["median_continuous_ms"] / 1000,
            "tail": stats["p95_continuous_ms"] / 1000,
            "finish": stats["median_wall_ms"] / 1000,
            "rate": stats["requests_s"],
            "audio": stats["audio_s_per_s"],
            "duration": sum(r["seconds"] for r in rows) / len(rows),
            "wall": stats["wall_s"],
            "chunks": sum(sizes),
            **extra.get(c, {}),
        }


def study():
    return {key: [dict(measurements(key, p)) for p in PASSES] for key in NAMES}


def aggregate(runs, c):
    return {k: median(r[c][k] for r in runs) for k in runs[0][c]}


def report(data):
    lines = [
        "# Waveform measurements and request logs",
        "",
        "[Interpretation and setup](../waveform.md) · [Audit script](../waveform.py)",
        "",
        "Each row below takes the median of three passes of 24 requests each.",
        "All 1,728 measured requests passed the text and speech checks.",
        "The four delay columns give first PCM, gap-free start, its p95 and",
        "full response in seconds. Other delays are medians. Audio s/s divides",
        "the sum of generated audio durations by the full measurement interval.",
        "",
        "| Policy | Clients | Req/s | Audio s/s | First | Gap-free | p95 | Full |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, runs in data.items():
        for c in LOADS:
            a = aggregate(runs, c)
            lines.append(
                f"| {NAMES[key]} | {c} | {a['rate']:.3f} | {a['audio']:.2f} | "
                f"{a['first']:.2f} | {a['start']:.2f} | {a['tail']:.2f} | {a['finish']:.2f} |"
            )
    lines += [
        "",
        "## Where the work went",
        "",
        "Each replay has a code width, real rows and padded lanes. Positions",
        "sum width × lanes. Padding counts only the unused lanes times width.",
        "An event belongs to one request. Several events can share a replay.",
        "Each value is a separate median over the three passes.",
        "",
        "| Policy | Clients | Replays | Events | Shared events | Peak real rows | Positions | Padding |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, runs in data.items():
        if key == "vllm":
            continue
        for c in LOADS:
            a = aggregate(runs, c)
            lines.append(
                f"| {NAMES[key]} | {c} | {a['replays']} | {a['events']} | {a['shared']} | "
                f"{a['peak']} | {a['positions']:,} | {a['padding']:,} |"
            )
    lines += [
        "",
        "## Individual passes",
        "",
        "The [client and server fields](../load/README.md) use",
        "the same units as the wider load study. The replay CSVs list launches",
        "in execution order with warmup launches removed. The first text and",
        "audio times are request medians, length is the mean audio duration",
        "per request and wall is the interval for all 24 requests. Times are",
        "in seconds. Each p95 is the 23rd ordered gap-free start in that pass.",
    ]
    for key, runs in data.items():
        lines.extend(["", f"### {NAMES[key]}", ""])
        for p, run in enumerate(runs, 1):
            name = f"{key}-{p}"
            link = f"Pass {p} · [Requests]({name}.csv)"
            if key != "vllm":
                link += f" · [Batches]({name}-batches.csv) · [Replays]({name}-replays.csv)"
            lines.extend([
                link, "",
                "| Clients | Wall | Req/s | Audio s/s | Text | Audio | p95 | Full | Length | Events |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for c, r in run.items():
                lines.append(
                    f"| {c} | {r['wall']:.2f} | {r['rate']:.3f} | {r['audio']:.2f} | "
                    f"{r['first_text']:.3f} | {r['first']:.2f} | {r['tail']:.2f} | "
                    f"{r['finish']:.2f} | {r['duration']:.2f} | {r['chunks']} |"
                )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument(
        "--extract", nargs=3, metavar=("TRACE", "WARMUP", "REQUESTS"), type=Path,
        help="save measured replays next to one exported client CSV",
    )
    args = parser.parse_args()
    if args.extract:
        extract(*args.extract)
        return
    result = report(study())
    target = DATA / "README.md"
    if args.check:
        if result != target.read_text():
            raise SystemExit(f"out of date {target}")
    else:
        target.write_text(result)


if __name__ == "__main__":
    main()
