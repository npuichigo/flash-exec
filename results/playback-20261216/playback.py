"""Extract and verify closed-loop Qwen3-TTS records for two scheduling policies."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import sys
from collections import Counter
from io import StringIO
from itertools import groupby
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "speech-20261215"))
from load_records import levels, log_rows, warm_completions
from report import TEXTS, edits, words

CLIENTS = (8, 32, 64)
COUNT = 768
PROFILES = (
    "fifo4",
    "deadline4",
    "fifo16",
    "deadline16",
    "rank16",
    "refill16",
    "fixed16",
    "broad16",
    "mixed-fifo4",
    "mixed-deadline4",
    "mixed-fifo16",
    "mixed-deadline16",
)
FIELDS = (
    "clients",
    "index",
    "client",
    "start_ns",
    "wall_ns",
    "frames",
    "first_ns",
    "limiting_ns",
    "prior_samples",
    "lead_ms",
    "transcript",
)


def observation(row):
    initial = [row[k] for k in FIELDS[:3]]
    initial.extend(round(row[k] * 1_000_000) for k in ("start_ms", "wall_ms"))
    if "error" in row:
        if row["error"] != "IncompleteRead":
            raise ValueError(f"unexpected error {row['error']}")
        return [*initial, 0, 0, 0, 0, 0, ""]
    # Keep the read that sets the greatest lower bound on uninterrupted
    # start time. The client counted only complete samples before that read.
    seen = 0
    limits = []
    for ms, size in row["arrivals"]:
        limits.append((ms - (seen // 2) / 24, ms, seen // 2))
        seen += size
    start, arrival, before = max(limits, key=lambda x: x[0])
    if seen % 3840 or abs(start - row["continuous_ms"]) > 1e-6:
        raise ValueError(f"bad duration or playback clock {row['id']}")
    first = round(1_000_000 * row["first_ms"])
    limiting = round(1_000_000 * arrival)
    for ms in (0, 10):
        if (start - row["first_ms"] > ms) != (
            24 * (limiting - first - 1_000_000 * ms) > 1_000_000 * before
        ):
            raise ValueError("rounding changes a stall classification")
    return [
        *initial,
        seen // 3840,
        first,
        limiting,
        before,
        round(row["lead_ms"]),
        row["transcript"],
    ]


def extract(name, logs, checked, dest):
    profile = name.split(".")[1]
    binary = (logs / f"{name}.sha").read_text().strip()
    chunk = 16 if profile.endswith("16") else 4
    stream = log_rows(checked / f"{name}.jsonl", False, False, None, seeded=True)
    groups = dict(levels(stream, False, clients=CLIENTS, attempts=COUNT))
    warmed = warm_completions(logs / name / "warmup.jsonl")
    replies = iter(
        json.loads(obj)
        for obj in re.findall(r'{"schedule": .*?}}}', (logs / f"{name}.server").read_text())
    )
    raw = StringIO()
    output = csv.writer(raw, lineterminator="\n")
    output.writerow(FIELDS)
    summary = []
    for c, rows in groups.items():
        for _ in range(warmed[c]):
            next(replies)
        complete = [r for r in rows if "error" not in r]
        frames = Counter()
        peak = chunks = 0
        for _ in complete:
            reply = next(replies)
            if (
                reply["schedule"] != "overlap"
                or reply["replay_streams"] != 2
                or reply["mix_prompts"] != profile.startswith("mixed-")
                or reply["chunk"] != chunk
                or reply["playback_reserve_ms"] != (None if "fifo" in profile else 20)
            ):
                raise ValueError(f"{name} has an unexpected configuration")
            gen, codec = (reply["batches"][s] for s in ("talker", "codec"))
            if (
                gen["steps"] != 1 + reply["frames"]
                or codec["steps"] != reply["chunks"]
                or not 0 <= reply["slot"] < 64
                or not 0 < codec["peak"] <= c
                or not 0 < gen["peak"] <= c
            ):
                raise ValueError(f"{name} has invalid batch counters")
            frames[reply["frames"]] += 1
            peak = max(peak, gen["peak"])
            chunks += reply["chunks"]
        if frames != Counter(round(r["seconds"] / 0.08) for r in complete):
            raise ValueError(f"{name} has different server and client durations")
        digest = hashlib.sha256()
        for r in rows:
            output.writerow(observation(r))
            digest.update(bytes.fromhex(r.get("sha256", "00" * 32)))
        summary.append(
            {
                "name": name,
                "clients": c,
                "peak": peak,
                "chunks": chunks,
                "warm_failed": c - warmed[c],
                "library_digest": binary,
                "pcm_digest": digest.hexdigest(),
            }
        )
    if next(replies, None) is not None:
        raise ValueError(f"extra server records in {name}")
    (dest / f"{name}.csv.gz").write_bytes(gzip.compress(raw.getvalue().encode(), mtime=0))
    return summary


def p95(xs):
    return sorted(xs)[math.ceil(len(xs) * 0.95) - 1]


def metrics(name, c, records, server):
    if len(records) != COUNT or not 0 < int(server["peak"]) <= c:
        raise ValueError(f"wrong load for {name} at {c}")
    available = [0] * c
    first, starts, gaps, audible = [], [], [], []
    matched = frames = word_errors = reference_words = 0
    beginning = min(r["start_ns"] for r in records)
    for i, r in enumerate(records):
        client = r["client"]
        if (
            r["index"] != i
            or not 0 <= client < c
            or i < c
            and i != client
            or r["start_ns"] + 2 < available[client]
            or r["wall_ns"] <= 0
        ):
            raise ValueError(f"invalid closed-loop order in {name}")
        available[client] = r["start_ns"] + r["wall_ns"]
        n = r["frames"]
        if not n:
            if any(r[k] for k in FIELDS[6:]):
                raise ValueError(f"unexpected output on failed reply in {name}")
            continue
        before = r["prior_samples"]
        if not (
            0 < n <= 256
            and 0 <= before < 1920 * n
            and 0 <= r["first_ns"] <= r["limiting_ns"] <= r["wall_ns"]
            and 0 <= r["lead_ms"] < 80 * n
        ):
            raise ValueError(f"invalid audio record in {name}")
        frames += n
        first.append(r["first_ns"] / 1_000_000)
        late = 24 * (r["limiting_ns"] - r["first_ns"]) - before * 1_000_000
        gaps.append(max(0, late) / 24_000_000)
        starts.append(first[-1] + gaps[-1])
        audible.append(starts[-1] + r["lead_ms"])
        target = words(TEXTS[i % 3])
        transcript = words(r["transcript"])
        matched += transcript == target
        reference_words += len(target)
        word_errors += edits(target, transcript)
    wall = (max(available) - beginning) / 1e9
    chunks = int(server["chunks"])
    if not len(first) <= chunks <= frames:
        raise ValueError("invalid delivery count")
    return {
        "complete": len(first),
        "failed": COUNT - len(first),
        "stalls": sum(v > 0 for v in gaps),
        "over_10_ms": sum(v > 10 for v in gaps),
        "exact": matched,
        "word_errors": word_errors,
        "reference_words": reference_words,
        "wer_pct": 100 * word_errors / reference_words,
        "warm_failed": int(server["warm_failed"]),
        "peak": int(server["peak"]),
        "median_first_ms": median(first),
        "p95_first_ms": p95(first),
        "p95_start_ms": p95(starts),
        "p95_gap_ms": p95(gaps),
        "median_audible_ms": median(audible),
        "calls_per_reply": chunks / len(first),
        "audio_s_s": frames * 0.08 / wall,
        "replies_s": len(first) / wall,
    }


def read_records(path):
    with gzip.open(path, "rt", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames) != FIELDS:
            raise ValueError("unexpected playback record")
        for r in reader:
            yield {k: int(v) if k != "transcript" else v for k, v in r.items()}


def render(rows):
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.3f}" if isinstance(v, float) else v for k, v in row.items()})
    return out.getvalue()


def summarize(root, names):
    with (root / "servers.csv").open() as f:
        servers = list(csv.DictReader(f))
    if [(s["name"], int(s["clients"])) for s in servers] != [
        (name, c) for name in names for c in CLIENTS
    ]:
        raise ValueError("incomplete set of server counts")
    binaries = {}
    for s in servers:
        profile = s["name"].split(".")[1]
        build = profile if profile in ("rank16", "refill16", "fixed16", "broad16") else "main"
        for key in ("pcm_digest", "library_digest"):
            if not re.fullmatch(r"[a-f0-9]{64}", s[key]):
                raise ValueError(f"missing {key}")
        if binaries.setdefault(build, s["library_digest"]) != s["library_digest"]:
            raise ValueError(f"binary changed during the study for {build}")
    if len(set(binaries.values())) != len(binaries):
        raise ValueError("control builds must use different binaries")
    counters = iter(servers)
    runs = []
    for name in names:
        block, profile = name.split(".")
        records = read_records(root / f"{name}.csv.gz")
        groups = [(c, list(g)) for c, g in groupby(records, key=lambda r: r["clients"])]
        if tuple(c for c, _ in groups) != CLIENTS:
            raise ValueError(f"incomplete pass {name}")
        for c, rows in groups:
            stats = metrics(name, c, rows, next(counters))
            runs.append(dict(profile=profile, block=block, clients=c, **stats))

    combined = []
    for profile in PROFILES:
        for c in CLIENTS:
            matches = [r for r in runs if r["profile"] == profile and r["clients"] == c]
            if not matches:
                continue
            values = {"profile": profile, "clients": c, "passes": len(matches)}
            for k in matches[0]:
                if k in values or k == "block":
                    continue
                if k == "peak":
                    aggregate = min
                elif k in (
                    "complete",
                    "failed",
                    "stalls",
                    "over_10_ms",
                    "exact",
                    "warm_failed",
                    "word_errors",
                    "reference_words",
                ):
                    aggregate = sum
                elif k == "wer_pct":
                    values[k] = (
                        100
                        * sum(r["word_errors"] for r in matches)
                        / sum(r["reference_words"] for r in matches)
                    )
                    continue
                else:
                    aggregate = median
                values[k] = aggregate(r[k] for r in matches)
            combined.append(values)
    return {"passes.csv": render(runs), "summary.csv": render(combined)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, help="source server logs and client directories")
    parser.add_argument("--checked", type=Path, help="output directory from verify_audio.py")
    parser.add_argument(
        "--out", type=Path, help="write a fresh report outside the published results"
    )
    args = parser.parse_args()
    names = [f"{b}.{p}" for b in "abcd" for p in PROFILES]
    if args.logs or args.checked or args.out:
        if not (args.logs and args.checked and args.out) or args.out.resolve() == HERE:
            parser.error("supply --logs, --checked and a separate --out together")
        root = args.out
        root.mkdir(parents=True, exist_ok=True)
        counters = [
            row for name in names for row in extract(name, args.logs, args.checked, root)
        ]
        (root / "servers.csv").write_text(render(counters))
        for file, text in summarize(root, names).items():
            (root / file).write_text(text)
    else:
        for file, text in summarize(HERE, names).items():
            if text != (HERE / file).read_text():
                raise SystemExit(f"stale {file}")
        print(
            f"Verified {len(names)} passes and {COUNT * len(CLIENTS) * len(names):,} attempts"
        )


if __name__ == "__main__":
    main()
