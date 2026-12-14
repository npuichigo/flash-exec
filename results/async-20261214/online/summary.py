"""Audit per-request timings. Use --extract to reduce bench-replay JSON Lines to the CSV format."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parent
TIMES = ("due_us", "start_us", "admit_us", "first_us", "last_us", "end_us")


def extract(path, out):
    columns = ["round", "mode", "index", "slot", *TIMES, "tokens", "sha256"]
    with path.open() as f, out.open("w") as dest:
        writer = csv.DictWriter(dest, columns, lineterminator="\n")
        writer.writeheader()
        for header in f:
            meta = json.loads(header)
            total = 0
            for i in range(meta["requests"]):
                row = json.loads(next(f))
                ids, us = row.pop("ids"), row.pop("at_us")
                if not ids or len(ids) != len(us) or us != sorted(us):
                    raise ValueError(f"invalid stream at {i}")
                total += len(ids)
                digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                writer.writerow(dict(row, round=meta["round"], mode=meta["mode"], index=i,
                                     first_us=us[0], last_us=us[-1], tokens=len(ids), sha256=digest))
            if total != meta["output_tokens"]:
                raise ValueError("invalid token total")


def analyze(path):
    pairs = defaultdict(dict)
    samples = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            mode = row["mode"]
            key = int(row["round"]), int(row["index"])
            times = [int(row[k]) for k in TIMES]
            if (times != sorted(times) or not 0 <= int(row["slot"]) < 8 or
                    mode in pairs[key] or int(row["tokens"]) < 1):
                raise ValueError(f"invalid request {key}")
            pairs[key][mode] = (times[0], row["sha256"])
            due, start, admit, first, _, end = times
            samples[mode].append((start-due, admit-start, first-admit, first-due, end-due))
    different = 0
    for entries in pairs.values():
        if set(entries) != {"callback", "composed"} or entries["callback"][0] != entries["composed"][0]:
            raise ValueError("unpaired requests")
        different += entries["callback"][1] != entries["composed"][1]
    print(f"{path.stem}  {len(pairs)} pairs  {different} different output hashes")
    print("  ms p50/p95     dispatch     queue        prefill      first token    total")
    for mode, sample in samples.items():
        def describe(xs):
            p95 = quantiles(xs, n=20, method="inclusive")[-1]
            return f"{median(xs)/1000:.3f}/{p95/1000:.3f}"
        print(f"  {mode:10s}", *(describe(xs) for xs in zip(*sample)))


def allocations(path):
    with path.open() as f:
        results = {(row["round"], int(row["n"]), row["mode"]):
                   (int(row["new_calls"]), int(row["bytes"])) for row in csv.DictReader(f)}
    for n in sorted({key[1] for key in results}):
        savings = []
        for trial in {key[0] for key in results if key[1] == n}:
            a = results[trial, n, "callback"]
            b = results[trial, n, "composed"]
            savings.append(tuple((x-y)/n for x, y in zip(a, b)))
        calls, size = map(median, zip(*savings))
        print(f"{path.stem}  n={n}  saved per request  {calls:g} allocations  {size:g} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, nargs=2, metavar=("JSONL", "CSV"))
    args = parser.parse_args()
    if args.extract:
        extract(*args.extract)
        analyze(args.extract[1])
    else:
        for file in sorted(ROOT.glob("*.csv")):
            (allocations if file.stem.startswith("allocations-") else analyze)(file)
