"""Reduce one Nsight Systems node trace to per-launch attention durations."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent
KERNELS = ("::prepare_pages", "::PrefillWithKVCacheKernel", "::decode_pages", "::merge_pages")
FIELDS = ("layers", "overlap_ns", "prefill_ns", "decode_ns", "merge_ns", "elapsed_ns")


def extract(db):
    names = {i: k for i, name in db.execute("SELECT id, value FROM StringIds")
             for k in KERNELS if k in name}
    if set(names.values()) != set(KERNELS):
        raise ValueError("expected FlashInfer prefill and paged decode kernels")
    launches = defaultdict(lambda: defaultdict(list))
    clause = ",".join("?" for _ in names)
    sql = f"""SELECT correlationId, demangledName, start, end FROM CUPTI_ACTIVITY_KIND_KERNEL
              WHERE graphNodeId IS NOT NULL AND demangledName IN ({clause}) ORDER BY start"""
    for launch, key, start, end in db.execute(sql, list(names)):
        launches[launch][names[key]].append((start, end))
    for group in launches.values():
        prepare, prefill, decode, merge = (group[k] for k in KERNELS)
        if not (prefill and decode):
            continue
        if any(len(v) != 28 for v in group.values()):
            raise ValueError("expected a complete 28-layer mixed Qwen3-0.6B graph")
        overlap = prompt = pages = reduce = elapsed = 0
        for (_, ready), (a, b), (c, d), (e, f) in zip(prepare, prefill, decode, merge, strict=True):
            if not (ready < min(b, d) and c <= e and d <= f):
                raise ValueError("unordered or unmatched attention kernels")
            # Intersect prefill with the union of decode and merge. The
            # profiler can report slight overlap even at a serial boundary.
            overlap += max(0, min(b, d) - max(a, c))
            overlap += max(0, min(b, f) - max(a, d, e))
            prompt += b - a
            pages += d - c
            reduce += f - e
            elapsed += max(b, f) - ready
        yield len(prefill), overlap, prompt, pages, reduce, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, help="Nsight Systems SQLite file for one run")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.extract:
        with sqlite3.connect(args.extract.resolve().as_uri() + "?mode=ro", uri=True) as db:
            data = list(extract(db))
        if not data:
            raise ValueError("no mixed graphs found")
        writer.writerow(FIELDS)
        writer.writerows(data)
        return
    writer.writerow(["graph", "launches", "layers", *(k.replace("_ns", "_us") for k in FIELDS[1:])])
    for label in ("serial", "parallel"):
        with (ROOT / f"{label}.csv").open() as f:
            source = csv.DictReader(f)
            if source.fieldnames != list(FIELDS):
                raise ValueError("unexpected trace header")
            rows = [[int(r[k]) for k in FIELDS] for r in source]
        if not rows or any(n != 28 or not 0 <= ov <= min(p, d + m) or total <= 0
                           for n, ov, p, d, m, total in rows):
            raise ValueError("unexpected trace durations")
        layers, *sums = map(sum, zip(*rows))
        writer.writerow([label, len(rows), layers, *(round(t / layers / 1000, 5) for t in sums)])


if __name__ == "__main__":
    main()
