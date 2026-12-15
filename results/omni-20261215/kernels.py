"""Measure concurrent CUDA Graph kernels in the three NVTX request ranges."""

import argparse
import json
import sqlite3
from itertools import combinations
from pathlib import Path

SCHEDULES = ("serial", "text-first", "overlap")
STAGES = ("thinker", "talker", "token2wav")


def intersection(a, b):
    """Common time in two sorted lists of disjoint half-open intervals."""
    total = i = j = 0
    while i < len(a) and j < len(b):
        start, end = a[i]
        other_start, other_end = b[j]
        total += max(0, min(end, other_end) - max(start, other_start))
        if end <= other_end:
            i += 1
        else:
            j += 1
    return total


def kernels(db, schedule):
    bounds = db.execute(
        "SELECT start, end FROM NVTX_EVENTS WHERE text = ? AND end IS NOT NULL", (schedule,)
    ).fetchall()
    if len(bounds) != 1:
        raise ValueError(f"expected one NVTX range named {schedule}")
    # Exclude media preparation and copies. Only replayed graph kernels
    # have a graph node ID. Merge overlapping intervals within each stream.
    query = """
        SELECT streamId, start, end FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE graphNodeId <> 0 AND start >= ? AND end <= ? ORDER BY start
    """
    intervals, counts = {}, {}
    for stream, start, end in db.execute(query, bounds[0]):
        counts[stream] = counts.get(stream, 0) + 1
        spans = intervals.setdefault(stream, [])
        if spans and start <= spans[-1][1]:
            spans[-1][1] = max(end, spans[-1][1])
        else:
            spans.append([start, end])
    if len(intervals) != 3:
        raise ValueError("expected three CUDA streams, use --cuda-graph-trace=node")
    return intervals, counts


def analyze(db):
    results = {}
    for schedule in SCHEDULES:
        intervals, counts = kernels(db, schedule)
        # Learn the stream mapping from first activity in the strictly serial
        # control. All three replays use the same streams and graph executables.
        if schedule == "serial":
            streams = dict(zip(STAGES, intervals))
        if set(streams.values()) != set(intervals):
            raise ValueError("schedules used different CUDA streams")
        spans = {name: intervals[stream] for name, stream in streams.items()}
        results[schedule] = {
            "kernels": {key: counts[stream] for key, stream in streams.items()},
            "active_ns": {key: sum(b - a for a, b in spans[key]) for key in STAGES},
            "concurrent_ns": {
                f"{a}+{b}": intersection(spans[a], spans[b]) for a, b in combinations(STAGES, 2)
            },
        }
    if any(results["serial"]["concurrent_ns"].values()):
        raise ValueError("a serial stage overlapped another stage")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="SQLite export of the --profile run")
    args = parser.parse_args()
    with sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True) as db:
        print(json.dumps(analyze(db), indent=2))


if __name__ == "__main__":
    main()
