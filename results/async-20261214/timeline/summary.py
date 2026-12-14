"""Compare GPU execution with host observation, without joining two passes."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys

from frames import read

ROOT = Path(__file__).resolve().parent
WAITS = (0, 50, 500)


def load(name, depth, us):
    frames = read(ROOT / "frames" / (name + ".csv"), depth)
    report = json.loads((ROOT / "reports" / (name + ".json")).read_text())
    expected = dict(engine="native", qwen35=False, slots=128, clients=64, context=2048,
                    rows=8192, depth=depth, poll_us=us, max_tokens=512, repeat=1,
                    policies=["continuous"], warmup=2, warmup_questions=128, warmup_cap=512,
                    workload_sha256="e0df94ac719c0dc40df6165302fb89210b8fc425d4c4d732857daec40b525704")
    if any(report[k] != v for k, v in expected.items()):
        raise ValueError(f"unexpected configuration in {name}")
    run, = report["runs"]
    if run["requests"] != 1319 or abs(run["seconds"] - frames[-1].observed * 1e-9) > 0.01:
        raise ValueError(f"incomplete timed interval in {name}")
    extra = sum(f.ids for f in frames) - run["output_tokens"]
    if not 0 <= extra <= (depth - 1) * run["stopped"]:
        raise ValueError(f"inconsistent ID counts in {name}")
    return frames, run


def series(depth, us):
    for order in "ab":
        name = f"{depth}-{us}.{order}"
        yield name, *load(name, depth, us)


def check_delivery(frames, run, raw, depth, us):
    """Check the frame accounting against the host's per-request delivery log."""
    with raw.open() as stream:
        header = json.loads(next(stream))
        if (header["seconds"], header["depth"], header["poll_us"]) != (run["seconds"], depth, us):
            raise ValueError(f"wrong replay in {raw}")
        stops = (151645, 151643)
        deliveries = sorted((t * 1000, token in stops) for r in map(json.loads, stream)
                            for t, token in zip(r["at_us"], r["ids"], strict=True))
    # The two clocks have different origins. Require one nonnegative
    # offset that places all IDs after their successful event query and
    # before the next one. Timestamps in the client are truncated to µs.
    lower, upper = 0, frames[-1].observed
    used, discard = 0, 0
    for i, frame in enumerate(frames):
        count = frame.ids - discard
        group = deliveries[used:used + count]
        if count <= 0 or len(group) != count:
            raise ValueError(f"wrong delivery count in {raw} at frame {i}")
        lower = max(lower, frame.observed - group[0][0])
        if i + 1 < len(frames):
            upper = min(upper, frames[i + 1].observed - group[-1][0])
        discard = (depth - 1) * sum(stop for _, stop in group)
        used += count
    if lower >= upper or used != len(deliveries) or used != run["output_tokens"]:
        raise ValueError(f"inconsistent delivery timestamps or counts in {raw}")


def row(depth, us, raw=None):
    passes = list(series(depth, us))
    if raw is not None:
        for name, frames, run in passes:
            check_delivery(frames, run, raw / (name + ".jsonl"), depth, us)
    transitions = [pair for _, frames, _ in passes for pair in zip(frames, frames[1:])]
    ids = sum(f.ids for _, frames, _ in passes for f in frames)
    returned = sum(r["output_tokens"] for _, _, r in passes)

    def percent(predicate):
        return 100 * sum(predicate(p, q) for p, q in transitions) / len(transitions)

    def us_median(interval):
        return median(interval(p, q) for p, q in transitions) / 1000

    return dict(depth=depth, poll_us=us, passes=len(passes), transitions=len(transitions),
                queued_before_copy_pct=percent(lambda p, q: q.queued < p.copy),
                queued_before_observed_pct=percent(lambda p, q: q.queued < p.observed),
                started_before_copied_pct=percent(lambda p, q: q.start < p.copied),
                started_before_observed_pct=percent(lambda p, q: q.start < p.observed),
                median_lead_us=us_median(lambda p, q: p.observed - q.start),
                median_gap_us=us_median(lambda p, q: q.start - p.finish),
                median_host_delay_us=us_median(lambda p, q: p.observed - p.copied),
                returned=returned, extra=ids - returned,
                stopped=sum(r["stopped"] for _, _, r in passes),
                min_correct=min(r["strict_hits"] for _, _, r in passes),
                max_correct=max(r["strict_hits"] for _, _, r in passes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="also verify delivery in this directory of JSONL files")
    args = parser.parse_args()
    rows = [row(depth, us, args.raw) for us in WAITS for depth in (1, 2)]
    writer = csv.DictWriter(sys.stdout, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
