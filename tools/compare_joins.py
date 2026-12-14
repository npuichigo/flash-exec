"""Compare interleaved one-token MTP joins from bench-verify, with paired intervals."""
import argparse
import csv
from pathlib import Path

import numpy as np

CASES = ("fixed1", "fixed8", "short1", "short8", "mixed")
ARMS = ("sender", "manual")
CLOCKS = ("first_ms", "end_ms", "released_ms")


def read(path):
    pairs = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = row["case"], int(row["round"])
            arm = row["join"]
            if row["mode"] != "mtp" or key[0] not in CASES or arm not in ARMS or key[1] < 0:
                raise ValueError(f"{path}: expected a paired MTP trace")
            by_arm = pairs.setdefault(key, {})
            if arm in by_arm:
                raise ValueError(f"{path}: duplicate {arm} in {key}")
            first, end, released = (float(row[k]) for k in CLOCKS)
            if not (0 < first <= end <= released < float("inf")):
                raise ValueError(f"{path}: bad clocks in {key}")
            by_arm[arm] = row
    if not pairs:
        raise ValueError(f"{path}: no data")
    count = max(i for _, i in pairs) + 1
    if count % 8 or len(pairs) != count * len(CASES):
        raise ValueError(f"{path}: use complete groups of eight rounds")
    for key, by_arm in pairs.items():
        if set(by_arm) != set(ARMS) or {r["position"] for r in by_arm.values()} != {"0", "1"}:
            raise ValueError(f"{path}: missing pair for {key}")
    for case in CASES:
        for i in range(0, count, 2):
            if pairs[case, i]["sender"]["position"] == pairs[case, i + 1]["sender"]["position"]:
                raise ValueError(f"{path}: unbalanced run order for {case} round {i}")
    return {case: [tuple(pairs[case, i][arm] for arm in ARMS) for i in range(count)]
            for case in CASES}


def compare(paths, clock):
    traces = [read(p) for p in paths]
    vocab = {r["draft_vocab"] for trace in traces for group in trace.values()
             for pair in group for r in pair}
    if len(vocab) != 1:
        raise ValueError("compare one draft vocabulary at a time")
    rng = np.random.default_rng(212)
    print(f"Draft rows {vocab.pop()}, clock {clock}. Delta = sender minus manual.")
    print("case     pairs  mismatches   sender ms   manual ms    delta us   95% interval (us)")
    for case in CASES:
        batches = [trace[case] for trace in traces]
        pairs = [pair for batch in batches for pair in batch]
        fields = ("requests", "inputs", "tokens", "hash")
        mismatches = sum(any(a[k] != b[k] for k in fields) for a, b in pairs)
        times = np.array([[float(r[clock]) for r in pair] for pair in pairs])
        sender, manual = np.median(times, axis=0)
        diff = (times[:, 0] - times[:, 1]) * 1000
        # One block covers a rotation of all eight single-request prompts.
        # Resample within each process so each load order keeps its weight.
        draws = []
        for part in np.split(diff, np.cumsum([len(b) for b in batches])[:-1]):
            blocks = part.reshape(-1, 8)
            draws.append(blocks[rng.integers(len(blocks), size=(6000, len(blocks)))])
        centers = np.median(np.concatenate(draws, axis=1), axis=(1, 2))
        lo, hi = np.percentile(centers, [2.5, 97.5])
        print(f"{case:7s} {len(pairs):6} {mismatches:11} {sender:11.4f} {manual:11.4f}"
              f" {np.median(diff):11.1f}  [{lo:8.1f}, {hi:7.1f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--clock", choices=CLOCKS, default="end_ms")
    args = parser.parse_args()
    compare(args.paths, args.clock)
