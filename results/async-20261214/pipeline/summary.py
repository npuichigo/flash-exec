"""Check mirrored orders and bootstrap paired differences by two-round block."""
import argparse
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from random import Random
from statistics import median
import sys

ARMS = set(product(("compute", "copy"), ("1", "2"), ("sender", "direct")))
DEFAULT = "copy", "2", "sender"
CONTROLS = {"direct FIFO": ("copy", "2", "direct"),
            "one frame": ("copy", "1", "sender"),
            "one stream": ("compute", "2", "sender"),
            "one frame and stream": ("compute", "1", "sender")}


def read(path):
    with path.open() as data:
        rows = list(csv.DictReader(data))
    if not rows or len(rows) % 16:
        raise ValueError(f"incomplete block in {path}")
    configs = {(r["batch"], r["steps"], r["seed"]) for r in rows}
    if len(configs) != 1:
        raise ValueError(f"inconsistent settings in {path}")
    rounds = []
    for i in range(0, len(rows), 8):
        run = {}
        for j, row in enumerate(rows[i:i+8]):
            first, end = float(row["first_ms"]), float(row["end_ms"])
            if (not 0 < first <= end or not isfinite(end) or not 0 <= int(row["hash"]) < 2**64
                    or (int(row["round"]), int(row["position"])) != (i // 8, j)):
                raise ValueError(f"bad record in {path} at {i+j}")
            run[row["readback"], row["depth"], row["api"]] = row
        if set(run) != ARMS or (i % 16 and list(run) != list(reversed(rounds[-1]))):
            raise ValueError(f"unbalanced order in {path} at {i}")
        rounds.append(run)
    return configs.pop(), rounds


def estimate(path, clock):
    (batch, steps, seed), runs = read(path)
    rng = Random(527)
    for name, control in CONTROLS.items():
        pairs = [(r[DEFAULT], r[control]) for r in runs]
        differences = [1000 * (float(a[clock]) - float(b[clock])) for a, b in pairs]
        blocks = list(zip(differences[::2], differences[1::2], strict=True))
        samples = sorted(median(d for block in rng.choices(blocks, k=len(blocks)) for d in block)
                         for _ in range(2000))
        yield dict(batch=batch, steps=steps, seed=seed, clock=clock, control=name, pairs=len(pairs),
                   mismatches=sum(a["hash"] != b["hash"] for a, b in pairs),
                   sender_ms=median(float(a[clock]) for a, _ in pairs),
                   control_ms=median(float(b[clock]) for _, b in pairs),
                   delta_us=median(differences), lower_us=samples[50], upper_us=samples[-51])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    paths = args.paths or sorted(Path(__file__).parent.glob("h100-*.csv"))
    if not paths:
        parser.error("provide at least one pipeline trace")
    rows = [r for p in paths for clock in ("first_ms", "end_ms") for r in estimate(p, clock)]
    writer = csv.DictWriter(sys.stdout, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})
