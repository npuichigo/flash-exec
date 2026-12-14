"""Validate paired observations and resample complete AB/BA blocks."""
from collections import Counter
import csv
from pathlib import Path
import random
from statistics import median
import sys


def summarize(path):
    with path.open() as file:
        rows = list(csv.DictReader(file))
    rng = random.Random(232)
    if {r["requests"] for r in rows} != {"1", "8"}:
        raise ValueError("expected batches of 1 and 8")
    for size in (8, 1):
        group = [r for r in rows if int(r["requests"]) == size]
        work = Counter((r["hash"], r["frames"], r["sampled"]) for r in group)
        if len(work) != 1:
            raise ValueError(f"inconsistent work for {size} requests")
        rounds = len(group) // 2
        if not rounds or rounds % 2 or 2 * rounds != len(group):
            raise ValueError("incomplete block")
        names = tuple(sorted({r["api"] for r in group}))
        if names not in (("callback", "starts_on"), ("custom", "nvexec")):
            raise ValueError(f"unexpected comparison {names}")
        for i in range(0, len(group), 4):
            block = group[i:i+4]
            if ([int(r["round"]) for r in block] != [i//2, i//2, i//2+1, i//2+1]
                    or [r["position"] for r in block] != ["0", "1", "0", "1"]
                    or sorted(r["api"] for r in block[:2]) != list(names)
                    or [r["api"] for r in block] != [r["api"] for r in reversed(block)]):
                raise ValueError(f"unbalanced block starting at round {i//2}")
        print(f"{path.name}  {size} requests  {rounds} pairs  hash, frames, samples {next(iter(work))}")
        for field in ("first_ms", "end_ms", "released_ms"):
            a, b = ([float(r[field]) for r in group if r["api"] == name] for name in names)
            diff = [1000 * (y-x) for x, y in zip(a, b)]
            blocks = list(zip(diff[::2], diff[1::2]))
            boot = sorted(median(v for pair in rng.choices(blocks, k=len(blocks)) for v in pair)
                          for _ in range(2000))
            print(f"  {field:12} {median(a):10.5f} vs {median(b):10.5f}  "
                  f"paired {median(diff):+7.2f} us  95% [{boot[50]:.2f}, {boot[-51]:.2f}]")


if __name__ == "__main__":
    for source in sys.argv[1:] or sorted(Path(__file__).parent.glob("h100-*.csv")):
        summarize(Path(source))
