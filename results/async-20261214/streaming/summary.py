"""Check balanced ordering and equal work, then summarize the streaming benchmark."""
from collections import Counter
import csv
from pathlib import Path
from statistics import median, quantiles
import sys


def summarize(path):
    with Path(path).open(newline="") as file:
        rows = list(csv.DictReader(file))
    names = ("callback", "await_inline", "await_caller")
    for count, frames, samples in [(8, 128, 1024), (1, 3, 3)]:
        group = [r for r in rows if int(r["requests"]) == count]
        order = Counter((r["api"], int(r["position"])) for r in group)
        rounds = sorted({int(r["round"]) for r in group})
        if (not rounds or len(rounds) % 6 or len(group) != 3 * len(rounds)
                or any(order[api, pos] != len(rounds) // 3 for api in names for pos in range(3))):
            raise ValueError("expected complete, balanced trials")
        if len({(r["round"], r["api"]) for r in group}) != len(group):
            raise ValueError("repeated trial")
        if (len({r["hash"] for r in group}) != 1
                or any((int(r["frames"]), int(r["sampled"])) != (frames, samples) for r in group)):
            raise ValueError("output or GPU work differed")
        times = {(r["round"], r["api"]): float(r["end_ms"]) for r in group}
        for name in names:
            values = [times[str(i), name] for i in rounds]
            paired = [1000 * (value - times[str(i), "callback"]) for value, i in zip(values, rounds)]
            tail = quantiles(values, n=100, method="inclusive")[94]
            print(f"{count} {name:13s} {len(rounds):4d} trials   median {median(values):8.4f} ms"
                  f"   p95 {tail:8.4f} ms   paired delta {median(paired):+7.2f} us")


if __name__ == "__main__":
    summarize(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("h100.csv"))
