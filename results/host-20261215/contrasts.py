"""Paired changes, resampling whole launch blocks within each H100."""
from collections import defaultdict
from itertools import product

from pathlib import Path
import sys

from summary import rows, write

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blocks import paired_ratio


def changes(suite):
    if suite == "window":
        for depth in (1, 2):
            yield f"sender-{depth}", f"fifo-{depth}"
        for name in ("sender", "fifo"):
            yield name + "-2", name + "-1"
        return
    for flash in ("flash-2-50", "flash-2-0"):
        for baseline in ("vllm-on", "sglang-on"):
            yield flash, baseline
    if suite == "per-token":
        # Vary the wait without changing how many frames can be in flight.
        for depth in (1, 2):
            for wait in (50, 500):
                yield f"flash-{depth}-{wait}", f"flash-{depth}-0"
        for wait in (0, 50, 500):
            yield f"flash-2-{wait}", f"flash-1-{wait}"
        for name in ("vllm", "sglang"):
            yield name + "-on", name + "-off"
    else:
        yield "flash-2-50", "flash-2-0"


def contrasts(processes):
    metrics = {"cpu_us_per_token": ("cpu_seconds", "output_tokens"),
               "us_per_token": ("seconds", "output_tokens"),
               "correct_s": ("correct", "seconds"),
               "mean_ttft_p95_ms": ("mean_ttft_p95_ms", None)}
    groups = defaultdict(dict)
    blocks = list(product("ab", range(1, 5)))
    for row in processes:
        groups[row["suite"], row["case"]][row["card"], row["block"]] = row
    for suite in sorted({s for s, _ in groups}):
        for candidate, reference in changes(suite):
            for metric, (value, denominator) in metrics.items():
                # Each launch contains four passes. Using the same draws for
                # both systems keeps the comparison on the same card and round.
                def series(case):
                    data = groups[suite, case]
                    return [(data[k][value], data[k][denominator] if denominator else 1) for k in blocks]

                change, low, high, pairs = paired_ratio(series(candidate), series(reference))
                wins = sum(d > 0 if metric == "correct_s" else d < 0 for d in pairs)
                yield dict(suite=suite, candidate=candidate, reference=reference, metric=metric,
                           change_pct=change, low_pct=low, high_pct=high,
                           better_pairs=wins, pairs=len(pairs), min_pair_pct=min(pairs), max_pair_pct=max(pairs))


if __name__ == "__main__":
    write(contrasts(rows(True)))
