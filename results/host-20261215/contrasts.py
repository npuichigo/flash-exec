"""Paired changes, resampling whole launch blocks within each H100."""
from collections import Counter, defaultdict
from itertools import product

from summary import rows, write


def resamples():
    # The four launches on each card can be drawn in 4**4 ordered ways.
    # Collapse identical multisets without changing their probabilities.
    counts = Counter(tuple(sorted(ids)) for ids in product(range(4), repeat=4))
    for (a, na), (b, nb) in product(counts.items(), repeat=2):
        yield a + tuple(j + 4 for j in b), na * nb


def bounds(samples):
    # Nearest ranks at the 2.5th and 97.5th percentiles, including repeats.
    seen = 0
    lower = None
    for value, count in sorted(samples):
        seen += count
        if lower is None and seen * 40 >= 4**8:
            lower = value
        if seen * 40 >= 39 * 4**8:
            return lower, value
    raise ValueError("incomplete resampling distribution")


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
    draws = list(resamples())
    for suite in sorted({s for s, _ in groups}):
        for candidate, reference in changes(suite):
            for metric, (value, denominator) in metrics.items():
                # Each launch contains four passes. Using the same draws for
                # both systems keeps the comparison on the same card and round.
                def series(case):
                    data = groups[suite, case]
                    return [(data[k][value], data[k][denominator] if denominator else 1) for k in blocks]

                a, b = series(candidate), series(reference)

                def delta(ids):
                    ratio_a = sum(a[i][0] for i in ids) / sum(a[i][1] for i in ids)
                    ratio_b = sum(b[i][0] for i in ids) / sum(b[i][1] for i in ids)
                    return 100 * (ratio_a / ratio_b - 1)

                low, high = bounds((delta(ids), count) for ids, count in draws)
                pairs = [delta([j]) for j in range(8)]
                wins = sum(d > 0 if metric == "correct_s" else d < 0 for d in pairs)
                yield dict(suite=suite, candidate=candidate, reference=reference, metric=metric,
                           change_pct=delta(range(8)), low_pct=low, high_pct=high,
                           better_pairs=wins, pairs=len(pairs), min_pair_pct=min(pairs), max_pair_pct=max(pairs))


if __name__ == "__main__":
    write(contrasts(rows(True)))
