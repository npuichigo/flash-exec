"""Paired ratios for two cards with four launch blocks per card."""

from collections import Counter
from itertools import product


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


def paired_ratio(a, b):
    """Relative change in pooled rates. Keep each card and launch matched."""
    if len(a) != 8 or len(b) != 8:
        raise ValueError("need four launch blocks per card")

    def delta(ids):
        ratio_a = sum(a[i][0] for i in ids) / sum(a[i][1] for i in ids)
        ratio_b = sum(b[i][0] for i in ids) / sum(b[i][1] for i in ids)
        return 100 * (ratio_a / ratio_b - 1)

    low, high = bounds((delta(ids), count) for ids, count in resamples())
    pairs = [delta([j]) for j in range(8)]
    return delta(range(8)), low, high, pairs
