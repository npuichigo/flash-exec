"""Create a deterministic alternating load for the continuous service test."""

import argparse
import random
from pathlib import Path


def positions(seed):
    # Rescale within each phase. The two conditions share one request clock.
    rng = random.Random(seed)
    yield 0, "light"
    start = 0.0
    for _ in range(2):
        for count, rate, phase in [(140, 40, "light"), (519, 160, "busy")]:
            gaps = [rng.expovariate(1) for _ in range(count)]
            scale = count / (rate * sum(gaps))
            elapsed = 0.0
            for gap in gaps:
                elapsed += gap
                yield round((start + elapsed * scale) * 1e6), phase
            start += count / rate


def trace(seed):
    return "".join(f"{us}\n" for us, _ in positions(seed)).encode("ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1493)
    args = parser.parse_args()
    args.output.write_bytes(trace(args.seed))
