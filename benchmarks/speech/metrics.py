"""Client timing for mono PCM16 at 24 kHz. No server clocks are involved."""

import array
import sys
from hashlib import sha256
from math import isfinite

RATE = 24000
BLOCK = RATE // 100  # 10 ms
THRESHOLD = BLOCK * (0.01 * 32768) ** 2  # -40 dBFS RMS relative to full scale


def leading_samples(pcm):
    """Locate the first complete 10 ms block above the energy floor."""
    for pos in range(0, len(pcm) - BLOCK * 2 + 1, BLOCK * 2):
        samples = array.array("h", pcm[pos : pos + BLOCK * 2])
        if sys.byteorder == "big":
            samples.byteswap()
        if sum(x * x for x in samples) >= THRESHOLD:
            return pos // 2
    raise ValueError("no nonquiet audio in the response")


def playback(arrivals, lead):
    """Return earliest uninterrupted start and first nonquiet block arrival.

    An arrival is the elapsed time in ms and the number of new PCM bytes.
    Only complete samples that arrived earlier can cover a delay.
    """
    seen = 0
    start = 0.0
    active = None
    previous = 0.0
    for ms, size in arrivals:
        if not isfinite(ms) or ms < previous or size <= 0:
            raise ValueError("invalid PCM arrival")
        previous = ms
        start = max(start, ms - 1000 * (seen // 2) / RATE)
        seen += size
        if active is None and seen >= 2 * (lead + BLOCK):
            active = ms
    if active is None:
        raise ValueError("short PCM stream")
    return start, active


def measure(pcm, arrivals, elapsed):
    if not pcm or pcm.startswith(b"RIFF") or len(pcm) % 2:
        raise ValueError("expected raw PCM16")
    if (
        not isfinite(elapsed)
        or sum(n for _, n in arrivals) != len(pcm)
        or arrivals[-1][0] > elapsed
    ):
        raise ValueError("inconsistent arrival log")
    lead = leading_samples(pcm)
    start, active = playback(arrivals, lead)
    seconds = len(pcm) / (2 * RATE)
    return {
        "first_ms": arrivals[0][0],
        "continuous_ms": start,
        "lead_ms": 1000 * lead / RATE,
        "active_ms": active,
        "wall_ms": elapsed,
        "seconds": seconds,
        "rtf": elapsed / (1000 * seconds),
        "sha256": sha256(pcm).hexdigest(),
        "arrivals": arrivals,
    }
