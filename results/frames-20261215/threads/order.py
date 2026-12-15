"""Emit the same matched eight-process blocks for a named card."""

from itertools import product
from random import Random
import sys


def order(card):
    if card not in ("a", "b"):
        raise ValueError("card must be a or b")
    for turn in (0, 1):
        r = Random(1493 + 2 * "ab".index(card) + turn)
        jobs = list(product((12, 2), (50, 0)))
        r.shuffle(jobs)
        for flip in (0, 1):
            block = turn * 2 + flip + 1
            for pos, (count, wait) in enumerate(jobs if not flip else reversed(jobs)):
                pair = ("sender", "fifo")
                if (turn + flip + "ab".index(card) + (count == 2) + (wait == 0)) % 2:
                    pair = pair[::-1]
                for i, case in enumerate(pair):
                    yield block, 2 * pos + i + 1, count, wait, case


if __name__ == "__main__":
    for row in order(sys.argv[1]):
        print(*row)
