"""Recover each frame of the single-worker replay from an Nsight Systems export."""
import argparse
from contextlib import closing
import csv
from pathlib import Path
import sqlite3
import sys
from typing import NamedTuple


class Frame(NamedTuple):
    # Nanoseconds from the beginning of the NVTX range.
    submit: int      # First host call to stage a frame
    queued: int      # Return from cudaMemcpyAsync for the ID readback
    start: int       # First GPU graph or kernel
    finish: int      # End of last GPU graph or kernel
    copy: int        # Start of the D2H transfer
    copied: int      # End of the D2H transfer
    observed: int    # Return from successful cudaEventQuery
    ids: int         # Includes results later discarded after EOS


def validate(frames, depth):
    if len(frames) < 2:
        raise ValueError("incomplete trace")
    for i, f in enumerate(frames):
        if not (0 <= f.submit < f.queued <= f.observed and
                f.submit <= f.start < f.finish <= f.copy < f.copied <= f.observed and 1 <= f.ids <= 64):
            raise ValueError(f"invalid frame {i}")
        if i:
            p = frames[i - 1]
            if p.queued > f.submit or p.finish > f.start or p.copied > f.copy or p.observed > f.observed:
                raise ValueError(f"out of order at frame {i}")
        if i >= depth and frames[i - depth].observed > f.submit:
            raise ValueError(f"frame {i} overwrites an in-flight operation")


def read(path, depth):
    with path.open() as stream:
        reader = csv.reader(stream)
        if tuple(next(reader)) != Frame._fields:
            raise ValueError(f"unexpected columns in {path}")
        frames = [Frame(*map(int, r)) for r in reader]
    validate(frames, depth)
    return frames


def extract(db):
    (begin, end), = db.execute("SELECT start, end FROM NVTX_EVENTS WHERE text='GSM8K'")
    # Use launch order on the host. The next GPU step can begin before
    # the current copy starts on the independent readback stream.
    events = []
    for kind in ("MEMCPY", "GRAPH_TRACE", "KERNEL"):
        extra = "m.copyKind, m.bytes" if kind == "MEMCPY" else "0, 0"
        query = f"""SELECT r.start, r.end, r.globalTid, m.start, m.end, m.streamId, {extra}
                    FROM CUPTI_ACTIVITY_KIND_{kind} m
                    JOIN CUPTI_ACTIVITY_KIND_RUNTIME r USING (correlationId)
                    WHERE r.start BETWEEN ? AND ? AND r.returnValue = 0"""
        events.extend(db.execute(query, (begin, end)))
    ready = list(db.execute("""SELECT r.end, r.globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                               JOIN StringIds s ON s.id = r.nameId
                               WHERE s.value LIKE 'cudaEventQuery%' AND r.returnValue = 0
                               AND r.start BETWEEN ? AND ? ORDER BY r.start""", (begin, end)))
    if len({e[2] for e in events} | {t for _, t in ready}) != 1:
        raise ValueError("expected one CUDA worker")
    compute, delivery = set(), set()
    frames = []
    submit, work = None, []
    for call, returned, _, start, finish, stream, direction, size in sorted(events):
        if direction == 1:
            compute.add(stream)
            if submit is None:
                submit = call
        elif direction == 0:
            compute.add(stream)
            work.append((start, finish))
        elif direction == 2:
            delivery.add(stream)
            if not work or submit is None or size % 4 or len(frames) >= len(ready):
                raise ValueError("unexpected readback")
            observed = ready[len(frames)][0]
            frames.append(Frame(submit - begin, returned - begin,
                                min(t for t, _ in work) - begin, max(t for _, t in work) - begin,
                                start - begin, finish - begin, observed - begin, size // 4))
            submit, work = None, []
        else:
            raise ValueError("unexpected transfer direction")
    if len(compute) != 1 or len(delivery) != 1 or delivery == compute:
        raise ValueError("expected distinct compute and readback streams")
    if len(ready) != len(frames) or submit is not None or work:
        raise ValueError("unmatched frames and ready events")
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--depth", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    with closing(sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        frames = extract(db)
    validate(frames, args.depth)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(Frame._fields)
    out.writerows(frames)
