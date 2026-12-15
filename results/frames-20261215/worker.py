"""Separate CPU clocks for the client and worker in the two frame windows."""

import argparse
from functools import partial
from itertools import product
from collections import Counter

from frames import ROOT, ORDERS, check, write_csv
from blocks import paired_ratio
from trials import Trials, require, span

WINDOWS = ("sender", "fifo")
METRICS = {
    "wall_us_token": ("wall", "tokens"),
    "worker_us_token": ("worker", "tokens"),
    "client_us_token": ("client", "tokens"),
    "process_us_token": ("process", "tokens"),
    "correct_s": ("hits", "seconds"),
}


def check_clocks(window, doc, *, cores, wait):
    spec = dict(case="worker", depth=2, ops="sender", layers=0, copy=1, graphs=1, poll_us=wait)
    check(window, doc, spec=spec, cores=cores)
    for clocks, host in zip(doc["thread_cpu"], doc["host_cpu"], strict=True):
        for role in ("client", "worker"):
            stats = clocks[role]
            require(
                stats["runtime_ns"] > 0
                and stats["slices"] > 0
                and min(stats["voluntary"], stats["preempted"], stats["runnable_ns"]) >= 0,
                (window, role),
            )
        # The process ticks round user and system time separately. The
        # per-thread scheduler statistics also have slightly wider boundaries.
        tick = 1e9 / host["ticks_per_second"]
        proc, client = clocks["process_ns"], clocks["client_ns"]
        require(
            0 < client < proc
            and abs(proc - tick * host["ticks"]) < 2 * tick
            and abs(client - clocks["client"]["runtime_ns"]) < tick
            and proc + tick > client + clocks["worker"]["runtime_ns"],
            window,
        )


def totals(doc):
    total = Counter()
    for run, clocks, active in zip(
        doc["runs"], doc["thread_cpu"], doc["gpu_active_pct"], strict=True
    ):
        worker = clocks["worker"]
        total.update(
            wall=run["seconds"] * 1e6,
            seconds=run["seconds"],
            process=clocks["process_ns"] / 1000,
            client=clocks["client_ns"] / 1000,
            worker=worker["runtime_ns"] / 1000,
            tokens=run["output_tokens"],
            hits=run["strict_hits"],
            passes=1,
            activity=active * run["seconds"],
            slices=worker["slices"],
            voluntary=worker["voluntary"],
            runnable=worker["runnable_ns"] / 1e6,
        )
    return total


def summarize(cores, wait, entries, counts):
    for window in WINDOWS:
        for card in ("all", "a", "b"):
            ids = [i for i, name in enumerate(ORDERS) if card == "all" or name.startswith(card)]
            pooled = sum((counts[window][i] for i in ids), Counter())
            hits = [r["strict_hits"] for i in ids for r in entries[window][i][0]["runs"]]
            yield dict(
                cores=cores,
                wait_us=wait,
                window=window,
                card=card,
                passes=len(hits),
                score=span(hits),
                **{
                    metric: pooled[value] / pooled[den]
                    for metric, (value, den) in METRICS.items()
                },
                active_pct=pooled["activity"] / pooled["seconds"],
                worker_slices=pooled["slices"] / pooled["passes"],
                worker_voluntary=pooled["voluntary"] / pooled["passes"],
                worker_runnable_ms=pooled["runnable"] / pooled["passes"],
            )


def changes(cores, wait, counts):
    for metric, (value, den) in METRICS.items():
        estimates = [[(x[value], x[den]) for x in counts[window]] for window in WINDOWS]
        change, low, high, pairs = paired_ratio(*estimates)
        yield dict(
            cores=cores,
            wait_us=wait,
            metric=metric,
            change_pct=change,
            low_pct=low,
            high_pct=high,
            sender_higher=sum(p > 0 for p in pairs),
            min_pct=min(pairs),
            max_pct=max(pairs),
        )


def collect():
    trials = Trials(ROOT / "threads")
    summary, contrasts = [], []
    for cores, wait in product((12, 2), (0, 50)):
        entries = trials.pairs(
            f"qwen3-0.6b/cores-{cores}-{wait}",
            WINDOWS,
            partial(check_clocks, cores=cores, wait=wait),
            orders=ORDERS,
        )
        counts = {k: [totals(doc) for doc, _ in pairs] for k, pairs in entries.items()}
        summary.extend(summarize(cores, wait, entries, counts))
        contrasts.extend(changes(cores, wait, counts))
    trials.finish()
    return summary, contrasts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    summary, contrasts = collect()
    write_csv("threads/summary.csv", summary, args.check)
    write_csv("threads/contrasts.csv", contrasts, args.check)
