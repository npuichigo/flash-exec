"""Measure the cost of the MTP join and the effect of when it publishes."""

from collections import Counter
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from blocks import paired_ratio
from trials import Trials, require

EXPERIMENTS = {
    ("sender", "manual"): "a1a91ae859fa87f23b28a9175b37ca8b01b333a85e37ecb89b2404ced414f64e",
    ("before", "after"): "24ae1d634fcb47838d738264322591543f559b4caa0367c62ba08915a0f6f79a",
}
LIBRARY = {case: version for pair, version in EXPERIMENTS.items() for case in pair}
ORDERS = [f"{gpu}{block}" for gpu in "ab" for block in range(4)]
METRICS = {
    "elapsed_us_per_token": ("wall", "tokens"),
    "worker_us_per_token": ("worker", "tokens"),
    "client_us_per_token": ("client", "tokens"),
    "process_us_per_token": ("process", "tokens"),
    "correct_s": ("hits", "seconds"),
    "output_tokens_s": ("tokens", "seconds"),
    "mean_gap_p95_ms": ("gap", "passes"),
    "mean_refill_p95_ms": ("refill", "passes"),
    "mean_reply_p95_ms": ("reply", "passes"),
}


def check(join, doc):
    require(doc["engine_defaults"] and doc["version"] == LIBRARY[join] and doc["settings"] == {}
            and doc["model"] == "weights" and doc["sampling"] == {} and doc["qwen35"]
            and (doc["slots"], doc["rows"], doc["context"]) == (128, 8192, 2048)
            and (doc["depth"], doc["poll_us"], doc["prefill_delay_steps"],
                 doc["prefill_delay_min_decode"]) == (2, 0, 0, 0)
            and doc["warmup_questions"] == 128 and doc["warmup_cap"] == 64
            and doc["verification"] == "mtp" and doc["verification_join"] == join
            and doc["draft_tokens"] == 1 and doc["draft_vocab"] == 248320
            and doc["text_decoder"] == "tokenizers 0.23.2" and not doc["prefix_cache"], join)
    for clocks, host in zip(doc["thread_cpu"], doc["host_cpu"], strict=True):
        tick = 1e9 / host["ticks_per_second"]
        proc, client = clocks["process_ns"], clocks["client_ns"]
        require(host["allowed_cpus"] == 12 and host["processes"] == 1
                and 0 < client < proc and clocks["worker"]["runtime_ns"] > 0
                and abs(proc - host["ticks"] * tick) < 2 * tick
                and abs(client - clocks["client"]["runtime_ns"]) < tick
                and proc + tick > clocks["worker"]["runtime_ns"] + client, join)


def totals(doc):
    counts = Counter()
    for run, clock in zip(doc["runs"], doc["thread_cpu"], strict=True):
        counts.update(
            gap=run["itl_p95_ms"], refill=run["refill_ttft_p95_ms"],
            reply=run["latency_p95_ms"], passes=1,
            hits=run["strict_hits"], tokens=run["output_tokens"], seconds=run["seconds"],
            wall=run["seconds"] * 1e6, process=clock["process_ns"] / 1000,
            client=clock["client_ns"] / 1000, worker=clock["worker"]["runtime_ns"] / 1000,
        )
    return counts


def contrast(entries, pair, clients):
    counts = {k: [totals(doc) for doc, _ in entries[k]] for k in pair}
    runs = [[r for doc, _ in entries[k] for r in doc["runs"]] for k in pair]
    grades = ["".join(flags for _, items in entries[k] for flags, _ in items) for k in pair]
    matches = sum(a["completion_sha256"] == b["completion_sha256"]
                  for a, b in zip(*runs, strict=True))
    changed = sum((a == "+") != (b == "+") for a, b in zip(*grades, strict=True))
    for metric, (value, denominator) in METRICS.items():
        ratios = [[(c[value], c[denominator]) for c in counts[k]] for k in pair]
        change, low, high, blocks = paired_ratio(*ratios)
        a, b = (sum(v for v, _ in group) / sum(d for _, d in group) for group in ratios)
        yield dict(clients=clients, test=pair[0], control=pair[1], metric=metric,
                   test_value=a, control_value=b, change_pct=change, low_pct=low, high_pct=high,
                   test_higher=sum(d > 0 for d in blocks), blocks=len(blocks),
                   matched_outputs=matches, paired_passes=len(runs[0]), changed_grades=changed)


def summary():
    trials = Trials(ROOT)
    for clients in (8, 64):
        suite = f"qwen3.5-0.8b/scale-{clients}"
        entries = trials.pairs(suite, LIBRARY, check, orders=ORDERS)
        for pair in EXPERIMENTS:
            yield from contrast(entries, pair, clients)
    trials.finish()


def main():
    rows = list(summary())
    writer = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.5f}" if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
