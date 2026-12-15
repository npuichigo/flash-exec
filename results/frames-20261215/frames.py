"""Check the frame-window controls and recompute matched CPU, GPU and throughput results."""

import argparse
import csv
import io
import sys
from functools import partial
from pathlib import Path
from statistics import median

from plan import plan

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blocks import paired_ratio
from trials import Trials, require, span, write_or_check
from compare_serving import host_seconds

ROOT = Path(__file__).resolve().parent
BUILDS = {
    "sender": "75e7ac69cd59a15d497a5d1c9fd0ad3cbca68b7547c8d586fa10c2cd3e3b20c3",
    "fifo": "f0c4aa6a32e1e3759f12e3cdc23c5cb0c53fb19027ebc11ac30f96d10bc18666",
}
ORDERS = [f"{card}{i}" for card in "ab" for i in range(1, 5)]
CASES = list(dict.fromkeys(row["case"] for row in plan()))


def check(window, doc, *, spec, cores=12):
    flags = {
        "FLASH_ATTENTION": "flashinfer",
        "FLASH_BACKEND": "custom",
        "FLASH_FAST": "1",
        "FLASH_KV_TOKENS": "131072",
        "FLASH_MMA": "0",
        "FLASH_OPS": spec["ops"],
        "FLASH_GRAPHS": str(spec["graphs"]),
        "FLASH_LOOKAHEAD_LAYERS": str(spec["layers"]),
        "FLASH_COPY_STREAM": str(spec["copy"]),
    }
    require(
        doc["model"] == "qwen3_0_6b"
        and doc["version"] == BUILDS[window]
        and doc["settings"] == flags
        and doc["depth"] == spec["depth"]
        and doc["poll_us"] == spec["poll_us"]
        and doc["prefill_delay_steps"] == 0
        and doc["clients"] == 64
        and doc["slots"] == 128
        and doc["rows"] == 8192
        and doc["context"] == 2048
        and doc["warmup_questions"] == 128
        and doc["warmup_cap"] == 512
        and not doc.get("sampling")
        and len(doc["gpu_active_pct"]) == len(doc["host_cpu"]) == 3
        and all(
            x["allowed_cpus"] == cores
            and x["processes"] == 1
            and x["ticks_per_second"] == 100
            and x["ticks"] == x["root_ticks"] > 0
            for x in doc["host_cpu"]
        ),
        (spec["case"], window),
    )


def totals(doc):
    runs = doc["runs"]
    seconds = sum(r["seconds"] for r in runs)
    gpu = sum(pct * r["seconds"] for r, pct in zip(runs, doc["gpu_active_pct"], strict=True))
    return {
        "seconds": seconds,
        "tokens": sum(r["output_tokens"] for r in runs),
        "correct": sum(r["strict_hits"] for r in runs),
        "cpu": sum(host_seconds(doc["host_cpu"], runs)),
        "gpu_pct_seconds": gpu,
    }


def collect():
    trials = Trials(ROOT)
    plan_by_case = {row["case"]: row for row in plan()}
    entries = {}
    for case in CASES:
        checks = partial(check, spec=plan_by_case[case])
        for window, docs in trials.pairs(
            f"qwen3-0.6b/{case}", BUILDS, checks, orders=ORDERS
        ).items():
            entries[f"{case}/{window}"] = [doc for doc, _ in docs]
    trials.finish()
    return entries


def summaries(entries):
    for key, docs in entries.items():
        case, window = key.split("/")
        for card, group in (("all", docs), ("a", docs[:4]), ("b", docs[4:])):
            runs = [r for doc in group for r in doc["runs"]]
            stats = [totals(doc) for doc in group]
            total = {name: sum(item[name] for item in stats) for name in stats[0]}
            seconds, tokens, correct = (total[k] for k in ("seconds", "tokens", "correct"))
            yield dict(
                case=case,
                window=window,
                card=card,
                passes=len(runs),
                score=span([r["strict_hits"] for r in runs]),
                strict_pct=100 * correct / (1319 * len(runs)),
                correct_s=correct / seconds,
                tokens_s=tokens / seconds,
                wall_us_token=1e6 * seconds / tokens,
                cpu_us_token=1e6 * total["cpu"] / tokens,
                gpu_active_pct=total["gpu_pct_seconds"] / seconds,
                first_p95_ms=median(r["ttft_p95_ms"] for r in runs),
                refill_p95_ms=median(r["refill_ttft_p95_ms"] for r in runs),
                gap_p95_ms=median(r["itl_p95_ms"] for r in runs),
                finish_p95_ms=median(r["latency_p95_ms"] for r in runs),
            )


def comparisons():
    for case in CASES:
        yield "window", f"{case}/sender", f"{case}/fifo"
    for window in BUILDS:
        reference = f"early-50/{window}"
        for wait in (0, 50, 500):
            yield "depth", f"early-{wait}/{window}", f"one-{wait}/{window}"
        for wait in (50, 500):
            yield "planning", f"late-{wait}/{window}", f"early-{wait}/{window}"
            yield "worker wait", f"early-{wait}/{window}", f"early-0/{window}"
        yield "copy stream", reference, f"early-50-same/{window}"
        yield "operators", reference, f"early-50-raw/{window}"
        yield "operators", f"early-50-eager/{window}", f"early-50-eager-raw/{window}"
        yield "graphs", reference, f"early-50-eager/{window}"


def contrasts(entries):
    by_order = {key: list(map(totals, docs)) for key, docs in entries.items()}
    for axis, candidate, reference in comparisons():
        for metric, value, denominator in (
            ("wall_us_token", "seconds", "tokens"),
            ("cpu_us_token", "cpu", "tokens"),
            ("correct_s", "correct", "seconds"),
        ):

            def series(label):
                return [(x[value], x[denominator]) for x in by_order[label]]

            change, low, high, pairs = paired_ratio(series(candidate), series(reference))
            wins = sum(d > 0 if metric == "correct_s" else d < 0 for d in pairs)
            yield dict(
                axis=axis,
                candidate=candidate,
                reference=reference,
                metric=metric,
                change_pct=change,
                low_pct=low,
                high_pct=high,
                better_pairs=wins,
                min_pair_pct=min(pairs),
                max_pair_pct=max(pairs),
            )


def write_csv(name, rows, check):
    data = list(rows)
    out = io.StringIO()
    writer = csv.DictWriter(out, data[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in data:
        writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
    write_or_check(ROOT / name, out.getvalue().splitlines(), check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    records = collect()
    write_csv("summary.csv", summaries(records), args.check)
    write_csv("contrasts.csv", contrasts(records), args.check)
