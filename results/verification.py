"""Validate the paired Qwen3.5 trials, including workload, process orders and grades."""

import argparse
import csv
import io
import math
from dataclasses import dataclass
from functools import partial
from statistics import median
import sys

from trials import Trials, aggregate, require, write_or_check
from compare_serving import host_seconds

FAMILY = "qwen3.5-0.8b"
TRACES = {
    25: "f564a1db713c83acf01bf7ff9a915499549eca23b9f286f43f0867188bf36072",
    55: "28827e154ae3f2a5e6dd1b84a3161f7754bb03d49aa3f73cdee2787bb54d2df6",
    130: "1ced63fc2dfa102fe3c26d0d8b083e372744badba48fa2a08c9ee41bb05d9be0",
    150: "6e15fbd27aaa94875647435ac481e2cc8d0dee0fb8d513fe76624ef52983c110",
}


@dataclass(frozen=True)
class Case:
    label: str
    version: str
    delay: int = 0
    control: str = ""
    policy: str = "mtp"
    vocab: int = 248320
    draft: int = 1
    graph: dict | None = None
    min_decode: int = 0


PEERS = {
    "vllm-4": Case("vLLM · K=4", "0.34.0", draft=4),
    "sglang-4": Case("SGLang · K=4", "1.0.0", draft=4),
    "sglang-5": Case("SGLang · K=5", "1.0.0", draft=5),
}


def settings(case, doc, *, cases, clients, rate, trace=None):
    spec = cases[case]
    peer, _, tag = case.partition("-")
    engine = peer if tag else "flash"
    require(
        doc["version"] == spec.version
        and doc["engine"] == engine
        and doc["clients"] == clients
        and doc["context"] == 1020
        and doc["slots"] == 64
        and doc["rows"] == 8192
        and doc["depth"] == 2
        and doc["warmup_questions"] == (1319 if rate else 64)
        and doc["warmup_cap"] == (512 if rate else 64)
        and doc["draft_tokens"] == spec.draft
        and doc["draft_vocab"] == spec.vocab
        and doc.get("arrival_sha256") == (trace or TRACES.get(rate))
        and not doc["disable_overlap"]
        and not doc["sampling"]
        and (doc.get("graph_options") or None) == spec.graph
        and all(sample["allowed_cpus"] == 12 for sample in doc["host_cpu"]),
        case,
    )
    if engine == "flash":
        require(
            doc["prefill_delay_steps"] == spec.delay
            and doc.get("prefill_delay_min_decode", 0) == spec.min_decode
            and doc["verification"] == spec.policy
            and doc["poll_us"] == 0
            and doc["settings"] == {},
            case,
        )
    elif engine == "vllm":
        require(doc["scheduler"] == {"async_scheduling": True}, case)
    else:
        require(
            doc["scheduler"] == {"disable_overlap_schedule": False},
            case,
        )
    for run in doc["runs"]:
        first = run["ttft_p95_ms"]
        require(
            0 <= first <= run["latency_p95_ms"]
            and math.isfinite(run["latency_p95_ms"])
            and 0 <= run["itl_p95_ms"]
            and 0 <= run["stopped"] <= 1319,
            case,
        )
        if rate:
            require(
                0 <= run["dispatch_p95_ms"] <= first
                and 0 <= run["post_dispatch_ttft_p95_ms"] <= first,
                case,
            )


def summarize(entries):
    runs = [run for doc, _ in entries for run in doc["runs"]]
    grades = [flags for _, passes in entries for flags, _ in passes]
    times = sum(n for _, passes in entries for _, n in passes)
    tokens = sum(r["output_tokens"] for r in runs)
    cpu = sum(sum(host_seconds(doc["host_cpu"], doc["runs"])) for doc, _ in entries)
    stats = aggregate(runs)

    def p95(clock):
        return (
            median(r[clock + "_p95_ms"] for r in runs) if clock + "_p95_ms" in runs[0] else ""
        )

    return dict(
        passes=len(runs),
        score=stats["score"],
        correct_s=stats["correct"],
        output_tokens_s=stats["tokens"],
        first_p95_ms=stats["first"],
        gap_p95_ms=stats["gap"],
        completion_p95_ms=p95("latency"),
        dispatch_p95_ms=p95("dispatch"),
        after_dispatch_p95_ms=p95("post_dispatch_ttft"),
        cpu_us_per_token=cpu * 1e6 / tokens,
        delivery_pct=100 * times / tokens,
        min_correct_s=stats["min_rate"],
        max_correct_s=stats["max_rate"],
        mean_capped=sum(1319 - r["stopped"] for r in runs) / len(runs),
        changed=sum(len(set(row)) > 1 for row in zip(*grades, strict=True)),
    )


def hits(entries):
    return {
        (i, j, k)
        for i, (_, passes) in enumerate(entries)
        for j, (flags, _) in enumerate(passes)
        for k, flag in enumerate(flags)
        if flag == "+"
    }


def collect(root, plan, cases):
    study = Trials(root)
    for suite, clients, rate, variants in plan():
        pairs = study.pairs(
            f"{FAMILY}/{suite}",
            variants,
            partial(settings, cases=cases, clients=clients, rate=rate),
            arrival_rate=rate,
        )
        for case, entries in pairs.items():
            control = cases[case].control
            gained = lost = ""
            if control in pairs:
                old, new = hits(pairs[control]), hits(entries)
                gained, lost = len(new - old), len(old - new)
            yield dict(
                suite=suite,
                clients=clients,
                arrival_rate=rate or 0,
                case=case,
                label=cases[case].label,
                engine=entries[0][0]["engine"],
                **summarize(entries),
                control=control if control in pairs else "",
                gained=gained,
                lost=lost,
            )
    study.finish()


def csv_output(rows):
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})
    return data.getvalue()


def tables(rows, plan, title, axis, caption, controls):
    yield f"# Qwen3.5-0.8B {title} results"
    yield ""
    yield "Each row pools six GSM8K passes. Hits are strict matches per 1,319 questions."
    yield "Times are medians of per-pass p95s in milliseconds. CPU µs/token includes"
    yield "the streaming client and its workers. [Methods and settings](reproduce.md)"
    for suite, clients, rate, _ in plan():
        yield ""
        if suite.startswith("peers-"):
            yield f"## {clients} clients on a second GPU"
        else:
            yield f"## {rate} arrivals/s" if rate else f"## {clients} clients"
        yield ""
        labels = [
            "Configuration",
            "Hits",
            "Correct/s",
            "Tokens/s",
            "First",
            "Gap",
            "Completion",
            "CPU µs/token",
        ]
        if rate:
            labels.extend(["Dispatch", "First after dispatch"])
        yield "| " + " | ".join(labels) + " |"
        yield "| --- | " + " | ".join(["---:"] * (len(labels) - 1)) + " |"
        for row in rows:
            if row["suite"] != suite:
                continue
            values = [
                row["label"],
                row["score"],
                f"{row['correct_s']:.2f}",
                f"{row['output_tokens_s']:,.0f}",
            ]
            clocks = ["first_p95_ms", "gap_p95_ms", "completion_p95_ms", "cpu_us_per_token"]
            if rate:
                clocks.extend(["dispatch_p95_ms", "after_dispatch_p95_ms"])
            values.extend(f"{row[k]:.2f}" for k in clocks)
            yield "| " + " | ".join(values) + " |"

    yield ""
    yield f"## Changing only {axis}"
    yield ""
    yield caption
    yield "Gains and losses count all 7,914 question comparisons per row, matched by"
    yield "question, order and pass. The same questions recur in each pass."
    yield ""
    yield "| Load | Delay | Correct/s | Tokens/s | Newly correct | Newly incorrect |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: |"
    index = {(r["suite"], r["case"]): r for r in rows}
    for r in rows:
        if r["control"] not in controls:
            continue
        base = index[r["suite"], r["control"]]
        load = f"{r['arrival_rate']}/s" if r["arrival_rate"] else f"{r['clients']} clients"
        ratios = [f"{r[k] / base[k] - 1:+.1%}" for k in ("correct_s", "output_tokens_s")]
        yield (
            f"| {load} | {4 if r['case'] == 'delay' else 0} | {ratios[0]} | {ratios[1]} | "
            f"{r['gained']} | {r['lost']} |"
        )


def main(root, plan, cases, *, title, axis, caption, controls):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = list(collect(root, plan, cases))
    data = csv_output(rows)
    if args.check or args.write:
        write_or_check(root / "summary.csv", data.splitlines(), args.check)
        write_or_check(
            root / "tables.md", tables(rows, plan, title, axis, caption, controls), args.check
        )
        print(f"Checked {sum(r['passes'] for r in rows)} passes")
    else:
        sys.stdout.write(data)
