"""Rebuild the paired attention comparisons from pass reports and question outcomes."""

import argparse
import csv
import io
import math
import sys
from functools import partial
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from compare_serving import host_seconds
from trials import Trials, aggregate, require, write_or_check

ROOT = Path(__file__).resolve().parent
FAMILY = "qwen3.5-0.8b"
BEFORE = "3dea670a9aa0c59abf402c798b7c00bd8683af6bf9442e0141200a100650be6b"
PAIRED = "ad0679162af876817dc2706940c40c741d0c15cc1bfc7ded7b7c7c7d02ad6431"
TRACES = {
    25: "f564a1db713c83acf01bf7ff9a915499549eca23b9f286f43f0867188bf36072",
    55: "28827e154ae3f2a5e6dd1b84a3161f7754bb03d49aa3f73cdee2787bb54d2df6",
    130: "1ced63fc2dfa102fe3c26d0d8b083e372744badba48fa2a08c9ee41bb05d9be0",
    150: "6e15fbd27aaa94875647435ac481e2cc8d0dee0fb8d513fe76624ef52983c110",
}
LABELS = {
    "prior": "Separate",
    "paired": "Paired",
    "earlier": "Separate · delay 4",
    "delay": "Paired · delay 4",
    "short": "Paired · delay 4 · short",
    "vllm-4": "vLLM · K=4",
    "sglang-4": "SGLang · K=4",
    "sglang-5": "SGLang · K=5",
}
KERNELS = ("prior", "paired", "earlier", "delay")


def settings(case, doc, *, clients, rate):
    peer, _, length = case.partition("-")
    engine = peer if length else "flash"
    require(
        doc["engine"] == engine
        and doc["clients"] == clients
        and doc["context"] == 1020
        and doc["slots"] == 64
        and doc["rows"] == 8192
        and doc["depth"] == 2
        and doc["warmup_questions"] == (1319 if rate else 64)
        and doc["warmup_cap"] == (512 if rate else 64)
        and doc["draft_tokens"] == (int(length) if length else 1)
        and doc["draft_vocab"] == (32768 if case == "short" else 248320)
        and doc.get("arrival_sha256") == TRACES.get(rate)
        and not doc["disable_overlap"]
        and not doc["sampling"]
        and not doc.get("graph_options")
        and all(sample["allowed_cpus"] == 12 for sample in doc["host_cpu"]),
        case,
    )
    if engine == "flash":
        require(
            doc["version"] == (BEFORE if case in ("prior", "earlier") else PAIRED)
            and doc["prefill_delay_steps"]
            == (4 if case in ("earlier", "delay", "short") else 0)
            and doc["verification"] == "mtp"
            and doc["poll_us"] == 0
            and doc["settings"] == {},
            case,
        )
    elif engine == "vllm":
        require(
            doc["version"] == "0.34.0" and doc["scheduler"] == {"async_scheduling": True}, case
        )
    else:
        require(
            doc["version"] == "1.0.0"
            and doc["scheduler"] == {"disable_overlap_schedule": False},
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


def plan():
    for clients in (8, 32, 64):
        sglang = "sglang-5" if clients == 64 else "sglang-4"
        yield f"scale-{clients}", clients, None, (*KERNELS, "short", "vllm-4", sglang)
    for rate in TRACES:
        cases = ("paired", "delay", "vllm-4", "sglang-4") if rate in (25, 55) else KERNELS
        yield f"arrivals-{rate}", 64, rate, cases


def collect():
    study = Trials(ROOT)
    for suite, clients, rate, variants in plan():
        pairs = study.pairs(
            f"{FAMILY}/{suite}",
            variants,
            partial(settings, clients=clients, rate=rate),
            arrival_rate=rate,
        )
        for case, entries in pairs.items():
            control = {"paired": "prior", "delay": "earlier", "short": "delay"}.get(case)
            gained = lost = ""
            if control in pairs:
                old, new = hits(pairs[control]), hits(entries)
                gained, lost = len(new - old), len(old - new)
            yield dict(
                suite=suite,
                clients=clients,
                arrival_rate=rate or 0,
                case=case,
                label=LABELS[case],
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


def tables(rows):
    yield "# Qwen3.5-0.8B paired attention results"
    yield ""
    yield "Each row pools six GSM8K passes. Hits are strict matches per 1,319 questions."
    yield "Times are medians of per-pass p95s in milliseconds. CPU µs/token includes"
    yield "the streaming client and its workers. [Methods and settings](reproduce.md)"
    for suite, clients, rate, _ in plan():
        yield ""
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
    yield "## Changing only attention"
    yield ""
    yield "For each delay, compare paired against separate attention at the same load."
    yield "Gains and losses count all 7,914 question comparisons per row, matched by"
    yield "question, order and pass. The same questions recur in each pass."
    yield ""
    yield "| Load | Delay | Correct/s | Tokens/s | Newly correct | Newly incorrect |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: |"
    index = {(r["suite"], r["case"]): r for r in rows}
    for r in rows:
        if r["control"] not in ("prior", "earlier"):
            continue
        base = index[r["suite"], r["control"]]
        load = f"{r['arrival_rate']}/s" if r["arrival_rate"] else f"{r['clients']} clients"
        ratios = [f"{r[k] / base[k] - 1:+.1%}" for k in ("correct_s", "output_tokens_s")]
        yield (
            f"| {load} | {4 if r['case'] == 'delay' else 0} | {ratios[0]} | {ratios[1]} | "
            f"{r['gained']} | {r['lost']} |"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = list(collect())
    data = csv_output(rows)
    if args.check or args.write:
        write_or_check(ROOT / "summary.csv", data.splitlines(), args.check)
        write_or_check(ROOT / "tables.md", tables(rows), args.check)
        print(f"Checked {sum(r['passes'] for r in rows)} passes")
    else:
        sys.stdout.write(data)


if __name__ == "__main__":
    main()
