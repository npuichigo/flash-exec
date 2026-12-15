"""Verify load, task outcomes, client clocks and native prompt counters."""

import argparse
import csv
import io
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from compare_serving import host_seconds
from trials import Trials, aggregate, check_suite, require, write_or_check

ROOT = Path(__file__).resolve().parent
FAMILY = "qwen3.5-0.8b"
EXACT = "dfe52dec55c78a88268938e039530e1da236bf570a668c67f44d53f2a6d0ba94"
GROUPED = "3dea670a9aa0c59abf402c798b7c00bd8683af6bf9442e0141200a100650be6b"
TRACES = {
    110: "ac0e8a043fac13cd62127b43115aadb1459ac9416cb19ba3e7d006c6b49b1ef5",
    130: "1ced63fc2dfa102fe3c26d0d8b083e372744badba48fa2a08c9ee41bb05d9be0",
    150: "6e15fbd27aaa94875647435ac481e2cc8d0dee0fb8d513fe76624ef52983c110",
}


def plan():
    for clients in (8, 32, 64):
        yield f"scale-{clients}", clients, 0, (0, 1, 2, 4)
    yield "wait-64", 64, 0, (0, 4)
    for rate in TRACES:
        yield f"arrivals-{rate}", 64, rate, (0, 2, 4)
    yield "refill", 64, 0, (0, 2, 4)
    for clients in (32, 64):
        yield f"graphs-scale-{clients}", clients, 0, (0, 4)
    for rate in (110, 130):
        yield f"graphs-arrivals-{rate}", 64, rate, (0, 4)


def settings(name, doc, clients, rate, delay, build):
    native = doc["engine"] == "native"
    require(
        doc["clients"] == clients
        and doc["slots"] == 64
        and doc["context"] == 1020
        and doc["rows"] == 8192
        and doc["depth"] == 2
        and doc["draft_tokens"] == 1
        and doc["draft_vocab"] == 248320
        and doc["prefill_delay_steps"] == delay
        and doc["poll_us"] == (50 if "/wait-64/" in name else 0)
        and doc.get("arrival_rate", 0) == rate
        and doc.get("arrival_sha256") == TRACES.get(rate)
        and native == ("/refill/" in name),
        name,
    )
    if native:
        require(
            doc["dynamic_clients"]
            and len(doc["leases"]) == len(doc["runs"]) == 4
            and doc["policies"] == ["continuous", "waves", "waves", "continuous"],
            name,
        )
        return doc["cpu_seconds"]
    require(
        doc["version"] == (GROUPED if build == "grouped" else EXACT)
        and doc["verification"] == "mtp"
        and not doc["disable_overlap"]
        and doc["warmup"] == 2
        and doc["warmup_questions"] == (1319 if rate else 64)
        and doc["warmup_cap"] == (512 if rate else 64)
        and doc["repeat"] == 3
        and doc["seed"] == 1493
        and not doc["settings"]
        and not doc["sampling"]
        and doc.get("policies") == (["arrivals"] * 3 if rate else None)
        and all(
            sample["allowed_cpus"] == 12 and sample["processes"] == 1
            for sample in doc["host_cpu"]
        ),
        name,
    )
    return host_seconds(doc["host_cpu"], doc["runs"])


def check_counts(name, usage):
    require(
        0 < usage["occupied_fraction"] <= 1
        and usage["prefill_rows"] == 138788
        and 0 < usage["prefill_steps"] <= usage["prefill_rows"]
        and 0 < usage["decode_steps"] <= usage["decode_rows"] <= 64 * usage["decode_steps"]
        and math.isclose(usage["mean_rows"] * usage["decode_steps"], usage["decode_rows"])
        and math.isclose(
            usage["mean_prefill_rows"] * usage["prefill_steps"], usage["prefill_rows"]
        ),
        name,
    )


def collect():
    trials = Trials(ROOT)
    for suite, clients, rate, delays in plan():
        reports = []
        groups = defaultdict(list)
        builds = ("exact", "grouped") if suite.startswith("graphs-") else ("delay",)
        for build in builds:
            for delay in delays:
                for order in ("a", "b"):
                    name = f"{FAMILY}/{suite}/{build}-{delay}.{order}"
                    file = ROOT / "reports" / f"{name}.json"
                    trials.files.remove(file)
                    doc = json.loads(file.read_text())
                    cpu = settings(name, doc, clients, rate, delay, build)
                    reports.append((name, doc))
                    runs = doc["runs"]
                    policies = doc.get("policies", ["continuous"] * len(runs))
                    for i, (run, policy) in enumerate(zip(runs, policies, strict=True)):
                        flags, times = trials.flags.pop((name, i))
                        require(
                            run["requests"] == 1319
                            and flags.count("+") == run["strict_hits"]
                            and flags.count(".") == 1319 - run["strict_answers"]
                            and 1319 <= times <= run["output_tokens"]
                            and math.isclose(
                                run["strict_hits"], run["correct_s"] * run["seconds"]
                            )
                            and math.isclose(
                                run["output_tokens"], run["output_tokens_s"] * run["seconds"]
                            )
                            and 0 <= run["ttft_p95_ms"] <= run["latency_p95_ms"]
                            and (
                                not rate
                                or 0
                                <= max(run["dispatch_p95_ms"], run["post_dispatch_ttft_p95_ms"])
                                <= run["ttft_p95_ms"]
                            ),
                            (name, i),
                        )
                        usage = {}
                        if suite == "refill":
                            usage = doc["leases"][i]
                            check_counts(name, usage)
                        groups[policy, build, delay].append(
                            dict(run, **usage, cpu=cpu[i], flags=flags, times=times)
                        )
        check_suite(reports)
        for (policy, build, delay), runs in groups.items():
            base = groups[policy, builds[0], 0]
            yield summarize(suite, clients, rate, policy, build, delay, runs, base)
    trials.finish()


def summarize(suite, clients, rate, policy, build, delay, runs, base):
    def middle(k):
        return median(run[k] for run in runs) if k in runs[0] else ""

    def hits(rows):
        return {
            (i, j)
            for i, r in enumerate(rows)
            for j, flag in enumerate(r["flags"])
            if flag == "+"
        }

    old, new = hits(base), hits(runs)
    return dict(
        suite=suite,
        clients=clients,
        arrival_rate=rate,
        policy=policy,
        build="exact" if build == "delay" else build,
        delay=delay,
        passes=len(runs),
        **aggregate(runs),
        first_after_dispatch=middle("post_dispatch_ttft_p95_ms"),
        dispatch=middle("dispatch_p95_ms"),
        last=middle("latency_p95_ms"),
        gained=len(new - old),
        lost=len(old - new),
        prefill_steps=middle("prefill_steps"),
        prefill_rows_per_step=middle("mean_prefill_rows"),
        decode_rows_per_step=middle("mean_rows"),
        cpu_us_per_token=1e6
        * sum(r["cpu"] for r in runs)
        / sum(r["output_tokens"] for r in runs),
        delivery_pct=100
        * sum(r["times"] for r in runs)
        / sum(r["output_tokens"] for r in runs),
    )


def as_csv(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})
    return buffer.getvalue()


def tables(rows):
    yield "# Prefill delay and decode graph measurements"
    yield ""
    yield "Rates pool all timed passes. First, gap, completion, dispatch and first after"
    yield "dispatch are medians of per-pass p95s in milliseconds. Hits are strict"
    yield "answers per 1,319 questions. CPU time per token includes the client."
    yield "Delay counts productive decode launches. The [methods](README.md)"
    yield "describe the clocks and ordering. The [CSV](summary.csv) includes"
    yield "grade changes and the range of single-pass answer rates."
    for heading, graph, timed in (
        ("Closed clients", False, False),
        ("Timed arrivals", False, True),
        ("Decode graphs with closed clients", True, False),
        ("Decode graphs with timed arrivals", True, True),
    ):
        yield ""
        yield f"## {heading}"
        yield ""
        labels = [
            "Offered/s" if timed else "Clients",
            "Build" if graph else "Poll µs",
            "Delay",
            "Hits",
            "Correct/s",
            "Tokens/s",
            "First",
            "Gap",
            "Completion",
            "CPU µs/token",
        ]
        if timed:
            labels.extend(["Dispatch", "First after dispatch"])
        yield "| " + " | ".join(labels) + " |"
        yield "| " + " | ".join(["---:"] * len(labels)) + " |"
        for r in rows:
            suite = r["suite"]
            if (
                suite == "refill"
                or graph != suite.startswith("graphs-")
                or timed != bool(r["arrival_rate"])
            ):
                continue
            values = [
                r["arrival_rate"] or r["clients"],
                r["build"] if graph else 50 if suite == "wait-64" else 0,
                r["delay"],
                r["score"],
                f"{r['correct']:.2f}",
                f"{r['tokens']:,.0f}",
            ]
            values.extend(f"{r[k]:.2f}" for k in ("first", "gap", "last", "cpu_us_per_token"))
            if timed:
                values.extend(f"{r[k]:.2f}" for k in ("dispatch", "first_after_dispatch"))
            yield "| " + " | ".join(map(str, values)) + " |"

    yield ""
    yield "## Native replay at 64 clients"
    yield ""
    yield "Prefill launches, input rows per prefill and live decode rows per"
    yield "launch are medians over four passes. Every pass has 138,788 input rows."
    yield ""
    yield "| Policy | Delay | Hits | Correct/s | First | Gap | Completion | Prefills | Input rows | Decode rows |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for r in sorted(
        (r for r in rows if r["suite"] == "refill"), key=lambda r: (r["policy"], r["delay"])
    ):
        yield (
            f"| {r['policy']} | {r['delay']} | {r['score']} | {r['correct']:.2f} | "
            f"{r['first']:.2f} | {r['gap']:.2f} | {r['last']:.2f} | {r['prefill_steps']:g} | "
            f"{r['prefill_rows_per_step']:.2f} | {r['decode_rows_per_step']:.2f} |"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = list(collect())
    text = as_csv(rows)
    if args.write or args.check:
        write_or_check(ROOT / "summary.csv", text.splitlines(), args.check)
        write_or_check(ROOT / "tables.md", tables(rows), args.check)
        print(f"Checked {sum(row['passes'] for row in rows)} passes")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
