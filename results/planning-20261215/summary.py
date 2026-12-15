"""Check the request clocks and rebuild the Qwen3 planning comparison."""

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
LIBRARY = "83b9c2f20b9474cde2b718b951e1c1182dfe7731a8d89eb78553d2f06b961541"
MODELS = {
    "qwen3-0.6b": (
        "qwen3_0_6b",
        140,
        "9c2eb977475967e8e3786b68a9e80c73dbb5da324073016c070bdd08cf0d4440",
    ),
    "qwen3-1.7b": (
        "Qwen3-1.7B",
        90,
        "fae1e07230528fdba662ee77d78247d552232dff8e6889fa9b4eacc04c15ff0c",
    ),
    "qwen3-4b": (
        "Qwen3-4B",
        55,
        "28827e154ae3f2a5e6dd1b84a3161f7754bb03d49aa3f73cdee2787bb54d2df6",
    ),
}
POLICIES = {"one": "One frame", "early": "Immediate", "late": "Six layers"}
PEERS = {"vllm": "vLLM", "sglang": "SGLang"}
CLIENTS = 64


def configurations(rate):
    for wait in (50, 500) if rate else (0, 50, 500):
        for policy in POLICIES:
            if rate and wait == 50 and policy == "one":
                continue
            yield f"{policy}-{wait}"
    yield from PEERS


def settings(case, doc, *, family, rate):
    engine = case if case in PEERS else "flash"
    name, offered, trace = MODELS[family]
    require(
        doc["model"] == name
        and doc["engine"] == engine
        and doc["clients"] == CLIENTS
        and doc["slots"] == 128
        and doc["rows"] == 8192
        and doc["context"] == 2048
        and doc["warmup_questions"] == (1319 if rate else 128)
        and doc["warmup_cap"] == 512
        and rate in (None, offered)
        and doc.get("arrival_sha256") == (trace if rate else None)
        and not doc.get("disable_overlap")
        and not doc["sampling"]
        and all(sample["allowed_cpus"] == 12 for sample in doc["host_cpu"]),
        case,
    )
    if engine == "flash":
        policy, wait = case.split("-")
        flags = {
            "FLASH_ATTENTION": "flashinfer",
            "FLASH_BACKEND": "custom",
            "FLASH_FAST": "1",
            "FLASH_GRAPHS": "1",
            "FLASH_KV_TOKENS": "131072",
            "FLASH_MMA": "2" if family == "qwen3-4b" else "0",
            "FLASH_OPS": "sender",
            "FLASH_LOOKAHEAD_LAYERS": "6" if policy == "late" else "0",
        }
        require(
            doc["settings"] == flags
            and doc["version"] == LIBRARY
            and not doc.get("graph_options")
            and doc["depth"] == (1 if policy == "one" else 2)
            and doc["poll_us"] == int(wait)
            and doc["prefill_delay_steps"] == 0,
            case,
        )
    elif engine == "vllm":
        grid = [1, 2, 4, *range(8, 257, 8), *range(288, 513, 32), *range(576, 1025, 64)]
        require(
            doc["version"] == "0.34.0"
            and doc["scheduler"] == {"async_scheduling": True}
            and doc["graph_options"]
            == {
                "compilation_config": {
                    "cudagraph_mode": "FULL",
                    "prefill_cudagraph_capture_token_sizes": grid,
                }
            },
            case,
        )
    else:
        options = {"enable_mixed_chunk": True}
        if family != "qwen3-4b":
            options["cuda_graph_config"] = {
                "prefill": {"backend": "full", "full_prefill_max_req": 64}
            }
        require(
            doc["version"] == "1.0.0"
            and doc["scheduler"] == {"disable_overlap_schedule": False}
            and doc["graph_options"] == options,
            case,
        )


def read_clocks():
    result = {}
    with (ROOT / "outcomes.tsv").open() as data:
        for row in csv.DictReader(data, delimiter="\t"):
            key = (row["report"], int(row["pass"]))
            first = list(map(int, row["first_us"].split(",")))
            delays = list(map(int, row["dispatch_us"].split(","))) if row["dispatch_us"] else []
            require(key not in result and len(first) == 1319 and min(first) >= 0, key)
            result[key] = (first, delays)
    return result


def percentile_ms(microseconds, p):
    # Linear interpolation at (n - 1) * p / 100, as in the streaming client.
    i, fraction = divmod((len(microseconds) - 1) * p, 100)
    lo = microseconds[i]
    hi = microseconds[i + 1] if fraction else lo
    return (lo * (100 - fraction) + hi * fraction) / 100000


def check_clocks(data, key, run, timed):
    first, delays = data.pop(key)
    require(bool(delays) == timed and max(first) <= run["seconds"] * 1e6 + 1, key)
    require(
        0 <= run["itl_p95_ms"] <= run["seconds"] * 1000 + 0.001 and 0 <= run["stopped"] <= 1319,
        key,
    )

    def check(field, values, levels):
        values = sorted(values)
        for level in levels:
            name = f"{field}_p{level}_ms"
            require(
                math.isclose(run[name], percentile_ms(values, level), abs_tol=1e-8), (key, name)
            )

    check("ttft", first, [50, 90, 95, 99])
    if timed:
        require(len(delays) == len(first) and min(delays) >= 0, key)
        service = [x - d for x, d in zip(first, delays, strict=True)]
        require(min(service) >= 0, key)
        check("dispatch", delays, [95])
        check("post_dispatch_ttft", service, [95])
        return {}
    check("refill_ttft", first[CLIENTS:], [50, 90, 95, 99])
    initial = sorted(first[:CLIENTS])
    return {
        "initial_p50_ms": percentile_ms(initial, 50),
        "initial_p95_ms": percentile_ms(initial, 95),
    }


def collect():
    study = Trials(ROOT)
    data = read_clocks()
    for family, (_, offered, _) in MODELS.items():
        for rate in (None, offered):
            suite = f"arrivals-{rate}" if rate else f"scale-{CLIENTS}"
            prefix = f"{family}/{suite}"
            checks = partial(settings, family=family, rate=rate)
            cases = study.pairs(prefix, configurations(rate), checks, arrival_rate=rate)
            for case, entries in cases.items():
                engine = entries[0][0]["engine"]
                runs = []
                cpu = 0
                tokens = 0
                for order, (doc, _) in zip("ab", entries, strict=True):
                    cpu += sum(host_seconds(doc["host_cpu"], doc["runs"]))
                    for i, run in enumerate(doc["runs"]):
                        key = (f"{prefix}/{case}.{order}", i)
                        extra = check_clocks(data, key, run, bool(rate))
                        runs.append({**run, **extra})
                        tokens += run["output_tokens"]
                clocks = [
                    f"{field}_p{p}_ms"
                    for field in ("ttft", "refill_ttft")
                    for p in (50, 90, 95, 99)
                ]
                clocks += [
                    "initial_p50_ms",
                    "initial_p95_ms",
                    "dispatch_p95_ms",
                    "post_dispatch_ttft_p95_ms",
                    "latency_p95_ms",
                    "itl_p95_ms",
                ]
                stats = aggregate(runs)
                policy, _, wait = case.partition("-")
                yield {
                    "model": family,
                    "suite": suite,
                    "case": case,
                    "engine": engine,
                    "label": PEERS[case] if case in PEERS else POLICIES[policy],
                    "poll_us": wait,
                    "passes": len(runs),
                    "score": stats["score"],
                    "correct_s": stats["correct"],
                    "output_tokens_s": stats["tokens"],
                    "cpu_us_per_token": cpu * 1e6 / tokens,
                    "cpu_cores": cpu / sum(r["seconds"] for r in runs),
                    **{k: median(r[k] for r in runs) if k in runs[0] else "" for k in clocks},
                }
    study.finish()
    require(not data, "unused clocks")


def csv_output(rows):
    body = io.StringIO()
    writer = csv.DictWriter(body, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})
    return body.getvalue()


def tables(rows):
    yield "# Qwen3 planning results"
    yield ""
    yield "Each row pools six GSM8K passes. Hits are strict matches per 1,319 questions."
    yield "Times in ms are medians of the per-pass percentiles. CPU µs/token includes"
    yield "the client and its workers. [Policies and clocks](README.md) · [Commands](reproduce.md)"
    for family, (_, rate, _) in MODELS.items():
        for suite, title in (
            ("scale-64", "64 continuous clients"),
            (f"arrivals-{rate}", f"{rate} requests/s"),
        ):
            yield ""
            yield f"## {family.replace('qwen', 'Qwen').replace('b', 'B')} with {title}"
            yield ""
            head = ["Configuration", "Wait µs", "Hits", "Correct/s", "Tokens/s", "CPU µs/token"]
            clocks = {
                "ttft_p50_ms": "First p50",
                "ttft_p95_ms": "First p95",
                "ttft_p99_ms": "First p99",
            }
            if suite == "scale-64":
                clocks.update(initial_p95_ms="Initial p95", refill_ttft_p95_ms="Refill p95")
            else:
                clocks.update(
                    dispatch_p95_ms="Dispatch p95",
                    post_dispatch_ttft_p95_ms="After dispatch p95",
                )
            clocks.update(itl_p95_ms="Gap p95", latency_p95_ms="Finish p95")
            head.extend(clocks.values())
            yield "| " + " | ".join(head) + " |"
            yield "| --- | " + " | ".join(["---:"] * (len(head) - 1)) + " |"
            for row in rows:
                if row["model"] != family or row["suite"] != suite:
                    continue
                values = [
                    row["label"],
                    row["poll_us"] or "—",
                    row["score"],
                    f"{row['correct_s']:.2f}",
                    f"{row['output_tokens_s']:,.0f}",
                    f"{row['cpu_us_per_token']:.2f}",
                ]
                values.extend(f"{row[k]:.2f}" for k in clocks)
                yield "| " + " | ".join(values) + " |"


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
        passes = sum(r["passes"] for r in rows)
        print(f"Checked {passes} passes and {passes * 1319:,} first-token times")
    else:
        sys.stdout.write(data)


if __name__ == "__main__":
    main()
