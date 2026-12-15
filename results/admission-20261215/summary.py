"""Recompute prompt admission metrics, including latency within each burst phase."""

import argparse
import csv
from functools import partial
from hashlib import sha256
import math
from pathlib import Path
from statistics import median
import sys

from bursts import positions, trace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trials import Trials, require, write_or_check
from verification import Case, FAMILY, csv_output, settings, summarize

ROOT = Path(__file__).resolve().parent
VERSION = "4775ef1649e28a7ce3fef12a90807405bec1e6a32270f1e83171f4dc6e2c41a6"
CASES = {
    "immediate": Case("Immediate", VERSION),
    "delay": Case("Delay 4", VERSION, delay=4),
    "threshold": Case("Delay 4 at 32+", VERSION, delay=4, min_decode=32),
}
BURSTS = {"bursts": (1493, "A"), "bursts2": (73, "B")}
METRICS = ("dispatch", "first", "after", "completion")


def p95(values):
    data = sorted(values)
    a, fraction = divmod((len(data) - 1) * 95, 100)
    return (data[a] + (data[a + 1] - data[a]) * fraction / 100) / 1000


def read_clocks():
    result = {}
    with (ROOT / "clocks.tsv").open() as file:
        for row in csv.DictReader(file, delimiter="\t"):
            key = row["report"], int(row["pass"])
            require(key not in result, key)
            result[key] = tuple(
                list(map(int, row[k].split(",")))
                for k in ("dispatch_us", "first_us", "complete_us")
            )
    return result


def check_raw(raw, key, offsets, columns):
    import numpy as np

    report, i = key
    with np.load(raw / f"{report}.npz", allow_pickle=False) as saved:
        data = saved[f"us{i}"].astype(np.int64)
    dispatch = data[:, 0] - offsets
    for actual, expected in zip(
        (dispatch, dispatch + data[:, 1], data[:, -1] - offsets), columns, strict=True
    ):
        require(np.array_equal(actual, expected), key)


def by_phase(prefix, entries, clocks, offered, raw):
    offsets = [t for t, _ in offered]
    all_p95 = {"light": [], "busy": []}
    for order, (doc, _) in zip("ab", entries, strict=True):
        for i, run in enumerate(doc["runs"]):
            key = f"{prefix}.{order}", i
            dispatch, first, complete = columns = clocks.pop(key)
            require(all(len(c) == len(offered) for c in columns), key)
            for start, wait, token, finish in zip(offsets, *columns, strict=True):
                require(0 <= wait <= token <= finish <= run["seconds"] * 1e6 - start + 1, key)
            if raw:
                check_raw(raw, key, offsets, columns)
            after = [a - b for a, b in zip(first, dispatch, strict=True)]
            values = dispatch, first, after, complete
            for samples, name in zip(
                values, ("dispatch", "ttft", "post_dispatch_ttft", "latency"), strict=True
            ):
                require(math.isclose(p95(samples), run[name + "_p95_ms"]), (key, name))
            for phase, rows in all_p95.items():
                rows.append(
                    [
                        p95(x for x, (_, p) in zip(v, offered, strict=True) if p == phase)
                        for v in values
                    ]
                )
    return {
        f"{phase}_{metric}_p95_ms": median(column)
        for phase, rows in all_p95.items()
        for metric, column in zip(METRICS, zip(*rows, strict=True), strict=True)
    }


def collect(raw):
    study, clocks = Trials(ROOT), read_clocks()
    for suite in ["scale-64", "arrivals-55", "arrivals-130", "arrivals-150", *BURSTS]:
        digest = rate = None
        if suite in BURSTS:
            seed, label = BURSTS[suite]
            offered = list(positions(seed))
            require(len(offered) == 1319, suite)
            digest = sha256(trace(seed)).hexdigest()
            rate = 1318_000_000 / offered[-1][0]
            load = f"Burst {label}"
        elif suite.startswith("arrivals-"):
            rate = int(suite.split("-")[1])
            load = f"{rate}/s"
        else:
            load = "64 clients"
        check = partial(settings, cases=CASES, clients=64, rate=rate, trace=digest)
        pairs = study.pairs(f"{FAMILY}/{suite}", CASES, check, arrival_rate=rate)
        for case, entries in pairs.items():
            spec = CASES[case]
            for doc, _ in entries:
                require(doc.get("arrival_source") == ("trace" if digest else None), suite)
                require(doc["prefill_delay_min_decode"] == spec.min_decode, case)
            phases = {f"{p}_{k}_p95_ms": "" for p in ("light", "busy") for k in METRICS}
            if digest:
                phases = by_phase(f"{FAMILY}/{suite}/{case}", entries, clocks, offered, raw)
            yield dict(
                suite=suite,
                load=load,
                case=case,
                label=spec.label,
                clients=64,
                delay=spec.delay,
                min_decode=spec.min_decode,
                **summarize(entries),
                **phases,
            )
    study.finish()
    require(not clocks, "unclaimed clocks")


def tables(rows):
    yield "# Qwen3.5-0.8B prompt admission on one H100"
    yield ""
    yield "[Interpretation](README.md) · [Reproduce](reproduce.md) · [CSV](summary.csv)"
    yield ""
    yield "Each row covers six runs of 1,319 questions. Rates pool counts and wall time."
    yield "Every latency is a median of six per-run p95s in milliseconds."
    yield "First and finish start at scheduled arrival, or at submission for 64 continuous clients."
    yield "Dispatch measures time until the client starts the request. After measures time"
    yield "from dispatch to first token. The two p95s can come from different requests."
    yield ""
    yield "| Load | Policy | Correct | Correct/s | Dispatch | After | First | Finish | Gap |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    for r in rows:
        before = f"{r['dispatch_p95_ms']:.2f}" if r["dispatch_p95_ms"] != "" else "—"
        after = f"{r['after_dispatch_p95_ms']:.2f}" if r["after_dispatch_p95_ms"] != "" else "—"
        yield (
            f"| [{r['load']}](reports/{FAMILY}/{r['suite']}) | {r['label']} | {r['score']} | "
            f"{r['correct_s']:.2f} | {before} | {after} | {r['first_p95_ms']:.2f} | "
            f"{r['completion_p95_ms']:.2f} | {r['gap_p95_ms']:.2f} |"
        )
    yield ""
    yield "## Inside each burst trace"
    yield ""
    yield "Each trace alternates 40 and 160 arrivals/s twice. Group by scheduled arrival,"
    yield "including requests that finished after a phase change. The first request belongs"
    yield "to the light phase, giving 281 light and 1,038 busy requests per run."
    yield ""
    yield "| Trace | Phase | Policy | Dispatch | First | After | Finish |"
    yield "|---|---|---|---:|---:|---:|---:|"
    for suite, (_, label) in BURSTS.items():
        for phase in ("light", "busy"):
            for r in rows:
                if r["suite"] != suite:
                    continue
                times = " | ".join(f"{r[f'{phase}_{k}_p95_ms']:.2f}" for k in METRICS)
                yield f"| {label} | {phase} | {r['label']} | {times} |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument(
        "--raw", type=Path, help="also compare burst clocks to original NPZ files"
    )
    args = parser.parse_args()
    rows = list(collect(args.raw))
    data = csv_output(rows)
    if args.check or args.write:
        write_or_check(ROOT / "summary.csv", data.splitlines(), args.check)
        write_or_check(ROOT / "tables.md", tables(rows), args.check)
        print(f"Checked {sum(r['passes'] for r in rows)} passes")
    else:
        sys.stdout.write(data)


if __name__ == "__main__":
    main()
