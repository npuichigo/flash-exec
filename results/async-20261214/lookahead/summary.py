"""Check both readback experiments and pool their process pairs."""
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2] / "tools"))
from compare_serving import compare, summarize


def cases(suite):
    for depth in (1, 2):
        if suite == "polling":
            intervals = (0, 50, 200, 500)
        else:
            intervals = (0, 10000) if depth == 1 else (0, 50, 200, 10000)
        for us in intervals:
            yield depth, us


def check(path, clients, depth, us, flags):
    d = json.loads(path.read_text())
    expected = dict(engine="native", qwen35=False, input_tokens=137582,
                    workload_sha256="e0df94ac719c0dc40df6165302fb89210b8fc425d4c4d732857daec40b525704",
                    data_sha256="3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
                    slots=128, clients=clients, context=2048, rows=8192, dynamic_clients=True,
                    depth=depth, poll_us=us, max_tokens=512, draft_tokens=0, draft_vocab=0,
                    stop_ids=[151645, 151643], warmup=2, warmup_cap=512, warmup_questions=128,
                    repeat=3, policies=["continuous"] * 3)
    if any(d[k] != v for k, v in expected.items()) or d.get("wake_on_readback", False) is not (us == 10000):
        raise ValueError(f"unexpected configuration in {path}")
    if len(d["cpu_seconds"]) != 3 or len(d["runs"]) != 3:
        raise ValueError(f"incomplete process in {path}")
    name = path.relative_to(ROOT / "reports").with_suffix("").as_posix()
    for i, r in enumerate(d["runs"]):
        s = flags.pop((name, i))
        if (len(s) != 1319 or r["requests"] != 1319 or set(s) - set("+-.")
                or s.count("+") != r["strict_hits"] or 1319 - s.count(".") != r["strict_answers"]
                or r["itl_p95_ms"] < 0 or not isfinite(r["itl_p95_ms"])
                or not isclose(r["correct_s"] * r["seconds"], r["strict_hits"])
                or not isclose(r["output_tokens_s"] * r["seconds"], r["output_tokens"])
                or not isclose(r["questions_s"] * r["seconds"], r["requests"])):
            raise ValueError(f"inconsistent pass {i} in {path}")
    return d


def summary():
    flags = {}
    with (ROOT / "outcomes.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = row["report"], int(row["pass"])
            if key in flags:
                raise ValueError(f"duplicate pass {key}")
            flags[key] = row["strict"]
    pending = set((ROOT / "reports").rglob("*.json"))
    for suite in ("polling", "signals"):
        for clients in (8, 64):
            trials = {}
            for depth, us in cases(suite):
                for order in ("a", "b"):
                    path = ROOT / "reports" / suite / str(clients) / f"{depth}-{us}.{order}.json"
                    pending.remove(path)
                    trials[depth, us, order] = check(path, clients, depth, us, flags)
            list(compare(trials.items()))
            for depth, us in cases(suite):
                a, b = (trials[depth, us, order] for order in ("a", "b"))
                d = a.copy()
                for field in ("runs", "policies", "cpu_seconds"):
                    d[field] = a[field] + b[field]
                totals, = summarize(d)
                yield dict(model="qwen3-0.6b", suite=suite, clients=clients, depth=depth,
                           wake_on_readback=d.get("wake_on_readback", False),
                           cpu_seconds=sum(d["cpu_seconds"]), wall_seconds=sum(r["seconds"] for r in d["runs"]),
                           mean_itl_p95_ms=mean(r["itl_p95_ms"] for r in d["runs"]), **totals)
    if pending or flags:
        raise ValueError("unused reports or outcomes")


if __name__ == "__main__":
    rows = list(summary())
    writer = csv.DictWriter(sys.stdout, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})
