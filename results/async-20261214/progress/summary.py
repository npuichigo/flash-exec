"""Check the native progress study and write pooled CPU and latency metrics."""
import csv
import json
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2] / "tools"))
from compare_serving import compare, summarize

Q3 = "e0df94ac719c0dc40df6165302fb89210b8fc425d4c4d732857daec40b525704"
Q35 = "6a939af8ddc37da0c4ca0924cb1bb3b6f97e05425b22e892bbd7bae8ba89b657"


def summary():
    for family, clients in (("qwen3-0.6b", 8), ("qwen3-0.6b", 64), ("qwen3.5-0.8b", 8)):
        hybrid = family == "qwen3.5-0.8b"
        slots = 8 if hybrid else 128
        expected = dict(engine="native", qwen35=hybrid, workload_sha256=Q35 if hybrid else Q3,
                        data_sha256="3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
                        slots=slots, clients=clients, context=1020 if hybrid else 2048,
                        rows=1024 if hybrid else 8192, dynamic_clients=True, max_tokens=512,
                        draft_tokens=int(hybrid), draft_vocab=248320 if hybrid else 0,
                        stop_ids=[248046, 248044] if hybrid else [151645, 151643],
                        warmup=2, warmup_cap=512, warmup_questions=slots, repeat=3,
                        policies=["continuous"] * 3)
        trials = {}
        for us in (0, 50):
            for order in ("a", "b"):
                path = ROOT / "reports" / family / f"{clients}-{us}-{order}.json"
                d = json.loads(path.read_text())
                if d["poll_us"] != us or any(d[k] != v for k, v in expected.items()):
                    raise ValueError(f"unexpected configuration in {path.name}")
                for r in d["runs"]:
                    if (r["requests"] != 1319 or not isclose(r["correct_s"] * r["seconds"], r["strict_hits"])
                            or not isclose(r["output_tokens_s"] * r["seconds"], r["output_tokens"])):
                        raise ValueError(f"inconsistent totals in {path.name}")
                trials[us, order] = d
        list(compare(trials.items()))
        for us in (0, 50):
            a, b = trials[us, "a"], trials[us, "b"]
            combined = a.copy()
            for field in ("runs", "policies", "cpu_seconds"):
                combined[field] = a[field] + b[field]
            totals, = summarize(combined)
            yield dict(model=family, clients=clients, cpu_seconds=sum(combined["cpu_seconds"]),
                       wall_seconds=sum(r["seconds"] for r in combined["runs"]), **totals)


if __name__ == "__main__":
    rows = list(summary())
    writer = csv.DictWriter(sys.stdout, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})
