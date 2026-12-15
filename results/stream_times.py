"""Recompute streaming percentiles from per-request timestamp archives."""

from math import isclose, isfinite
from statistics import mean

CLOCKS = ("ttft", "itl", "tpot", "latency")


def require(ok, label):
    if not ok:
        raise ValueError(f"inconsistent stream measurement in {label}")


def check_times(path, results):
    import numpy as np

    with np.load(path, allow_pickle=False) as saved:
        require(len(saved.files) == sum(len(obs["runs"]) for obs in results.values()), path)
        for label, obs in results.items():
            for i, run in enumerate(obs["runs"]):
                ms = saved[f"{label}-{i}"]
                require(
                    ms.shape == (run["requests"], obs["outputs"] + 2)
                    and np.isfinite(ms).all()
                    and ms.min() >= 0
                    and ms.max() <= run["seconds"] * 1000
                    and (np.diff(ms, axis=1) >= 0).all(),
                    (path, label, i),
                )
                gaps = np.diff(ms[:, 1:-1], axis=1)
                times = (ms[:, 1] - ms[:, 0], gaps, gaps.mean(axis=1), ms[:, -1] - ms[:, 0])
                for key, vals in zip(CLOCKS, times, strict=True):
                    for q in (50, 95, 99):
                        require(
                            isclose(
                                run[f"{key}_p{q}_ms"],
                                float(np.percentile(vals, q)),
                                abs_tol=1.0e-8,
                            ),
                            (path, label, i, key, q),
                        )


def check_points(name, results, labels, workloads):
    for label, (a, b, c) in labels.items():
        data = results[label]
        key = name, label
        digest = data["workload_sha256"]
        require(len(digest) == 64 and workloads.setdefault(label, digest) == digest, key)
        require((data["inputs"], data["outputs"], data["clients"]) == (a, b, c), key)
        require(len(data["runs"]) == 3, key)
        for run in data["runs"]:
            require(
                run["requests"] == 2 * c
                and 0 <= run["fact_hits"] <= 2 * c
                and 2 * c <= run["chunks"] <= 2 * b * c
                and len(run["tokens_sha256"]) == 64
                and 0 < run["seconds"] < float("inf")
                and isclose(run["seconds"] * run["output_tokens_s"], 2 * b * c),
                key,
            )
            for metric in CLOCKS:
                x, y, z = [run[f"{metric}_p{q}_ms"] for q in (50, 95, 99)]
                require(0 <= x <= y <= z and isfinite(z), key)


def fixed_totals(rows, count):
    def rate(trials):
        return round(count / mean(r["seconds"] for r in trials), 2)

    values = dict(
        output_tokens_s=rate(rows),
        a_tokens_s=rate(rows[:3]),
        b_tokens_s=rate(rows[3:]),
        min_hits=min(r["fact_hits"] for r in rows),
        max_hits=max(r["fact_hits"] for r in rows),
        mean_chunks=round(mean(r["chunks"] for r in rows), 2),
    )
    for metric in CLOCKS:
        key = f"{metric}_p95_ms"
        values["mean_" + key] = round(mean(r[key] for r in rows), 4)
    return values
