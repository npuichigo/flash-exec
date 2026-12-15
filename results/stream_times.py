"""Recompute streaming percentiles from per-request timestamp archives."""

from math import isclose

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
