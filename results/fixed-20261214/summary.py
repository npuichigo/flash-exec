"""Compare six streaming passes per engine at equal input and output lengths."""
import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent / "reports"
MODELS = {"0.6": "qwen3_0_6b", "1.7": "Qwen3-1.7B", "4": "Qwen3-4B"}
SHAPES = ((64, 32), (64, 128), (1024, 128), (64, 512), (1024, 512))
CLIENTS = (1, 8, 64)
ENGINES = ("flash", "vllm", "sglang")
CLOCKS = ("ttft", "itl", "tpot", "latency")


def require(ok, label):
    if not ok:
        raise ValueError(f"inconsistent stream measurement in {label}")


def check_times(path, results):
    import numpy as np

    with np.load(path, allow_pickle=False) as saved:
        require(len(saved.files) == 3 * len(results), path)
        for label, obs in results.items():
            for i, run in enumerate(obs["runs"]):
                ms = saved[f"{label}-{i}"]
                require(ms.shape == (run["requests"], obs["outputs"] + 2)
                        and np.isfinite(ms).all() and ms.min() >= 0
                        and ms.max() <= run["seconds"] * 1000
                        and (np.diff(ms, axis=1) >= 0).all(), (path, label, i))
                gaps = np.diff(ms[:, 1:-1], axis=1)
                times = (ms[:, 1] - ms[:, 0], gaps, gaps.mean(axis=1), ms[:, -1] - ms[:, 0])
                for key, vals in zip(CLOCKS, times, strict=True):
                    for q in (50, 95, 99):
                        require(isclose(run[f"{key}_p{q}_ms"], float(np.percentile(vals, q)),
                                        abs_tol=1.e-8), (path, label, i, key, q))


def checked(size, engine, order, workloads, versions, timings):
    name = Path(f"qwen3-{size}b/{engine}.{order}.json")
    doc = json.loads((ROOT / name).read_text())
    for k, y in dict(engine=engine, model=MODELS[size], dtype="bfloat16", slots=128,
                     rows=8192, context=2048, prefix_cache=False, temperature=0,
                     rounds=2, repeat=3, warmup=1, spacing_ms=0).items():
        require(doc[k] == y, (name, k))
    require(versions.setdefault(engine, doc["version"]) == doc["version"], name)
    if engine == "flash":
        expected = dict(FLASH_ATTENTION="flashinfer", FLASH_BACKEND="custom", FLASH_FAST="1",
                        FLASH_GRAPHS="1", FLASH_KV_TOKENS="131072", FLASH_OPS="sender",
                        FLASH_MMA="2" if size == "4" else "0")
        require(doc["depth"] == 2 and doc["settings"] == expected, name)
    labels = {f"{a}x{b}@{c}": (a, b, c) for a, b in SHAPES for c in CLIENTS}
    results = doc["results"]
    require(list(results) == (list(labels) if order == "a" else list(reversed(labels))), name)
    for label, (a, b, c) in labels.items():
        data = results[label]
        key = name, label
        digest = data["workload_sha256"]
        require(len(digest) == 64 and workloads.setdefault(label, digest) == digest, key)
        require((data["inputs"], data["outputs"], data["clients"]) == (a, b, c), key)
        require(len(data["runs"]) == 3, key)
        for run in data["runs"]:
            require(run["requests"] == 2 * c and 0 <= run["fact_hits"] <= 2 * c
                    and 2 * c <= run["chunks"] <= 2 * b * c
                    and len(run["tokens_sha256"]) == 64 and 0 < run["seconds"] < float("inf")
                    and isclose(run["seconds"] * run["output_tokens_s"], 2 * b * c), key)
            for metric in CLOCKS:
                x, y, z = [run[f"{metric}_p{q}_ms"] for q in (50, 95, 99)]
                require(0 <= x <= y <= z and isfinite(z), key)
    if timings:
        check_times(timings / name.with_suffix(".npz"), results)
    return results


def aggregate(rows, count):
    def rate(trials):
        return round(count / mean(r["seconds"] for r in trials), 2)
    values = dict(output_tokens_s=rate(rows), a_tokens_s=rate(rows[:3]), b_tokens_s=rate(rows[3:]),
                  min_hits=min(r["fact_hits"] for r in rows), max_hits=max(r["fact_hits"] for r in rows),
                  mean_chunks=round(mean(r["chunks"] for r in rows), 2))
    for metric in CLOCKS:
        key = f"{metric}_p95_ms"
        values["mean_" + key] = round(mean(r[key] for r in rows), 4)
    return values


def summary(timings=None):
    workloads, versions = {}, {}
    for size in MODELS:
        reports = {e: [checked(size, e, order, workloads, versions, timings) for order in "ab"]
                   for e in ENGINES}
        for a, b in SHAPES:
            for c in CLIENTS:
                for engine in ENGINES:
                    rows = [run for group in reports[engine] for run in group[f"{a}x{b}@{c}"]["runs"]]
                    yield dict(model=f"Qwen3-{size}B", inputs=a, outputs=b, clients=c, engine=engine,
                               passes=len(rows), requests_per_pass=2 * c, **aggregate(rows, 2 * b * c))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", type=Path, help="optional reports directory with timestamp NPZ files")
    rows = list(summary(parser.parse_args().timings))
    writer = csv.DictWriter(sys.stdout, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
