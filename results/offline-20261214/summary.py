"""Validate workloads and regenerate the offline timing table using the standard library."""
import csv
import json
import re
from math import isclose, isfinite
from pathlib import Path
from statistics import median
import sys

REPORTS = Path(__file__).resolve().parent / "reports"
ENGINES = ("flash", "vllm", "sglang", "nano", "mini")
SHAPES = ("64x1", "512x1", "1024x1", "64x32", "64x128", "1024x128", "64x512", "1024x512")
PROVIDERS = {"base": (0, 0), "xqa": (1, 0), "tune": (0, 1), "both": (1, 1)}
MODELS = {"0.6": "qwen3_0_6b", "1.7": "Qwen3-1.7B", "4": "Qwen3-4B"}


def require(ok, key):
    if not ok:
        raise ValueError(f"bad offline report or mismatched conditions in {key}")


def checked(path, size, suite, variant):
    doc = json.loads(path.read_text())
    engine = "flash" if variant in PROVIDERS else variant
    fixed = suite == "fixed"
    batch, warmup, repeat = (8, 5, 10) if fixed else (256, 2, 3)
    for key, value in dict(model=MODELS[size], dtype="bfloat16", tp=1, temperature=0,
                           prefix_cache=False, context=2048, engine=engine, batch=batch,
                           warmup=warmup, repeat=repeat).items():
        require(doc[key] == value, (path, key))
    if engine == "flash":
        expected = dict(FLASH_ATTENTION="flashinfer", FLASH_BACKEND="custom", FLASH_FAST="1",
                        FLASH_GRAPHS="1", FLASH_KV_TOKENS="327680", FLASH_OPS="sender",
                        FLASH_MMA="2" if size == "4" else "0")
        if suite == "providers":
            xqa, tune = PROVIDERS[variant]
            expected.update(FLASH_XQA=str(xqa), FLASH_TUNE_GEMM=str(tune))
        require(doc["rows"] == 16384 and doc["frame_depth"] == 2 and doc["settings"] == expected, path)
    require(set(doc["results"]) == set(SHAPES if fixed else ["mixed"]), path)
    for label, case in doc["results"].items():
        counts = tuple(batch * int(x) for x in label.split("x")) if fixed else (142827, 133966)
        require((case["input_tokens"], case["output_tokens"]) == counts, (path, label))
        times = case["seconds"]
        require(len(times) == repeat and all(isfinite(x) and x > 0 for x in times), (path, label))
        require(isclose(median(times) * 1000, case["median_batch_ms"])
                and isclose(counts[1] / median(times), case["output_tokens_s"]), (path, label))
        hits = case["fact_hits"]
        if fixed:
            require(len(hits) == repeat and all(0 <= x <= batch for x in hits)
                    and len(case["first_words"]) == batch, (path, label))
        else:
            require(hits is None and case["first_words"] is None, path)
        outputs = case["completion_sha256"]
        require(1 <= len(set(outputs)) == len(outputs) <= repeat
                and all(re.fullmatch("[0-9a-f]{64}", x)
                        for x in [case["workload_sha256"], *outputs]), (path, label))
    return doc


def measure(reports, label):
    rows = [doc["results"][label] for doc in reports]
    times = [x for case in rows for x in case["seconds"]]
    hits = [x for case in rows for x in case["fact_hits"] or ()]
    tokens = rows[0]["output_tokens"]
    return dict(batch=reports[0]["batch"], passes=len(times), median_ms=round(1000 * median(times), 4),
                output_tokens_s=round(tokens / median(times), 2),
                min_tokens_s=round(tokens / max(times), 2), max_tokens_s=round(tokens / min(times), 2),
                min_hits=min(hits, default=""), max_hits=max(hits, default=""))


def summary():
    workloads = {}
    versions = {}
    unseen = set(REPORTS.rglob("*.json"))
    for size in MODELS:
        for suite in ("fixed", "mixed", "providers"):
            if suite == "providers" and size != "4":
                continue
            provider = suite == "providers"
            variants = (*PROVIDERS, "vllm", "sglang") if provider else ENGINES
            groups = {}
            for variant in variants:
                docs = []
                for suffix in (".a", ".b") if provider else ("",):
                    path = REPORTS / f"qwen3-{size}b" / suite / f"{variant}{suffix}.json"
                    unseen.remove(path)
                    doc = checked(path, size, suite, variant)
                    key = (doc["engine"], provider and doc["engine"] == "flash")
                    require(versions.setdefault(key, doc["version"]) == doc["version"], path)
                    for label, case in doc["results"].items():
                        digest = case["workload_sha256"]
                        require(workloads.setdefault(label, digest) == digest, (path, label))
                    docs.append(doc)
                groups[variant] = docs
            for label in SHAPES if suite == "fixed" else ("mixed",):
                for variant, reports in groups.items():
                    yield dict(model=f"Qwen3-{size}B", suite=suite, shape=label, case=variant,
                               **measure(reports, label))
    require(not unseen, unseen)


if __name__ == "__main__":
    rows = list(summary())
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
