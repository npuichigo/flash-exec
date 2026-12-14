"""Rebuild the H100 graph and scheduling study from the recorded passes."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "tools"))
from compare_serving import compare, summarize

ENGINES = ("flash", "vllm", "sglang")
CASES = {
    "coverage": ("flash-default", "flash-one", "vllm-default", "vllm-full", "vllm-wide",
                 "sglang-default", "sglang-mixed", "sglang-full", "sglang-both"),
    "stages": ("flash-base", "flash-buckets", "flash-parallel", "flash-one", "vllm-wide", "sglang-both"),
    "rotation": ENGINES,
    "second": ENGINES,
    "scheduling": tuple(f"{e}-{s}" for e in ENGINES for s in ("on", "off")),
    "rate-100": ENGINES,
    "rate-160": ENGINES,
    "rate-220": ENGINES,
    "limit-64": ENGINES,
    "limit-128": ENGINES,
    "slots": ("sglang-64", "sglang-128"),
}
# A new build can have a different binary digest even from identical sources.
BUILDS = {
    "base": "10480d50178a40068598e94648b7146b2c55d4b2aab5570b0cea5154395e06ee",
    "buckets": "74ff0eb44bd8d5774c3c747dde795ce2b004af98c1c4acf8bfbcb7c55b3da694",
    "parallel": "b87b9f555e5ec60456c1d901070261241f56bce247c347e50fa5e5efaa50fcb3",
}
GRID = [1, 2, 4, *range(8, 257, 8), *range(288, 513, 32), *range(576, 1025, 64)]
FAMILIES = ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b")
MODELS = dict(zip(FAMILIES, ("qwen3_0_6b", "Qwen3-1.7B", "Qwen3-4B")))
TRACES = {
    100: "a4d4cfe9d9c23e328208b46611af1ab26ed9b762473b5834c0303aaf38e1514b",
    160: "e63817ee5a84ec0dc8ff6f9a96dde4730c52a3a9ba4a21efeea42e37cd7cf45f",
    220: "d7c334d538c2eef23fe6f710ae997a8d8f484a0d37632a6d3a13d3d097d4fbf1",
}
PROMPTS = "e0df94ac719c0dc40df6165302fb89210b8fc425d4c4d732857daec40b525704"
SPLIT = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"


def require(test, name):
    if not test:
        raise ValueError(f"inconsistent benchmark data in {name}")


def expected_options(family, suite, case, order):
    engine, _, variant = case.partition("-")
    if engine == "flash" or variant == "default":
        return {}
    if engine == "vllm":
        config = dict(cudagraph_mode="FULL")
        if variant != "full":
            # The pilot used the shared grid option. Its resolved decode sizes
            # were identical to the defaults with the split prefill option.
            shared = suite in ("coverage", "stages") or (case == "vllm-off" and order == "a")
            key = "cudagraph_capture_sizes" if shared else "prefill_cudagraph_capture_token_sizes"
            config[key] = GRID
        return dict(compilation_config=config)
    if variant == "full":
        return dict(cuda_graph_backend_prefill="full")
    if variant == "mixed" or (family == "qwen3-4b" and suite in ("rotation", "second")):
        return dict(enable_mixed_chunk=True)
    slots = int(variant) if suite == "slots" else 64
    return dict(enable_mixed_chunk=True, cuda_graph_config=dict(prefill=dict(backend="full", full_prefill_max_req=slots)))


def check(path, family, suite, case, order, flags):
    d = json.loads(path.read_text())
    engine, _, variant = case.partition("-")
    rate = int(suite.split("-")[1]) if suite.startswith("rate-") else None
    if suite.startswith("limit-") or suite == "slots":
        rate = 220
    clients = 128 if suite in ("limit-128", "slots") else 64
    n = 3 if rate else 4
    require(d["model"] == MODELS[family] and not d.get("qwen35")
            and d.get("arrival_sha256") == TRACES.get(rate)
            and all(("post_dispatch_ttft_p95_ms" in r) == bool(rate) for r in d["runs"]), path)
    require(d["engine"] == engine and d["data_sha256"] == SPLIT and d["workload_sha256"] == PROMPTS
            and (d["max_tokens"], d["input_tokens"], d["stop_ids"]) == (512, 137582, [151645, 151643])
            and (d["slots"], d["clients"], d["context"], d["rows"]) == (128, clients, 2048, 8192)
            and (d["temperature"], d["dtype"], d["stream_interval"]) == (0, "bfloat16", 1)
            and not (d["prefix_cache"] or d["thinking"] or d["sampling"])
            and (d["warmup"], d["warmup_cap"], d["warmup_questions"]) == (2, 512, 1319 if rate else 128)
            and d["repeat"] == len(d["runs"]) == len(d["gpu_active_pct"]) == n
            and d.get("arrival_rate") == rate and d["seed"] == (None if suite in ("coverage", "stages") else 73)
            and d.get("graph_options", {}) == expected_options(family, suite, case, order)
            and d.get("disable_overlap", False) == (variant == "off" and engine != "flash"), path)
    if engine == "flash":
        build = "base" if suite == "coverage" or variant == "base" else (
            "buckets" if variant == "buckets" else "parallel")
        require(d["version"] == BUILDS[build] and d["poll_us"] == 0
                and d["depth"] == (1 if variant in ("one", "off") else 2)
                and d["settings"] == dict(FLASH_ATTENTION="flashinfer", FLASH_BACKEND="custom",
                                          FLASH_FAST="1", FLASH_GRAPHS="1", FLASH_KV_TOKENS="131072",
                                          FLASH_MMA="2" if family == "qwen3-4b" else "0", FLASH_OPS="sender"), path)
    else:
        require(d["version"] == {"vllm": "0.34.0", "sglang": "1.0.0"}[engine], path)
    if suite in ("rotation", "second") or rate:
        require(len(d["host_clock"]) == n and all(x["samples"] > 0 and x["busy_ticks"] > 0
                and 0 < x["busy_khz_ticks"] <= 4_000_000 * x["busy_ticks"] for x in d["host_clock"]), path)
    key = path.relative_to(ROOT / "reports").with_suffix("").as_posix()
    for i, r in enumerate(d["runs"]):
        symbols = flags.pop((key, i))
        require(r["requests"] == len(symbols) == 1319 and set(symbols) <= set("+-.")
                and r["strict_hits"] == symbols.count("+") and r["strict_answers"] == 1319 - symbols.count(".")
                and isclose(r["strict_hits"] / r["seconds"], r["correct_s"])
                and isclose(r["output_tokens"] / r["seconds"], r["output_tokens_s"])
                and len(bytes.fromhex(r["completion_sha256"])) == 32, path)
    return d


def aggregate(family, suite, case, reports, order=""):
    first = reports[0]
    runs = [r for d in reports for r in d["runs"]]
    activity = [p for d in reports for p in d["gpu_active_pct"]]
    all_runs = dict(first, runs=runs, gpu_active_pct=activity)
    if "policies" in first:
        all_runs["policies"] = [p for d in reports for p in d["policies"]]
    stats, = summarize(all_runs)
    wall = 64000 / stats["output_tokens_s"]
    active = wall * stats["gpu_active_pct"] / 100
    clocks = [c for d in reports for c in d.get("host_clock", [])]
    ghz = sum(c["busy_khz_ticks"] for c in clocks) / sum(c["busy_ticks"] for c in clocks) / 1e6 if clocks else ""
    row = dict(model=family, suite=suite, case=case, engine=first["engine"], order=order,
               passes=len(runs), min_correct=stats["min_correct"], max_correct=stats["max_correct"],
               correct_s=stats["correct_s"], output_tokens_s=stats["output_tokens_s"],
               mean_ttft_p95_ms=stats["mean_ttft_p95_ms"], mean_latency_p95_ms=stats["mean_latency_p95_ms"],
               mean_dispatch_p95_ms=stats.get("mean_dispatch_p95_ms", ""),
               mean_post_dispatch_ttft_p95_ms=stats.get("mean_post_dispatch_ttft_p95_ms", ""),
               gpu_active_pct=stats["gpu_active_pct"],
               wall_ms_64=wall, active_ms_64=active, outside_ms_64=wall-active, host_ghz=ghz)
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}


def rows(individual):
    flags = {}
    with (ROOT / "outcomes.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = row["report"], int(row["pass"])
            require(key not in flags, key)
            flags[key] = row["strict"]
    files = set((ROOT / "reports").rglob("*.json"))
    for family in FAMILIES:
        rotations = {engine: [] for engine in ENGINES}
        for suite, cases in CASES.items():
            if family != FAMILIES[0] and suite not in ("coverage", "stages", "rotation", "second"):
                continue
            rotated = suite in ("rotation", "second")
            orders = "abc" if rotated else "ab"
            group = {}
            for case in cases:
                reports = []
                for order in orders:
                    path = ROOT / "reports" / family / suite / f"{case}.{order}.json"
                    files.remove(path)
                    report = check(path, family, suite, case, order, flags)
                    group[path.stem] = report
                    reports.append(report)
                    if individual:
                        yield aggregate(family, suite, case, [report], order)
                if rotated:
                    rotations[case].extend(reports)
                if not individual:
                    yield aggregate(family, suite, case, reports)
            require(len(list(compare(group.items()))) == len(group), suite)
        if not individual:
            for engine, records in rotations.items():
                yield aggregate(family, "pooled", engine, records)
    require(not files and not flags, "unmatched files or outcomes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--individual", action="store_true", help="one row per fresh engine process")
    data = list(rows(parser.parse_args().individual))
    writer = csv.DictWriter(sys.stdout, data[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
