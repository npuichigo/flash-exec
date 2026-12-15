"""Check the host accounting study and rebuild the pooled or per-process CSV."""
import argparse
from collections import defaultdict
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys

from plan import cases

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "tools"))
from compare_serving import summarize

VERSIONS = {"flash": "b389a9e3c14bd297c6220721bed2523cd29418c1482db511b7045e5143f3b61d",
            "sender": "c4dd92a12ddf844ab27f7222e2b92f2db08ea7bcca6ddb937b4379d463027e23",
            "fifo": "63b46df734f9132ce89798328858a0054fffa1319e479c44351925521ed02cca",
            "vllm": "0.34.0", "sglang": "1.0.0"}
WORKLOAD = dict(model="qwen3_0_6b", dtype="bfloat16", slots=128, clients=64, rows=8192,
                context=2048, max_tokens=512, stop_ids=[151645, 151643], temperature=0,
                prefix_cache=False, thinking=False, sampling={}, seed=73, warmup=2,
                warmup_questions=128, warmup_cap=512, repeat=4, input_tokens=137582,
                data_sha256="3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
                workload_sha256="e0df94ac719c0dc40df6165302fb89210b8fc425d4c4d732857daec40b525704")
GRID = [1, 2, 4, *range(8, 257, 8), *range(288, 513, 32), *range(576, 1025, 64)]


def require(condition, name):
    if not condition:
        raise ValueError(f"inconsistent study data in {name}")


def settings(spec):
    engine, enabled = spec["engine"], spec["overlap"]
    if engine == "flash":
        return dict(depth=1 + enabled, poll_us=spec["poll_us"],
                    settings=dict(FLASH_ATTENTION="flashinfer", FLASH_BACKEND="custom", FLASH_FAST="1",
                                  FLASH_GRAPHS="1", FLASH_KV_TOKENS="131072", FLASH_MMA="0", FLASH_OPS="sender"))
    if engine == "vllm":
        config = dict(cudagraph_mode="FULL", prefill_cudagraph_capture_token_sizes=GRID)
        return dict(scheduler=dict(async_scheduling=enabled), graph_options=dict(compilation_config=config))
    opts = dict(enable_mixed_chunk=True, cuda_graph_config=dict(prefill=dict(backend="full", full_prefill_max_req=64)))
    return dict(scheduler=dict(disable_overlap_schedule=not enabled), graph_options=opts)


def reports():
    answers = {}
    with (ROOT / "outcomes.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = row["report"], int(row["pass"])
            require(key not in answers, key)
            answers[key] = row["strict"], int(row["distinct_times"])
    paths = {p.relative_to(ROOT / "reports").with_suffix("").as_posix()
             for p in (ROOT / "reports").rglob("*.json")}
    for spec in cases():
        path = spec["path"]
        paths.remove(path)
        data = json.loads((ROOT / "reports" / (path + ".json")).read_text())
        engine = spec["engine"]
        build = spec["case"].split("-")[0] if spec["suite"] == "window" else engine
        expected = dict(WORKLOAD, engine=engine, version=VERSIONS[build],
                        stream_interval=spec["interval"], **settings(spec))
        require(all(data.get(k) == v for k, v in expected.items()), path)
        require(data.get("disable_overlap", False) == (engine != "flash" and not spec["overlap"])
                and not {"arrival_rate", "policies", "draft_tokens", "cpu_seconds"} & data.keys(), path)
        require(len(data["runs"]) == len(data["host_cpu"]) == len(data["gpu_active_pct"]) == 4, path)
        updates = 0
        for i, (run, cpu) in enumerate(zip(data["runs"], data["host_cpu"])):
            flags, count = answers.pop((path, i))
            require(cpu["allowed_cpus"] == spec["cores"] and cpu["ticks_per_second"] == 100
                    and cpu["ticks"] > 0 and cpu["processes"] >= (1 if engine == "flash" else 2), path)
            require(run["requests"] == len(flags) == 1319 and set(flags) <= set("+-.")
                    and run["strict_hits"] == flags.count("+")
                    and run["strict_answers"] == 1319 - flags.count(".")
                    and isclose(run["strict_hits"] / run["seconds"], run["correct_s"])
                    and isclose(run["output_tokens"] / run["seconds"], run["output_tokens_s"])
                    and len(bytes.fromhex(run["completion_sha256"])) == 32
                    and run["requests"] <= count <= run["output_tokens"], path)
            updates += count
        yield spec, data, updates
    require(not paths and not answers, "unmatched reports or grades")


def aggregate(group, card, process=False):
    spec, first, _ = group[0]
    merged = first.copy()
    for key in ("runs", "host_cpu", "gpu_active_pct"):
        merged[key] = [row for _, data, _ in group for row in data[key]]
    stats, = summarize(merged)
    cpu, runs = merged["host_cpu"], merged["runs"]
    tokens = sum(r["output_tokens"] for r in runs)
    hits = sum(r["strict_hits"] for r in runs)
    seconds = sum(r["seconds"] for r in runs)
    work = sum(c["ticks"] for c in cpu) / 100
    root = sum(c["root_ticks"] for c in cpu) / 100
    wall = 64000 / stats["output_tokens_s"]
    active = wall * stats["gpu_active_pct"] / 100
    meta = dict(block=spec["block"], position=spec["position"], report=spec["path"]) if process else {}
    return dict(suite=spec["suite"], card=card, **meta, case=spec["case"], engine=spec["engine"],
                allowed_cpus=spec["cores"], stream_interval=spec["interval"],
                passes=len(runs), min_correct=stats["min_correct"], max_correct=stats["max_correct"],
                correct=hits, output_tokens=tokens, seconds=seconds, cpu_seconds=work,
                correct_s=stats["correct_s"], output_tokens_s=stats["output_tokens_s"],
                us_per_token=1e6 * seconds / tokens,
                cpu_cores=stats["cpu_cores"], cpu_us_per_token=stats["cpu_us_per_token"],
                root_us_per_token=1e6 * root / tokens, cpu_ms_per_correct=1e3 * work / hits,
                mean_ttft_p95_ms=stats["mean_ttft_p95_ms"], mean_latency_p95_ms=stats["mean_latency_p95_ms"],
                mean_itl_p95_ms=mean(r["itl_p95_ms"] for r in runs), gpu_active_pct=stats["gpu_active_pct"],
                wall_ms_64=wall, active_ms_64=active, outside_ms_64=wall - active,
                ids_per_timestamp=tokens / sum(n for _, _, n in group),
                min_processes=min(c["processes"] for c in cpu), max_processes=max(c["processes"] for c in cpu),
                max_extra_ms=max(1e3 * (c["span_seconds"] - r["seconds"]) for c, r in zip(cpu, runs)))


def rows(individual):
    groups = defaultdict(list)
    for item in reports():
        spec = item[0]
        if individual:
            yield aggregate([item], spec["card"], True)
        else:
            for card in ("both", spec["card"]):
                groups[spec["suite"], card, spec["case"]].append(item)
    for (suite, card, case), group in sorted(groups.items()):
        require(len(group) == (8 if card == "both" else 4), (suite, card, case))
        yield aggregate(group, card)


def sensitivity():
    """Keep the same eight blocks and change just the interrupted GPU monitor case."""
    launches = {spec["path"]: data for spec, data, _ in reports()
                if spec["suite"] == "per-token" and spec["case"] == "vllm-on"}
    key = "qwen3-0.6b/per-token/vllm-on.a2"
    previous = json.loads((ROOT / "extra/short-monitor.json").read_text())
    varying = ("runs", "host_cpu", "gpu_active_pct")
    fixed = {k: v for k, v in launches[key].items() if k not in varying}
    require(len(launches) == 8 and fixed == {k: v for k, v in previous.items() if k not in varying}, key)
    for label, data in (("complete", launches[key]), ("interrupted", previous)):
        launches[key] = data
        merged = dict(fixed, **{k: [v for d in launches.values() for v in d[k]] for k in varying})
        stats, = summarize(merged)
        require(stats["repeats"] == 32, key)
        yield dict(monitor=label, passes=stats["repeats"], correct_s=stats["correct_s"],
                   cpu_us_per_token=stats["cpu_us_per_token"])


def write(rows):
    data = list(rows)
    writer = csv.DictWriter(sys.stdout, data[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in data:
        writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--processes", action="store_true", help="print one row per launch in study order")
    mode.add_argument("--sensitivity", action="store_true", help="substitute the vLLM run with partial monitoring")
    args = parser.parse_args()
    write(sensitivity() if args.sensitivity else rows(args.processes))
