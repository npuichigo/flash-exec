"""Combine repeated measurements within each GSM8K report. Write CSV to stdout."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys

# Draft and overlap settings are deliberate variables. Keep the requests,
# stopping rules, client concurrency and warmup policy fixed.
COMMON = ("data_sha256", "workload_sha256", "input_tokens", "stop_ids", "max_tokens")
CLIENT = ("model", "dtype", "slots", "clients", "context", "rows", "temperature",
          "sampling", "seed", "thinking", "stream_interval", "prefix_cache", "warmup",
          "warmup_questions", "warmup_cap")
ENGINE_LIMITS = ("slots", "context", "rows", "prefix_cache", "stream_interval")


def host_seconds(samples, runs):
    if not isinstance(samples, list) or len(samples) != len(runs):
        raise ValueError("expected one host CPU sample per timed pass")
    times = []
    for sample, run in zip(samples, runs):
        positive = ("processes", "allowed_cpus", "ticks_per_second")
        if (not isinstance(sample, dict)
                or any(type(sample.get(k)) is not int or sample[k] < 1 for k in positive)
                or any(type(sample.get(k)) is not int for k in ("ticks", "root_ticks"))
                or not 0 <= sample["root_ticks"] <= sample["ticks"]
                or type(sample.get("span_seconds")) not in (int, float)
                or not run["seconds"] <= sample["span_seconds"] < math.inf):
            raise ValueError("invalid host CPU sample")
        times.append(sample["ticks"] / sample["ticks_per_second"])
    return times


def first_token_clocks(runs, policies, clients):
    """Validate complete clock groups while accepting legacy p95-only files."""
    full = tuple(f"ttft_p{p}_ms" for p in (50, 90, 95, 99))
    refill = tuple("refill_" + k for k in full)
    extended = full[0] in runs[0]
    for run, policy in zip(runs, policies):
        expected = full if extended else ("ttft_p95_ms",)
        if extended and policy == "continuous" and clients is not None and clients < run["requests"]:
            expected += refill
        if any((key in run) != (key in expected) for key in full + refill):
            raise ValueError("incomplete first-token measurements")
        for series in (full, refill):
            if series[0] in run:
                values = [run[k] for k in series]
                if (any(type(v) not in (float, int) or not 0 <= v < math.inf for v in values)
                        or sorted(values) != values):
                    raise ValueError("invalid first-token percentiles")
    return full + refill


def summarize(report):
    runs = report["runs"]
    policies = report.get("policies", ["continuous"] * len(runs))
    timed = "arrival_rate" in report
    allowed = {"arrivals"} if timed else {"continuous", "waves"}
    if not runs or len(runs) != len(policies) or set(policies) - allowed:
        raise ValueError("missing runs or invalid policies")
    if timed:
        rate = report["arrival_rate"]
        custom = report.get("arrival_source") == "trace"
        # A trace can be slower than one request per second or have zero span.
        valid = (type(rate) in (int, float) and math.isfinite(rate)
                 and (rate > 0 if custom else rate >= 1))
        if not report.get("arrival_sha256") or not (valid or (custom and rate is None)):
            raise ValueError("invalid arrival experiment")
    cpu = report.get("cpu_seconds")
    if "host_cpu" in report:
        if cpu is not None or report["engine"] == "native":
            raise ValueError("cannot combine native and process tree accounting")
        cpu = host_seconds(report["host_cpu"], runs)
    if cpu is not None and (not isinstance(cpu, list) or len(cpu) != len(runs)
                            or any(type(t) not in (int, float) or not 0 <= t < math.inf for t in cpu)):
        raise ValueError("invalid process CPU readings")
    activity = report.get("gpu_active_pct")
    if "gpu_active_pct" in report and (
            not isinstance(activity, list) or len(activity) != len(runs)
            or any(type(pct) not in (int, float) or not 0 <= pct <= 100 for pct in activity)):
        raise ValueError("invalid GPU activity readings")
    requests = runs[0]["requests"]
    clocks = first_token_clocks(runs, policies, report.get("clients"))
    post_dispatch = "post_dispatch_ttft_p95_ms" in runs[0]
    for run in runs:
        sec = run["seconds"]
        if ("post_dispatch_ttft_p95_ms" in run) != post_dispatch:
            raise ValueError("incomplete dispatch measurements")
        if post_dispatch:
            after = run["post_dispatch_ttft_p95_ms"]
            if not timed or type(after) not in (float, int) or not 0 <= after <= run["ttft_p95_ms"]:
                raise ValueError("invalid time from dispatch to first token")
        if (requests < 1 or run["requests"] != requests or
                (timed and not 0 <= run["dispatch_p95_ms"] <= run["ttft_p95_ms"]) or
                not 0 <= run["strict_hits"] <= requests or not 0 < sec < math.inf or
                not requests <= run["output_tokens"] <= requests * report["max_tokens"] or
                not 0 <= run["ttft_p95_ms"] <= run["latency_p95_ms"] < math.inf):
            raise ValueError("invalid run totals")
    for policy in dict.fromkeys(policies):
        group = [run for run, label in zip(runs, policies) if label == policy]
        hits = [r["strict_hits"] for r in group]
        seconds = sum(r["seconds"] for r in group)
        tokens = sum(r["output_tokens"] for r in group)
        extra = dict(poll_us=report.get("poll_us", ""),
                     prefill_delay_steps=report.get("prefill_delay_steps", ""), cpu_cores="")
        # Preserve the CSV schema of studies recorded before this setting.
        if "prefill_delay_min_decode" in report:
            extra["prefill_delay_min_decode"] = report["prefill_delay_min_decode"]
        for key in clocks:
            if key != "ttft_p95_ms" and key in group[0]:
                extra["mean_" + key] = mean(r[key] for r in group)
        if cpu is not None and (report["engine"] == "native" or "host_cpu" in report):
            elapsed_cpu = sum(t for t, p in zip(cpu, policies) if p == policy)
            extra["cpu_cores"] = elapsed_cpu / seconds
            if "host_cpu" in report:
                extra["cpu_us_per_token"] = 1e6 * elapsed_cpu / tokens
        if activity is not None:
            active = sum(pct * run["seconds"] for pct, run, p in zip(activity, runs, policies) if p == policy)
            extra["gpu_active_pct"] = active / seconds
        if "graph_options" in report:
            extra["graph_options"] = json.dumps(report["graph_options"], sort_keys=True, separators=(",", ":"))
        if timed:
            extra.update(arrival_rate=report["arrival_rate"],
                         mean_dispatch_p95_ms=mean(r["dispatch_p95_ms"] for r in group))
            if post_dispatch:
                extra["mean_post_dispatch_ttft_p95_ms"] = mean(r["post_dispatch_ttft_p95_ms"] for r in group)
        yield dict(policy=policy, repeats=len(group), questions=requests, min_correct=min(hits),
                   max_correct=max(hits), seconds=seconds / len(group), correct_s=sum(hits) / seconds,
                   output_tokens_s=tokens / seconds,
                   mean_ttft_p95_ms=mean(r["ttft_p95_ms"] for r in group),
                   mean_latency_p95_ms=mean(r["latency_p95_ms"] for r in group), **extra)


def compare(reports):
    baseline = None
    for source, report in reports:
        native = report["engine"] == "native"
        flash = report["engine"] == "flash"
        fields = COMMON if native else COMMON + CLIENT
        defaults = report.get("engine_defaults", False)
        if defaults:
            fields = tuple(k for k in fields if k not in ENGINE_LIMITS)
        signature = {k: report[k] for k in fields}
        if native:
            signature.update({k: report.get(k) for k in ("model", "slots", "context", "rows", "warmup",
                                                          "warmup_questions", "warmup_cap")})
            signature["clients"] = report.get("clients", report.get("slots"))
        signature.update(native=native, engine_defaults=defaults, qwen35=report.get("qwen35", False),
                         arrival_rate=report.get("arrival_rate"), arrival_sha256=report.get("arrival_sha256"),
                         warmup_per_policy=report.get("warmup_per_policy", 0))
        for totals in summarize(report):
            signature["requests"] = totals["questions"]
            if baseline is None:
                baseline = signature.copy()
            if signature != baseline:
                diff = [k for k in signature.keys() | baseline.keys()
                        if signature.get(k) != baseline.get(k)]
                raise ValueError(f"{source}: different workload or client settings {sorted(diff)}")
            if defaults:
                totals.update(engine_defaults=True, **{k: report[k] for k in ENGINE_LIMITS})
            yield dict(source=source, engine=report["engine"],
                       draft_tokens=report.get("draft_tokens", ""),
                       draft_vocab=report["draft_vocab"] if report.get("draft_tokens") else "",
                       verification=report.get("verification", ""),
                       depth=report.get("depth", "") if flash or native else "",
                       disable_overlap=report.get("disable_overlap", "") if not (flash or native) else "",
                       **totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    # Validate all inputs before writing any rows.
    rows = list(compare((p.stem, json.loads(p.read_text())) for p in args.paths))
    writer = csv.DictWriter(sys.stdout, list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
