"""Rebuild the engine-defaults comparison from per-pass timings and question grades."""

import csv
import math
import sys
from functools import partial
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from trials import Trials, aggregate, require
from compare_serving import host_seconds

VERSIONS = {
    "flash": "c9a2b57e88af56835c7103d3f67153a69e3c21ceca28e69a0ce2b7c5aad52e9f",
    "vllm": "0.34.0",
    "sglang": "1.0.0",
}
MODELS = {
    "qwen3-0.6b": "qwen3_0_6b",
    "qwen3-1.7b": "Qwen3-1.7B",
    "qwen3-4b": "Qwen3-4B",
    "qwen3.5-0.8b": "weights",
}
CLIENTS = (8, 16, 32, 64)
PASSES = {"all": (0, 1, 2), "first": (0,), "repeat": (1, 2)}
MTP = {
    "vllm": dict(speculative_config=dict(method="mtp", num_speculative_tokens=1)),
    "sglang": dict(speculative_algorithm="EAGLE", speculative_num_steps=1,
                   speculative_eagle_topk=1, speculative_num_draft_tokens=2),
}


def check(family, case, doc):
    engine, _, suffix = case.partition("-")
    hybrid = family == "qwen3.5-0.8b"
    draft = int(suffix or 0)
    label = (family, doc["clients"], case)
    require(doc["engine_defaults"] and doc["model"] == MODELS[family]
            and doc["engine"] == engine and doc["version"] == VERSIONS[engine]
            and doc["sampling"] == {} and not doc.get("disable_overlap")
            and doc["warmup_questions"] == 128 and doc["warmup_cap"] == (64 if hybrid else 512)
            and doc.get("draft_tokens") == (draft if hybrid else None)
            and doc.get("draft_vocab") == (248320 if hybrid else None)
            and not doc.get("graph_options") and not doc.get("speculative_config")
            and doc["prefix_cache"] == (engine != "flash"), label)
    require(all(x["allowed_cpus"] == 12 for x in doc["host_cpu"]), label)
    if engine == "flash":
        require(doc["settings"] == {} and doc["text_decoder"] == "tokenizers 0.23.2"
                and doc["depth"] == 2 and doc["slots"] == 128
                and doc["rows"] == 8192 and doc["context"] == 2048
                and doc["poll_us"] == doc["prefill_delay_steps"] == doc["prefill_delay_min_decode"] == 0
                and doc.get("verification") == ("mtp" if draft else None), label)
    else:
        require(doc["engine_options"] == (MTP[engine] if draft else {})
                and doc["context"] == (262144 if hybrid else 40960), label)
        if engine == "vllm":
            require(doc["scheduler"] == {"async_scheduling": True}
                    and doc["slots"] == 128 and doc["rows"] == 2048, label)
        else:
            require(doc["scheduler"] == {"disable_overlap_schedule": False}
                    and doc["slots"] == (48 if draft else None) and doc["rows"] == 8192
                    and not doc["incremental_streaming_output"], label)
    for run in doc["runs"]:
        require(0 <= run["strict_hits"] <= run["strict_answers"] <= run["requests"]
                and 0 <= run["stopped"] <= run["requests"]
                and run["requests"] <= run["output_tokens"] <= run["requests"] * doc["max_tokens"]
                and math.isclose(run["questions_s"] * run["seconds"], run["requests"]), label)


def measurements(family, clients, case, pair, phase):
    indices = PASSES[phase]
    runs = [doc["runs"][i] for doc, _ in pair for i in indices]
    cpu = [host_seconds(doc["host_cpu"], doc["runs"]) for doc, _ in pair]
    host = sum(samples[i] for samples in cpu for i in indices)
    pooled = aggregate(runs)
    seconds = sum(r["seconds"] for r in runs)
    hits = sum(r["strict_hits"] for r in runs)
    tokens = sum(r["output_tokens"] for r in runs)
    count = sum(r["requests"] for r in runs)
    return dict(
        model=family, clients=clients, case=case, phase=phase, passes=len(runs),
        correct_s=pooled["correct"], output_tokens_s=pooled["tokens"],
        min_correct=min(r["strict_hits"] for r in runs),
        max_correct=max(r["strict_hits"] for r in runs),
        correct_pct=100 * hits / count, tokens_per_request=tokens / count,
        capped=count - sum(r["stopped"] for r in runs),
        first_p95_ms=pooled["first"], gap_p95_ms=pooled["gap"],
        refill_p95_ms=median(r["refill_ttft_p95_ms"] for r in runs),
        latency_p95_ms=median(r["latency_p95_ms"] for r in runs),
        cpu_cores=host / seconds, cpu_us_per_token=1e6 * host / tokens,
        order_a_correct_s=aggregate([pair[0][0]["runs"][i] for i in indices])["correct"],
        order_b_correct_s=aggregate([pair[1][0]["runs"][i] for i in indices])["correct"],
    )


def summary():
    trials = Trials(ROOT)
    for family in MODELS:
        suffixes = ("-0", "-1") if family == "qwen3.5-0.8b" else ("",)
        cases = [engine + suffix for suffix in suffixes for engine in VERSIONS]
        for clients in CLIENTS:
            suite = f"{family}/scale-{clients}"
            pairs = trials.pairs(suite, cases, partial(check, family))
            for case, pair in pairs.items():
                for phase in PASSES:
                    yield measurements(family, clients, case, pair, phase)
    trials.finish()


def main():
    rows = list(summary())
    writer = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
