"""Recompute both Qwen3-8B process orders and the separate KV growth check."""

import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from trials import Trials, aggregate, require
from compare_serving import host_seconds


def check(engine, d):
    flash = engine == "flash"
    require(d["model"] == "Qwen3-8B" and d["engine"] == engine and d["clients"] == 64
            and d["engine_defaults"] and d["warmup_questions"] == 128 and d["warmup_cap"] == 512
            and d["prefix_cache"] == (not flash) and d["context"] == (2048 if flash else 40960)
            and all(cpu["allowed_cpus"] == 12 for cpu in d["host_cpu"]), engine)
    if flash:
        require(d["poll_us"] == 50 and not d["settings"] and d["depth"] == 2, engine)
    else:
        require(d["version"] == {"vllm": "0.34.0", "sglang": "1.0.0"}[engine]
                and not d["engine_options"], engine)


def show(label, pairs, passes):
    for engine, pair in pairs.items():
        require(len({d["version"] for d, _ in pair}) == 1, engine)
        runs = [d["runs"][i] for d, _ in pair for i in passes]
        cpu = [host_seconds(d["host_cpu"], d["runs"]) for d, _ in pair]
        stats = aggregate(runs)
        values = [stats[key] for key in ("correct", "tokens", "first", "gap")]
        values.append(mean(samples[i] for samples in cpu for i in passes))
        print(label, engine, stats["score"], *(f"{x:.2f}" for x in values), sep=" | ")


def first_hits(entry):
    _, outcomes = entry
    flags, _ = outcomes[0]
    return {i for i, flag in enumerate(flags) if flag == "+"}


def main():
    trials = Trials(ROOT)
    orders = trials.pairs("qwen3-8b/scale-64", ("flash", "vllm", "sglang"), check)
    growth = trials.pairs("qwen3-8b/growth", ("flash",), check, orders=("a",))
    trials.finish()
    flash = orders["flash"] + growth["flash"]
    require(len({r["completion_sha256"] for d, _ in flash for r in d["runs"]}) == 1,
            "Flash Exec output IDs")
    print("Pass | Engine | Hits | Correct/s | Tokens/s | First p95 ms | Gap p95 ms | CPU s")
    show("First", orders, (0,))
    show("Repeat", orders, (1, 2))
    show("Combined", orders, (0, 1, 2))
    show("KV growth", growth, (0, 1, 2))
    for engine in ("vllm", "sglang"):
        for tag, ours, theirs in zip("ab", orders["flash"], orders[engine], strict=True):
            a, b = first_hits(ours), first_hits(theirs)
            print(f"First {tag} vs {engine}: Flash Exec only {len(a - b)}, peer only {len(b - a)}")


if __name__ == "__main__":
    main()
