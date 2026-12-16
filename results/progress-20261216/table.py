"""Print pass means from the two polling orders and the separate peer run."""
import json
from pathlib import Path
from statistics import mean


def row(paths, clients, interval):
    docs = [json.loads(path.read_text()) for path in paths]
    size = 1319 if clients == 64 else 64
    repeat = 3 if clients == 64 else 2
    for d in docs:
        if (d["clients"] != clients or not d["engine_defaults"] or d.get("poll_us") != interval
                or len(d["runs"]) != repeat or len(d["host_cpu"]) != repeat
                or any(r["requests"] != size for r in d["runs"])
                or any(s["allowed_cpus"] != 12 for s in d["host_cpu"])):
            raise ValueError(f"unexpected settings for {paths}")
    runs = [run for d in docs for run in d["runs"]]
    cpu = [s["ticks"] / s["ticks_per_second"] for d in docs for s in d["host_cpu"]]
    hits = [r["strict_hits"] for r in runs]
    wait = "default" if interval is None else f"{interval} µs"
    stats = [mean(r[k] for r in runs) for k in ("correct_s", "ttft_p95_ms", "itl_p95_ms")]
    model = docs[0]["model"]
    if docs[0].get("qwen35"):
        model = "Qwen3.5-0.8B " + ("MTP" if docs[0]["draft_tokens"] else "AR")
    print(model, docs[0]["engine"], clients, wait, f"{min(hits)}–{max(hits)}",
          f"{mean(cpu):.2f}", *(f"{x:.3f}" for x in stats), sep=" | ")
    return docs


def main():
    root = Path(__file__).with_name("reports")
    print("Model | Engine | Clients | Wait | Hits | CPU s | Correct/s | First p95 ms | Gap p95 ms")
    for model, clients in (("0.6b", 64), ("4b", 64), ("qwen35-ar", 64), ("qwen35-mtp", 64),
                           ("single", 1)):
        docs = []
        for us in (0, 50):
            docs += row([root / f"{model}-{us}-{tag}.json" for tag in "ab"], clients, us)
        for key in ("workload_sha256", "model", "version", "text_decoder", "seed", "warmup",
                    "depth", "rows", "slots", "context", "max_tokens"):
            if len({d[key] for d in docs}) != 1:
                raise ValueError(f"unmatched {key} in {model}")
        if model.startswith("qwen35"):
            draft = int(model == "qwen35-mtp")
            if any(not d["qwen35"] or d["draft_tokens"] != draft for d in docs):
                raise ValueError(f"wrong decoding mode in {model}")
            if len({r["completion_sha256"] for d in docs for r in d["runs"]}) != 1:
                raise ValueError(f"output IDs changed in {model}")
    peers = [row([root / f"peer-{name}.json"], 64, wait)[0]
             for name, wait in (("vllm", None), ("flash", 50))]
    if peers[0]["workload_sha256"] != peers[1]["workload_sha256"]:
        raise ValueError("different peer prompts")


if __name__ == "__main__":
    main()
