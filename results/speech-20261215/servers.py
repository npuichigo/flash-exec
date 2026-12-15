"""Compare continuous Omni servers and diffusion replay strategies."""

import argparse
from pathlib import Path

from load_records import HERE, pack, warm_completions
from streams import export
from waveform import LOADS, PASSES, aggregate, measurements

DATA = HERE / "servers"
ENGINES = {
    "sdpa": "Flash Exec · SDPA",
    "cuda": "Flash Exec · direct KV",
    "early": "Flash Exec · direct KV, first 24",
    "vllm": "vLLM-Omni",
}
GRAPHS = {
    "step": "One step per replay",
    "conditional": "Conditional loop",
    "window": "Unrolled window",
}

LIMITS = {
    "one-serial": "Serial · one waveform row",
    "one-overlap": "Overlap · one waveform row",
    "many-serial": "Serial · batched waveform",
    "many-overlap": "Overlap · batched waveform",
}
CASES = ENGINES | GRAPHS | LIMITS


def settings(name):
    if name == "vllm":
        return None
    config = {
        "schedule": "serial" if name.endswith("-serial") else "overlap",
        "replay_streams": 3,
        "decode_attention": "sdpa" if name == "sdpa" else "cuda",
        "first_window": 24 if name == "early" else 48,
        "window": 96,
        "diffusion": name if name in GRAPHS else "step",
    }
    if name.startswith("one-"):
        config["waveform_max_batch"] = 1
    return config


def collect(source, target, name, run):
    config = settings(name)
    if config:
        return export(source, target, name, run, configuration=config)
    target.mkdir(exist_ok=True, parents=True)
    if warm_completions(source / "warmup.jsonl") != {n: n for n in LOADS}:
        raise ValueError("unexpected warmups")
    pack(source / "checked.jsonl", target / f"{name}-{run}.csv", True, True, clients=LOADS)
    return dict(measurements(name, run, root=target))


def study(root=DATA):
    return {
        name: [
            dict(measurements(name, run, root=root, configuration=settings(name)))
            for run in PASSES
        ]
        for name in CASES
    }


def table(data, names):
    yield "| Clients | Configuration | Req/s | Audio s/s | Text | First PCM | Gap-free | p95 | Full | Length |"
    yield "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for n in LOADS:
        for name, label in names.items():
            a = aggregate(data[name], n)
            yield (
                f"| {n} | {label} | {a['rate']:.3f} | {a['audio']:.2f} | "
                f"{a['first_text']:.3f} | {a['first']:.2f} | {a['start']:.2f} | "
                f"{a['tail']:.2f} | {a['finish']:.2f} | {a['duration']:.2f} |"
            )


def activity(data):
    for n in LOADS:
        for name, label in LIMITS.items():
            a = aggregate(data[name], n)
            if (
                name.startswith("many-")
                and n == 16
                and any(run[n]["peak"] < 2 for run in data[name])
            ):
                raise ValueError(f"no shared waveform replay for {name}")
            yield (
                f"| {n} | {label} | {a['replays']} | {a['events']} | "
                f"{a['shared']} | {a['peak']} | {a['positions']:,} |"
            )


def report(data):
    lines = [
        "# Qwen2.5-Omni-3B served under load",
        "",
        "[Setup and interpretation](../servers.md) · [Rebuild](../servers.py)",
        "",
        "Each entry is the median of three passes with 24 measured replies",
        "per load. All 2,376 replies passed the text and speech checks.",
        "Latency columns are in seconds. Text and first PCM are the medians",
        "of time to first text and audio. Gap-free and p95 measure the median",
        "and 95th percentile of the earliest uninterrupted playback start.",
        "Full is median response time. Length is mean audio duration.",
        "",
        "## Server comparison",
        "",
        *table(data, ENGINES),
        "",
        "## Diffusion graphs",
        "",
        "These passes used a different H100. Each run uses direct KV access",
        "and the same 48-code first window. Only diffusion capture changes.",
        "",
        *table(data, GRAPHS),
        "",
        "## Waveform batching and dependencies",
        "",
        "All four configurations use the direct KV decoder, three streams,",
        "16 live slots and the same code budget on the server comparison GPU.",
        "Each single-row run limits only the renderer. The Talker and Thinker",
        "can still combine work across requests.",
        "",
        *table(data, LIMITS),
        "",
        "Each replay runs on one width. Events count client audio chunks",
        "and shared counts chunks rendered with another client. Peak is the",
        "largest number of real requests in one replay. Positions include",
        "context and padded lanes. Values are medians of three pass counts.",
        "",
        "| Clients | Schedule | Replays | Events | Shared | Peak | Positions |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        *activity(data),
        "",
        "## Individual passes",
        "",
        "Wall includes the initial stagger and final drain. Events count",
        "audio chunks. Positions include both context and padded lanes.",
        "",
    ]
    for name, label in CASES.items():
        lines.extend([f"### {label}", ""])
        for run, series in enumerate(data[name], 1):
            stem = f"{name}-{run}"
            link = f"Pass {run} · [Requests]({stem}.csv)"
            if name != "vllm":
                link += f" · [Batches]({stem}-batches.csv) · [Replays]({stem}-replays.csv)"
            lines += [
                link,
                "",
                "| Clients | Wall | Req/s | Audio s/s | First PCM | Gap-free | p95 | Full | Length | Events | Positions |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for n, a in series.items():
                positions = f"{a['positions']:,}" if "positions" in a else "–"
                lines.append(
                    f"| {n} | {a['wall']:.2f} | {a['rate']:.3f} | {a['audio']:.2f} | "
                    f"{a['first']:.2f} | {a['start']:.2f} | {a['tail']:.2f} | {a['finish']:.2f} | "
                    f"{a['duration']:.2f} | {a['chunks']} | {positions} |"
                )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--extract", type=Path, help="client directory with checked.jsonl")
    parser.add_argument("--directory", type=Path, default=DATA)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--pass-number", type=int, choices=PASSES)
    args = parser.parse_args()
    if args.extract:
        if not args.case or not args.pass_number:
            parser.error("supply --case and --pass-number with --extract")
        collect(args.extract, args.directory, args.case, args.pass_number)
        return
    if args.case or args.pass_number:
        parser.error("--case and --pass-number need --extract")
    result = report(study(args.directory))
    path = args.directory / "README.md"
    if args.check:
        if path.read_text() != result:
            raise SystemExit(f"out of date {path}")
    else:
        path.write_text(result)


if __name__ == "__main__":
    main()
